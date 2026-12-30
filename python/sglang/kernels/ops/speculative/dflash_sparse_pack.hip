// pack_shard_topk's contract in one launch on wave32 gfx12 (gfx1250): the exact top-W of each contiguous fp32
// vocab-shard row on merge_shard_topk's order-preserving key, ties at the W-th key to the lowest columns, written as
// [W float bits | W global ids + bit 31] int32. One 1024-lane block per row; the row stays in registers.
//
// 1. Each lane loads CPT consecutive columns (16-byte loads) and keeps its maximum key.
// 2. Threshold: one 11-bit histogram pass over the lane maxima gives T0 = the lower edge of the digit holding the
//    W-th largest maximum. At least W lanes own a key >= T0, so the top W keys are all >= T0 and the exact select
//    below only counts keys >= T0 (a few hundred on real logits instead of the whole row).
// 3. Exact radix select over the keys >= T0 in 11/11/10-bit digits (LDS histogram, one wave scans it), stopping
//    early once the digit's whole bucket is taken.
// 4. Compaction in column order: keys above the W-th first, then the lowest-column ties; one block scan.

#include <hip/hip_runtime.h>
#include <stdint.h>

#if defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE != 32
#error "dflash_sparse_pack.hip assumes wave32"
#endif

namespace {

constexpr int kThreads = 1024;  // _PACK_HIP_THREADS in dflash_sparse_verify.py
constexpr int kWave = 32;
constexpr int kWaves = kThreads / kWave;
constexpr int kBins = 2048;
// Each lane of the scanning wave owns 64 consecutive bins; 4 pad words per 64 keep its 16-byte reads
// at most 2-way bank conflicted.
constexpr int kLaneBins = kBins / kWave;
constexpr int kLaneStride = kLaneBins + 4;

__device__ __forceinline__ int hist_slot(uint32_t bin) { return int(bin + 4 * (bin >> 6)); }

// merge_shard_topk's key (xb >= 0 ? xb : xb ^ 0x7FFFFFFF as int32), sign-flipped to compare as uint32.
__device__ __forceinline__ uint32_t to_ukey(uint32_t xb) {
  const int32_t k = int32_t(xb);
  return uint32_t(k >= 0 ? k : (k ^ 0x7FFFFFFF)) ^ 0x80000000u;
}

__device__ __forceinline__ uint32_t from_ukey(uint32_t u) {
  const int32_t k = int32_t(u ^ 0x80000000u);
  return uint32_t(k >= 0 ? k : (k ^ 0x7FFFFFFF));
}

// Wave 0 only: the bin holding the k_rem-th largest counted key, the count of keys in higher bins and the bin's own
// count, into sel[0..2]; then clears the histogram for the next pass.
__device__ void wave_select(int* hist, int k_rem, int lane, int* sel) {
  int4* own = reinterpret_cast<int4*>(hist + lane * kLaneStride);
  int group[kLaneBins / 4];
  int sum = 0;
#pragma unroll
  for (int i = 0; i < kLaneBins / 4; ++i) {
    const int4 v = own[i];
    group[i] = v.x + v.y + v.z + v.w;
    sum += group[i];
  }
  // Inclusive suffix sum over lanes: keys in this lane's bins and every higher lane's.
  int suffix = sum;
#pragma unroll
  for (int d = 1; d < kWave; d <<= 1) {
    const int t = __shfl_down(suffix, d, kWave);
    if (lane + d < kWave) suffix += t;
  }
  int run = suffix - sum;
  if (run < k_rem && suffix >= k_rem) {
    int g = 0;
#pragma unroll
    for (int i = kLaneBins / 4 - 1; i >= 0; --i) {
      if (run + group[i] >= k_rem) {
        g = i;
        break;
      }
      run += group[i];
    }
    const int4 v = own[g];
    const int h[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int j = 3; j >= 0; --j) {
      if (run + h[j] >= k_rem) {
        sel[0] = lane * kLaneBins + 4 * g + j;
        sel[1] = run;
        sel[2] = h[j];
        break;
      }
      run += h[j];
    }
  }
#pragma unroll
  for (int i = 0; i < kLaneBins / 4; ++i) own[i] = make_int4(0, 0, 0, 0);
}

// logits [rows, n_cols] fp32 (rows 16-byte aligned, n_cols % 4 == 0), out [rows, 2 * w] int32; one block per row.
// cpt = columns per lane (a multiple of 4, <= kMaxCpt) with ceil(n_cols / cpt) >= w lanes owning a column.
// scale: the logit scale where the head left it to its reader, else 1.
template <int kMaxCpt>
__device__ __forceinline__ void pack_topk(
    const float* __restrict__ logits,
    int* __restrict__ out,
    int n_cols,
    int row_stride,
    int col_offset,
    int w,
    int cpt,
    float scale) {
  __shared__ __attribute__((aligned(16))) int hist[kWave * kLaneStride];
  __shared__ int sel[4];
  __shared__ uint32_t wave_sums[kWaves];

  const int tid = threadIdx.x;
  const int lane = tid & (kWave - 1);
  const int wave = tid / kWave;
  for (int i = tid; i < kWave * kLaneStride; i += kThreads) hist[i] = 0;

  const float* src = logits + int64_t(blockIdx.x) * row_stride;
  const int c0 = tid * cpt;
  const int nv = max(0, min(cpt, n_cols - c0));
  uint32_t u[kMaxCpt];
  uint32_t lane_max = 0;
#pragma unroll
  for (int q = 0; q < kMaxCpt / 4; ++q) {
    if (4 * q < nv) {
      const float4 v = *reinterpret_cast<const float4*>(src + c0 + 4 * q);
      u[4 * q + 0] = to_ukey(__float_as_uint(v.x * scale));
      u[4 * q + 1] = to_ukey(__float_as_uint(v.y * scale));
      u[4 * q + 2] = to_ukey(__float_as_uint(v.z * scale));
      u[4 * q + 3] = to_ukey(__float_as_uint(v.w * scale));
      lane_max = max(lane_max, max(max(u[4 * q], u[4 * q + 1]), max(u[4 * q + 2], u[4 * q + 3])));
    } else {
      u[4 * q + 0] = u[4 * q + 1] = u[4 * q + 2] = u[4 * q + 3] = 0;
    }
  }
  __syncthreads();

  // Threshold T0 from the lane maxima.
  if (nv > 0) atomicAdd(&hist[hist_slot(lane_max >> 21)], 1);
  __syncthreads();
  if (wave == 0) wave_select(hist, w, lane, sel);
  __syncthreads();
  const uint32_t t0 = uint32_t(sel[0]) << 21;

  // Exact select over the keys >= t0.
  uint32_t prefix = 0, prefix_mask = 0;
  int k_rem = w;
  bool whole_bucket = false;
#pragma unroll
  for (int pass = 0; pass < 3; ++pass) {
    const int shift = pass == 0 ? 21 : (pass == 1 ? 10 : 0);
    const uint32_t digit_mask = pass == 2 ? 1023u : 2047u;
#pragma unroll
    for (int j = 0; j < kMaxCpt; ++j) {
      if (j < nv && u[j] >= t0 && (u[j] & prefix_mask) == prefix)
        atomicAdd(&hist[hist_slot((u[j] >> shift) & digit_mask)], 1);
    }
    __syncthreads();
    if (wave == 0) wave_select(hist, k_rem, lane, sel);
    __syncthreads();
    const int bin = sel[0], above = sel[1], count = sel[2];
    prefix |= uint32_t(bin) << shift;
    prefix_mask |= digit_mask << shift;
    k_rem -= above;
    if (count == k_rem) {
      whole_bucket = true;
      break;
    }
  }
  // whole_bucket: every key >= prefix is taken (exactly w). Otherwise prefix is the w-th key itself, held by more
  // than k_rem columns: keys above it, then its lowest k_rem columns.
  const int take = whole_bucket ? 0 : k_rem;

  uint32_t n_gt = 0, n_eq = 0;
#pragma unroll
  for (int j = 0; j < kMaxCpt; ++j) {
    if (j < nv) {
      n_gt += whole_bucket ? (u[j] >= prefix) : (u[j] > prefix);
      n_eq += !whole_bucket && u[j] == prefix;
    }
  }
  // Block exclusive scan of (n_gt | n_eq << 16): n_gt sums to < w, n_eq to <= n_cols < 65536.
  const uint32_t packed = n_gt | (n_eq << 16);
  uint32_t incl = packed;
#pragma unroll
  for (int d = 1; d < kWave; d <<= 1) {
    const uint32_t t = __shfl_up(incl, d, kWave);
    if (lane >= d) incl += t;
  }
  if (lane == kWave - 1) wave_sums[wave] = incl;
  __syncthreads();
  uint32_t excl = incl - packed;
  for (int i = 0; i < wave; ++i) excl += wave_sums[i];
  int gt_slot = int(excl & 0xFFFFu);
  int eq_rank = int(excl >> 16);

  int* dst = out + int64_t(blockIdx.x) * 2 * w;
  const int eq_base = w - take;
#pragma unroll
  for (int j = 0; j < kMaxCpt; ++j) {
    if (j < nv) {
      const bool gt = whole_bucket ? (u[j] >= prefix) : (u[j] > prefix);
      int slot = -1;
      if (gt) {
        slot = gt_slot++;
      } else if (!whole_bucket && u[j] == prefix) {
        if (eq_rank < take) slot = eq_base + eq_rank;
        ++eq_rank;
      }
      if (slot >= 0) {
        dst[slot] = int(from_ukey(u[j]));
        dst[w + slot] = int(uint32_t(c0 + j + col_offset) | 0x80000000u);  // ID_TAG in dflash_sparse_verify.py
      }
    }
  }
}

}  // namespace

// Columns per lane, _PACK_HIP_MAX_CPT: a shard of up to 32768 columns, or of up to 53248 (a 200K vocabulary on TP4).
#define PACK_KERNEL(name, max_cpt)                                                                                 \
  extern "C" __global__ __launch_bounds__(kThreads) void name(                                                     \
      const float* __restrict__ logits, int* __restrict__ out, int n_cols, int row_stride, int col_offset, int w,  \
      int cpt, float scale) {                                                                                      \
    pack_topk<max_cpt>(logits, out, n_cols, row_stride, col_offset, w, cpt, scale);                                \
  }
PACK_KERNEL(dflash_sparse_pack_topk, 32)
PACK_KERNEL(dflash_sparse_pack_topk_wide, 52)
