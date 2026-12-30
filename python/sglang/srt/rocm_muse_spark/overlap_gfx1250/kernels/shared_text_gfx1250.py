# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Taken from vLLM (AMD's Muse Spark kernels, vllm/models/muse_spark/amd/ops and vllm/models/ergo/amd/ops); edits are marked "sglang:".
"""Pieces of kernel text that more than one launch of this package uses, put into the sources as they stand."""

# Tags in memory that launches wait for: read, written and counted past the caches of a chiplet.
TAGS = r"""#ifndef HAND
#define HAND "SCOPE_DEV"
#endif
__device__ inline unsigned tag_load(const unsigned *p) {
  unsigned v;
  asm volatile("global_load_b32 %0, %1, off scope:" HAND "\n\ts_wait_loadcnt 0x0" : "=v"(v) : "v"(p) : "memory");
  return v;
}
__device__ inline void tag_store(unsigned *p, unsigned v) {
  asm volatile("global_store_b32 %0, %1, off scope:" HAND : : "v"(p), "v"(v) : "memory");
}
__device__ inline void tag_add(unsigned *p) {
  asm volatile("global_atomic_add_u32 %0, %1, off scope:" HAND : : "v"(p), "v"(1u) : "memory");
}"""

# Words of a row: BF16 pairs and FP32 sums, the sum over a wave and over a group, and rows sent to another card.
WORDS = r"""typedef unsigned v4 __attribute__((ext_vector_type(4)));
typedef float f4 __attribute__((ext_vector_type(4)));
typedef int i4 __attribute__((vector_size(16)));
typedef __attribute__((address_space(1))) i4 gi4;
typedef __attribute__((address_space(3))) i4 li4;
constexpr int H = 8192, W = 4, NT = 512, NW = 16, ROWB = 16384, MAXR = 512;
constexpr int BESIDE = 32;
__device__ inline float lo(unsigned w) { return __builtin_bit_cast(float, w << 16); }
__device__ inline float hi(unsigned w) { return __builtin_bit_cast(float, w & 0xffff0000u); }
typedef __bf16 b2 __attribute__((vector_size(4)));
__device__ inline float bf(float f) { return (float)(__bf16)f; }
__device__ inline unsigned pack(float a, float b) { return __builtin_bit_cast(unsigned, b2{(__bf16)a, (__bf16)b}); }
__device__ inline float wave_sum(float v) {
  for (int n = 16; n; n >>= 1) v += OTHER_LANE(v, n);
  return v;
}
__device__ inline void meet() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
__device__ inline float row_sum(float v, float *part) {
  v = wave_sum(v);
  int t = threadIdx.x;
  if ((t & 31) == 0) part[t >> 5] = v;
  meet();
  float s[NW];
#pragma unroll
  for (int i = 0; i < NW; i++) s[i] = part[i];
#pragma unroll
  for (int n = NW / 2; n; n >>= 1)
#pragma unroll
    for (int i = 0; i < n; i++) s[i] = s[2 * i] + s[2 * i + 1];
  return s[0];
}
__device__ inline void put(char *p, v4 v) {
  asm volatile("global_store_b128 %0, %1, off scope:SCOPE_SYS" : : "v"(p), "v"(v) : "memory");
}"""

# What both boundaries do with a row: the ranks' parts added, norms, the residual, and the row in MXFP8.
OWN_SUMS = r"""#ifndef MB_LOAD
#define MB_LOAD "SCOPE_SYS"
#endif
#define ASK(K, OFF) "s_and_b32 exec_lo, %[all], %[m" #K "]\n\tglobal_load_b128 %[v" #K "], %[at], off offset:" #OFF " scope:" MB_LOAD "\n\t"
#define PACK(K) [v##K] "+&v"(o[K])
#define MASK(K) [m##K] "s"(open[K])
__device__ inline void ask(v4 *o, const char *at, const unsigned *open) {
  unsigned all;
  asm volatile("s_mov_b32 %[all], exec_lo\n\t" ASK(0, 0) ASK(1, 8192) ASK(2, 16384) ASK(3, 24576) ASK(4, 32768) ASK(5, 40960) ASK(6, 49152) ASK(7, 57344)
               "s_mov_b32 exec_lo, %[all]\n\ts_wait_loadcnt 0x0"
               : [all] "=&s"(all), PACK(0), PACK(1), PACK(2), PACK(3), PACK(4), PACK(5), PACK(6), PACK(7)
               : [at] "v"(at), MASK(0), MASK(1), MASK(2), MASK(3), MASK(4), MASK(5), MASK(6), MASK(7)
               : "memory", "scc");
}
__device__ inline void lds_to_stores(void *word) {
  asm volatile("s_wait_asynccnt 0x0\n\ts_wait_dscnt 0x0" : : : "memory");
  if ((threadIdx.x & 31) < 6) asm volatile("s_wait_alu depctr_va_vdst(0)\n\tds_or_b32 %0, %1\n\ts_wait_alu depctr_vm_vsrc(0)" : : "v"((unsigned)(unsigned long)(li4 *)word), "v"(0) : "memory");
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
}
__device__ inline bool gap(v4 v) { return v.x == ~0u || v.y == ~0u || v.z == ~0u || v.w == ~0u; }
__device__ inline v4 sendable(v4 v) {
  return v4{v.x == ~0u ? ~1u : v.x, v.y == ~0u ? ~1u : v.y, v.z == ~0u ? ~1u : v.z, v.w == ~0u ? ~1u : v.w};
}

struct Norms {
  f4 a[4], b[4], c[4], next[4];
  float cc;
  __device__ inline void weights(const f4 *pw, const f4 *bc, const f4 *rc, const f4 *nw, int t) {
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const int i = (t + (k >> 1) * NT) * 2 + (k & 1);
      a[k] = pw ? pw[i] : f4{1, 1, 1, 1}; b[k] = bc[i]; c[k] = rc[i]; next[k] = nw[i];
    }
  }
  __device__ inline void residual(const f4 (&res)[4]) {
    float q = 0;
#pragma unroll
    for (int k = 0; k < 4; k++) {
      b[k] *= a[k]; c[k] *= res[k]; a[k] *= a[k];
#pragma unroll
      for (int e = 0; e < 4; e++) q = fmaf(c[k][e], c[k][e], q);
    }
    cc = wave_sum(q);
#pragma unroll
    for (int k = 0; k < 4; k++) asm volatile("" : "+v"(a[k]), "+v"(b[k]), "+v"(c[k]), "+v"(next[k]));
    asm volatile("" : "+v"(cc));
  }
  __device__ inline void apply(float (&y)[16], v4 (&out)[2], float eps, float post_eps, f4 *part) const {
    typedef float f2 __attribute__((ext_vector_type(2)));
    f2 aa{0, 0}, bb{0, 0}, bc{0, 0};
#pragma unroll
    for (int k = 0; k < 16; k += 2) {
      const int i = k >> 2, e = k & 3;
      f2 v{y[k], y[k + 1]};
      aa = __builtin_elementwise_fma(v * v, f2{a[i][e], a[i][e + 1]}, aa);
      v *= f2{b[i][e], b[i][e + 1]};
      bb = __builtin_elementwise_fma(v, v, bb); bc = __builtin_elementwise_fma(v, f2{c[i][e], c[i][e + 1]}, bc);
      y[k] = v.x; y[k + 1] = v.y;
    }
    f4 s{aa.x + aa.y, bb.x + bb.y, bc.x + bc.y, 0};
#pragma unroll
    for (int n = 16; n; n >>= 1) { s.x += OTHER_LANE(s.x, n); s.y += OTHER_LANE(s.y, n); s.z += OTHER_LANE(s.z, n); }
    s.w = cc;
    if (!(threadIdx.x & 31)) part[threadIdx.x >> 5] = s;
    meet();
    s = part[threadIdx.x & (NW - 1)];
#pragma unroll
    for (int n = NW / 2; n; n >>= 1) s += f4{OTHER_LANE(s.x, n), OTHER_LANE(s.y, n), OTHER_LANE(s.z, n), OTHER_LANE(s.w, n)};
    const float u = __builtin_amdgcn_rsqf(s.x / H + post_eps), rr = s.w + u * (2 * s.z + u * s.y);
    const float v = __builtin_amdgcn_rsqf((rr < 0.f ? 0.f : rr) / H + eps);
#pragma unroll
    for (int k = 0; k < 16; k++) y[k] = fmaf(y[k], u, c[k >> 2][k & 3]);
#pragma unroll
    for (int p = 0; p < 2; p++) {
      unsigned w[4];
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const int e = p * 8 + 2 * k;
        w[k] = pack(y[e] * next[e >> 2][e & 3] * v, y[e + 1] * next[(e + 1) >> 2][(e + 1) & 3] * v);
      }
      out[p] = v4{w[0], w[1], w[2], w[3]};
    }
  }
};

template <class T> __device__ inline T *use_of(T *uses, int i) { return uses + (size_t)i * 64; }
__device__ inline void leave(unsigned *uses, int g, unsigned use, int split) {
  if (threadIdx.x) return;
  unsigned *left = use_of(uses, MAXR + g);
  if (__hip_atomic_fetch_add(left, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != (unsigned)split) return;
  __hip_atomic_store(left, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  __hip_atomic_store(use_of(uses, g), use + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ inline void added(const v4 *in, float *out) {
  unsigned upper = 0xffff0000u;
  asm volatile("" : "+v"(upper));
  const auto high = [&](unsigned w) __attribute__((always_inline)) { return __builtin_bit_cast(float, w & upper); };
  float sum[8];
#pragma unroll
  for (int r = 0; r < W; r++) {
    const v4 v = in[r * 2];
    const unsigned w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int k = 0; k < 4; k++) {
      sum[2 * k] = r ? sum[2 * k] + lo(w[k]) : lo(w[k]);
      sum[2 * k + 1] = r ? sum[2 * k + 1] + high(w[k]) : high(w[k]);
    }
  }
#pragma unroll
  for (int k = 0; k < 8; k++) out[k] = bf(sum[k]);
}

typedef int i2 __attribute__((vector_size(8)));
struct Coded { i2 codes; int scales; };
__device__ inline Coded coded(v4 v, int at) {
  typedef unsigned short u16x2 __attribute__((ext_vector_type(2)));
  typedef __bf16 b8 __attribute__((vector_size(16)));
  const auto pair = [](unsigned w) { return __builtin_bit_cast(u16x2, w & 0x7fff7fffu); };
  const auto larger = [](u16x2 a, u16x2 b) { return __builtin_elementwise_max(a, b); };
  const u16x2 p = larger(larger(pair(v.x), pair(v.y)), larger(pair(v.z), pair(v.w)));
  int top = max((int)p.x, (int)p.y);
  top = max(top, (int)__builtin_amdgcn_update_dpp(top, top, 0x160 + 1, 15, 15, true));
  top = max(top, (int)__builtin_amdgcn_update_dpp(top, top, 0x160 + 2, 15, 15, true));
  const unsigned bits = ((unsigned)top << 16) + 0x200000u;
  const int scale = bits >= 0x7f800000u ? 254 : max((int)(bits >> 23 & 0xff) - 8, 0);
  i2 c = (i2)__builtin_amdgcn_cvt_scalef32_pk8_fp8_bf16(__builtin_bit_cast(b8, v), __uint_as_float((unsigned)max(scale, 1) << 23));
#pragma unroll
  for (int i = 0; i < 2; i++) c[i] = c[i] == -1 ? 0x7f7f7f7f : c[i];
  int four = scale << 8 * (at >> 2 & 3);
  four |= __builtin_amdgcn_update_dpp(four, four, 0x160 + 4, 15, 15, true);
  four |= __builtin_amdgcn_update_dpp(four, four, 0x160 + 8, 15, 15, true);
  return {c, four};
}
__device__ inline void store_coded(const Coded &c, char *codes, int rows, int row, int at) {
  *(i2 *)(codes + (size_t)row * H + at * 8) = c.codes;
  *(int *)(codes + (size_t)rows * H + row * (H / 32) + at / 16 * 4) = c.scales;
}
__device__ inline void store_codes(v4 v, char *codes, int rows, int row, int at) {
  store_coded(coded(v, at), codes, rows, row, at);
}"""

# The experts' sums: rounded to BF16 where SGLang rounds them, and the lanes in front of a lane.
ROUNDING = r"""__device__ __forceinline__ unsigned round_(float f) {
  const unsigned b = __float_as_uint(f);
  return (b + 0x7fffu + (b >> 16 & 1u)) >> 16;
}
template <int Q> __device__ __forceinline__ int across(int v) {
  if (Q == 16) return __builtin_amdgcn_permlanex16(v, v, 0x76543210, 0xfedcba98, true, false);
  return __builtin_amdgcn_update_dpp(v, v, 0x160 + (Q & 15), 15, 15, true);
}
template <int Q> __device__ __forceinline__ float plus(float v) { return v + __int_as_float(across<Q>(__float_as_int(v))); }
__device__ __forceinline__ int before(int own) {
  int s = own;
  s += __builtin_amdgcn_update_dpp(0, s, 0x111, 15, 15, 1);
  s += __builtin_amdgcn_update_dpp(0, s, 0x112, 15, 15, 1);
  s += __builtin_amdgcn_update_dpp(0, s, 0x114, 15, 15, 1);
  s += __builtin_amdgcn_update_dpp(0, s, 0x118, 15, 15, 1);
  const int half = __builtin_amdgcn_readlane(s, 15);
  return s + ((threadIdx.x & 31) >= 16 ? half : 0) - own;
}"""

# Where the K and V of a token lie in a page of the cache, for the split and the paired form, and their way into the LDS.
PAGES = r"""#if SPLIT == 2  // sglang: rows of K and V side by side; the K pool has the first 64 tokens of a page, the V pool the others
#define IN_PAGE(t, page, token) ((long)((t) & 63) * (token) + ((t) >> 6 & 1) * far)
#else
#define IN_PAGE(t, page, token) ((long)((t) & ((page) - 1)) * (token))
#endif
#if SPLIT == 1  // sglang: K and V lie in pools of their own; a row in LDS is K of both heads, then V of both
#define KEY_AT(h) ((h) * D)
#define VALUE_AT(h) (2 * D + (h) * D)
#else
#define KEY_AT(h) ((h) * WIDE)
#define VALUE_AT(h) ((h) * WIDE + D)
#endif
// rows of `bytes` each `stride` (the pool), written to LDS each `lds`
template <int BYTES, int LDS> __device__ inline void load_part(const char *from, unsigned to, int rows, int stride) {
  static_assert(BYTES == 64 || BYTES == 128);
  const unsigned long long at = (unsigned long long)from;
  const v4s where = {1, uni(to), uni((int)at), uni((int)((unsigned)(at >> 32) | 1u << 31))};
  const v8s shape = {((LDS - BYTES) / 4 - 1) << 25 | (BYTES == 64 ? 3 : 4) << 22 | 1 << 20, BYTES << 16, uni(rows) << 16, BYTES << 16, uni(rows), uni(stride), 0, 0};
  asm volatile("s_wait_alu depctr_va_sdst(0) depctr_sa_sdst(0)\n\ts_wait_tensorcnt 10\n\ttensor_load_to_lds %0, %1 th:TH_LOAD_NT\n\tv_nop_e32\n\tv_nop_e32" : : "s"(where), "s"(shape) : "memory");
}"""
