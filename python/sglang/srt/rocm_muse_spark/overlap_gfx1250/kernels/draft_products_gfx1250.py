# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Taken from vLLM (AMD's Muse Spark kernels, vllm/models/muse_spark/amd/ops/draft_products_gfx1250 and
# vllm/models/ergo/amd/ops/attention_products_gfx1250); edits are marked "sglang:".
"""Matrix products around the attention of a DFlash2 block, up to 32 rows, with the convolutions
of the attention half."""

import ctypes
import functools
import struct

import torch

from . import draft_attention_gfx1250 as attention
from .hip import _check, _hip, compile_hip
from .window_attention_gfx1250 import COMMON, PART_ROWS, _launcher

COLUMNS = 2560
INNER = 2048
H = 8192
MAX_ROWS = 32
# What a buffer of partial sums has room for; how a launch of the products is cut.
PARTS = 4
THREADS = 256
WIDE = 96
FEW_ROWS = 16
_GROUPS = COLUMNS // 80 * PARTS


def _sub(text: str, old: str, new: str) -> str:
    assert text.count(old) == 1, old
    return text.replace(old, new)


_SOURCE = (
    COMMON
    + r"""
#ifndef BULK
#define BULK 8
#endif
constexpr int NT = 256, NW = NT / 32, KS = 2048, KC = KS / NW, ST = KC / 32;
constexpr int ROWS = PART_ROWS;
constexpr int BATCH = 36;
constexpr int PITCH = KC * 2 / 16 + 1;
constexpr int SLOTS = 4, ROOM = SLOTS * 16 * PITCH;
template <int CT> __device__ inline void load_weights(const char *w, long row, i4 *mine, b16 (&b)[CT][ST]) {
  const int l = threadIdx.x % 32, q = l % 16, h = l / 16;
  auto fetch = [&](int tile) {
#pragma unroll
    for (int i = 0; i < 16; i++)
      __builtin_amdgcn_global_load_async_to_lds_b128((gi4 *)(w + (tile * 16 + i) * row + l * 16), (li4 *)&mine[(tile % SLOTS * 16 + i) * PITCH + l], 0, 0);
  };
  constexpr int AHEAD = CT < 3 ? CT : 3;
#pragma unroll
  for (int c = 0; c < AHEAD; c++) fetch(c);
#pragma unroll
  for (int c = 0; c < CT; c++) {
    if (c + 2 < CT) __builtin_amdgcn_s_wait_asynccnt(32);
    else if (c + 1 < CT) __builtin_amdgcn_s_wait_asynccnt(16);
    else __builtin_amdgcn_s_wait_asynccnt(0);
#pragma unroll
    for (int s = 0; s < ST; s++) {
      const i4 *at = &mine[(c % SLOTS * 16 + q) * PITCH + s * 4 + h * 2];
      b[c][s] = __builtin_bit_cast(b16, B8{__builtin_bit_cast(b8, at[0]), __builtin_bit_cast(b8, at[1])});
    }
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    if (c + AHEAD < CT) fetch(c + AHEAD);
  }
}
template <int CT, int SP> __device__ inline void multiply(const i4 *mine, i4 *sums, int rows, const b16 (&w)[CT][ST]) {
  const int l = threadIdx.x % 32, q = l % 16, h = l / 16;
#pragma clang loop unroll(disable)
  for (int r0 = 0; r0 < rows; r0 += 16) {
    const int row = r0 + q;
    b16 x[ST];
#pragma unroll
    for (int s = 0; s < ST; s++) {
      const i4 *at = &mine[row * PITCH + s * 4 + h * 2];
      x[s] = row < rows ? __builtin_bit_cast(b16, B8{__builtin_bit_cast(b8, at[0]), __builtin_bit_cast(b8, at[1])}) : b16{};
    }
    f8 acc[CT];
#pragma unroll
    for (int c = 0; c < CT; c++) {
      acc[c] = f8{};
#pragma unroll
      for (int s = 0; s < ST; s++) acc[c] = __builtin_amdgcn_wmma_f32_16x16x32_bf16(0, w[c][s], 0, x[s], 0, acc[c], 0, 0);
    }
    const int place = min(row, rows);
#pragma unroll
    for (int c = 0; c < CT; c++) {
      f4 *to = (f4 *)&sums[place * SP + c * 4 + h * 2];
      to[0] = f4{acc[c][0], acc[c][1], acc[c][2], acc[c][3]};
      to[1] = f4{acc[c][4], acc[c][5], acc[c][6], acc[c][7]};
    }
  }
  __syncthreads();
}
__device__ inline void lds_meet() {
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
template <int SP> __device__ inline f4 total(const i4 *room, int at, int row) {
  f4 s[NW];
#pragma unroll
  for (int i = 0; i < NW; i++) s[i] = *(const f4 *)&room[i * ROOM + at + row * SP + threadIdx.x % 32];
#pragma unroll
  for (int n = NW / 2; n; n >>= 1)
#pragma unroll
    for (int i = 0; i < n; i++) s[i] = s[2 * i] + s[2 * i + 1];
  return s[0];
}
__device__ __forceinline__ void load_rows(const char *slice, long row_bytes, int first, int rows, i4 *mine) {
  const int l = threadIdx.x % 32;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const int r = min(first + i, rows - 1);
    __builtin_amdgcn_global_load_async_to_lds_b128((gi4 *)(slice + r * row_bytes + l * 16), (li4 *)&mine[r * PITCH + l], 0, BULK);
  }
}
__device__ inline void marked_rows(const char *x, int real, i4 *mine) {
  const int l = threadIdx.x % 32, wv = __builtin_amdgcn_readfirstlane(threadIdx.x / 32);
  constexpr long ROW = KS * 2;
  Deadline wait;
  if (!wv && real > 0) {
    const char *line = x + (size_t)(blockIdx.x % real) * ROW + blockIdx.x / real % NW * (KC * 2) + l * 16;
#pragma clang loop unroll(disable)
    for (;;) {
      const u4 v = load_four(line);
      if (!__ballot(marked(v.xy) || marked(v.zw))) break;
      wait.check();
    }
  }
  __syncthreads();
  const char *slice = x + wv * (KC * 2);
  unsigned open = (1u << (real + 7) / 8) - 1;
#pragma clang loop unroll(disable)
  while (open) {
#pragma clang loop unroll(disable)
    for (unsigned left = open; left; left &= left - 1) load_rows(slice, ROW, __builtin_ctz(left) * 8, real, mine);
    __builtin_amdgcn_s_wait_asynccnt(0);
    asm volatile("" : : : "memory");
#pragma clang loop unroll(disable)
    for (unsigned left = open; left; left &= left - 1) {
      const int block = __builtin_ctz(left);
      u4 v[8];
      unsigned top = 0;
#pragma unroll
      for (int i = 0; i < 8; i++) v[i] = *(const u4 *)&mine[min(block * 8 + i, real - 1) * PITCH + l];
#pragma unroll
      for (int i = 0; i < 8; i++) top = max(top, max(max(v[i].x, v[i].y), max(v[i].z, v[i].w)));
      if (!__ballot(top == MARK)) open &= ~(1u << block);
    }
    if (open) wait.check();
  }
}
struct QkvArgs {
  const char *x, *w; float *sums, *other;
  const unsigned *gate; char *out; const int *real; int rows, cols, need;
};
#define KERNEL extern "C" __global__ __launch_bounds__(NT) __attribute__((amdgpu_num_vgpr(512), amdgpu_waves_per_eu(1, 2)))
constexpr int SUMS_AT = BATCH * PITCH;

KERNEL void qkv_product(QkvArgs p) {
  PREFETCH_CODE(output_product);
  constexpr int CT = 5, COLS = CT * 16, K = 8192, PARTS = K / KS, SP = COLS / 4 + 1;
  static_assert(SUMS_AT + (BATCH + 1) * SP <= ROOM);
  __shared__ i4 room[NW * ROOM];
  const int t = threadIdx.x, l = t % 32, wv = __builtin_amdgcn_readfirstlane(t / 32);
  int block = blockIdx.x / PARTS, part = blockIdx.x % PARTS;
  if (p.cols == 2560) {
    const int id = by_chiplet(blockIdx.x), at = id / 8, half = id >> 2 & 1;
    part = id % 4;
    block = at < 13 ? half * 13 + at : (int)((half ? 0x1f1e1bu : 0x1d1c1au) >> (at - 13) * 8 & 31);
  }
  i4 *const mine = &room[wv * ROOM];
  const size_t k0 = part * KS + wv * KC;
  const size_t place = (size_t)part * ROWS * p.cols + block * COLS;
  b16 w[CT][ST];
  load_weights<CT>(p.w + ((size_t)block * COLS * K + k0) * 2, K * 2, mine, w);
  auto mark = [&](int from, int to) {
#pragma unroll
    for (int r = from + wv; r < to; r += NW)
      *(u4 *)(p.other + place + (size_t)r * p.cols + l * 4) = u4{MARK, MARK, MARK, MARK};
  };
  __syncthreads();
  if (p.gate) {
    if (t < 32) {
      Deadline wait;
#pragma clang loop unroll(disable)
      while ((int)(tag_load(p.gate + (part * 32 + t) * 32) - (unsigned)p.need) < 0)
        wait.check();
    }
    __syncthreads();
  }
  if (l < COLS / 4) mark(0, 32);
#pragma clang loop unroll(disable)
  for (int i = blockIdx.x * NW + wv; i < p.rows * (KS * 2 / 512); i += p.cols / COLS * PARTS * NW)
    ((u4 *)(p.out + (size_t)i * 512))[l] = u4{MARK, MARK, MARK, MARK};
  if (const int i = blockIdx.x * NW + wv; i < 256)
    ((u4 *)((char *)p.real + (size_t)i * 512))[l] = u4{MARK, MARK, MARK, MARK};
  // The weights stay in registers, the rows pass through the LDS.
  const int pass = p.rows <= BATCH ? BATCH : 32;
#pragma clang loop unroll(disable)
  for (int r0 = 0; r0 < p.rows; r0 += pass) {
    const int n = min(p.rows - r0, pass);
#pragma clang loop unroll(disable)
    for (int r = 0; r < n; r += 8) load_rows(p.x + (r0 * (size_t)K + k0) * 2, K * 2, r, n, mine);
    __builtin_amdgcn_s_wait_asynccnt(0);
    if (r0) lds_meet();
    multiply<CT, SP>(mine, mine + SUMS_AT, n, w);
    asm volatile("s_wait_storecnt 0x0" : : : "memory");
    if (l < COLS / 4)
#pragma clang loop unroll(disable)
      for (int r = wv; r < n; r += NW) {
        const f4 s = total<SP>(room, SUMS_AT, r);
        asm volatile("global_store_b128 %0, %1, off scope:" HAND : : "v"(p.sums + place + (size_t)(r0 + r) * p.cols + l * 4), "v"(s) : "memory");
      }
  }
}

struct OutArgs { const char *x, *w; unsigned short *y; const int *real; int rows, cols, wide, me; char *const *box; const unsigned *gate; int need; const f4 *table; const char *coefs; };
template <int CT> __device__ inline void output(const OutArgs &p, i4 *room, int first) {
  constexpr int SP = CT * 4 + 1;
  static_assert(SUMS_AT + (BATCH + 1) * SP <= ROOM);
  const int t = threadIdx.x, l = t % 32, wv = __builtin_amdgcn_readfirstlane(t / 32);
  i4 *const mine = &room[wv * ROOM];
  b16 w[CT][ST];
  load_weights<CT>(p.w + ((size_t)first * KS + wv * KC) * 2, KS * 2, mine, w);
  const int real = __builtin_amdgcn_readfirstlane(*p.real);
  char *box[4] = {};
  if (p.box)
#pragma unroll
    for (int d = 0; d < 4; d++) box[d] = p.box[d];
  if (p.gate && !t)
    for (Deadline wait; tag_load(p.gate + blockIdx.x % p.rows * 32) != (unsigned)p.need;) wait.check();
  const f4 t0 = p.table[(first / 4 + l) % 2048], t1 = p.table[2048 + (first / 4 + l) % 2048];
  __syncthreads();
  marked_rows(p.x, real, mine);
  constexpr int MINE = 32 / NW;
  float c0[MINE], c1[MINE];
#pragma unroll
  for (int i = 0; i < MINE; i++) {
    const int r = min(wv + i * NW, p.rows - 1), channel = first + l % (CT * 4) * 4;
    const unsigned short *co = (const unsigned short *)(p.coefs + ((size_t)(channel / 64) * 64 + r) * 16) + channel % 64 / 16;
    c0[i] = lo(__scoped_atomic_load_n(co, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE));
    c1[i] = lo(__scoped_atomic_load_n(co + 4, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE));
  }
  multiply<CT, SP>(mine, mine + SUMS_AT, real, w);
  if (l < CT * 4)
#pragma clang loop unroll(disable)
    for (int r = wv; r < p.rows; r += NW) {
      const bool front = r % 8 == 0;
      const f4 none{0, 0, 0, 0}, a = r < real ? total<SP>(room, SUMS_AT, r) : none;
      const f4 b = r < real && !front ? total<SP>(room, SUMS_AT, r - 1) : none;
      const float k0 = c0[r / NW], k1 = c1[r / NW];
      const f4 s{(t0.x + k0) * a.x + (t1.x + k1) * b.x, (t0.y + k0) * a.y + (t1.y + k1) * b.y,
                 (t0.z + k0) * a.z + (t1.z + k1) * b.z, (t0.w + k0) * a.w + (t1.w + k1) * b.w};
      const u2 v{pack(s.x, s.y), pack(s.z, s.w)};
      if (!p.box) {
        ((u2 *)(p.y + (size_t)r * p.cols + first))[l] = v;
        continue;
      }
      const u2 sent{min(v.x, ~1u), min(v.y, ~1u)};
      const long at = ((long)r * 4 + p.me) * 2 * 16384 + first * 2 + l * 8;
#pragma unroll
      for (int d = 1; d <= 4; d++)
        asm volatile("global_store_b64 %0, %1, off scope:SCOPE_SYS" : : "v"(box[(p.me + d) % 4] + at), "v"(sent) : "memory");
    }
}
KERNEL void output_product(OutArgs p) {
  PREFETCH_CODE(code_end);
  __shared__ i4 room[NW * ROOM];
  const int b = blockIdx.x;
  if (b < p.wide) output<4>(p, room, b * 64);
  else output<2>(p, room, p.wide * 64 + (b - p.wide) * 32);
}

struct SetArgs { char *sums, *outs, *ends; long part, out, end; int pieces, more, launched; };
extern "C" __global__ __launch_bounds__(NT) void mark_sets(SetArgs p) {
  const int all = 2 * 4 * p.pieces;
#pragma clang loop unroll(disable)
  for (int i = blockIdx.x * NW + threadIdx.x / 32; i < all + 2 * p.more + 512; i += p.launched * NW) {
    const int o = i - all, e = o - 2 * p.more;
    char *const to = o < 0 ? p.sums + i / p.pieces * p.part + (size_t)(i % p.pieces) * 512 : e < 0 ? p.outs + o / p.more * p.out + (size_t)(o % p.more) * 512 : p.ends + e / 256 * p.end + (size_t)(e % 256) * 512;
    ((u4 *)to)[threadIdx.x % 32] = u4{MARK, MARK, MARK, MARK};
  }
}
CODE_END
"""
)


@functools.cache
def _function(name: str, device: int) -> ctypes.c_void_p:
    hip = _hip()
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    code = compile_hip(_SOURCE)
    _check(hip.hipModuleLoadData(ctypes.byref(module), code), "module load")
    _check(hip.hipModuleGetFunction(ctypes.byref(fn), module, name.encode()), name)
    return fn


_ENDS = 64 * 2 * attention.GROUPS
assert _ENDS * 4 == 256 * 512


_BEFORE = r"""
__device__ inline void layer_begins(const unsigned *before, int need, int rows) {
  if (!before) return;
  Deadline wait;
#pragma clang loop unroll(disable)
  while (__ballot(threadIdx.x % 32 == 0 && (int)(tag_load(before + blockIdx.x % rows * 32) - (unsigned)need) < 0)) wait.check();
}
"""


_TILES = 4
_PART_WORDS = 128
_SPLIT = (
    (
        "template <int J, bool SUMS> __device__ inline void parts(",
        "template <int J, bool SUMS, int SPLIT = 1> __device__ inline void parts(",
    ),
    (
        "  const int id = p.kvh == 2 ? by_chiplet(blockIdx.x) : blockIdx.x;\n  const int kh = p.kvh == 2 ? id >> 2 & 1 : id / p.per, g",
        ""
        ""
        "  const int tile = SPLIT > 1 ? uni(blockIdx.x / 8 % SPLIT) : 0, block = SPLIT > 1 ? blockIdx.x / (8 * SPLIT) * 8 + blockIdx.x % 8 : blockIdx.x;\n"
        "  const int q0 = tile * 16 * J;\n"
        "  const int id = p.kvh == 2 ? by_chiplet(block) : block;\n  const int kh = p.kvh == 2 ? id >> 2 & 1 : id / p.per, g",
    ),
    ("  if (one.r < 0) return;\n", "  if (one.r < 0 || q0 / 8 >= one.n) return;\n"),
    (
        "if (const int row = mine / 8 + k; row < n) turn_q",
        "if (const int row = (q0 + mine) / 8 + k; row < n) turn_q",
    ),
    (
        "      const int row = (mine + k) / 8;\n",
        "      const int row = (q0 + mine + k) / 8;\n",
    ),
    ("      if (slot >= 0) {\n", "      if (slot >= 0 && !tile) {\n"),
    ("row = j * 2 + (int)(l % 16 / 8);", "row = q0 / 8 + j * 2 + (int)(l % 16 / 8);"),
    (
        "      if ((mine + y) / 8 < n) store_dev(p.part + ((size_t)place * 64 + mine + y) * PART",
        "      if ((q0 + mine + y) / 8 < n) store_dev((SPLIT > 1 && p.marked ? p.marked + (size_t)group * 64 * PART : p.part + (size_t)place * 64 * PART) + (size_t)(q0 + mine + y) * PART",
    ),
    (
        '    asm volatile("s_wait_storecnt 0x0" : : : "memory");\n    if (const int query',
        '    if (SPLIT == 1 || !p.marked) asm volatile("s_wait_storecnt 0x0" : : : "memory");\n    if (const int query',
    ),
    (
        "if (const int query = mine + l; l < 2 * J && query / 8 < n) {",
        "if (const int query = mine + l; l < 2 * J && (q0 + query) / 8 < n) {",
    ),
    (
        '(size_t)query * PLACES + place), "v"(all)',
        '(size_t)(q0 + query) * PLACES + place), "v"(all)',
    ),
    (
        "KERNEL void attention_parts1(Args p)",
        "KERNEL void attention_tiles_sums(Args p) { PREFETCH_CODE(attention_parts1); parts<1, true, 4>(p); }\nKERNEL void attention_parts1(Args p)",
    ),
)


_LAY = r"""    if (SPLIT > 1 && p.next)
#pragma unroll
      for (int y = 0; y < 2 * J; y++) {
        const u4 none{MARK, MARK, MARK, MARK};
        asm volatile("global_store_b128 %0, %1, off scope:" HAND : : "v"((u4 *)(p.next + ((size_t)group * 64 + q0 + mine + y) * PART) + l), "v"(none) : "memory");
      }
"""
_LAID = r"""  if (SPLIT > 1 && p.next) asm volatile("s_wait_storecnt 0x0" : : : "memory");
"""


def _marked_merge(merge: str) -> str:
    merge = _sub(
        merge, "void attention_merge(Args p)", "void attention_tiles_merge(Args p)"
    )
    merge = _sub(
        merge,
        "(const char *)(p.part + (place * 64 + query) * PART);",
        "(const char *)(p.marked + (place / 2 * 64 + query) * PART);",
    )
    merge = _sub(
        merge,
        "constexpr long STEP = 2 * 64 * PART * 4;",
        "constexpr long STEP = 64 * PART * 4;",
    )
    loads = merge[
        merge.index(
            "#pragma unroll\n    for (int k = 0; k < M; k++)\n      v[k] = k < mine"
        ) : merge.index("#pragma unroll\n    for (int k = 0; k < M; k++) acc += v[k];")
    ]
    again = (
        "    for (;;) {\n"
        + loads
        + "      unsigned top = 0;\n#pragma unroll\n      for (int k = 0; k < M; k++) {\n"
        "        const u4 w = __builtin_bit_cast(u4, v[k]);\n        top = max(top, max(max(w.x, w.y), max(w.z, w.w)));\n      }\n"
        "      if (!__ballot(top == MARK)) break;\n      wait.check();\n    }\n"
    )
    return _sub(merge, loads, "#pragma clang loop unroll(disable)\n" + again)


def _attention_source() -> str:
    line = "  if (t < splits) *(unsigned *)ends = MARK;\n"
    text = _sub(attention._SOURCE, line, "")
    for old, new in _SPLIT:
        text = _sub(text, old, new)
    text = _sub(
        text,
        "  Tags tags;\n};\n",
        "  Tags tags; const unsigned *before; int need, rows; float *marked, *next;\n};\n"
        + _BEFORE,
    )
    text = _sub(
        text,
        "    if constexpr (SUMS) load_parts(",
        "    if (SUMS && !m) layer_begins(p.before, p.need, p.rows);\n"
        + _LAY
        + "    if constexpr (SUMS) load_parts(",
    )
    text = _sub(
        text,
        "  // Four dimensions a lane, once for each request of the group.\n",
        _LAID + "  // Four dimensions a lane, once for each request of the group.\n",
    )
    text = _sub(
        text,
        "  Deadline wait;\n  unsigned end = 0;\n#pragma clang loop unroll(disable)\n  for (;;) {\n    if (t < splits) end",
        "  layer_begins(p.before, p.need, p.rows);\n"
        "  Deadline wait;\n  unsigned end = 0;\n#pragma clang loop unroll(disable)\n  for (;;) {\n    if (t < splits) end",
    )
    start = text.index(
        'extern "C" __global__ __launch_bounds__(128) void attention_merge(Args p)'
    )
    merge = text[start : text.index("// For many requests, which have few parts each")]
    first = _sub(
        merge,
        "PREFETCH_CODE(attention_merge_many)",
        "PREFETCH_CODE(attention_tiles_merge)",
    )
    return _sub(text, merge, first + _marked_merge(merge))


@functools.cache
def _attention(name: str, device: int) -> ctypes.c_void_p:
    hip = _hip()
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    # 1: `attention_parts4` with clang of ROCm 10.1, one register that is read once a turn of its outer loop
    code = compile_hip(_attention_source(), 1)
    _check(hip.hipModuleLoadData(ctypes.byref(module), code), "module load")
    _check(hip.hipModuleGetFunction(ctypes.byref(fn), module, name.encode()), name)
    return fn


class DraftProducts:
    """Both products and the buffers between them and attention, shared by the draft's layers."""

    MAX_ROWS = MAX_ROWS
    SPLIT_REQUESTS = 8
    MARKED_PARTS = True

    @staticmethod
    def places(requests: int) -> int:
        return min(9 * requests, attention.GROUPS // 2 // _TILES)

    def __init__(self, comm, device: torch.device) -> None:
        self.comm, self.device = comm, device

        new = functools.partial(torch.zeros, device=device)
        self.sums = new(2, PARTS, PART_ROWS, COLUMNS, dtype=torch.int32).fill_(-1)
        self.outputs = new(2, PART_ROWS, INNER // 2, dtype=torch.int32).fill_(-1)
        size = 64 * 2 * attention.GROUPS * attention._PART
        self.heads = new(2, size, dtype=torch.float32)
        self.ends = self.heads[:, -_ENDS:]
        self.ends.view(torch.int32).fill_(-1)
        for tiles in range(1, attention.MAX_QUERY_LEN // 2 + 1):
            _attention(f"attention_parts{tiles}_sums", device.index)
        _attention("attention_merge", device.index)
        _attention("attention_tiles_sums", device.index)
        _attention("attention_tiles_merge", device.index)
        shape = (2, 2, attention.GROUPS // 2 // _TILES, 64 * _PART_WORDS)
        self.marked_parts = new(*shape, dtype=torch.int32).fill_(-1)
        self.turn, self.rows = 0, 0
        for name in ("qkv_product", "output_product", "mark_sets"):
            _function(name, device.index)

    @staticmethod
    def takes(qkv: torch.Tensor, output: torch.Tensor) -> bool:
        return (
            qkv.shape == (COLUMNS, H)
            and output.shape == (H, INNER)
            and all(w.dtype == torch.bfloat16 for w in (qkv, output))
            and all(w.is_contiguous() for w in (qkv, output))
        )

    def _launch(self, name: str, args: bytes, groups: int, threads=THREADS) -> None:
        assert len(args) % 8 == 0
        buf = ctypes.create_string_buffer(args, len(args))
        size = ctypes.c_size_t(len(args))
        extra = (ctypes.c_void_p * 5)(
            1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3
        )
        stream = torch.cuda.current_stream(self.device).cuda_stream
        grid = (groups * threads, 1, 1, threads, 1, 1)
        function = _attention if name.startswith("attention_") else _function
        fn, params = function(name, self.device.index), ctypes.addressof(extra)
        rc = _launcher()(fn, *grid, 0, stream, None, params, None, None, 1)
        _check(rc, name)

    def used(self, rows: int) -> tuple[torch.Tensor, ...]:
        if rows > self.MAX_ROWS:
            return ()
        used = (self.sums[:, :, :rows], self.outputs[:, :rows], self.ends)
        if self.MARKED_PARTS and rows <= 8 * self.SPLIT_REQUESTS:
            used += (self.marked_parts[self.turn][:, : self.places(-(-rows // 8))],)
        return used

    def begin(self, rows: int, full: bool = False) -> None:
        assert 0 < rows <= self.MAX_ROWS
        self.turn, self.rows = 1, rows
        if full:
            return
        sets = (self.sums, self.outputs, self.ends)
        steps = (
            4 * self.sums.stride(1),
            4 * self.outputs.stride(0),
            4 * self.ends.stride(0),
        )
        pieces = (rows * COLUMNS * 4 // 512, rows * INNER * 2 // 512)
        args = struct.pack(
            "<3Q3q3i4x", *(t.data_ptr() for t in sets), *steps, *pieces, 128
        )
        self._launch("mark_sets", args, 128)
        if self.MARKED_PARTS and rows <= 8 * self.SPLIT_REQUESTS:
            size = self.marked_parts[0].nbytes
            pointers = (
                self.sums.data_ptr(),
                self.marked_parts.data_ptr(),
                self.ends.data_ptr(),
            )
            args = struct.pack(
                "<3Q3q3i4x", *pointers, steps[0], size, steps[2], 0, size // 512, 128
            )
            self._launch("mark_sets", args, 128)

    def qkv(self, x: torch.Tensor, weight: torch.Tensor, gate: tuple) -> torch.Tensor:
        e = self.turn = 1 - self.turn
        tensors = (
            x,
            weight,
            self.sums[e],
            self.sums[1 - e],
            gate[0],
            self.outputs[1 - e],
        )
        pointers = (*(t.data_ptr() for t in tensors), self.ends[1 - e].data_ptr())
        args = struct.pack("<7Q3i4x", *pointers, self.rows, COLUMNS, gate[1])
        self._launch("qkv_product", args, _GROUPS)
        return self.sums[e]

    @staticmethod
    def takes_requests(requests: int) -> bool:
        return requests <= attention.FEW_REQUESTS

    # sglang: ``cache`` is (K pool, V pool), BF16 [tokens, 2, 128] each; ``table`` [places, tokens] has a slot for each token,
    # ``which`` the requests' places; ``seq_lens`` leaves the block's own rows out.
    def attention(
        self,
        cache,
        table,
        which,
        seq_lens,
        starts,
        longest,
        q_norm,
        k_norm,
        eps,
        scale,
        positions,
        turn,
        window,
        causal,
        most,
        before=(0, 0),
    ) -> None:
        requests, page, out = seq_lens.shape[0], 1, self.outputs[self.turn]
        key, value = cache
        heads, per = 16, attention.GROUPS // 2
        tiles = (longest + 1) // 2
        split = longest == 2 * _TILES and requests <= self.SPLIT_REQUESTS
        if split:
            per //= _TILES
        assert all(
            t.dtype == torch.bfloat16 and t.is_contiguous() and t.shape[1:] == (2, 128)
            for t in cache
        )
        assert (
            longest <= attention.MAX_QUERY_LEN
            and table.dtype == torch.int32
            and which.dtype == torch.int64
        )
        assert self.takes_requests(requests)
        assert starts.dtype == torch.int32 and seq_lens.dtype in (
            torch.int32,
            torch.int64,
        )
        assert positions.dtype == torch.int64
        tensors = (
            self.sums[self.turn],
            key,
            table,
            seq_lens,
            starts,
            None,
            q_norm,
            k_norm,
        )
        tensors += (self.heads[self.turn], out, positions, turn)
        args = struct.pack(
            "<12Q4qQq10i2f",
            *(0 if t is None else t.data_ptr() for t in tensors),
            *(
                0,
                2 * key.stride(1),
                2 * key.stride(0),
                value.data_ptr() - key.data_ptr(),
                which.data_ptr(),
                seq_lens.element_size() // 4,
            ),
            *(heads, 2, page, page.bit_length() - 1, table.stride(0)),
            *(
                requests,
                per,
                longest,
                window,
                int(causal),
                eps,
                scale * 1.4426950408889634,
            ),
        )
        args += struct.pack("<4Q2i", 0, 0, 0, out.data_ptr(), 0, 2 * per)
        marked = split and self.MARKED_PARTS
        # sglang: the window is what the table holds, ``most`` tokens at most
        assert min(window, most) <= 2048 + 2 * 32
        parts = [
            self.marked_parts[k].data_ptr() if marked else 0
            for k in (self.turn, 1 - self.turn)
        ]
        args += struct.pack("<Q2i2Q", *before, self.rows, *parts)
        name = "attention_tiles_sums" if split else f"attention_parts{tiles}_sums"
        self._launch(name, args, 2 * per * (_TILES if split else 1))
        self._launch(
            "attention_tiles_merge" if marked else "attention_merge",
            args,
            self.rows * heads,
            128,
        )

    def output(self, weight, table, coefs, real: torch.Tensor, emptied=(0, 0)) -> None:
        wide = H // 64 if self.rows <= FEW_ROWS else WIDE
        pointers = (self.outputs[self.turn].data_ptr(), weight.data_ptr(), 0)
        args = struct.pack(
            "<3QQ4i", *pointers, real.data_ptr(), self.rows, H, wide, self.comm.rank
        )
        args += struct.pack("<2Qi4x", self.comm.outbox(0), *emptied)
        args += struct.pack("<2Q", table.data_ptr(), coefs.data_ptr())
        self._launch("output_product", args, wide + (H - wide * 64) // 32)
