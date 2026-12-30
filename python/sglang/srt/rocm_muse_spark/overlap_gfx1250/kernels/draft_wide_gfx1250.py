# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Taken from vLLM (AMD's Muse Spark kernels, vllm/models/muse_spark/amd/ops/draft_wide_gfx1250); edits are marked "sglang:".
"""BF16 matrices of a DFlash2 block for 65 to 128 rows: y = x @ w.T, a workgroup has all rows, 80
or 128 columns and a part of the inputs. A second launch adds up the parts: workgroups that waited for others of their
own launch would keep the compute units which those may need to start."""

import ctypes
import functools
import struct

import torch

from .draft_runtime import tag_set
from .hip import _check, _hip, compile_hip
from .window_attention_gfx1250 import COMMON

MAX_ROWS = 128
MAX_GROUPS = 224
_THREADS = 128
_LINE = 32

_SOURCE = (
    COMMON
    + r"""
constexpr int KS = 128, PITCH = KS * 2 / 16 + 1;
__device__ inline int uni(int v) { return __builtin_amdgcn_readfirstlane(v); }
__device__ inline float bf(float f) { return (float)(__bf16)f; }
#define MMA(a, b, c) __builtin_amdgcn_wmma_f32_16x16x32_bf16(0, a, 0, b, 0, c, 0, 0)
#define APART() __builtin_amdgcn_sched_barrier(0)
__device__ inline void meet() {
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
__device__ __forceinline__ b16 operand(const i4 *tile, int s) {
  const int l = threadIdx.x % 32;
  const i4 *at = &tile[l % 16 * PITCH + s * 4 + l / 16 * 2];
  return __builtin_bit_cast(b16, B8{__builtin_bit_cast(b8, at[0]), __builtin_bit_cast(b8, at[1])});
}
typedef int v4s __attribute__((vector_size(16)));
typedef int v8s __attribute__((vector_size(32)));
template <bool ONCE = true> __device__ __forceinline__ void move_rows(const char *from, const i4 *to, int rows, int pitch) {
  static_assert(PITCH == 17);
  const unsigned long long at = (unsigned long long)from;
  const v4s where = {1, uni((int)(unsigned long)(const li4 *)to), uni((int)at), uni((int)((unsigned)(at >> 32) | 1u << 31))};
  const v8s shape = {3 << 25 | 5 << 22 | 1 << 20, 256 << 16, rows << 16, 256 << 16, rows, pitch, 0, 0};
  if constexpr (ONCE) asm volatile("s_wait_alu depctr_va_sdst(0) depctr_sa_sdst(0)\n\ts_wait_tensorcnt 10\n\ttensor_load_to_lds %0, %1 th:TH_LOAD_NT\n\tv_nop_e32\n\tv_nop_e32" : : "s"(where), "s"(shape) : "memory");
  else asm volatile("s_wait_alu depctr_va_sdst(0) depctr_sa_sdst(0)\n\ts_wait_tensorcnt 10\n\ttensor_load_to_lds %0, %1\n\tv_nop_e32\n\tv_nop_e32" : : "s"(where), "s"(shape) : "memory");
}
template <int N> struct Int { static constexpr int value = N; };
constexpr int WAVES = 4, THREADS = 128, MOST = 128;
struct WideArgs { const char *x, *w; char *parts; unsigned *mail; int rows, columns, number, unused; };
struct GateArgs { const unsigned *tags; int need, unused; };
// Of the sums of a workgroup's `rows` rows by `pieces` quads those that `to` of its set's shares of the rows get.
__device__ inline size_t region_bytes(int rows, int parts, int pieces) { return ((size_t)((rows + parts - 1) / parts) * pieces * 16 + 255) / 256 * 256; }
template <int CT, int RT, int K, int PARTS, bool SILU, bool BESIDE, int PITCHK = K> __device__ inline void wide(const WideArgs &p, const GateArgs &gate) {
  constexpr int KG = K / PARTS, KWAVE = KG / WAVES, STEPS = KWAVE / KS, XU = RT * 16 * PITCH, UNITS = XU + CT * 16 * PITCH;
  constexpr int COLS = CT * 16, OUT = SILU ? COLS / 2 : COLS, PIECES = CT * 4, SP = PIECES + 1;
  static_assert(KG % (WAVES * KS) == 0 && KG * PARTS == K);
  constexpr int EACH = (RT * 16 + PARTS - 1) / PARTS, SUMS = WAVES * RT * 16 * SP;
  constexpr int SHARED = WAVES * UNITS > SUMS ? WAVES * UNITS : SUMS;
  __shared__ __align__(16) i4 room[SHARED];
  const int t = threadIdx.x, l = t % 32, q = l % 16, h = l / 16, wv = uni(t / 32);
  const int id = uni(eights_by_half(blockIdx.x)), part = id % PARTS, block = id / PARTS, first = block * OUT;
  if (first >= p.columns) return;
  const int mine = min(OUT, p.columns - first), rows = p.rows;
  const long k0 = ((long)part * KG + wv * KWAVE) * 2;
  i4 *const slot = room + wv * UNITS;
  const int turn = uni(block) % STEPS;
  auto place = [&](int j) __attribute__((always_inline)) { return k0 + (j + turn - (j + turn >= STEPS ? STEPS : 0)) * (KS * 2); };
  auto load = [&](int j, auto both) __attribute__((always_inline)) {
    const long at = place(j);
    if constexpr (decltype(both)::value) move_rows<false>(p.x + at, slot, rows, PITCHK * 2);
    if constexpr (SILU) {
      move_rows(p.w + (size_t)first * (PITCHK * 2) + at, slot + XU, mine, PITCHK * 2);
      move_rows(p.w + (size_t)(p.columns + first) * (PITCHK * 2) + at, slot + XU + OUT * PITCH, mine, PITCHK * 2);
    } else move_rows(p.w + (size_t)first * (PITCHK * 2) + at, slot + XU, mine, PITCHK * 2);
  };
  if constexpr (BESIDE) {
    load(0, Int<0>{});
    if (gate.tags) {
      Deadline wait;
#pragma clang loop unroll(disable)
      while (__ballot(t < rows && tag_load(gate.tags + t * 32) != (unsigned)gate.need)) wait.check();
      meet();
    }
    move_rows<false>(p.x + place(0), slot, rows, PITCHK * 2);
  } else load(0, Int<1>{});
  f8 acc[RT][CT];
#pragma unroll
  for (int r = 0; r < RT; r++)
#pragma unroll
    for (int c = 0; c < CT; c++) acc[r][c] = f8{};
  constexpr int RING = (RT * CT + 4 * (RT + CT)) * 8 <= 880 ? 4 : 3;
  b16 a[RING][CT], b[RING][RT];
  auto take = [&](auto which) __attribute__((always_inline)) {
    constexpr int S = decltype(which)::value;
#pragma unroll
    for (int r = 0; r < RT; r++) b[S % RING][r] = operand(slot + r * 16 * PITCH, S);
#pragma unroll
    for (int c = 0; c < CT; c++) a[S % RING][c] = operand(slot + XU + c * 16 * PITCH, S);
  };
  auto products = [&](auto which) __attribute__((always_inline)) {
    constexpr int S = decltype(which)::value;
    APART();
#pragma unroll
    for (int r = 0; r < RT; r++)
#pragma unroll
      for (int c = 0; c < CT; c++) acc[r][c] = MMA(a[S % RING][c], b[S % RING][r], acc[r][c]);
    APART();
  };
#pragma clang loop unroll(disable)
  for (int j = 0; j < STEPS; j++) {
    asm volatile("s_wait_tensorcnt 0x0" : : : "memory");
    take(Int<0>{}), take(Int<1>{}), take(Int<2>{});
    if constexpr (RING == 3) products(Int<0>{});
    take(Int<3>{});
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    if (j + 1 < STEPS) load(j + 1, Int<1>{});
    if constexpr (RING == 4) products(Int<0>{});
    products(Int<1>{}), products(Int<2>{}), products(Int<3>{});
  }
  meet();
#pragma unroll
  for (int r = 0; r < RT; r++)
#pragma unroll
    for (int c = 0; c < CT; c++) {
      f4 *at = (f4 *)room + ((wv * RT * 16 + r * 16 + q) * SP + c * 4 + h * 2);
      at[0] = f4{acc[r][c][0], acc[r][c][1], acc[r][c][2], acc[r][c][3]}, at[1] = f4{acc[r][c][4], acc[r][c][5], acc[r][c][6], acc[r][c][7]};
    }
  meet();
  constexpr int LAPS = (EACH * PIECES + THREADS - 1) / THREADS;
  const int each = (rows + PARTS - 1) / PARTS;
  auto sum = [&](int row, int piece) __attribute__((always_inline)) {
    f4 s[WAVES];
#pragma unroll
    for (int v = 0; v < WAVES; v++) s[v] = ((const f4 *)room)[(v * RT * 16 + row) * SP + piece];
    return (s[0] + s[1]) + (s[2] + s[3]);
  };
  const size_t REGION = region_bytes(RT * 16, PARTS, PIECES);
  auto region = [&](int from, int to) __attribute__((always_inline)) { return p.parts + ((size_t)(block * PARTS + from) * PARTS + to) * REGION; };
#pragma unroll
  for (int to = 0; to < PARTS; to++) {
    char *const out = region(part, to);
#pragma clang loop unroll(disable)
    for (int i = 0; i < LAPS; i++) {
      const int n = i * THREADS + t, row = to * each + n / PIECES;
      if (n / PIECES < each && row < rows) *(f4 *)(out + (size_t)n * 16) = sum(row, n % PIECES);
    }
  }
  asm volatile("s_wait_storecnt 0x0" : : : "memory");
  meet();
  if (t == 0) tag_store(p.mail + id * 32, p.number);
}
struct SumArgs { char *y; const char *parts; const unsigned *mail; const float *before; unsigned *done; int rows, columns, number, most, last, ready; };
// A workgroup has the columns of one set of the launch before and one share of the rows. `before`: FP32 sums that are added,
// `last`: into BF16.
template <int CT, int PARTS, bool SILU> __device__ inline void sums(const SumArgs &p) {
  constexpr int PIECES = CT * 4, OUT = SILU ? CT * 8 : CT * 16, SHOWN = OUT / 4, SHARE = (MOST + PARTS - 1) / PARTS * PIECES + THREADS;
  __shared__ __align__(16) i4 room[PARTS * SHARE];
  const int t = threadIdx.x, id = blockIdx.x, its = id % PARTS, block = id / PARTS, first = block * OUT;
  const int each = (p.rows + PARTS - 1) / PARTS, mine = min(OUT, p.columns - first);
  const size_t region = region_bytes(p.most, PARTS, PIECES);
  if (t < PARTS) {
    Deadline wait;
#pragma clang loop unroll(disable)
    while (tag_load(p.mail + (block * PARTS + t) * 32) != (unsigned)p.number) wait.check();
  }
  meet();
#pragma clang loop unroll(disable)
  for (int n = t; n < each * PIECES; n += THREADS)
#pragma unroll
    for (int o = 0; o < PARTS; o++)
      __builtin_amdgcn_global_load_async_to_lds_b128((gi4 *)(p.parts + ((size_t)(block * PARTS + (its + o) % PARTS) * PARTS + its) * region + (size_t)n * 16), (li4 *)&room[o * SHARE + n], 0, 16);
  __builtin_amdgcn_s_wait_asynccnt(0);
  asm volatile("" : : : "memory");
  meet();
  auto whole = [&](int n) __attribute__((always_inline)) {
    f4 s[PARTS];
#pragma unroll
    for (int o = 0; o < PARTS; o++) s[o] = ((const f4 *)room)[o * SHARE + n];
#pragma unroll
    for (int m = PARTS / 2; m; m >>= 1)
#pragma unroll
      for (int i = 0; i < m; i++) s[i] = s[2 * i] + s[2 * i + 1];
    return s[0];
  };
#pragma clang loop unroll(disable)
  for (int n = t; n < each * SHOWN; n += THREADS) {
    const int row = its * each + n / SHOWN, piece = n % SHOWN, from = n / SHOWN * PIECES + piece;
    if (row >= p.rows || piece * 4 >= mine) continue;
    const f4 v = whole(from);
    float f[4];
    if constexpr (SILU) {
      const f4 u = whole(from + SHOWN);
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const float s = bf(v[e]);
        f[e] = bf(s / (1.f + __builtin_amdgcn_exp2f(-s * 1.44269504088896341f))) * bf(u[e]);
      }
    } else
#pragma unroll
      for (int e = 0; e < 4; e++) f[e] = v[e];
    const size_t at = (size_t)row * p.columns + first + piece * 4;
    if (p.before) {
      const f4 o = *(const f4 *)(p.before + at);
#pragma unroll
      for (int e = 0; e < 4; e++) f[e] = o[e] + f[e];
    }
    if (p.last) *(u2 *)(p.y + at * 2) = u2{pack(f[0], f[1]), pack(f[2], f[3])};
    else *(f4 *)(p.y + at * 4) = f4{f[0], f[1], f[2], f[3]};
  }
  if (p.done) {
    asm volatile("s_wait_storecnt 0x0" : : : "memory");
    meet();
    if (t == 0) tag_store(p.done + id * 32, p.ready);
  }
}
#define WIDE(NAME, CT, RT, K, PARTS, SILU, BESIDE, PITCHK) \
  extern "C" __global__ __launch_bounds__(THREADS) __attribute__((amdgpu_num_vgpr(1024), amdgpu_waves_per_eu(1, 1))) \
  void NAME(WideArgs p, GateArgs gate) { wide<CT, RT, K, PARTS, SILU, BESIDE, PITCHK>(p, gate); }
#define SUMS_OF(NAME, CT, PARTS, SILU, NEXT) \
  extern "C" __global__ __launch_bounds__(THREADS) __attribute__((amdgpu_num_vgpr(128))) \
  void NAME##_sums(SumArgs p) { PREFETCH_CODE(NEXT); sums<CT, PARTS, SILU>(p); }
FORMS
CODE_END
"""
)
# Tiles of 16 columns, inputs, parts, gate and up in one matrix, inputs from row to row.
FORMS = {
    "gated": (8, 8192, 2, True, 8192),
    "down": (5, 7168, 2, False, 7168),
    "coefs": (5, 8192, 8, False, 8192),
    "qkv": (6, 8192, 8, False, 8192),
    "context": (6, 40960, 8, False, 40960),
    "state": (8, 8192, 4, False, 40960),
    "kv": (8, 8192, 4, False, 8192),
}
_BEHIND, _BESIDE = ("gated", "down", "coefs", "qkv"), ("qkv", "context", "state", "kv")
_TILES = (5, 6, 8)
_SOURCE = _SOURCE.replace(
    "FORMS\n",
    "".join(
        f"WIDE({form}_{r}{'_beside' if beside else ''}, {c}, {r}, {k}, {p}, {str(s).lower()}, {str(beside).lower()}, {pitch})\n"
        for beside, forms in ((False, _BEHIND), (True, _BESIDE))
        for form, (c, k, p, s, pitch) in ((n, FORMS[n]) for n in forms)
        for r in _TILES
    )
    + "".join(
        f"SUMS_OF({form}, {c}, {p}, {str(s).lower()}, {after})\n"
        for (form, (c, _, p, s, _)), after in zip(
            FORMS.items(), (*(f"{x}_sums" for x in list(FORMS)[1:]), "code_end")
        )
    ),
)


@functools.cache
def _function(name: str, device: int) -> ctypes.c_void_p:
    hip = _hip()
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    _check(
        hip.hipModuleLoadData(ctypes.byref(module), compile_hip(_SOURCE)), "module load"
    )
    _check(hip.hipModuleGetFunction(ctypes.byref(fn), module, name.encode()), name)
    return fn


def _launch(
    name: str, args: bytes, groups: int, beside: bool, device: torch.device
) -> None:
    buf = ctypes.create_string_buffer(args, len(args))
    size = ctypes.c_size_t(len(args))
    extra = (ctypes.c_void_p * 5)(
        1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3
    )
    stream = torch.cuda.current_stream(device).cuda_stream
    grid = (groups * _THREADS, 1, 1, _THREADS, 1, 1)
    rc = _hip().hipExtModuleLaunchKernel(
        _function(name, device.index),
        *grid,
        0,
        stream,
        None,
        ctypes.addressof(extra),
        None,
        None,
        int(beside),
    )
    _check(rc, name)


def product(
    form: str,
    x: int,
    w: int,
    y: int,
    shape: tuple[int, int],
    shared: tuple[int, int],
    number: int,
    device: torch.device,
    beside: bool = False,
    gate: tuple[int, int] | None = None,
    done: tuple[int, int] = (0, 0),
    before: int = 0,
    last: bool = True,
) -> None:
    """Both launches; tensors as addresses. ``shape``: rows and columns of the result, ``shared``: memory for the parts and their
    tags, ``gate``: tags of the rows of ``x`` and the number to wait for, ``done``: tags to set and their number, one for each
    workgroup of the sums. ``before``, ``last``: see the kernel."""
    tiles, _, parts, silu, _ = FORMS[form]
    rows, columns = shape
    tile = next(r for r in _TILES if rows <= r * 16)
    groups = -(-columns // (tiles * (8 if silu else 16))) * parts
    assert groups <= MAX_GROUPS
    args = struct.pack(
        "<4Q4iQ2i", x, w, *shared, rows, columns, number, 0, *(gate or (0, 0)), 0
    )
    name = f"{form}_{tile}" + ("" if gate is None else "_beside")
    _launch(name, args, -(-groups // 16) * 16, beside, device)
    args = struct.pack(
        "<5Q6i",
        y,
        *shared,
        before,
        done[0],
        rows,
        columns,
        number,
        tile * 16,
        int(last),
        done[1],
    )
    _launch(f"{form}_sums", args, groups, True, device)


class WideProducts:
    """The launches and the memory that they share."""

    ROWS = range(65, MAX_ROWS + 1)

    @staticmethod
    def takes(form: str, w: torch.Tensor) -> bool:
        tiles, inputs, parts, silu, _ = FORMS[form]
        columns, out = (
            (w.shape[0] // 2, tiles * 8) if silu else (w.shape[0], tiles * 16)
        )
        whole = w.dtype == torch.bfloat16 and w.is_contiguous() and w.shape[1] == inputs
        return whole and -(-columns // out) * parts <= MAX_GROUPS

    def __init__(self, device: torch.device) -> None:
        self.device, self.number = device, 0
        self.parts = torch.empty(MAX_GROUPS * 2**14, dtype=torch.float32, device=device)
        self.mail = tag_set(device, MAX_GROUPS * _LINE)
        for r in _TILES:
            for name in (
                *(f"{x}_{r}" for x in _BEHIND),
                *(f"{x}_{r}_beside" for x in _BESIDE),
            ):
                _function(name, device.index)
        for form in FORMS:
            _function(f"{form}_sums", device.index)

    def __call__(self, form: str, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        columns = w.shape[0] // (2 if FORMS[form][3] else 1)
        y = torch.empty(x.shape[0], columns, dtype=torch.bfloat16, device=x.device)
        self._start(form, x, w, y)
        return y

    def beside(
        self, form: str, x, w, y, gate: tuple[int, int], done: tuple[int, int]
    ) -> None:
        self._start(form, x, w, y, beside=bool(gate[0]), gate=gate, done=done)

    def _start(self, form: str, x, w, y, **options) -> None:
        shape = x.shape[0], w.shape[0] // (2 if FORMS[form][3] else 1)
        assert shape[0] <= MAX_ROWS and x.shape[1] == w.shape[1] == FORMS[form][1]
        assert x.is_contiguous() and w.is_contiguous()
        assert y.shape == shape and y.is_contiguous() and y.dtype == torch.bfloat16
        self.number += 1
        shared = self.parts.data_ptr(), self.mail.data_ptr()
        pointers = (t.data_ptr() for t in (x, w, y))
        product(form, *pointers, shape, shared, self.number, self.device, **options)
