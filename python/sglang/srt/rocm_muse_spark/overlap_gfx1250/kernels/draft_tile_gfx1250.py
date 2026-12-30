# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Taken from vLLM (AMD's Muse Spark kernels, vllm/models/muse_spark/amd/ops/draft_tile_gfx1250); edits are marked "sglang:".
"""BF16 matrices of a DFlash2 block's feed-forward half for 129 to 256 rows: SiLU(gate) x value,
and down. A second launch adds up the parts of the inputs (draft_wide_gfx1250)."""

import ctypes
import functools
import struct

import torch

from .draft_half_gfx1250 import STREAM
from .draft_runtime import tag_set
from .hip import _check, _hip, compile_hip

BLOCK, PARTS, GROUPS = 8, 4, 256
FIRST_ROWS, MAX_ROWS = 129, 256
_THREADS = 128
_LINE = 32
_TILES = (5, 6, 7, 8)
FORMS = {"gated": (7, 8192, True), "down": (4, 7168, False)}

_SOURCE = (
    STREAM
    + r"""
constexpr int WV = 4, TT = 128, MOST = 256;
struct TileArgs { const char *x, *w; char *parts; unsigned *mail; int rows, columns, number, unused; };
__device__ __forceinline__ void store_lines(const char *at, const i4 *here, int bytes, int room, int rows) {
  const unsigned long long a = (unsigned long long)at;
  const v4s where = {1, uni((int)(unsigned long)(const li4 *)here), uni((int)a), uni((int)((unsigned)(a >> 32) | 2u << 30))};
  const v8s shape = {0, uni(bytes << 16), (int)0xffff0000, uni((int)(0x7fffu | (unsigned)room << 16)), uni(rows), uni(bytes), 0, 0};
  asm volatile("s_wait_alu depctr_va_sdst(0) depctr_sa_sdst(0)\n\ts_wait_tensorcnt 10\n\ttensor_store_from_lds %0, %1 scope:SCOPE_SE\n\tv_nop_e32\n\tv_nop_e32" : : "s"(where), "s"(shape) : "memory");
}
__device__ __forceinline__ void load_lines(const char *at, const i4 *here, int bytes, int room, int rows) {
  const unsigned long long a = (unsigned long long)at;
  const v4s where = {1, uni((int)(unsigned long)(const li4 *)here), uni((int)a), uni((int)((unsigned)(a >> 32) | 2u << 30))};
  const v8s shape = {0, uni(bytes << 16), (int)0xffff0000, uni((int)(0x7fffu | (unsigned)room << 16)), uni(rows), uni(bytes), 0, 0};
  asm volatile("s_wait_alu depctr_va_sdst(0) depctr_sa_sdst(0)\n\ts_wait_tensorcnt 10\n\ttensor_load_to_lds %0, %1 scope:SCOPE_DEV\n\tv_nop_e32\n\tv_nop_e32" : : "s"(where), "s"(shape) : "memory");
}
template <int CT, int RT, int K, int PARTS, bool SILU> __device__ inline void tile(const TileArgs &p) {
  constexpr int KG = K / PARTS, STEPS = KG / KS, R = 2 * RT * 16, C = 2 * CT * 16, XU = RT * 16 * PITCH, WU_ = CT * 16 * PITCH, STEP = 2 * (XU + WU_);
  constexpr int SP = C / 4 + 1, SHARE = R / PARTS, OUT = SILU ? C / 2 : C, SUMS = PARTS * SHARE * SP;
  static_assert(KG % KS == 0 && K % PARTS == 0 && SHARE % BLOCK == 0);
  constexpr int ROOM = 2 * STEP > SUMS ? 2 * STEP : SUMS;
  static_assert(ROOM * 16 <= 320 * 1024);
  __shared__ __align__(16) i4 room[ROOM];
  const int t = threadIdx.x, l = t % 32, q = l % 16, h = l / 16, wv = uni(t / 32), rh = wv & 1, ch = wv >> 1;
  const int id = uni(eights_by_half(blockIdx.x)), part = id % PARTS, block = id / PARTS, rows = p.rows;
  const long k0 = (long)part * KG * 2;
  const int turn = uni(block) % STEPS;
  const bool of_rows = wv == 0 || wv == 3;
  const int half = wv >> 1;
  const int first = SILU ? block * OUT : block * C + half * CT * 16;
  const char *const from = of_rows ? p.x + (size_t)half * RT * 16 * (K * 2) : p.w + (size_t)(SILU ? half * p.columns + block * OUT : first) * (K * 2);
  const int lines = uni(of_rows ? max(min(rows - half * RT * 16, RT * 16), 1) : CT * 16);
  i4 *const to = room + (of_rows ? half * XU : 2 * XU + half * WU_);
  auto load = [&](int j) __attribute__((always_inline)) {
    const int k = j + turn;
    const char *at = from + k0 + (k >= STEPS ? k - STEPS : k) * (KS * 2);
    if (of_rows) move_rows<false>(at, to + (j & 1) * STEP, lines, K * 2); else move_rows<true>(at, to + (j & 1) * STEP, lines, K * 2);
  };
  const i4 *const my_rows = room + rh * XU, *const my_columns = room + 2 * XU + ch * WU_;
  load(0), load(1);
  f8 acc[RT][CT];
#pragma unroll
  for (int r = 0; r < RT; r++)
#pragma unroll
    for (int c = 0; c < CT; c++) acc[r][c] = f8{};
  b16 a[4][CT], b[4][RT];
  auto take = [&](auto which, int j) __attribute__((always_inline)) {
    constexpr int S = decltype(which)::value;
    const i4 *const x = my_rows + (j & 1) * STEP, *const w = my_columns + (j & 1) * STEP;
    APART();
#pragma unroll
    for (int r = 0; r < RT; r++) b[S][r] = operand(x + r * 16 * PITCH, S);
#pragma unroll
    for (int c = 0; c < CT; c++) a[S][c] = operand(w + c * 16 * PITCH, S);
    APART();
  };
  auto products = [&](auto which) __attribute__((always_inline)) {
    constexpr int S = decltype(which)::value;
    APART();
#pragma unroll
    for (int r = 0; r < RT; r++)
#pragma unroll
      for (int c = 0; c < CT; c++) acc[r][c] = MMA(a[S][c], b[S][r], acc[r][c]);
    APART();
  };
  MOVES_LEFT(1);
  __builtin_amdgcn_s_barrier_signal(-1);
  __builtin_amdgcn_s_barrier_wait(-1);
  asm volatile("" : : : "memory");
  take(Int<0>{}, 0), take(Int<1>{}, 0);
#pragma clang loop unroll(disable)
  for (int j = 0; j < STEPS; j++) {
    take(Int<2>{}, j), products(Int<0>{});
    take(Int<3>{}, j), products(Int<1>{});
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    MOVES_LEFT(0);
    __builtin_amdgcn_s_barrier_signal(-1);
    __builtin_amdgcn_s_barrier_wait(-1);
    asm volatile("" : : : "memory");
    if (j + 2 < STEPS) load(j + 2);
    if (j + 1 < STEPS) take(Int<0>{}, j + 1);
    products(Int<2>{});
    if (j + 1 < STEPS) take(Int<1>{}, j + 1);
    products(Int<3>{});
  }
  auto place = [&](int r) __attribute__((always_inline)) { const int req = r / 8; return (req % PARTS * SHARE + req / PARTS * 8 + r % 8) * SP; };
#pragma unroll
  for (int r = 0; r < RT; r++) {
    f4 *const at = (f4 *)room + place(rh * RT * 16 + r * 16 + q) + ch * CT * 4 + h * 2;
#pragma unroll
    for (int c = 0; c < CT; c++) at[c * 4] = f4{acc[r][c][0], acc[r][c][1], acc[r][c][2], acc[r][c][3]}, at[c * 4 + 1] = f4{acc[r][c][4], acc[r][c][5], acc[r][c][6], acc[r][c][7]};
  }
  meet();
  constexpr int MINE = SHARE / WV;
  static_assert(MINE * WV == SHARE);
  constexpr size_t REGION = (size_t)SHARE * C * 4;
  auto region = [&](int a_, int b_) __attribute__((always_inline)) { return p.parts + ((size_t)(block * PARTS + a_) * PARTS + b_) * REGION; };
  lds_to_stores(room + wv);
#pragma unroll
  for (int to = 0; to < PARTS; to++) store_lines(region(part, to) + wv * MINE * C * 4, room + (to * SHARE + wv * MINE) * SP, C * 4, SP * 16, MINE);
  MOVES_LEFT(0);
  asm volatile("s_wait_storecnt 0x0" : : : "memory");
  meet();
  if (t == 0) tag_store(p.mail + id * 32, p.number);
}
struct SumArgs { char *y; const char *parts; const unsigned *mail; int rows, columns, number, tiles; };
// A workgroup has the columns of one set of the launch before and one share of the rows.
template <int CT, int PARTS, bool SILU> __device__ inline void sums(const SumArgs &p) {
  constexpr int C = 2 * CT * 16, SP = C / 4 + 1, OUT = SILU ? C / 2 : C, SHOWN = OUT / 4, SHARE = MOST / PARTS;
  __shared__ __align__(16) i4 room[PARTS * SHARE * SP];
  const int t = threadIdx.x, wv = uni(t / 32), id = blockIdx.x, its = id % PARTS, block = id / PARTS, share = p.tiles * 32 / PARTS, lines = share / WV;
  const size_t region = (size_t)share * C * 4;
  if (t < PARTS) {
    Deadline wait;
#pragma clang loop unroll(disable)
    while (tag_load(p.mail + (block * PARTS + t) * 32) != (unsigned)p.number) wait.check();
  }
  meet();
#pragma unroll
  for (int o = 0; o < PARTS; o++)
    load_lines(p.parts + ((size_t)(block * PARTS + o) * PARTS + its) * region + wv * lines * C * 4, room + (o * SHARE + wv * lines) * SP, C * 4, SP * 16, lines);
  MOVES_LEFT(0);
  asm volatile("" : : : "memory");
  meet();
  auto whole = [&](int row, int piece) __attribute__((always_inline)) {
    f4 s[PARTS];
#pragma unroll
    for (int o = 0; o < PARTS; o++) s[o] = ((const f4 *)room)[(o * SHARE + row) * SP + piece];
#pragma unroll
    for (int m = PARTS / 2; m; m >>= 1)
#pragma unroll
      for (int i = 0; i < m; i++) s[i] = s[2 * i] + s[2 * i + 1];
    return s[0];
  };
#pragma clang loop unroll(disable)
  for (int n = t; n < share * SHOWN; n += blockDim.x) {
    const int at = n / SHOWN, piece = n % SHOWN, row = (at / 8 * PARTS + its) * 8 + at % 8;
    if (row >= p.rows) continue;
    const f4 v = whole(at, piece);
    float f[4];
    if constexpr (SILU) {
      const f4 u = whole(at, SHOWN + piece);
#pragma unroll
      for (int e = 0; e < 4; e++) { const float s = bf(v[e]); f[e] = bf(s / (1.f + __builtin_amdgcn_exp2f(-s * 1.44269504088896341f))) * bf(u[e]); }
    } else
#pragma unroll
      for (int e = 0; e < 4; e++) f[e] = v[e];
    *(u2 *)(p.y + (size_t)row * (p.columns * 2) + (block * OUT + piece * 4) * 2) = u2{pack(f[0], f[1]), pack(f[2], f[3])};
  }
}
"""
    + "".join(
        'extern "C" __global__ __launch_bounds__(TT) '
        "__attribute__((amdgpu_num_vgpr(1024), amdgpu_waves_per_eu(1, 1)))\n"
        "void %s_%d(TileArgs p) { tile<%d, %d, %d, %d, %s>(p); }\n"
        % (name, r, c, r, k, PARTS, str(s).lower())
        for name, (c, k, s) in FORMS.items()
        for r in _TILES
    )
    + "".join(
        'extern "C" __global__ __launch_bounds__(TT) __attribute__((amdgpu_num_vgpr(128))) '
        "void %s_sums(SumArgs p) { PREFETCH_CODE(%s); sums<%d, %d, %s>(p); }\n"
        % (name, after, c, PARTS, str(s).lower())
        for (name, (c, k, s)), after in zip(FORMS.items(), ("down_sums", "code_end"))
    )
    + "CODE_END\n"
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


class TileProducts:
    """Both launches and the memory that they share."""

    @staticmethod
    def refusal(gate_up: torch.Tensor, down: torch.Tensor) -> str | None:
        units = torch.cuda.get_device_properties(gate_up.device).multi_processor_count
        if units < GROUPS:
            return f"{units} compute units"
        for w, (tiles, inputs, silu) in zip(
            (gate_up, down), FORMS.values(), strict=True
        ):
            shape = (GROUPS // PARTS * tiles * 32, inputs)
            if (
                w.dtype != torch.bfloat16
                or tuple(w.shape) != shape
                or not w.is_contiguous()
            ):
                return "the weights"
        return None

    @staticmethod
    def serves(rows: int) -> bool:
        return FIRST_ROWS <= rows <= MAX_ROWS and rows % BLOCK == 0

    def __init__(self, device: torch.device) -> None:
        self.device, self.number = device, 0
        self.held: tuple = ()
        columns = 32 * max(tiles for tiles, _, _ in FORMS.values())
        size = GROUPS * PARTS * (MAX_ROWS // PARTS) * columns
        self.parts = torch.empty(size, dtype=torch.float32, device=device)
        self.mail = tag_set(device, GROUPS * _LINE)
        for name in FORMS:
            for kind in (*_TILES, "sums"):
                _function(f"{name}_{kind}", device.index)

    def __call__(self, form: str, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        _, inputs, silu = FORMS[form]
        rows, columns = x.shape[0], w.shape[0] // (2 if silu else 1)
        assert self.serves(rows) and x.shape[1] == w.shape[1] == inputs
        assert x.dtype == torch.bfloat16 and x.is_contiguous()
        y = torch.empty(rows, columns, dtype=torch.bfloat16, device=x.device)
        self.number += 1
        tile = next(r for r in _TILES if rows <= r * 32)
        shared = self.parts.data_ptr(), self.mail.data_ptr()
        args = struct.pack(
            "<4Q4i", x.data_ptr(), w.data_ptr(), *shared, rows, columns, self.number, 0
        )
        self._launch(f"{form}_{tile}", args, False)
        args = struct.pack(
            "<3Q4i", y.data_ptr(), *shared, rows, columns, self.number, tile
        )
        self._launch(f"{form}_sums", args, True)
        self.held = (x, y)
        return y

    def _launch(self, name: str, args: bytes, beside: bool) -> None:
        buf = ctypes.create_string_buffer(args, len(args))
        size = ctypes.c_size_t(len(args))
        extra = (ctypes.c_void_p * 5)(
            1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3
        )
        stream = torch.cuda.current_stream(self.device).cuda_stream
        fn = _function(name, self.device.index)
        grid = (GROUPS * _THREADS, 1, 1, _THREADS, 1, 1)
        rc = _hip().hipExtModuleLaunchKernel(
            fn, *grid, 0, stream, None, ctypes.addressof(extra), None, None, int(beside)
        )
        _check(rc, name)
