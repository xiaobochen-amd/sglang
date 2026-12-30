# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Taken from vLLM (AMD's Muse Spark kernels, vllm/models/muse_spark/amd/ops/step_start_gfx1250); edits are marked "sglang:".
"""Start of a decode step in one launch: embedding, norm and first input of each row, the input's MXFP8 codes too;
buffers of the step set to their start values. ``Captures``: the states the draft reads, side by side in BF16, in a launch
that runs beside the layers behind them."""

import struct

import torch

from . import boundary_gfx1250 as boundary
from .peers import function, launch, map_tensor
from .runtime import MAX_ROWS, Rows, init_logger

logger = init_logger(__name__)

_text = boundary._SOURCE
_CODES = _text[
    _text.index("typedef int i2 __attribute__((vector_size(8)));") : _text.index(
        "// PLAIN: a pre-norm block's"
    )
]

H = 8192
FILLS = 16
PIECE = 256 * 1024

_SOURCE = (
    (
        r"""
#include <hip/hip_runtime.h>
typedef unsigned v4 __attribute__((ext_vector_type(4)));
typedef float f4 __attribute__((ext_vector_type(4)));
typedef __bf16 b2 __attribute__((vector_size(4)));
constexpr int H = 8192, NT = 512, NW = 16, FILLS = FILLS_;
constexpr long PIECE = PIECE_;
__device__ inline float lo(unsigned w) { return __builtin_bit_cast(float, w << 16); }
__device__ inline float hi(unsigned w) { return __builtin_bit_cast(float, w & 0xffff0000u); }
__device__ inline unsigned pack(float a, float b) { return __builtin_bit_cast(unsigned, b2{(__bf16)a, (__bf16)b}); }
CODES_
struct Fill { char *to; long bytes, value, count, step; };
struct Args {
  const long long *ids; const v4 *const *shards; const f4 *weight; f4 *stream; v4 *out; char *codes;
  int rows, tokens, ranks, fills; float eps, first_eps;
  Fill fill[FILLS];
};
__device__ inline float scale(const float *x, float *part, float eps) {
  const int t = threadIdx.x;
  float s = 0;
#pragma unroll
  for (int k = 0; k < 16; k++) s += x[k] * x[k];
#pragma unroll
  for (int k = 16; k; k >>= 1) s += OTHER_LANE(s, k);
  if (t % 32 == 0) part[t / 32] = s;
  __syncthreads();
  s = 0;
#pragma unroll
  for (int i = 0; i < NW; i++) s += part[i];
  return __builtin_amdgcn_rsqf(s / H + eps);
}
extern "C" __global__ __launch_bounds__(NT) void step_start(Args a) {
  __shared__ float part[2][NW];
  const int t = threadIdx.x;
  if (blockIdx.x >= a.rows) {
    const auto *const fill = (const __attribute__((address_space(4))) Fill *)((const __attribute__((address_space(4))) char *)__builtin_amdgcn_kernarg_segment_ptr() + __builtin_offsetof(Args, fill));
    long piece = blockIdx.x - a.rows;
    int i = 0;
#pragma clang loop unroll(disable)
    for (; i < a.fills; i++) {
      const long n = (fill[i].bytes + PIECE - 1) / PIECE * fill[i].count;
      if (piece < n) break;
      piece -= n;
    }
    if (i >= a.fills) return;
    const long each = (fill[i].bytes + PIECE - 1) / PIECE;
    char *const to = fill[i].to + piece / each * fill[i].step + piece % each * PIECE;
    piece %= each;
    const long end = min(fill[i].bytes - piece * PIECE, PIECE);
    const unsigned v = (unsigned)fill[i].value;
#pragma clang loop unroll_count(4)
    for (long at = t * 16; at < end; at += NT * 16) *(v4 *)(to + at) = v4{v, v, v, v};
    return;
  }
  const size_t g = blockIdx.x;
  int each = 0;
  asm volatile("" : "+v"(each));
  const unsigned long shard = (unsigned long)a.shards[min(t % 32, a.ranks - 1)];
  const f4 w[4] = {a.weight[t * 2], a.weight[t * 2 + 1], a.weight[(NT + t) * 2], a.weight[(NT + t) * 2 + 1]};
  const int id = __builtin_amdgcn_readfirstlane((int)a.ids[g + each]);
  const bool known = id >= 0 && id < a.tokens * a.ranks;
  const int rank = known ? id / a.tokens : 0;
  const unsigned long base = (unsigned long)(unsigned)__builtin_amdgcn_readlane((int)(shard >> 32), rank) << 32 | (unsigned)__builtin_amdgcn_readlane((int)shard, rank);
  const v4 *row = (const v4 *)base + (size_t)(known ? id % a.tokens : 0) * (H / 8);
  const v4 p0 = row[t], p1 = row[NT + t];
  const unsigned d[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
  float x[16];
#pragma unroll
  for (int k = 0; k < 8; k++) x[2 * k] = known ? lo(d[k]) : 0.f, x[2 * k + 1] = known ? hi(d[k]) : 0.f;
  float r = scale(x, part[0], a.eps);
#pragma unroll
  for (int k = 0; k < 16; k++) x[k] *= r;
  r = scale(x, part[1], a.first_eps);
#pragma unroll
  for (int p = 0; p < 2; p++) {
    const size_t at = g * (H / 8) + p * NT + t;
    const f4 u = w[p * 2], v = w[p * 2 + 1];
    const float *y = x + p * 8;
    a.stream[at * 2] = f4{y[0], y[1], y[2], y[3]}, a.stream[at * 2 + 1] = f4{y[4], y[5], y[6], y[7]};
    const v4 next{pack(y[0] * r * u.x, y[1] * r * u.y), pack(y[2] * r * u.z, y[3] * r * u.w), pack(y[4] * r * v.x, y[5] * r * v.y), pack(y[6] * r * v.z, y[7] * r * v.w)};
    a.out[at] = next;
    store_codes(next, a.codes, a.rows, g, p * NT + t);
  }
}
"""
    )
    .replace("CODES_", _CODES)
    .replace("FILLS_", str(FILLS))
    .replace("PIECE_", str(PIECE))
)


def stretches(x: torch.Tensor) -> tuple[int, int, int]:
    """`x` as stretches of memory: their number, distance and size in bytes."""
    inner = x.dim()
    while inner and x.stride(inner - 1) == x[(0,) * inner].numel():
        inner -= 1
    size = x[(0,) * inner].nbytes
    outer = [
        (n, x.stride(i) * x.element_size())
        for i, n in enumerate(x.shape[:inner])
        if n > 1
    ]
    count = 1
    for n, step in reversed(outer):
        assert step == outer[-1][1] * count, "stretches at uneven distances"
        count *= n
    return count, outer[-1][1] if outer else size, size


class StepStart:
    """sglang: of a ``MuseSpark1xModel``; made collectively, behind the loading of the weights."""

    def __init__(self, model, tp_group) -> None:
        table = model.embed_tokens.weight.data
        self.table, self.ranks = table, tp_group.world_size
        self.addresses = map_tensor(table, tp_group.cpu_group, table.device)
        self.eps = model.embed_norm.eps
        first = model.layers[0].self_attn.pre_attn_norm
        self.weight = first._get_effective_weight().detach().float().contiguous()
        self.first_eps = first.eps
        self.fn = function(_SOURCE, "step_start", table.device.index)

    @staticmethod
    def refusal(model) -> str | None:
        embed, first = model.embed_tokens, model.layers[0].self_attn.pre_attn_norm
        table = embed.weight
        if (
            table.dtype != torch.bfloat16
            or table.shape[1] != H
            or not table.is_contiguous()
        ):
            return f"the embedding table {table.dtype} {tuple(table.shape)}"
        if table.shape[0] * embed.tp_size != embed.org_vocab_size:
            return "a vocabulary that is not cut into equal shards"
        if (
            model.embed_norm is None
            or model.embed_norm.weight is not None
            or first.weight is None
        ):
            return "the norms in front of the first layer"
        return None

    def fill(self, fills) -> None:
        """The buffers of ``fills`` alone: a launch without rows."""
        for first in range(0, len(fills), FILLS):
            some = fills[first : first + FILLS]
            args = struct.pack("<6Q4i2f", *(0,) * 6, 0, 1, 1, len(some), 0.0, 0.0)
            packed, groups = self._pack(some)
            launch(self.fn, args + packed, groups, 512, self.table.device)

    @staticmethod
    def _pack(fills) -> tuple[bytes, int]:
        args, groups = b"", 0
        for x, value in fills:
            count, step, size = stretches(x)
            assert size % 16 == 0 and x.data_ptr() % 16 == 0
            args += struct.pack(
                "<5q", x.data_ptr(), size, value & 0xFFFFFFFF, count, step
            )
            groups += -(-size // PIECE) * count
        return args + bytes(40 * (FILLS - len(fills))), groups

    def __call__(self, ids, fills) -> tuple[torch.Tensor, Rows]:
        assert (
            ids.dtype == torch.int64 and ids.is_contiguous() and len(fills) <= FILLS
        ), len(fills)
        n, device = ids.shape[0], ids.device
        assert 0 < n <= MAX_ROWS
        stream = torch.empty(n, H, dtype=torch.float32, device=device)
        out = torch.empty(n, H, dtype=torch.bfloat16, device=device)
        codes = torch.empty(n * (H + H // 32), dtype=torch.uint8, device=device)
        tensors = (ids, self.addresses, self.weight, stream, out, codes)
        numbers = (
            n,
            self.table.shape[0],
            self.ranks,
            len(fills),
            self.eps,
            self.first_eps,
        )
        args = struct.pack("<6Q4i2f", *(t.data_ptr() for t in tensors), *numbers)
        packed, groups = self._pack(fills)
        launch(self.fn, args + packed, n + groups, 512, device)
        logger.info_once(
            "Muse start: %d fills, %d workgroups for them", len(fills), groups
        )
        return stream, Rows(out, codes=codes)


_CAPTURE = r"""
#include <hip/hip_runtime.h>
typedef unsigned v4 __attribute__((ext_vector_type(4)));
typedef float f4 __attribute__((ext_vector_type(4)));
typedef __bf16 b2 __attribute__((vector_size(4)));
__device__ inline unsigned pack(float a, float b) { return __builtin_bit_cast(unsigned, b2{(__bf16)a, (__bf16)b}); }
extern "C" __global__ __launch_bounds__(1024) void capture(const f4 *const from0, const f4 *const from1, const f4 *const from2, const f4 *const from3, const f4 *const from4, v4 *to, int rows, int apart) {
  const int row = blockIdx.x % rows, k = blockIdx.x / rows, t = threadIdx.x;
  const f4 *const from = (k == 0 ? from0 : k == 1 ? from1 : k == 2 ? from2 : k == 3 ? from3 : from4) + (size_t)row * 2048 + t * 2;
  const f4 a = from[0], b = from[1];
  to[((size_t)row * apart + (size_t)k) * 1024 + t] = v4{pack(a.x, a.y), pack(a.z, a.w), pack(b.x, b.y), pack(b.z, b.w)};
}
"""
MOST_AT_ONCE = 5


class Captures:
    """sglang: the residual streams behind some layers, [rows][captures x H] in BF16."""

    def __init__(self, count: int, rows: int, device: torch.device) -> None:
        self.fn = function(_CAPTURE, "capture", device.index)
        self.out = torch.empty(rows, count * H, dtype=torch.bfloat16, device=device)
        self.count, self.waiting, self.done = count, [], 0
        self.held: list[
            torch.Tensor
        ] = []  # (their memory must not go to a later buffer of the step)

    def add(self, stream: torch.Tensor) -> None:
        assert stream.dtype == torch.float32 and stream.is_contiguous()
        self.waiting.append(stream)
        self.held.append(stream)

    def store(self, beside: bool) -> None:
        """Every state that waits; ``beside``: a launch before this one has waited for all that made them."""
        while self.waiting:
            now, self.waiting = self.waiting[:MOST_AT_ONCE], self.waiting[MOST_AT_ONCE:]
            rows = self.out.shape[0]
            pointers = [t.data_ptr() for t in now] + [0] * (MOST_AT_ONCE - len(now))
            to = self.out[:, self.done * H :].data_ptr()
            args = struct.pack("<6Q2i", *pointers, to, rows, self.count)
            launch(self.fn, args, rows * len(now), 1024, self.out.device, beside)
            self.done += len(now)
