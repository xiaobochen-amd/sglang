# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Taken from vLLM (AMD's Muse Spark kernels, vllm/models/muse_spark/amd/ops/select_walk_gfx1250); edits are marked "sglang:".
"""DFlash2's choice of the drafted tokens in one launch: the 16 best tokens of each position from
all shards, pair scores, and the walk over the positions. sglang: the walk draws with the step's coins, and it hands over the
candidates' probabilities; a request's temperature and top-k come from the table of sampling parameters."""

import struct

import torch
import torch.distributed as dist

from .best_tokens_gfx1250 import COMMON, SHARD, THREADS, WORLD
from .peers import function, launch
from .rocm_code_fetch_gfx1250 import CODE_FETCH
from .verify_topk_gfx1250 import CANDIDATES, MAX_REQS, STEPS, Packets

CLEARS = 6

RANK = 256

_SOURCE = (
    f"#define CODE_WAVES {THREADS // 32}\n"
    + COMMON
    + CODE_FETCH
    + r"""
constexpr int S = STEPS, D = CANDIDATES, K = 256, KS = K / 32;
struct Args {
  const char *logits;
  const v4 *before, *after, *hidden;
  const long long *anchor;
  const long long *slot; const float *coins;
  const float *temp; const int *top_k; const unsigned char *force;
  long long *cand; float *probs;
  long long *out;
  char *const *boxes;
  float *used_temp; unsigned char *used_greedy;
  int anchor_stride, places, rank, reqs, vocab; float mul, cap; int unused;
  struct { char *to; long bytes, value, count, step; } clear[CLEARS];
};
constexpr long PIECE = 256 * 1024;
__device__ inline void clear_piece(long g) {
  const auto *const a = (const __attribute__((address_space(4))) Args *)__builtin_amdgcn_kernarg_segment_ptr();
  int i = 0;
#pragma clang loop unroll(disable)
  for (; i < CLEARS; i++) {
    const long n = (a->clear[i].bytes + PIECE - 1) / PIECE * a->clear[i].count;
    if (g < n) break;
    g -= n;
  }
  if (i >= CLEARS) return;
  const unsigned v = (unsigned)a->clear[i].value;
  const long each = (a->clear[i].bytes + PIECE - 1) / PIECE;
  char *const to = a->clear[i].to + g / each * a->clear[i].step + g % each * PIECE;
  const long end = min(a->clear[i].bytes - g % each * PIECE, PIECE);
#pragma clang loop unroll_count(4)
  for (long at = threadIdx.x * 16; at < end; at += NT * 16) *(v4 *)(to + at) = v4{v, v, v, v};
}
__device__ inline void row_group(const Args &a, int row) {
  __shared__ __align__(16) Best m;
  __shared__ __align__(16) unsigned words[D];
  const int from = row / S * (S + 1) + 1 + row % S;  // each request's first row is the anchor's
  best_tokens<D>(a.logits + (size_t)from * V * 2, m, words);
  send_words<D>(words, a.boxes, ((size_t)row * W + a.rank) * D * 4, a.rank);
}
__device__ inline void request_group(const Args &a, int me) {
  __shared__ __align__(16) int cand[S][D];
  __shared__ __align__(16) float unary[S][D];
  __shared__ __align__(16) i4 rows[2][S][D][K / 8 + 1];
  __shared__ __align__(16) f8 pair[S][D][2];
  __shared__ int next[S][D];
  const int t = threadIdx.x, l = t % 32, s = uni(t / 32), q = l % 16, h = l / 16;
  if (s >= S) return;
  const int row = me * S + s;
  int each = 0;
  asm volatile("" : "+v"(each));
  const long long slot_ = a.slot[me + each];
  const float coin = a.coins[row + each];
  const int anchor_ = s ? 0 : (int)a.anchor[me * a.anchor_stride + each];
  char *const boxes = a.boxes[a.rank + each];
  const int slot = min(max(uni((int)slot_), 0), a.places - 1);
  const float temp_ = a.temp[slot + each];
  const int top_k_ = a.top_k[slot + each], force_ = a.force[each];
  b16 vec[KS];
  const int from = me * (S + 1) + 1 + s;
#pragma unroll
  for (int k = 0; k < KS; k++) {
    const v4 *p = a.hidden + (size_t)from * (K / 8) + k * 4 + h * 2;
    vec[k] = __builtin_bit_cast(b16, U8{p[0], p[1]});
  }
  const unsigned lane = l * 16;
  unsigned places[2][D];
  auto fetch = [&](int k, int c, const v4 *table, int id) __attribute__((always_inline)) {
    const char *row = (const char *)table + (size_t)id * (K * 2);
    asm volatile("global_load_async_to_lds_b128 %0, %1, %2" : : "v"(places[k][c]), "v"(lane), "s"(row) : "memory");
  };
  if (!s) {
    places[0][0] = (unsigned)(unsigned long)(li4 *)rows[0][0][0] + lane;
    fetch(0, 0, a.before, min(max(uni(anchor_), 0), a.vocab - 1));
  }
  v4 *const box = (v4 *)(boxes + ((size_t)row * W + l / 8) * D * 4) + l % 8 / 2;
  v4 w;
  Patience patience;
#pragma clang loop unroll(disable)
  for (;;) {
    w = look(box);
    if (!__ballot(w.x == ~0u || w.y == ~0u || w.z == ~0u || w.w == ~0u)) break;
    patience.wait();
  }
  const bool force = uni(force_) != 0, greedy = force || uni(top_k_) <= 1;
  const float temp = force ? 1.f : fmaxf(__builtin_bit_cast(float, uni(__builtin_bit_cast(int, temp_))), 1e-5f);
  if (!(l & 1)) put(box, v4{~0u, ~0u, ~0u, ~0u});
  const unsigned word[2] = {l & 1 ? w.z : w.x, l & 1 ? w.w : w.y};
  unsigned least[W][2];
  int n[W][2] = {};
#pragma unroll
  for (int r = 0; r < W; r++)
#pragma unroll
    for (int k = 0; k < 2; k++) least[r][k] = r == l / 8 ? word[k] + 1 : r < l / 8 ? word[k] & 0xffff0000u : (word[k] | 0xffffu) + 1;
#pragma unroll
  for (int d = 0; d < 32; d++)
#pragma unroll
    for (int i = 0; i < 2; i++) {
      const unsigned theirs = (unsigned)__builtin_amdgcn_readlane((int)word[i], d);
#pragma unroll
      for (int k = 0; k < 2; k++) n[d / 8][k] += theirs >= least[d / 8][k];
    }
  const int above[2] = {n[0][0] + n[1][0] + (n[2][0] + n[3][0]), n[0][1] + n[1][1] + (n[2][1] + n[3][1])};
#pragma unroll
  for (int k = 0; k < 2; k++)
    if (above[k] < D) {
      cand[s][above[k]] = l / 8 * V + (int)(0xffffu - (word[k] & 0xffffu));
      unary[s][above[k]] = word[k] >> 16 ? capped(value16(word[k] >> 16), a.mul, a.cap) : -HUGE_VALF;
    }
  meet();
#pragma unroll
  for (int k = 0; k < 2; k++)
#pragma unroll
    for (int c = 0; c < D; c++) {
      places[k][c] = (unsigned)(unsigned long)(li4 *)rows[k][s][c] + lane;
      asm volatile("" : "+v"(places[k][c]));
    }
  const int c_ = l < D ? cand[s][l] : 0, p_ = l < D && s ? cand[s - 1][l] : 0;
#pragma unroll
  for (int c = 0; c < D; c++) fetch(1, c, a.after, __builtin_amdgcn_readlane(c_, c));
  if (s)
#pragma unroll
    for (int c = 0; c < D; c++) fetch(0, c, a.before, min(max(__builtin_amdgcn_readlane(p_, c), 0), a.vocab - 1));
  __builtin_amdgcn_s_wait_asynccnt(0);
  asm volatile("" : : : "memory");
  f8 acc{};
  b16 x[KS], y[KS];
#pragma unroll
  for (int k = 0; k < KS; k++) {
    const i4 *f = &rows[0][s][s ? q : 0][k * 4 + h * 2], *b = &rows[1][s][q][k * 4 + h * 2];
    const b16 u = __builtin_bit_cast(b16, I8{f[0], f[1]});
#pragma unroll
    for (int e = 0; e < 16; e++) x[k][e] = (__bf16)((float)u[e] * (float)vec[k][e]);
    y[k] = __builtin_bit_cast(b16, I8{b[0], b[1]});
  }
#pragma unroll
  for (int k = 0; k < KS; k++) acc = __builtin_amdgcn_wmma_f32_16x16x32_bf16(0, y[k], 0, x[k], 0, acc, 0, 0);
  asm volatile("" : : "v"(acc));
  const float un = l < D ? unary[s][l] : 0.f, by = 1.f / temp;
  float best = -HUGE_VALF;
  int at = 0;
#pragma unroll
  for (int e = 0; e < 8; e++) {
    const float u0 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, un), e));
    const float u1 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, un), e + 8));
    acc[e] += h ? u1 : u0;
    if (acc[e] > best) best = acc[e], at = h * 8 + e;
  }
  // Behind each of the 16 tokens before it (a row): the token of the highest score, or the one the coin falls on.
  const float other = OTHER_LANE(best, 16);
  const int other_at = OTHER_LANE(at, 16);
  if (greedy) {
    if (!h) next[s][q] = other > best ? other_at : at;
  } else {
    const float top = fmaxf(best, other);
    float sum[8], part = 0;
#pragma unroll
    for (int e = 0; e < 8; e++) acc[e] = ex((acc[e] - top) * by), part += acc[e], sum[e] = part;
    const float theirs = OTHER_LANE(part, 16), before = h ? theirs : 0.f, all = h ? theirs + part : part + theirs;
    int below = 0;
#pragma unroll
    for (int e = 0; e < 8; e++) below += coin * all >= before + sum[e];
    below += OTHER_LANE(below, 16);
    if (!h) next[s][q] = min(below, D - 1);
    const float one = 1.f / all;
#pragma unroll
    for (int e = 0; e < 8; e++) acc[e] *= one;
  }
  pair[s][q][h] = acc;
  meet();
  int prev = 0;
#pragma unroll
  for (int j = 0; j < S; j++)
    if (j < s) prev = uni(next[j][l == 0 ? prev : 0]);
  const int pick = uni(next[s][l == 0 ? prev : 0]);
  if (!s && !l) a.used_temp[me] = temp, a.used_greedy[me] = greedy;
  if (l >= D) return;
  const int token = cand[s][l];
  const size_t place = (size_t)row * D + l;
  a.cand[place] = token;
  a.probs[place] = greedy ? (l == pick ? 1.f : 0.f) : ((const float *)&pair[s][prev][0])[l];
  if (l == pick) a.out[row] = token;
}
extern "C" __global__ __launch_bounds__(NT) void select_walk(Args a) {
  PREFETCH_CODE(code_end);
  const int g = blockIdx.x, rows = a.reqs * S;
  if (g < rows) row_group(a, g); else if (g < rows + a.reqs) request_group(a, g - rows); else clear_piece(g - rows - a.reqs);
}
CODE_END
"""
)
for _name, _value in (("STEPS", STEPS), ("CANDIDATES", CANDIDATES), ("CLEARS", CLEARS)):
    _SOURCE = _SOURCE.replace(_name, str(_value))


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


class SelectWalk:
    """One rank's side, created collectively."""

    def __init__(
        self,
        before: torch.Tensor,
        after: torch.Tensor,
        cpu_group,
        device: torch.device,
        mul: float,
        cap: float,
    ) -> None:
        self.rank, self.device = dist.get_rank(cpu_group), device
        assert dist.get_world_size(cpu_group) == WORLD
        assert before.shape == after.shape == (SHARD * WORLD, RANK)
        assert before.is_contiguous() and after.is_contiguous()
        assert before.dtype == after.dtype == torch.bfloat16
        self.before, self.after, self.mul, self.cap = before, after, mul, cap
        self.boxes = Packets(MAX_REQS * STEPS, CANDIDATES, cpu_group, device)
        self.fn = function(_SOURCE, "select_walk", device.index)
        dist.barrier(group=cpu_group)

    def __call__(
        self,
        logits: torch.Tensor,
        hidden: torch.Tensor,
        anchors: torch.Tensor,
        slots: torch.Tensor,
        coins: torch.Tensor,
        table,
        force_greedy: torch.Tensor,
        resolved: tuple[torch.Tensor, torch.Tensor],
        out: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        clears: tuple[tuple[torch.Tensor, int], ...] = (),
    ) -> None:
        """``logits``, ``hidden``: all rows, each request's anchor first. ``table``: SGLang's SamplingParamsTable. ``out``:
        tokens [requests x STEPS], candidates and probabilities [requests, STEPS, CANDIDATES]."""
        tokens, candidates, probs = out
        n, values = anchors.shape[0], table.values
        rows = n * (STEPS + 1)
        assert (
            0 < n <= MAX_REQS
            and logits.shape == (rows, SHARD)
            and hidden.shape == (rows, RANK)
        )
        assert (
            logits.is_contiguous()
            and hidden.is_contiguous()
            and logits.dtype == hidden.dtype == torch.bfloat16
        )
        assert (
            values.dtype == torch.int32
            and values.stride(1) == 1
            and force_greedy.dtype == torch.bool
        )
        assert all(x.dtype == torch.int64 for x in (anchors, slots, tokens, candidates))
        assert (
            all(x.dtype == torch.float32 for x in (coins, probs, resolved[0]))
            and resolved[1].dtype == torch.bool
        )
        assert all(x.is_contiguous() for x in (slots, coins, tokens, candidates, probs))
        assert (
            coins.numel() == tokens.numel() == n * STEPS
            and candidates.numel() == probs.numel() == n * STEPS * CANDIDATES
        )
        tensors = (logits, self.before, self.after, hidden, anchors, slots, coins)
        tensors += (values[table.TEMPERATURE], values[table.TOP_K], force_greedy)
        tensors += (candidates, probs, tokens, self.boxes.next(), *resolved)
        args = struct.pack(
            "<16Q5i2f4x",
            *(x.data_ptr() for x in tensors),
            anchors.stride(0),
            values.shape[1],
            self.rank,
            n,
            SHARD * WORLD,
            self.mul,
            self.cap,
        )
        groups = n * STEPS + n
        assert len(clears) <= CLEARS
        for x, value in clears:
            count, step, size = stretches(x)
            assert size % 16 == 0 and x.data_ptr() % 16 == 0
            args += struct.pack(
                "<5q", x.data_ptr(), size, value & 0xFFFFFFFF, count, step
            )
            groups += -(-size // (256 * 1024)) * count
        args += bytes(40 * (CLEARS - len(clears)))
        launch(self.fn, args, groups, THREADS, self.device)
