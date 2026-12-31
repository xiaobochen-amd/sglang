# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Taken from vLLM (AMD's Muse Spark kernels, vllm/models/muse_spark/amd/ops/verify_topk_gfx1250); edits are marked "sglang:".
"""Check of drafted tokens for requests with top-k up to 64 in one launch: the 64 best tokens of
each row from all shards, top-k cut, acceptance, next token. sglang: the logits are FP32; every request has eight rows; the draft's
probabilities, the coins and the rule of acceptance are SGLang's (a draft is taken when coin x q < p; what is drawn behind
the last one taken comes from max(p - q, 0); with ``block`` its block verification), and so are the outputs, those of its
fused commit."""

import struct

import torch
import torch.distributed as dist

from .best_tokens_gfx1250 import COMMON, SHARD, THREADS, WORLD
from .hip import _check, _hip
from .peers import function, launch, map_peers
from .rocm_code_fetch_gfx1250 import CODE_FETCH

STEPS = 7
KEPT = 64
CANDIDATES = 16
MAX_REQS = 64
MAX_ROWS = MAX_REQS * (STEPS + 1)

_SOURCE = (
    f"#define CODE_WAVES {THREADS // 32}\n"
    + COMMON
    + CODE_FETCH
    + r"""
constexpr int S = STEPS, K = KEPT, D = CANDIDATES;
struct Args {
  const char *logits;
  const long long *tokens, *q_ids; const float *q; const float *coins;
  const float *temp; const int *top_k; const int *prefix;
  int *correct, *taken; long long *next, *out, *new_len, *relay_len, *relay_token; const long long *relay_at;
  char *const *boxes;
  int rank, reqs, rows, top_k_words, prefix_words, forced, block, unused; float mul, cap;
};
__device__ inline float lane_value(float v, int lane) { return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), lane)); }
__device__ inline void row_group(const Args &a, int row) {
  __shared__ __align__(16) Best m;
  // Of each of the best tokens: a word (the upper half of its logit, the token), and its whole FP32 logit.
  __shared__ __align__(16) unsigned words[2 * K];
  const char *const logits = a.logits + (size_t)row * V * 4;
  best_tokens<K, true>(logits, m, words);
  if (const int t = threadIdx.x; t < K) words[K + t] = min(((const unsigned *)logits)[0xffffu - (words[t] & 0xffffu)], ~1u);
  meet();
  send_words<2 * K>(words, a.boxes, ((size_t)row * W + a.rank) * 2 * K * 4, a.rank);
}
__device__ inline void request_group(const Args &a, int me) {
  __shared__ int taken[S + 1], drawn[S + 1], tops[S + 1];
  __shared__ float ratio[S + 1];
  const int t = threadIdx.x, l = t % 32, i = uni(t / 32);
  if (i > S) return;
  const bool drafted = i < S;
  const int row = me * (S + 1) + i;
  int each = 0;
  asm volatile("" : "+v"(each));
  const float temp_ = a.temp[me + each], coin = a.coins[row + each], coin_before = a.coins[row - (i ? 1 : 0) + each], last_coin = a.coins[me * (S + 1) + S + each];
  const int top_k = uni(a.top_k[(size_t)me * a.top_k_words + each]);
  const int draft = uni((int)a.tokens[(size_t)me * (S + 1) + min(i + 1, S) + each]);
  const size_t from = ((size_t)me * S + min(i, S - 1)) * D + l % D;
  const int cand = drafted && l < D ? (int)a.q_ids[from] : -1;
  const float dq = drafted && l < D ? a.q[from] : 0.f;
  const bool greedy = top_k <= 1;
  const float inv = greedy ? 1.f : 1.f / temp_;
  v4 w[4] = {};
  const int src = l / 8;
  {
    v4 *const box = (v4 *)(a.boxes[a.rank] + ((size_t)row * W + src) * 2 * K * 4) + l % 8 * 2, *const values = box + K / 4;
    Patience patience;
#pragma clang loop unroll(disable)
    for (;;) {
      asm volatile("global_load_b128 %0, %4, off scope:SCOPE_SYS\n\tglobal_load_b128 %1, %4, off offset:16 scope:SCOPE_SYS\n\tglobal_load_b128 %2, %5, off scope:SCOPE_SYS\n\tglobal_load_b128 %3, %5, off offset:16 scope:SCOPE_SYS\n\ts_wait_loadcnt 0x0" : "=&v"(w[0]), "=&v"(w[1]), "=&v"(w[2]), "=&v"(w[3]) : "v"(box), "v"(values) : "memory");
      bool gap = false;
#pragma unroll
      for (int i = 0; i < 4; i++) gap |= w[i].x == ~0u || w[i].y == ~0u || w[i].z == ~0u || w[i].w == ~0u;
      if (!__ballot(gap)) break;
      patience.wait();
    }
    const v4 ones{~0u, ~0u, ~0u, ~0u};
    put(box, ones), put(box + 1, ones), put(values, ones), put(values + 1, ones);
  }
  const unsigned word[8] = {w[0].x, w[0].y, w[0].z, w[0].w, w[1].x, w[1].y, w[1].z, w[1].w};
  const unsigned value[8] = {w[2].x, w[2].y, w[2].z, w[2].w, w[3].x, w[3].y, w[3].z, w[3].w};
  unsigned code[8];  // in the order of the FP32 logits; 0: no token
  int token[8];
#pragma unroll
  for (int k = 0; k < 8; k++) {
    code[k] = word[k] >> 16 ? (value[k] & 0x80000000u ? ~value[k] : value[k] | 0x80000000u) : 0u;
    token[k] = src * V + (int)(0xffffu - (word[k] & 0xffffu));
  }
  const int keep = min(max(top_k, 1), K);
  auto count = [&](const auto &bound, auto &n) __attribute__((always_inline)) {
    constexpr int N = sizeof(n) / sizeof(n[0]);
    int own[N][8];
#pragma unroll
    for (int k = 0; k < 8; k++)
#pragma unroll
      for (int b = 0; b < N; b++) own[b][k] = code[k] >= bound[b];
#pragma unroll
    for (int step = 4; step; step >>= 1)
#pragma unroll
      for (int k = 0; k < step; k++)
#pragma unroll
        for (int b = 0; b < N; b++) own[b][k] += own[b][k + step];
#pragma unroll
    for (int b = 0; b < N; b++) n[b] = 0;
#pragma unroll
    for (int bit = 0; bit < 4; bit++)
#pragma unroll
      for (int b = 0; b < N; b++) n[b] += __builtin_popcount(__ballot(own[b][0] >> bit & 1)) << bit;
  };
  unsigned low = 0, high = ~0u;
  {
    // (a GPU's words are in the order of the upper halves only: its keep-th word has keep of its tokens at or above that half)
    unsigned top = 0, least = 0;
#pragma unroll
    for (int k = 0; k < 8; k++) top = max(top, code[k]), least = l % 8 * 8 + k == keep - 1 ? code[k] & 0xffff0000u : least;
#pragma unroll
    for (int d = 16; d; d >>= 1) top = max(top, (unsigned)OTHER_LANE((int)top, d)), least = max(least, (unsigned)OTHER_LANE((int)least, d));
    low = uni(least), high = uni(top) + 1;
  }
#pragma clang loop unroll(disable)
  while (high - low > 1) {
    unsigned bound[7];
    int n[7];
#pragma unroll
    for (int i = 0; i < 7; i++) bound[i] = low + (unsigned)((u64)(high - low) * (i + 1) / 8);
    count(bound, n);
    unsigned from = low, to = bound[0];
#pragma unroll
    for (int i = 0; i < 7; i++) from = n[i] >= keep ? bound[i] : from, to = n[i] >= keep ? (i < 6 ? bound[i + 1] : high) : to;
    low = from, high = to;
  }
  const unsigned behind[1] = {low + 1};
  int more[1], equal = 0, before = 0;
  count(behind, more);
  const int over = keep - more[0];
#pragma unroll
  for (int k = 0; k < 8; k++) equal += code[k] == low;
#pragma unroll
  for (int b = 0; b < 4; b++) before += (int)__builtin_amdgcn_mbcnt_lo(__ballot(equal >> b & 1), 0) << b;
  float x[8];
  float best = -HUGE_VALF;
  int in[8], ties[8];
#pragma unroll
  for (int k = 0; k < 8; k++) ties[k] = code[k] == low;
#pragma unroll
  for (int k = 0; k < 8; k++) {
    in[k] = (code[k] > low) | (ties[k] & (before < over));
    before += ties[k];
  }
#pragma unroll
  for (int k = 0; k < 8; k++) in[k] &= code[k] != 0;
#pragma unroll
  for (int k = 0; k < 8; k++) x[k] = __builtin_bit_cast(float, value[k]);
  capped_all(x, a.mul, a.cap);
#pragma unroll
  for (int k = 0; k < 8; k++) x[k] = in[k] ? x[k] * inv : -HUGE_VALF;
#pragma unroll
  for (int k = 0; k < 8; k++) best = fmaxf(best, x[k]);
  best = wave_max(best);
  float sum = 0;
#pragma unroll
  for (int k = 0; k < 8; k++) sum += x[k] = ex(x[k] - best);
  const float norm = 1.f / wave_sum(sum);
#pragma unroll
  for (int k = 0; k < 8; k++) x[k] *= norm;
  float qx[8] = {};
  if (drafted)
#pragma unroll
    for (int c = 0; c < D; c++) {
      const int have = __builtin_amdgcn_readlane(cand, c);
      const float v = lane_value(dq, c);
#pragma unroll
      for (int k = 0; k < 8; k++) qx[k] = token[k] == have ? v : qx[k];
    }
  float pd = 0, qd = cand == draft && drafted ? dq : 0.f;
#pragma unroll
  for (int k = 0; k < 8; k++) pd += token[k] == draft ? x[k] : 0.f;
  pd = wave_sum(pd), qd = wave_sum(qd);
  const int arg = [&]() {
    unsigned top = 0;
    int its = 0;
#pragma unroll
    for (int k = 0; k < 8; k++) top = max(top, code[k]);
    const unsigned mine = top;
#pragma unroll
    for (int d = 16; d; d >>= 1) top = max(top, (unsigned)OTHER_LANE((int)top, d));
#pragma unroll
    for (int k = 7; k >= 0; k--) its = code[k] == top ? token[k] : its;
    return (int)__builtin_amdgcn_readlane(its, __builtin_ctz(__ballot(mine == top)));
  }();
  const bool likely = drafted && qd > 0.f && qd <= 1.f, block = a.block && !greedy;
  float scale = 1.f;  // block verification: the clipped likelihood ratio of the i drafts before this row
  if (block) {
    if (!l) ratio[i] = likely ? pd / qd : 0.f;
    meet();
    const float ratio_ = l < S ? ratio[l] : 0.f;
#pragma unroll
    for (int j = 0; j < S; j++)
      if (j < i) scale = fminf(scale * lane_value(ratio_, j), 1.f);
  }
  float left = 0;
#pragma unroll
  for (int k = 0; k < 8; k++) left += fmaxf(scale * x[k] - qx[k], 0.f);
  left = wave_sum(left);
  bool fine = drafted && (greedy ? arg == draft : likely && coin * qd < pd);
  if (block) {  // whether the i drafts before this row may be taken together
    const float all = drafted && scale > 0.f && scale < 1.f ? left / (left + 1.f - scale) : scale;
    fine = i && coin_before < scale && coin_before < all;
  }
  int token_ = arg;
  if (!greedy) {
    // The draw: every GPU adds the same values in the same order.
    const bool rest = drafted && left > 0.f;
    float part = 0, run[8];
#pragma unroll
    for (int k = 0; k < 8; k++) x[k] = rest ? fmaxf(scale * x[k] - qx[k], 0.f) : x[k], part += x[k], run[k] = part;
    float before = 0, all = 0;
#pragma unroll
    for (int j = 0; j < 32; j++) {
      before = j == l ? all : before;
      all += lane_value(part, j);
    }
    int hit = -1, end = -1;
#pragma unroll
    for (int k = 7; k >= 0; k--) hit = x[k] > 0.f && before + run[k] > last_coin * all ? token[k] : hit;
#pragma unroll
    for (int k = 0; k < 8; k++) end = x[k] > 0.f ? token[k] : end;
    const unsigned hits = __ballot(hit >= 0), ends = __ballot(end >= 0);
    token_ = hits ? __builtin_amdgcn_readlane(hit, __builtin_ctz(hits)) : ends ? __builtin_amdgcn_readlane(end, 31 - __builtin_clz(ends)) : arg;
  }
  if (!l) taken[i] = fine, drawn[i] = token_, tops[i] = arg;
  meet();
  if (t > S) return;
  int stop = 0;
#pragma unroll
  for (int j = 0; j < S; j++) stop = block ? (taken[j + 1] ? j + 1 : stop) : stop + (stop == j && taken[j]);
  if (a.forced > 0) stop = a.forced - 1;  // SGLANG_SIMULATE_ACC_LEN: the length the host drew, and the row's best token
  const int bonus = a.forced > 0 ? tops[stop] : drawn[stop];
  const long long *const mine = a.tokens + (size_t)me * (S + 1);
  // (past the next token: the drafts that were not taken, as SGLang leaves them)
  a.out[(size_t)me * (S + 1) + t] = t == stop ? bonus : t == S ? 0 : mine[t + 1];
  if (t) return;
  const long long length = (a.prefix_words == 2 ? ((const long long *)a.prefix)[me] : a.prefix[me]) + stop + 1;
  a.correct[me] = stop, a.taken[me] = stop + 1, a.next[me] = bonus, a.new_len[me] = length;
  if (a.relay_len) a.relay_len[a.relay_at[me]] = length, a.relay_token[a.relay_at[me]] = bonus;
}
extern "C" __global__ __launch_bounds__(NT) void verify_topk(Args a) {
  PREFETCH_CODE(code_end);
  const int g = blockIdx.x;
  if (g < a.rows) row_group(a, g); else request_group(a, g - a.rows);
}
CODE_END
"""
)
for _name, _value in (
    ("STEPS", STEPS),
    ("KEPT", KEPT),
    ("CANDIDATES", CANDIDATES),
):
    _SOURCE = _SOURCE.replace(_name, str(_value))


class Packets:
    """Every rank's mailboxes [rows][rank][words], all ones: "nothing here" (collective)."""

    def __init__(self, rows: int, words: int, cpu_group, device: torch.device) -> None:
        size = rows * WORLD * words * 4
        peers = map_peers(2 * size, cpu_group, device)
        mine = int(peers[dist.get_rank(cpu_group)])
        _check(_hip().hipMemsetD32(mine, -1, 2 * size // 4), "mailbox reset")
        torch.cuda.synchronize(device)
        dist.barrier(group=cpu_group)
        self.sets = [peers, peers + size]
        self.turn = 0

    def next(self) -> torch.Tensor:
        self.turn ^= 1
        return self.sets[self.turn]


class TopKVerify:
    """One rank's side, created collectively."""

    def __init__(
        self,
        cpu_group,
        device: torch.device,
        mul: float,
        cap: float,
        block: bool = False,
    ) -> None:
        self.rank, self.device = dist.get_rank(cpu_group), device
        self.block = block  # block verification instead of token by token
        assert dist.get_world_size(cpu_group) == WORLD
        self.mul, self.cap = mul, cap
        self.boxes = Packets(MAX_ROWS, 2 * KEPT, cpu_group, device)
        self.fn = function(_SOURCE, "verify_topk", device.index)
        dist.barrier(group=cpu_group)

    def __call__(self, logits: torch.Tensor, forced: int = 0, **x) -> None:
        """``logits`` [requests x 8, shard] FP32, before scale and cap; ``x``: ``INPUTS`` and ``OUTPUTS`` by name, the
        relays None where there are none."""
        rows, i64, f32 = logits.shape[0], torch.int64, torch.float32
        n = rows // (STEPS + 1)
        assert 0 < rows <= MAX_ROWS and rows == n * (STEPS + 1)
        assert (
            logits.shape[1] == SHARD and logits.is_contiguous() and logits.dtype == f32
        )
        sizes = dict(
            tokens=(i64, rows),
            q_ids=(i64, n * STEPS * CANDIDATES),
            q_vals=(f32, n * STEPS * CANDIDATES),
            coins=(f32, rows),
            temperature=(f32, n),
            top_k=(None, n),
            prefix_len=(None, n),
            o_correct=(torch.int32, n),
            o_len=(torch.int32, n),
            o_next=(i64, n),
            o_tokens=(i64, rows),
            o_new_len=(i64, n),
        )
        for name, (kind, size) in sizes.items():
            v = x[name]
            right = v.dtype == kind if kind else v.dtype in (torch.int32, i64)
            assert right and v.is_contiguous() and v.numel() >= size, (
                f"{name}: {v.dtype} {tuple(v.shape)}"
            )
        relays = [x[k] for k in ("relay_len", "relay_token", "relay_at")]
        assert all(v is None or v.dtype == i64 for v in relays)
        args = struct.pack(
            "<17Q8i2f",
            logits.data_ptr(),
            *(x[k].data_ptr() for k in sizes),
            *(0 if v is None else v.data_ptr() for v in relays),
            self.boxes.next().data_ptr(),
            self.rank,
            n,
            rows,
            *(x[k].element_size() // 4 for k in ("top_k", "prefix_len")),
            forced,
            self.block,
            0,
            self.mul,
            self.cap,
        )
        launch(self.fn, args, rows + n, THREADS, self.device)
