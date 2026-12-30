# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
# Taken from vLLM (AMD's Muse Spark kernels, vllm/models/muse_spark/amd/ops/boundary_gfx1250); edits are marked "sglang:".
"""Sublayer boundary with its all-reduce in one launch, four ranks, up to 512 rows: partial rows
into the peers' mailboxes, sum in rank order (FP32), norms, residual, next input in BF16 or MXFP8.
The exchange protocol is that of amd-kernels' `norm/allreduce_ergo_residual_rmsnorm_h8192_ranks8`
(Apache-2.0)."""

import ctypes
import functools
import struct
from collections import deque

import torch
import torch.distributed as dist

from .hip import _UNCACHED, DEADLINE, _check, _hip, _IpcHandle, compile_hip
from .rocm_code_fetch_gfx1250 import CODE_FETCH
from .runtime import (
    BARRIER_EVERY,
    FEW_ROWS,
    SETS,
    Rows,
    Turns,
    fill,
    init_logger,
    starts_early,
    tag_set,
)
from .shared_text_gfx1250 import OWN_SUMS, TAGS, WORDS

logger = init_logger(__name__)

H = 8192
WORLD = 4
MAX_ROWS = 512
NUM_CUS = 256
MAX_SPLIT = 16
STREAM_APART = 39
BESIDE_ROWS, BESIDE_SPLIT = 32, 4
OWNERS_FROM = 129
INBOX_ROWS = 128
INBOX_SETS = 4
SENT_ROWS = 64  # sglang: rows that one launch of ``out_product_codes`` sends
OWN_WORDS_ROWS = FEW_ROWS
_ROW_B = H * 2
_DATA_B = 2 * MAX_ROWS * WORLD * _ROW_B

_SOURCE = (
    f"#define CODE_WAVES 16\n#define STREAM_APART {STREAM_APART}\n"
    + CODE_FETCH
    + r"""
#include <hip/hip_runtime.h>
"""
    + TAGS
    + r"""
DEADLINE_STRUCT
"""
    + WORDS
    + r"""
"""
    + OWN_SUMS
    + r"""

// PLAIN: a pre-norm block's
template <bool PLAIN = false, bool INBOX = false>
__device__ inline void boundary(const v4 *x, char *const *bufs, unsigned *uses, const f4 *res, f4 *rout,
                                const f4 *pw, const f4 *bc, const f4 *rc, const f4 *nw, v4 *next, int me,
                                float eps, float post_eps, int rows, int split,
                                unsigned *gate, int number, const unsigned *before, int before_number, char *codes) {
  __shared__ float part[2][NW];
  __shared__ f4 sums[NW];
  __shared__ v4 lds[INBOX ? 1 : H / 8];
  const int t = threadIdx.x;
  int group = blockIdx.x;
  if (!INBOX) {  // the groups that send start first: those that wait for the other GPUs' rows must never keep them out
    const int sent = rows * split;
    group += group < sent ? rows : -sent;
  }
  if (!INBOX && group >= rows) {
    const int j = group - rows, g = j / split, q = j % split;
    const int n = H / 8 / split;
    const unsigned use = *use_of(uses, g);
    const long set = (long)((use & 1) * MAXR + g) * W;
    char *buf[W];
#pragma unroll
    for (int r = 0; r < W; r++) buf[r] = bufs[r];
    for (int k = t; k < n; k += NT) {
      __builtin_amdgcn_global_load_async_to_lds_b128((gi4 *)&x[(size_t)g * (H / 8) + q * n + k], (li4 *)&lds[k], 0, 0);
    }
    __builtin_amdgcn_s_wait_asynccnt(0);
    lds_to_stores(&lds[t & ~31]);
    for (int k = t; k < n; k += NT) {
      const v4 v = lds[k];
      const bool marker = gap(v);
#pragma unroll
      for (int d = 1; d < W; d++) {
        char *to = buf[(me + d) % W] + (set + me) * ROWB + (q * n + k) * 16;
        if (__builtin_expect(marker, 0)) put(to, sendable(v));
        else __builtin_amdgcn_global_store_async_from_lds_b128((gi4 *)to, (li4 *)&lds[k], 0, 24);
      }
    }
    __builtin_amdgcn_s_wait_asynccnt(0);
    __syncthreads();
    leave(uses, g, use, split);
    return;
  }
  const int g = group;
  const unsigned use = INBOX ? 0 : *use_of(uses, g);
  const long set = (long)((use & 1) * MAXR + g) * W;
  char *buf[W];
#pragma unroll
  for (int r = 0; r < W; r++) buf[r] = bufs[r];
  const size_t row = (size_t)g * (H / 8);
  v4 own[2];
#pragma unroll
  for (int p = 0; p < 2; p++) own[p] = INBOX ? v4{0, 0, 0, 0} : sendable(x[row + t + p * NT]);
  Norms lane;
  f4 vres[4];
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const int c = (t + (k >> 1) * NT) * 2 + (k & 1);
    lane.a[k] = pw ? pw[c] : f4{1, 1, 1, 1}; lane.b[k] = bc[c]; lane.c[k] = rc[c]; lane.next[k] = nw[c];
    if constexpr (!INBOX) vres[k] = res[row * 2 + c];
  }
  auto residual = [&](Deadline &wait) __attribute__((always_inline)) {
    if (before && (t & 31) == 0)
      while (tag_load(before + g * 32) != (unsigned)before_number) wait.check();
#pragma unroll
    for (int k = 0; k < 4; k++)
      vres[k] = LOAD_FOUR(f4, &res[row * 2 + (t + (k >> 1) * NT) * 2 + (k & 1)], "agent");
  };
  bool made = PLAIN;
  auto make = [&]() __attribute__((always_inline)) {
    lane.residual(vres);
    made = true;
  };
  if (!PLAIN && !INBOX) make();
  char *const mine = buf[me] + set * ROWB + t * 16;
  float b[16];
  v4 in[8];
#pragma unroll
  for (int k = 0; k < 8; k++) in[k] = k / 2 == me && !INBOX ? own[k % 2] : v4{~0u, ~0u, ~0u, ~0u};
  Deadline wait;
  bool asked = !INBOX;
  unsigned open[8], mine_open = 0;
  const auto missing = [&]() __attribute__((always_inline)) {
    unsigned top[8], most = 0;
#pragma unroll
    for (int k = 0; k < 8; k++) top[k] = max(max(in[k].x, in[k].y), max(in[k].z, in[k].w)), most = max(most, top[k]);
    if (!__builtin_amdgcn_ballot_w32(most == ~0u)) return false;
#pragma unroll
    for (int k = 0; k < 8; k++) open[k] = __builtin_amdgcn_ballot_w32(top[k] == ~0u);
    return true;
  };
  while (!made) {
    const bool any = missing();
    if (asked) {
      make();
    } else {
      mine_open = any ? open[me * 2] | open[me * 2 + 1] : 0;
      if (!mine_open) residual(wait), asked = true;
    }
    if (!any) break;
    wait.check();
    ask(in, mine, open);
  }
  while (missing()) {
    wait.check();
    ask(in, mine, open);
  }
  if (!made) make();
  auto empty = [&]() {
#pragma unroll
    for (int k = 0; k < 8; k++)
      if (k / 2 != me || INBOX) put(mine + k / 2 * ROWB + k % 2 * NT * 16, v4{~0u, ~0u, ~0u, ~0u});
  };
  const bool late = rows <= BESIDE;
  if (!late) empty();
#pragma unroll
  for (int p = 0; p < 2; p++) added(in + p, b + p * 8);
  const bool apart = INBOX && gate && rows <= STREAM_APART;
  if constexpr (!PLAIN) {
    v4 v[2];
    lane.apply(b, v, eps, post_eps, sums);
    if (codes) {
      const Coded c[2] = {coded(v[0], t), coded(v[1], t + NT)};
#pragma unroll
      for (int p = 0; p < 2; p++) store_coded(c[p], codes, rows, g, t + p * NT);
    }
#pragma unroll
    for (int p = 0; p < 2; p++) {
      if (gate && next) asm volatile("global_store_b128 %0, %1, off scope:" HAND : : "v"(next + row + t + p * NT), "v"(v[p]) : "memory");
      else if (next) next[row + t + p * NT] = v[p];
    }
    if (!apart)
#pragma unroll
    for (int k = 0; k < 4; k++) rout[row * 2 + (t + (k >> 1) * NT) * 2 + (k & 1)] = f4{b[4 * k], b[4 * k + 1], b[4 * k + 2], b[4 * k + 3]};
  } else {
    float q = 0;
#pragma unroll
    for (int k = 0; k < 16; k++) {
      b[k] += vres[k >> 2][k & 3];
      q += b[k] * b[k];
    }
    float keep[16];
#pragma unroll
    for (int k = 0; k < 16; k++) keep[k] = bf(b[k]);
    const float rn = __builtin_amdgcn_rsqf(row_sum(q, part[1]) / H + eps);
#pragma unroll
    for (int p = 0; p < 2; p++) {
      unsigned w[4];
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const int e = p * 8 + 2 * k;
        w[k] = pack(b[e] * rn * lane.next[e >> 2][e & 3], b[e + 1] * rn * lane.next[(e + 1) >> 2][(e + 1) & 3]);
      }
      const v4 v{w[0], w[1], w[2], w[3]};
      if (codes) store_codes(v, codes, rows, g, t + p * NT);
      if (gate && next)
        asm volatile("global_store_b128 %0, %1, off scope:" HAND : : "v"(next + row + t + p * NT), "v"(v) : "memory");
      else if (next)
        next[row + t + p * NT] = v;
    }
#pragma unroll
    for (int k = 0; k < 4; k++) rout[row * 2 + (t + (k >> 1) * NT) * 2 + (k & 1)] = f4{keep[4 * k], keep[4 * k + 1], keep[4 * k + 2], keep[4 * k + 3]};
  }
  if (gate) {
    asm volatile("s_wait_storecnt 0x0" : : : "memory");
    __syncthreads();
    if (t == 0) tag_store(gate + g * 32, (unsigned)number);
  }
  if (apart)
#pragma unroll
    for (int k = 0; k < 4; k++) rout[row * 2 + (t + (k >> 1) * NT) * 2 + (k & 1)] = f4{b[4 * k], b[4 * k + 1], b[4 * k + 2], b[4 * k + 3]};
  if (late) empty();
  asm volatile("s_wait_storecnt 0x0" : : : "memory");
  if (apart) {
    meet();
    if (t == 0) tag_store(gate + g * 32 + 1, (unsigned)number);
  }
  if (!INBOX) leave(uses, g, use, split);
}
// Above `OWNERS_FROM` rows.
__device__ inline int not_mine(int a, int me) { return a / (W - 1) * W + a % (W - 1) + (a % (W - 1) >= me); }
__device__ inline void owners(const v4 *x, char *const *bufs, unsigned *uses, const f4 *res, f4 *rout,
                              const f4 *pw, const f4 *bc, const f4 *rc, const f4 *nw, v4 *next, int me,
                              float eps, float post_eps, int rows, unsigned *gate, int number, char *codes) {
  constexpr int TOGETHER = 3, L = H / 8;
  __shared__ float part[2][NW];
  __shared__ v4 lds[TOGETHER * L];
  const int t = threadIdx.x, group = blockIdx.x;
  const int mine = (rows - me + W - 1) / W, away = rows - mine, senders = (away + TOGETHER - 1) / TOGETHER;
  char *buf[W];
#pragma unroll
  for (int r = 0; r < W; r++) buf[r] = bufs[r];
  if (group < senders) {
    const int a0 = group * TOGETHER;
    unsigned use[TOGETHER];
#pragma unroll
    for (int i = 0; i < TOGETHER; i++) {
      if (a0 + i >= away) continue;
      const int g = not_mine(a0 + i, me);
      use[i] = *use_of(uses, g);
#pragma unroll
      for (int p = 0; p < 2; p++)
        __builtin_amdgcn_global_load_async_to_lds_b128((gi4 *)&x[(size_t)g * L + t + p * NT], (li4 *)&lds[i * L + t + p * NT], 0, 0);
    }
    __builtin_amdgcn_s_wait_asynccnt(0);
    lds_to_stores(&lds[t & ~31]);
#pragma unroll
    for (int i = 0; i < TOGETHER; i++) {
      if (a0 + i >= away) continue;
      const int g = not_mine(a0 + i, me);
      const long set = (long)((use[i] & 1) * MAXR + g) * W;
#pragma unroll
      for (int p = 0; p < 2; p++) {
        const v4 v = lds[i * L + t + p * NT];
        char *at = buf[g % W] + (set + me) * ROWB + (t + p * NT) * 16;
        if (__builtin_expect(gap(v), 0)) put(at, sendable(v));
        else __builtin_amdgcn_global_store_async_from_lds_b128((gi4 *)at, (li4 *)&lds[i * L + t + p * NT], 0, 24);
      }
    }
    __builtin_amdgcn_s_wait_asynccnt(0);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < TOGETHER; i++)
      if (a0 + i < away) leave(uses, not_mine(a0 + i, me), use[i], 1);
    return;
  }
  const int b = group - senders;
  const bool owner = b < mine;
  const int g = owner ? b * W + me : not_mine(b - mine, me), from = g % W;
  const unsigned use = *use_of(uses, g);
  const long set = (long)((use & 1) * MAXR + g) * W;
  const size_t row = (size_t)g * L;
  v4 own[2] = {};
  if (owner)
#pragma unroll
    for (int p = 0; p < 2; p++) own[p] = x[row + t + p * NT];
  f4 vpw[4], vbc[4], vrc[4], vnw[4], vres[4];
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const int c = (t + (k >> 1) * NT) * 2 + (k & 1);
    vpw[k] = pw ? pw[c] : f4{1, 1, 1, 1}; vbc[k] = bc[c]; vrc[k] = rc[c]; vnw[k] = nw[c];
    vres[k] = res[row * 2 + c];
  }
  char *const slot = buf[me] + set * ROWB + t * 16;
  auto wanted = [&](int k) __attribute__((always_inline)) {
    return owner ? k / 2 != me : k / 2 == from;
  };
  v4 in[8];
#pragma unroll
  for (int k = 0; k < 8; k++)
    in[k] = wanted(k) ? v4{~0u, ~0u, ~0u, ~0u} : owner ? sendable(own[k % 2]) : v4{0, 0, 0, 0};
  Deadline wait;
  for (;;) {
    unsigned open[8], any = 0;
#pragma unroll
    for (int k = 0; k < 8; k++) {
      open[k] = __builtin_amdgcn_ballot_w32(max(max(in[k].x, in[k].y), max(in[k].z, in[k].w)) == ~0u);
      any |= open[k];
    }
    if (!any) break;
    wait.check();
    ask(in, slot, open);
  }
#pragma unroll
  for (int k = 0; k < 8; k++)
    if (wanted(k)) put(slot + k / 2 * ROWB + k % 2 * NT * 16, v4{~0u, ~0u, ~0u, ~0u});
  float b_[16];
  if (owner) {
#pragma unroll
    for (int p = 0; p < 2; p++) added(in + p, b_ + p * 8);
#pragma unroll
    for (int p = 0; p < 2; p++) {
      const float *f = b_ + p * 8;
      lds[t + p * NT] = sendable(v4{pack(f[0], f[1]), pack(f[2], f[3]), pack(f[4], f[5]), pack(f[6], f[7])});
    }
    lds_to_stores(&lds[t & ~31]);
#pragma unroll
    for (int p = 0; p < 2; p++)
#pragma unroll
      for (int d = 1; d < W; d++)
        __builtin_amdgcn_global_store_async_from_lds_b128((gi4 *)(buf[(me + d) % W] + (set + me) * ROWB + (t + p * NT) * 16), (li4 *)&lds[t + p * NT], 0, 24);
  } else {
#pragma unroll
    for (int p = 0; p < 2; p++) {
      v4 v = in[p];
#pragma unroll
      for (int r = 1; r < W; r++)
        if (r == from) v = in[r * 2 + p];
      const unsigned w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int k = 0; k < 4; k++) { b_[p * 8 + 2 * k] = lo(w[k]); b_[p * 8 + 2 * k + 1] = hi(w[k]); }
    }
  }
  float q = 0;
#pragma unroll
  for (int k = 0; k < 16; k++) {
    b_[k] *= vpw[k >> 2][k & 3];
    q += b_[k] * b_[k];
  }
  const float rb = __builtin_amdgcn_rsqf(row_sum(q, part[0]) / H + post_eps);
  q = 0;
#pragma unroll
  for (int k = 0; k < 16; k++) {
    const int f = k >> 2, e = k & 3;
    b_[k] = vbc[f][e] * (b_[k] * rb) + vrc[f][e] * vres[f][e];
    q += b_[k] * b_[k];
  }
#pragma unroll
  for (int k = 0; k < 4; k++) rout[row * 2 + (t + (k >> 1) * NT) * 2 + (k & 1)] = f4{b_[4 * k], b_[4 * k + 1], b_[4 * k + 2], b_[4 * k + 3]};
  const float rn = __builtin_amdgcn_rsqf(row_sum(q, part[1]) / H + eps);
#pragma unroll
  for (int p = 0; p < 2; p++) {
    unsigned w[4];
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const int e = p * 8 + 2 * k;
      w[k] = pack(b_[e] * rn * vnw[e >> 2][e & 3], b_[e + 1] * rn * vnw[(e + 1) >> 2][(e + 1) & 3]);
    }
    const v4 v{w[0], w[1], w[2], w[3]};
    asm volatile("global_store_b128 %0, %1, off scope:" HAND : : "v"(next + row + t + p * NT), "v"(v) : "memory");
    if (codes) store_codes(v, codes, rows, g, t + p * NT);
  }
  if (gate) {
    asm volatile("s_wait_storecnt 0x0" : : : "memory");
    __syncthreads();
    if (t == 0) tag_store(gate + g * 32, (unsigned)number);
  }
  __builtin_amdgcn_s_wait_asynccnt(0);
  asm volatile("s_wait_storecnt 0x0" : : : "memory");
  __syncthreads();
  leave(uses, g, use, owner ? 0 : 1);
}
#define ARGS const v4 *x, char *const *bufs, unsigned *uses, const f4 *res, f4 *rout, const f4 *pw, const f4 *bc, \
             const f4 *rc, const f4 *nw, v4 *next, int me, float eps, float post_eps, int rows, int split, int number, \
             unsigned *gate, const unsigned *before, int before_number, char *codes
extern "C" __global__ __launch_bounds__(NT) void boundary_in(ARGS) {
  PREFETCH_CODE(boundary_plain);
  boundary<false, true>(x, bufs, uses, res, rout, pw, bc, rc, nw, next, me, eps, post_eps, rows, split, gate, number, before, before_number, codes);
}
extern "C" __global__ __launch_bounds__(NT) void boundary_plain(ARGS) {
  boundary<true>(x, bufs, uses, res, rout, pw, bc, rc, nw, next, me, eps, post_eps, rows, split, gate, number, before, before_number, codes);
}
extern "C" __global__ __launch_bounds__(NT) void owners1(ARGS) {
  PREFETCH_CODE(code_end);
  owners(x, bufs, uses, res, rout, pw, bc, rc, nw, next, me, eps, post_eps, rows, gate, number, codes);
}
CODE_END
"""
)
_SOURCE = _SOURCE.replace("DEADLINE_STRUCT\n", DEADLINE)


_DEFINES: list[str] = []


@functools.cache
def _function(name: str, device: int) -> ctypes.c_void_p:
    hip = _hip()
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    _check(
        hip.hipModuleLoadData(
            ctypes.byref(module), compile_hip(_SOURCE, 0, tuple(_DEFINES))
        ),
        "module load",
    )
    rc = hip.hipModuleGetFunction(ctypes.byref(fn), module, name.encode())
    _check(rc, f"kernel {name}")
    return fn


class OneHopBoundary:
    """The mailboxes of one rank, created collectively."""

    def __init__(self, rank: int, cpu_group, device: torch.device) -> None:
        world = dist.get_world_size(cpu_group)
        assert world == WORLD
        self.rank, self.device = rank, device
        # sglang: rows come from a product only (``receive``), so the boxes of the launch that sends them itself are not made
        size = INBOX_ROWS * WORLD * _ROW_B
        inbox = self._mailboxes(INBOX_SETS * size, cpu_group)
        sets = torch.arange(INBOX_SETS, device=device)
        self.inboxes = inbox + size * sets[:, None]
        size = FEW_ROWS * WORLD * _ROW_B
        assert (SETS + 1) * FEW_ROWS <= INBOX_SETS * INBOX_ROWS
        self.few_inboxes = inbox + size * torch.arange(SETS + 1, device=device)[:, None]
        self._later_boxes = {
            row: self.inboxes + row * WORLD * _ROW_B
            for row in range(SENT_ROWS, INBOX_ROWS, SENT_ROWS)
        }
        self._inbox_turn = 0
        self._sent: int | None = None
        self.codes: torch.Tensor | None = None
        self.writes_codes = True
        shape = 2, OWN_WORDS_ROWS + 1, H + H // 32
        self.words = torch.empty(shape, dtype=torch.uint8, device=device)
        self.turn = 0
        self.used: tuple[int, int] | None = None
        self.few_words = Turns(device, H + H // 32, later=BARRIER_EVERY - 1)
        self.gates = [tag_set(device, 32 * MAX_ROWS) for _ in range(2)]
        self.gates += tag_set(device, 2 * SETS, 32 * FEW_ROWS).unbind()
        self._gate = self._number = 0
        self._gate_uses = [0, 0]
        self._gated: int | None = None
        self._apart = False
        self._other: tuple[torch.Tensor, int, int] | None = None
        self._held: deque = deque(maxlen=INBOX_SETS)
        self.uses = torch.zeros(2 * MAX_ROWS * 64, dtype=torch.int32, device=device)
        _function("boundary_in", device.index)
        torch.cuda.synchronize(device)
        dist.barrier(group=cpu_group)

    def _mailboxes(self, size: int, cpu_group) -> torch.Tensor:
        rank, device, world = self.rank, self.device, WORLD
        hip = _hip()
        ptr = ctypes.c_void_p()
        rc = hip.hipExtMallocWithFlags(ctypes.byref(ptr), size, _UNCACHED)
        _check(rc, "mailbox allocation")
        _check(hip.hipMemsetD32(ptr, -1, size // 4), "mailbox reset")
        torch.cuda.synchronize(device)
        handle = _IpcHandle()
        _check(hip.hipIpcGetMemHandle(ctypes.byref(handle), ptr), "IPC handle")
        raw = ctypes.string_at(ctypes.addressof(handle), ctypes.sizeof(handle))
        handles: list[list] = [[raw if r == rank else None] for r in range(world)]
        for i, r in enumerate(sorted(dist.get_process_group_ranks(cpu_group))):
            dist.broadcast_object_list(handles[i], src=r, group=cpu_group, device="cpu")
        addrs = []
        for r in range(world):
            if r == rank:
                addrs.append(ptr.value)
                continue
            peer, p = _IpcHandle(), ctypes.c_void_p()
            ctypes.memmove(ctypes.addressof(peer), handles[r][0], ctypes.sizeof(peer))
            _check(hip.hipIpcOpenMemHandle(ctypes.byref(p), peer, 1), "IPC open")
            addrs.append(p.value)
        return torch.tensor(addrs, dtype=torch.int64, device=device)

    def gate_of(self, x: torch.Tensor) -> tuple | None:
        if x.data_ptr() != self._gated:
            return None
        return self.gates[self._gate], self._number, None

    def _next_tags(self, edge: int, x: torch.Tensor) -> tuple[int, int]:
        self._number = self._number % 0x7FFFFFFF + 1
        if starts_early():
            uses = self._gate_uses[edge]
            self._gate_uses[edge] += 1
            edge = 2 + uses % SETS * 2 + edge
        self._gate, self._gated = edge, x.data_ptr()
        return self.gates[edge].data_ptr(), self._number

    def new_step(self) -> None:
        self._gated = self._other = None
        self._nothing_sent()
        self._inbox_turn = 0
        self._gate_uses = [0, 0]
        self._held = deque(self._held, maxlen=SETS if starts_early() else INBOX_SETS)
        self.few_words.new_step()
        if not starts_early():
            fill(self.words, -1)
        self.turn, self.used = 0, None

    def take_used(self) -> tuple[int, int]:
        used, self.used = self.used, None
        return used or (0, 0)

    def _nothing_sent(self) -> None:
        if self._sent is not None:
            raise RuntimeError(
                "Muse exchange: the rows that the last product sent were not used "
                "(aborted step?); restart the server"
            )

    def serves(self, branch: torch.Tensor) -> bool:
        return 0 < branch.shape[0] <= MAX_ROWS and branch.dtype == torch.bfloat16

    def follow(self, x: Rows, stream: torch.Tensor) -> None:
        self._other = x.tags, x.number, stream.data_ptr()

    def _last_tags(self) -> tuple[int, int]:
        if self._other is not None:
            return self._other[0].data_ptr(), self._other[1]
        if self._gated is None:
            return 0, 0
        return self.gates[self._gate].data_ptr(), self._number

    def _boxes(self) -> torch.Tensor:
        return self.few_inboxes if starts_early() else self.inboxes

    def box_from(self, row: int) -> int:
        """sglang: the addresses for what the last ``outbox`` gave, from ``row`` on."""
        assert self._sent is not None and not starts_early()
        if row not in self._later_boxes:
            raise RuntimeError(f"Muse exchange: no boxes from row {row} on")
        return self._later_boxes[row][self._sent].data_ptr()

    def outbox(self) -> tuple[int, int, int]:
        self._nothing_sent()
        self._sent = self._inbox_turn
        self._inbox_turn = (self._inbox_turn + 1) % len(self._boxes())
        return self._boxes()[self._sent].data_ptr(), *self._last_tags()

    def receive(
        self,
        residual: torch.Tensor,
        post_weight: torch.Tensor | None,
        branch_coef: torch.Tensor,
        residual_coef: torch.Tensor,
        next_weight: torch.Tensor,
        eps: float,
        post_eps: float,
        edge: int,
        own_words: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._sent is None:
            raise RuntimeError("Muse exchange: no product has sent rows")
        assert residual.shape[0] <= INBOX_ROWS
        weights = (post_weight, branch_coef, residual_coef, next_weight)
        box, self._sent = self._boxes()[self._sent].data_ptr(), None
        logger.info_once(
            "Muse exchange serves rows that a product sends, up to %d", INBOX_ROWS
        )
        return self._exchange(
            "boundary_in", None, box, residual, weights, eps, post_eps, edge, own_words
        )

    def _exchange(
        self, name, branch, box, residual, weights, eps, post_eps, edge, own_words=False
    ):
        m = residual.shape[0]
        self._nothing_sent()
        assert 0 < m <= MAX_ROWS and residual.dtype == torch.float32
        assert all(
            w is None or w.dtype == torch.float32 and w.numel() == H for w in weights
        )
        rows = [residual] if branch is None else [residual, branch]
        assert all(x.shape == (m, H) and x.is_contiguous() for x in rows)
        residual_out = torch.empty_like(residual)
        to = "meta" if own_words else residual.device
        next_input = torch.empty(m, H, dtype=torch.bfloat16, device=to)
        codes = None
        if own_words:
            if self.used is not None:
                raise RuntimeError(
                    "Muse exchange: the marks of this buffer were not reset before use; restart the server"
                )
            if starts_early():
                codes, again = self.few_words.next()
            else:
                turn, self.turn = self.turn, 1 - self.turn
                codes = again = self.words[turn].view(-1)[: m * self.words.shape[2]]
            self.used = again.data_ptr(), again.numel()
            codes = codes.view(m, -1)
        elif self.writes_codes and name != "boundary_plain":
            logger.info_once(
                "Muse boundary serves codes behind the rows, up to %d", MAX_ROWS
            )
            codes = torch.empty(
                m, H + H // 32, dtype=torch.uint8, device=residual.device
            )
        self.codes = codes
        before, before_number = self._last_tags() if branch is None else (0, 0)
        written = (
            self._other[2]
            if self._other is not None
            else self._held[-1][2].data_ptr()
            if before
            else 0
        )
        if before and residual.data_ptr() != written:
            before = before_number = 0
        if before and self._other is None and self._apart:
            before += 4
        self._apart = branch is None and edge is not None and m <= STREAM_APART
        self._gated = self._other = None
        tags = (0, 0) if edge is None else self._next_tags(edge, next_input)
        self._held.append((branch, residual, residual_out, next_input, codes))
        split = min(
            BESIDE_SPLIT if m <= BESIDE_ROWS else MAX_SPLIT,
            1 << max(0, max(0, NUM_CUS // m - 1).bit_length() - 1),
        )
        groups = m * (1 + split)
        if branch is None:
            groups = m
        elif name == "owners1":
            mine = (m - self.rank + WORLD - 1) // WORLD
            groups = m - (-(m - mine) // 3)
        tensors = (residual, residual_out, *weights, next_input)
        args = struct.pack(
            "<10QiffiiiQQi4xQ",
            0 if branch is None else branch.data_ptr(),
            box,
            self.uses.data_ptr(),
            *(0 if x is None or x.is_meta else x.data_ptr() for x in tensors),
            *(
                self.rank,
                eps,
                post_eps,
                m,
                split,
                tags[1],
                tags[0],
                before,
                before_number,
            ),
            0 if codes is None else codes.data_ptr(),
        )
        self._launch(name, args, groups, branch is None)
        return residual_out, next_input

    def _launch(self, name: str, args: bytes, groups: int, any_order: bool) -> None:
        buf = ctypes.create_string_buffer(args, len(args))
        size = ctypes.c_size_t(len(args))
        extra = (ctypes.c_void_p * 5)(
            1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3
        )
        fn = _function(name, self.device.index)
        stream = torch.cuda.current_stream(self.device).cuda_stream
        launch, grid = _hip().hipExtModuleLaunchKernel, (groups * 512, 1, 1, 512, 1, 1)
        params = ctypes.addressof(extra)
        rc = launch(fn, *grid, 0, stream, None, params, None, None, int(any_order))
        _check(rc, f"{name} launch")
