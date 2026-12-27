"""gfx1250 sharded Muse Spark pooler / unpooler (``SGLANG_MUSE_GFX1250_SHARDED_PROJ``): the ROCm port of the CUDA
``gemm_ag`` / ``all_gather_norm_residual`` path (SM 10.3), for TP4 decode and target-verify widths.

Each rank computes its ``N / world`` column block of the replicated pooler / unpooler GEMM
(``sharded_proj_gemm``) and the all-gather of the blocks runs inside the consumer kernel:

* pooler: ``_joint_epilogue_shard`` = the stock joint router / pooler epilogue (top-8 routing from the replicated
  router columns, pooled RMSNorm, compact A4 quant) whose pooled-row programs push their 1024-column block to the
  peers and poll for the other three;
* unpooler: ``_unpool_boundary_shard`` / ``_norm_residual_shard`` = the stock FFN-boundary kernels (post-norm,
  gated residual, next pre-norm) whose row programs push their block and poll for the others.

Gather protocol (no multicast on MI455X: one xGMI hop per peer). A private symmetric buffer
(``SymmetricBuffer``: the hip_vmm uncached allocation of the custom all-reduce push plane, but its own memory and
state) holds per channel ``[3 slots][world senders][max_rows][block]`` BF16 records. The data is its own flag:
records start as 0xFFFF (a BF16 NaN an RNE rounding never produces). A producer writes its block into the row's
current slot of every peer as packed BF16 pairs with relaxed system-scope atomic swaps (no return, no waits); a
consumer polls its own inbox with system-scope cache-bypassing loads until no record of the row holds the sentinel.
A per-channel, per-row device counter holds the slot to use next and advances round robin, so the protocol is
CUDA-graph safe and identical on every rank (every rank issues the same calls with the same rows). At the start of
a call the consumer re-arms (writes the sentinel back into) the slot it read in its previous call, so the re-arm
overlaps the wait instead of sitting on the kernel's tail. This is safe with 3 slots: a peer writes that slot again
only two calls later, after it has consumed this rank's push of the next call, i.e. after the re-arming kernel
ended. Every poll is bounded (``max_spin`` iterations): on expiry the kernel sets ``err[0]``, leaves the missing
records as the NaN sentinel and exits (fail-stop, never a hang).

Every consumer keeps the stock kernel's tensor shapes and reductions. With ``SGLANG_MUSE_SHARDED_PROJ_EXACT=1`` the
slice GEMMs keep the stock per-element K order and the sharded result is the replicated one bit for bit (checked by
the sharded-projection kernel tests). The default uses a wider K split where the stock order is a long serial K chain (the
M <= 32 pooler, the M > 16 unpooler): FP32 split-K partials summed in a fixed order, deterministic and identical on
every rank, with a smaller error vs an FP64 product than the stock launch (sharded_proj_gemm launch tables).
"""

from __future__ import annotations

import logging
import os

import torch
import triton
import triton.language as tl
from aiter.ops.triton._triton_kernels.quant.quant import _mxfp4_quant_op

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("SGLANG_MUSE_GFX1250_SHARDED_PROJ", "0") == "1"
# 1: every slice GEMM keeps the stock per-element K order (outputs bitwise the replicated path's); 0 (default): the
# faster wider-split launches where the stock order is a long serial K chain (sharded_proj_gemm launch tables).
EXACT = os.environ.get("SGLANG_MUSE_SHARDED_PROJ_EXACT", "0") == "1"
MAX_ROWS = 512
POOL_BLOCK_TP4 = 1024  # 4096 / 4
# Poll bound: ~1 us per volatile poll round of a row (measured on gfx1250); 2^25 rounds ~ 30 s, above any rank skew
# in warmup (JIT compiles happen before the launch on the host, so a peer can be seconds late on first use).
MAX_SPIN = int(os.environ.get("SGLANG_MUSE_SHARDED_PROJ_MAX_SPIN", str(1 << 25)))

CH_POOL, CH_UNPOOL = 0, 1
# Inbox slots per row, used round robin (the per-row counter holds the slot to use next). With 3 slots a consumer
# re-arms the slot it read in its previous call at the start of the next call, off the kernel's tail: a peer writes
# that slot again only after consuming this rank's push of the call after that, i.e. after the re-arming kernel ended.
SLOTS = 3


# ----------------------------------------------------------------------------------------------------------------
# communicator
# ----------------------------------------------------------------------------------------------------------------
class ShardProjComm:
    """The gather inboxes of one TP group: per channel a symmetric [SLOTS, world, max_rows, block] BF16 region, the
    peers' base addresses, a per-row epoch counter and the error word. Collective to build (all ranks, outside
    graph capture)."""

    def __init__(self, cpu_group, device: torch.device, blocks: dict, max_rows: int = MAX_ROWS):
        import torch.distributed as dist

        from sglang.srt.distributed.device_communicators.symm_workspace import SymmetricBuffer

        self._cpu_group = cpu_group
        self.rank = dist.get_rank(group=cpu_group)
        self.world = dist.get_world_size(group=cpu_group)
        self.max_rows = max_rows
        self.device = device
        self.blocks = dict(blocks)  # channel -> block elements per row
        offsets, off = {}, 0
        for ch, blk in sorted(self.blocks.items()):
            offsets[ch] = off
            off += SLOTS * self.world * max_rows * blk * 2
            off = (off + 4095) // 4096 * 4096
        self.offsets = offsets
        self._buf = SymmetricBuffer(cpu_group, device, off)
        with torch.cuda.device(device):
            self._buf.slabs[self.rank].fill_(0xFF)  # every record starts as the sentinel
            torch.cuda.synchronize(device)
        dist.barrier(group=cpu_group)
        self.inbox = {}
        self.peers = {}
        self.epoch = {}
        for ch, o in offsets.items():
            n = SLOTS * self.world * max_rows * self.blocks[ch]
            self.inbox[ch] = self._buf.slabs[self.rank][o : o + 2 * n].view(torch.int16)
            self.peers[ch] = torch.tensor(
                [s.data_ptr() + o for s in self._buf.slabs], dtype=torch.int64, device=device
            )
            self.epoch[ch] = torch.zeros(max_rows, dtype=torch.int32, device=device)
        self.err = torch.zeros(1, dtype=torch.int32, device=device)

    def armed(self) -> bool:
        """Host check (syncs; tests): every record is the sentinel except, per row, the slot read last."""
        return inbox_armed(self.inbox, self.epoch, self.world, self.max_rows, self.blocks)

    def reset(self) -> None:
        """Tests only (collective, outside graph capture): every record back to the sentinel, counters to slot 0."""
        import torch.distributed as dist

        torch.cuda.synchronize(self.device)
        dist.barrier(group=self._cpu_group)
        self._buf.slabs[self.rank].fill_(0xFF)
        for e in self.epoch.values():
            e.zero_()
        self.err.zero_()
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self._cpu_group)

    def check(self) -> int:
        """Host check of the error word (syncs; for tests / debug)."""
        return int(self.err.item())


def inbox_armed(inbox: dict, epoch: dict, world: int, max_rows: int, blocks: dict) -> bool:
    """True if every inbox record is the sentinel except, per row, those of the slot the row read last (re-armed at
    the start of the row's next call)."""
    for ch, blk in blocks.items():
        recs = inbox[ch].view(SLOTS, world, max_rows, blk)
        last = (epoch[ch].long() + SLOTS - 1) % SLOTS  # [max_rows]
        keep = torch.arange(SLOTS, device=recs.device)[:, None] == last[None, :]  # [SLOTS, max_rows]
        if not bool(((recs == -1) | keep[:, None, :, None]).all().item()):
            return False
    return True


_COMM: ShardProjComm | None = None


def get_comm(tp_group=None, device=None) -> ShardProjComm | None:
    """The process-wide inboxes for the TP group (pooler 4096 / world, unpooler 8192 / world blocks)."""
    global _COMM
    if _COMM is None and tp_group is not None:
        w = tp_group.world_size
        _COMM = ShardProjComm(
            tp_group.cpu_group,
            device or torch.device("cuda", torch.cuda.current_device()),
            {CH_POOL: 4096 // w, CH_UNPOOL: 8192 // w},
        )
        logger.info(
            "Muse gfx1250 sharded projections: gather inboxes ready (rank %d / %d, %d rows)",
            _COMM.rank, _COMM.world, _COMM.max_rows,
        )  # fmt: skip
    return _COMM


# ----------------------------------------------------------------------------------------------------------------
# gather helpers (device)
# ----------------------------------------------------------------------------------------------------------------
@triton.jit
def _push_block(vals, PEERS, rank, slot, row, W: tl.constexpr, SL: tl.constexpr, MAXR: tl.constexpr):
    """Store this rank's block of the row vector ``vals`` (global columns rank * SL ..; the other entries are ignored)
    into slot ``slot`` of every peer as packed BF16 pairs, with relaxed system-scope 32-bit atomic swaps
    (``global_atomic_swap_b32 scope:SCOPE_SYS``, no return, no waits). The data must leave the writer's L2: plain
    stores to a peer stay there until the kernel ends (measured on 4 GPUs: every poll ran to its bound), and Triton's
    ``.wt`` store is a volatile 16-bit store with ``s_wait_storecnt 0`` after each (measured: 86 / 168 us per
    1024 / 2048-column gather)."""
    N: tl.constexpr = vals.shape[0]
    bits = vals.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
    lo, hi = tl.split(tl.reshape(bits, (N // 2, 2)))
    words = lo | (hi << 16)
    wk = tl.arange(0, N // 2)
    wmine = (wk >= rank * (SL // 2)) & (wk < rank * (SL // 2) + SL // 2)
    off = ((slot * W + rank) * MAXR + row).to(tl.int64) * (SL // 2) - rank * (SL // 2)
    for q in tl.static_range(W):
        if q != rank:
            base = tl.load(PEERS + q).to(tl.pointer_type(tl.int32))
            tl.atomic_xchg(base + off + wk, words, mask=wmine, sem="relaxed", scope="sys")


@triton.jit
def _prev_slot(slot):
    return tl.where(slot == 0, 2, slot - 1)


@triton.jit
def _next_slot(slot):
    return tl.where(slot == 2, 0, slot + 1)


@triton.jit
def _rearm(INBOX, rank, slot, row, N: tl.constexpr, W: tl.constexpr, SL: tl.constexpr, MAXR: tl.constexpr):
    """Reset the other ranks' records of ``row`` in slot ``slot`` to the sentinel, as packed pairs with the same
    system-scope atomic swaps as the pushes (a dirty L2 line written back later could overwrite a newer push)."""
    wk = tl.arange(0, N // 2)
    src = wk // (SL // 2)
    ptr = INBOX.to(tl.pointer_type(tl.int32)) + ((slot * W + src) * MAXR + row).to(tl.int64) * (SL // 2) + (
        wk - src * (SL // 2))
    tl.atomic_xchg(ptr, tl.full((N // 2,), -1, tl.int32), mask=src != rank, sem="relaxed", scope="sys")


@triton.jit
def _backoff(x):
    """``s_sleep 32`` (~2K cycles) between polls of the peers' records (a tight poll storm hung an earlier persistent MoE kernel);
    returns ``x`` so the call stays in the loop's dependency chain."""
    return tl.inline_asm_elementwise("s_sleep 32", "=v,0", [x], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _poll_others(INBOX, slot, row, cols, oth, ERR, max_spin, W: tl.constexpr, SL: tl.constexpr,
                 MAXR: tl.constexpr):
    """Poll this rank's inbox for the other ranks' blocks of ``row`` (global columns ``cols`` where ``oth``) until no
    record holds the sentinel; returns the raw int16 records, 0 where not ``oth``. Loads are system scope and bypass
    the caches (``.cv`` on gfx1250: ``buffer_load_b128 th:TH_LOAD_BYPASS scope:SCOPE_SYS``, vectorized, no waits
    between them), matching the producers' system-scope atomic swaps."""
    src = cols // SL
    ptr = INBOX + ((slot * W + src) * MAXR + row).to(tl.int64) * SL + (cols - src * SL)
    raw = tl.load(ptr, mask=oth, other=0, cache_modifier=".cv", volatile=True)
    pend = tl.sum((raw == -1).to(tl.int32), axis=0)
    it = 0
    while (pend > 0) & (it < max_spin):
        it = _backoff(it)
        raw = tl.load(ptr, mask=oth, other=0, cache_modifier=".cv", volatile=True)
        pend = tl.sum((raw == -1).to(tl.int32), axis=0)
        it += 1
    if pend > 0:
        tl.atomic_or(ERR, 1)
    return raw


# ----------------------------------------------------------------------------------------------------------------
# pooler consumer: kernels/ops/moe/router_pooler_topk._joint_epilogue with the pooled block gathered
# ----------------------------------------------------------------------------------------------------------------
@triton.jit
def _joint_epilogue_shard(
    P,
    BIAS,
    NORM,
    SCORES,
    IDS,
    Y,
    Q,
    QS,
    INBOX,
    PEERS,
    CNT,
    ERR,
    rank,
    max_spin,
    M: tl.constexpr,
    SK: tl.constexpr,
    MULT: tl.constexpr,
    SCALE: tl.constexpr,
    EPS: tl.constexpr,
    QUANT: tl.constexpr,
    W: tl.constexpr,
    SL: tl.constexpr,
    MAXR: tl.constexpr,
    MODE: tl.constexpr,
    LOOP: tl.constexpr,
):
    # P: this rank's joint partials [SK, M, SL + 512] FP32: pooler block (global columns rank * SL + c), then the
    # router high / low halves (replicated). MODE 0: push + gather (serving); 1: push only; 2: gather only (tests).
    # LOOP 0: the stock [SK, width] tile reductions (bitwise with the stock epilogue at its SK); LOOP 1 (wide
    # splits of the fast slice launch): the partials are summed in order s = 0..SK-1 one row vector at a time.
    LDP: tl.constexpr = SL + 512
    pid = tl.program_id(0)
    s = tl.arange(0, SK)
    if pid < M:
        if MODE != 1:
            n = tl.arange(0, 256)
            if LOOP:
                high = tl.load(P + pid * LDP + SL + n)
                low = tl.load(P + pid * LDP + SL + 256 + n)
                for i in tl.static_range(1, SK):
                    high += tl.load(P + i * M * LDP + pid * LDP + SL + n)
                    low += tl.load(P + i * M * LDP + pid * LDP + SL + 256 + n)
                logits = high + low
            else:
                high = tl.load(P + s[:, None] * M * LDP + pid * LDP + SL + n[None, :])
                low = tl.load(P + s[:, None] * M * LDP + pid * LDP + SL + 256 + n[None, :])
                logits = tl.sum(high, axis=0) + tl.sum(low, axis=0)
            scores = tl.sigmoid(logits * MULT)
            biased = scores + tl.load(BIAS + n)
            slots = tl.arange(0, 8)
            ids = tl.full((8,), 0, tl.int32)
            selected = tl.full((8,), 0, tl.float32)
            denominator = tl.full((), 0, tl.float32)
            for j in tl.static_range(8):
                idx = tl.argmax(biased, axis=0)
                score = tl.sum(tl.where(n == idx, scores, 0), axis=0)
                denominator += score
                biased = tl.where(n == idx, -float("inf"), biased)
                ids = tl.where(slots == j, idx, ids)
                selected = tl.where(slots == j, score, selected)
            tl.store(IDS + pid * 8 + slots, ids)
            tl.store(SCORES + pid * 8 + slots, selected * (SCALE / (denominator + 1e-15)))
    else:
        row = pid - M
        dn = tl.arange(0, 4096)
        mine = (dn >= rank * SL) & (dn < rank * SL + SL)
        lc = dn - rank * SL
        if LOOP:
            own = tl.load(P + row * LDP + lc, mask=mine, other=0.0)
            for i in tl.static_range(1, SK):
                own += tl.load(P + i * M * LDP + row * LDP + lc, mask=mine, other=0.0)
        else:
            partial = tl.load(P + s[:, None] * M * LDP + row * LDP + lc[None, :], mask=mine[None, :], other=0.0)
            own = tl.sum(partial, axis=0)
        slot = tl.load(CNT + row)
        if MODE != 2:
            _push_block(own, PEERS, rank, slot, row, W, SL, MAXR)
        if MODE != 1:
            _rearm(INBOX, rank, _prev_slot(slot), row, 4096, W, SL, MAXR)
            norm_w = tl.load(NORM + dn).to(tl.float32)  # poll-independent: issued before the first poll
            raw = _poll_others(INBOX, slot, row, dn, ~mine, ERR, max_spin, W, SL, MAXR)
            g = raw.to(tl.bfloat16, bitcast=True).to(tl.float32)
            if LOOP:
                value = tl.where(mine, own, g)
            else:
                value = tl.sum(partial + tl.where(s[:, None] == 0, g[None, :], 0.0), axis=0)
            value = value.to(tl.bfloat16).to(tl.float32)
            rstd = tl.rsqrt(tl.sum(value * value, axis=0) / 4096 + EPS)
            result = value * rstd * norm_w
            tl.store(Y + row * 4096 + dn, result)
            if QUANT:
                q, qs = _mxfp4_quant_op(result.to(tl.bfloat16).to(tl.float32)[None, :], 4096, 1, 32)
                tl.store(Q + row * 2048 + tl.arange(0, 2048), tl.reshape(q, (2048,)))
                tl.store(QS + row * 128 + tl.arange(0, 128), tl.reshape(qs, (128,)))
            tl.store(CNT + row, _next_slot(slot))


# ----------------------------------------------------------------------------------------------------------------
# unpooler consumers
# ----------------------------------------------------------------------------------------------------------------
@triton.jit
def _unpool_boundary_shard(
    PARTIAL,
    STREAM,
    OUTPUT,
    NEW_STREAM,
    POST_WEIGHT,
    PRE_WEIGHT,
    ALPHA,
    BETA,
    INBOX,
    PEERS,
    CNT,
    ERR,
    rank,
    max_spin,
    M: tl.constexpr,
    H: tl.constexpr,
    SK: tl.constexpr,
    POST_EPS: tl.constexpr,
    PRE_EPS: tl.constexpr,
    PRE_BF16: tl.constexpr,
    W: tl.constexpr,
    SL: tl.constexpr,
    MAXR: tl.constexpr,
    MODE: tl.constexpr,
    LOOP: tl.constexpr,
):
    # kernels/ops/gemm/unpool_gemm_norm_residual._unpool_reduce_boundary over the gathered branch; PARTIAL is this
    # rank's [SK, M, SL] FP32 split-K partials of its column block (global columns rank * SL + c). LOOP as in
    # _joint_epilogue_shard (wide splits summed in order, one row vector at a time).
    row = tl.program_id(0)
    h = tl.arange(0, H)
    split = tl.arange(0, SK)
    mine = (h >= rank * SL) & (h < rank * SL + SL)
    lc = h - rank * SL
    if LOOP:
        own = tl.load(PARTIAL + row * SL + lc, mask=mine, other=0.0)
        for i in tl.static_range(1, SK):
            own += tl.load(PARTIAL + i * M * SL + row * SL + lc, mask=mine, other=0.0)
    else:
        partial = tl.load(PARTIAL + split[:, None] * M * SL + row * SL + lc[None, :], mask=mine[None, :], other=0.0)
        own = tl.sum(partial, axis=0)
    slot = tl.load(CNT + row)
    if MODE != 2:
        _push_block(own, PEERS, rank, slot, row, W, SL, MAXR)
    if MODE != 1:
        _rearm(INBOX, rank, _prev_slot(slot), row, H, W, SL, MAXR)
        # poll-independent loads, issued before the first poll so they overlap the peers' hop
        post_weight = tl.load(POST_WEIGHT + h).to(tl.float32)
        stream = tl.load(STREAM + row * H + h)
        alpha, beta = tl.load(ALPHA + h), tl.load(BETA + h)
        pre_weight = tl.load(PRE_WEIGHT + h).to(tl.float32)
        raw = _poll_others(INBOX, slot, row, h, ~mine, ERR, max_spin, W, SL, MAXR)
        g = raw.to(tl.bfloat16, bitcast=True).to(tl.float32)
        if LOOP:
            branch = tl.where(mine, own, g)
        else:
            branch = tl.sum(partial + tl.where(split[:, None] == 0, g[None, :], 0.0), axis=0)
        branch = branch.to(tl.bfloat16).to(tl.float32)
        post_input = (branch * post_weight).to(tl.bfloat16).to(tl.float32)
        post_rstd = tl.rsqrt(tl.sum(post_input * post_input, axis=0) / H + POST_EPS)
        normed_branch = (post_input * post_rstd).to(tl.bfloat16).to(tl.float32)
        new_stream = alpha * stream + beta * normed_branch
        tl.store(NEW_STREAM + row * H + h, new_stream)
        pre_input = new_stream
        if PRE_BF16:
            pre_input = pre_input.to(tl.bfloat16).to(tl.float32)
        pre_rstd = tl.rsqrt(tl.sum(pre_input * pre_input, axis=0) / H + PRE_EPS)
        normalized = pre_input * pre_rstd * pre_weight
        tl.store(OUTPUT + row * H + h, normalized)
        tl.store(CNT + row, _next_slot(slot))


@triton.jit
def _norm_residual_shard(
    LOCAL,
    STREAM,
    OUTPUT,
    NEW_STREAM_OUT,
    POST_WEIGHT,
    PRE_WEIGHT,
    ALPHA,
    BETA,
    INBOX,
    PEERS,
    CNT,
    ERR,
    rank,
    max_spin,
    post_norm_eps,
    pre_norm_eps,
    H: tl.constexpr,
    PRE_NORM_BF16: tl.constexpr,
    W: tl.constexpr,
    SL: tl.constexpr,
    MAXR: tl.constexpr,
    MODE: tl.constexpr,
):
    # rocm_muse_spark/fused_norm_residual._fused_norm_residual_triton_kernel (FFN boundary flags: input-scale post
    # norm with weight, channel-wise residual gate, pre norm with weight, no router / FP8 copy, BLOCK_H == H) over
    # the gathered branch; LOCAL is this rank's BF16 [M, SL] block of the unpooler output.
    row = tl.program_id(0)
    offs = tl.arange(0, H)
    mine = (offs >= rank * SL) & (offs < rank * SL + SL)
    lc = offs - rank * SL
    loc = tl.load(LOCAL + row * SL + lc, mask=mine, other=0.0)
    slot = tl.load(CNT + row)
    if MODE != 2:
        _push_block(loc, PEERS, rank, slot, row, W, SL, MAXR)
    if MODE != 1:
        _rearm(INBOX, rank, _prev_slot(slot), row, H, W, SL, MAXR)
        # poll-independent loads, issued before the first poll so they overlap the peers' hop
        post_weight = tl.load(POST_WEIGHT + offs).to(tl.float32)
        stream = tl.load(STREAM + row * H + offs).to(tl.float32)
        alpha = tl.load(ALPHA + offs).to(tl.float32)
        beta = tl.load(BETA + offs).to(tl.float32)
        pre_weight = tl.load(PRE_WEIGHT + offs).to(tl.float32)
        raw = _poll_others(INBOX, slot, row, offs, ~mine, ERR, max_spin, W, SL, MAXR)
        branch = tl.where(mine, loc, raw.to(tl.bfloat16, bitcast=True)).to(tl.float32)
        post_input = (branch * post_weight).to(tl.bfloat16).to(tl.float32)
        post_sum_sq = tl.sum(post_input * post_input)
        post_rstd = tl.rsqrt(post_sum_sq / H + post_norm_eps)
        normed_branch = post_input * post_rstd
        normed_branch = normed_branch.to(tl.bfloat16).to(tl.float32)
        new_stream = alpha * stream + beta * normed_branch
        tl.store(NEW_STREAM_OUT + row * H + offs, new_stream)
        pre_input = new_stream
        if PRE_NORM_BF16:
            pre_input = pre_input.to(tl.bfloat16).to(tl.float32)
        pre_sum_sq = tl.sum(pre_input * pre_input)
        pre_rstd = tl.rsqrt(pre_sum_sq / H + pre_norm_eps)
        normed = pre_input * pre_rstd
        normed = normed * pre_weight
        if PRE_NORM_BF16:
            normed = normed.to(tl.bfloat16).to(tl.float32)
        tl.store(OUTPUT + row * H + offs, normed)
        tl.store(CNT + row, _next_slot(slot))


# ----------------------------------------------------------------------------------------------------------------
# standalone gather (tests / latency probe): out[row, :] = the W blocks of the row
# ----------------------------------------------------------------------------------------------------------------
@triton.jit
def _gather_rows(
    LOCAL, OUT, INBOX, PEERS, CNT, ERR, rank, max_spin,
    N: tl.constexpr, W: tl.constexpr, SL: tl.constexpr, MAXR: tl.constexpr, MODE: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0)
    c = tl.arange(0, N)
    mine = (c >= rank * SL) & (c < rank * SL + SL)
    lc = c - rank * SL
    loc = tl.load(LOCAL + row * SL + lc, mask=mine, other=0.0)
    slot = tl.load(CNT + row)
    if MODE != 2:
        _push_block(loc, PEERS, rank, slot, row, W, SL, MAXR)
    if MODE != 1:
        _rearm(INBOX, rank, _prev_slot(slot), row, N, W, SL, MAXR)
        raw = _poll_others(INBOX, slot, row, c, ~mine, ERR, max_spin, W, SL, MAXR)
        tl.store(OUT + row * N + c, tl.where(mine, loc, raw.to(tl.bfloat16, bitcast=True)))
        tl.store(CNT + row, _next_slot(slot))


def gather_rows(comm: ShardProjComm, ch: int, local: torch.Tensor, out: torch.Tensor | None = None,
                mode: int = 0, max_spin: int | None = None, num_warps: int = 4) -> torch.Tensor:  # fmt: skip
    m, sl = local.shape
    assert sl == comm.blocks[ch] and m <= comm.max_rows and local.dtype == torch.bfloat16
    n = sl * comm.world
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=local.device)
    _gather_rows[(m,)](
        local, out, comm.inbox[ch], comm.peers[ch], comm.epoch[ch], comm.err, comm.rank,
        MAX_SPIN if max_spin is None else max_spin, n, comm.world, sl, comm.max_rows, mode, num_warps=num_warps,
    )  # fmt: skip
    return out


# ----------------------------------------------------------------------------------------------------------------
# launchers
# ----------------------------------------------------------------------------------------------------------------
JOINT_EPILOGUE_WARPS = 4  # router_pooler_topk.JOINT_EPILOGUE_WARPS (exact mode: same reduction order)
# Fast mode from 64 rows: 8 warps (4 GPUs, slice GEMM + consumer per layer: M 64 16.4 us vs 17.3 at 4 warps,
# M 128 21.3 vs 21.8); below 64 rows 4 (M 8 13.3 us vs 15.2 at 8 warps, M 16 14.2 vs 16.1).
JOINT_EPILOGUE_WARPS_FAST_MIN_ROWS = 64
JOINT_EPILOGUE_WARPS_FAST = 8
UNPOOL_BOUNDARY_WARPS = 16  # unpool_gemm_norm_residual default: exact mode keeps it (same norm reduction order)
# Fast mode: 8 warps. With 16 the consumer's push / gather costs twice as much (4 GPUs, gather-only 2048
# columns 14.2-14.8 us at 16 warps vs 6.8-7.3 at 4; unpool consumer 14.8-17.7 us at 16 vs 8.0-9.0 at 8, M 8-64).
UNPOOL_BOUNDARY_WARPS_FAST = 8


def joint_route_sharded(comm, partial, sk, bias, norm, multiplier, scale, eps, quant_out=None, mode=0, num_warps=None,
                        max_spin=None):  # fmt: skip
    """(scores, ids, expert_input) of ``router_pooler_topk._joint_finish`` from this rank's joint slice partials
    ``[SK, M, block + 512]``; the pooled block is gathered inside."""
    _, m, ldp = partial.shape
    blk = comm.blocks[CH_POOL]
    assert ldp == blk + 512 and partial.dtype == torch.float32 and partial.is_contiguous()
    assert 0 < m <= comm.max_rows and sk & (sk - 1) == 0
    scores = torch.empty((m, 8), device=partial.device, dtype=torch.float32)
    ids = torch.empty((m, 8), device=partial.device, dtype=torch.int32)
    expert_input = torch.empty((m, 4096), device=partial.device, dtype=torch.bfloat16)
    _joint_epilogue_shard[(2 * m,)](
        partial, bias, norm, scores, ids, expert_input, *(quant_out or (expert_input, expert_input)),
        comm.inbox[CH_POOL], comm.peers[CH_POOL], comm.epoch[CH_POOL], comm.err, comm.rank,
        MAX_SPIN if max_spin is None else max_spin,
        m, sk, multiplier, scale, eps, quant_out is not None, comm.world, blk, comm.max_rows, mode, sk > 4,
        num_warps=num_warps or JOINT_EPILOGUE_WARPS,
    )  # fmt: skip
    return scores, ids, expert_input


def unpool_boundary_sharded(comm, partial, stream, post_weight, pre_weight, alpha, beta, post_eps, pre_eps,
                            pre_bf16=False, mode=0, max_spin=None, num_warps=None):  # fmt: skip
    """(next attention input BF16, new FP32 stream) of ``_unpool_reduce_boundary`` from this rank's split-K partials
    ``[SK, M, block]`` of its unpooler column block; the branch is gathered inside."""
    sk, m, blk = partial.shape
    h = blk * comm.world
    assert blk == comm.blocks[CH_UNPOOL] and partial.dtype == torch.float32 and partial.is_contiguous()
    assert stream.dtype == torch.float32 and stream.shape == (m, h) and stream.is_contiguous()
    output = torch.empty((m, h), dtype=torch.bfloat16, device=stream.device)
    new_stream = torch.empty_like(stream)
    _unpool_boundary_shard[(m,)](
        partial, stream, output, new_stream, post_weight, pre_weight, alpha, beta,
        comm.inbox[CH_UNPOOL], comm.peers[CH_UNPOOL], comm.epoch[CH_UNPOOL], comm.err, comm.rank,
        MAX_SPIN if max_spin is None else max_spin,
        m, h, sk, post_eps, pre_eps, pre_bf16, comm.world, blk, comm.max_rows, mode, sk > 4,
        num_warps=num_warps or UNPOOL_BOUNDARY_WARPS, num_stages=1,
    )  # fmt: skip
    return output, new_stream


def norm_residual_sharded(comm, local, stream, boundary, pre_norm_dtype=None, mode=0, max_spin=None):
    """(next attention input BF16, new FP32 stream) of ``FusedPostNormResidualPreNorm.forward_triton`` (FFN boundary
    flags) from this rank's BF16 ``[M, block]`` unpooler block; the branch is gathered inside."""
    from sglang.srt.rocm_muse_spark.fused_norm_residual import _fused_norm_residual_config

    m, blk = local.shape
    h = blk * comm.world
    assert blk == comm.blocks[CH_UNPOOL] and local.dtype == torch.bfloat16 and local.is_contiguous()
    assert stream.dtype == torch.float32 and stream.shape == (m, h) and stream.is_contiguous()
    boundary._ensure_cached_weights(torch.bfloat16)
    output = torch.empty((m, h), dtype=torch.bfloat16, device=stream.device)
    new_stream = torch.empty((m, h), dtype=torch.float32, device=stream.device)
    m_bucket = 0 if m <= 256 else (1 if m <= 2048 else 2)
    num_warps, num_stages, extra = _fused_norm_residual_config(h, m_bucket, m, boundary._post_norm_is_input_scale)
    _norm_residual_shard[(m,)](
        local, stream, output, new_stream, boundary._cc_post_weight, boundary._cc_pre_weight, boundary._cc_alpha,
        boundary._cc_beta, comm.inbox[CH_UNPOOL], comm.peers[CH_UNPOOL], comm.epoch[CH_UNPOOL], comm.err,
        comm.rank, MAX_SPIN if max_spin is None else max_spin, boundary._post_norm.eps, boundary._pre_norm.eps,
        h, pre_norm_dtype is torch.bfloat16, comm.world, blk, comm.max_rows, mode,
        num_warps=num_warps, num_stages=num_stages, **extra,
    )  # fmt: skip
    return output, new_stream


def boundary_supported(boundary, h: int) -> bool:
    """The FFN-boundary flags ``_norm_residual_shard`` implements."""
    return (
        boundary is not None
        and boundary._post_norm_is_input_scale
        and boundary._use_residual_gate
        and boundary._post_norm.has_weight
        and boundary._pre_norm.has_weight
        and boundary._residual_add.gate.numel() == h
    )


# ----------------------------------------------------------------------------------------------------------------
# model hooks (rocm_muse_spark/model.py, router_pooler.py)
# ----------------------------------------------------------------------------------------------------------------
# Row bound of the sharded path: the joint router / pooler covers up to 128 rows; at 128+ verify rows sequence
# parallelism takes the layer (sp is not None) and the replicated / SP paths run unchanged.
SHARD_MAX_ROWS = min(int(os.environ.get("SGLANG_MUSE_SHARDED_PROJ_MAX_ROWS", "128")), MAX_ROWS)
_logged: set = set()


def _log_once(key, msg, *args):
    if key not in _logged:
        _logged.add(key)
        logger.info(msg, *args)


@torch.no_grad()
def prepare_layers(moe_layers) -> None:
    """After loading (every TP rank, outside graph capture): build the gather inboxes and mark the MoE layers whose
    joint router/pooler and unpooler weights the sharded path can read in place (each rank reads its row ranges of
    the replicated weights, no copy). Only the exact mode keeps ``router_pooler_shard_weight``, a contiguous copy of
    [pooler rows of this rank; router high; router low] (1536 x 8192 BF16) for the FlyDSL launch at <= 16 rows."""
    from sglang.srt.distributed.parallel_state import get_tp_group

    if not ENABLED or not moe_layers:
        return
    tp = get_tp_group()
    if tp.world_size != 4 or "gfx1250" not in torch.cuda.get_device_properties(0).gcnArchName:
        logger.warning("SGLANG_MUSE_GFX1250_SHARDED_PROJ: needs gfx1250 at TP4 (tp=%d); stays off", tp.world_size)
        return
    comm = get_comm(tp, torch.device("cuda", torch.cuda.current_device()))
    r, w = comm.rank, comm.world
    pb = 4096 // w
    ready = 0
    for moe in moe_layers:
        packed = getattr(moe, "router_pooler_packed_weight", None)
        unpool = getattr(moe, "post_expert_proj", None)
        ok = (
            packed is not None
            and packed.shape == (4608, 8192)
            and packed.dtype == torch.bfloat16
            and unpool is not None
            and unpool.bias is None
            and unpool.weight.shape == (8192, 4096)
            and unpool.weight.dtype == torch.bfloat16
            and unpool.weight.is_contiguous()
        )
        moe.sharded_proj_ready = bool(ok) and packed.is_contiguous()
        if not moe.sharded_proj_ready:
            moe.router_pooler_shard_weight = None
            continue
        if EXACT:
            shard = torch.cat([packed[r * pb : (r + 1) * pb], packed[4096:]])
            old = getattr(moe, "router_pooler_shard_weight", None)
            if old is not None and old.shape == shard.shape:
                old.copy_(shard)
            else:
                moe.router_pooler_shard_weight = shard
        else:
            moe.router_pooler_shard_weight = None
        ready += 1
    logger.info(
        "Muse gfx1250 sharded pooler / unpooler: %d MoE layers, rank %d of %d, rows <= %d",
        ready, r, w, SHARD_MAX_ROWS,
    )  # fmt: skip


def _rows_ok(x: torch.Tensor, k: int) -> bool:
    return (
        x.dim() == 2
        and 0 < x.shape[0] <= SHARD_MAX_ROWS
        and x.shape[1] == k
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
    )


def route_applies(moe, x: torch.Tensor, sp, x_fp8, prefill_fp8: bool, defer_norm: bool) -> bool:
    """The pooler may run sharded: replicated rows (no sequence parallelism), the BF16 joint path."""
    return (
        ENABLED
        and _COMM is not None
        and sp is None
        and x_fp8 is None
        and not prefill_fp8
        and not defer_norm
        and getattr(moe, "sharded_proj_ready", False)
        and _rows_ok(x, 8192)
    )


def joint_route(moe, x: torch.Tensor, norm_weight: torch.Tensor, quant_out=None):
    """``router_pooler_topk.joint_router_pooler_topk`` with the pooler sharded: (scores, ids, expert input)."""
    _log_once(("pool", x.shape[0]), "Muse sharded pooler active: rows=%d", x.shape[0])
    return pool_forward(
        _COMM, x, moe.router_pooler_packed_weight, moe.expert_bias, norm_weight, float(moe.router_multiplier),
        float(moe.route_scale), float(moe.pre_expert_norm.eps), quant_out=quant_out, exact=EXACT,
        packed_r=moe.router_pooler_shard_weight,
    )  # fmt: skip


def pool_forward(comm, x, packed, bias, norm, multiplier, scale, eps, quant_out=None, exact=False, packed_r=None,
                 max_spin=None):  # fmt: skip
    """The sharded joint router/pooler of ``x`` [M, 8192] on the whole joint weight ``packed``: this rank's slice
    GEMM, then the fused epilogue that gathers the pooled block."""
    from sglang.srt.rocm_muse_spark import sharded_proj_gemm as sg

    part = sg.pooler_slice_partials(x, packed, comm.rank, exact, packed_r, comm.world)
    return joint_route_sharded(comm, part, part.shape[0], bias, norm, multiplier, scale, eps, quant_out=quant_out,
                               num_warps=JOINT_EPILOGUE_WARPS_FAST
                               if not exact and x.shape[0] >= JOINT_EPILOGUE_WARPS_FAST_MIN_ROWS
                               else JOINT_EPILOGUE_WARPS,
                               max_spin=max_spin)  # fmt: skip


def unpool_applies(moe, x: torch.Tensor, boundary, prefill_fp8: bool, fused_small: bool) -> bool:
    """The unpooler + FFN boundary may run sharded for the FFN input ``x`` [M, 8192]. ``fused_small``: the stock
    replicated path would fuse the unpooler into the boundary at these rows (M <= 16); above 16 rows the stock
    path is the row-major unpooler GEMM + the Triton boundary kernel (checked by the caller)."""
    return (
        ENABLED
        and _COMM is not None
        and not prefill_fp8
        and getattr(moe, "sharded_proj_ready", False)
        and _rows_ok(x, 8192)
        and (x.shape[0] > 16 or fused_small)
        and boundary_supported(boundary, 8192)
    )


def unpool_boundary(moe, expert_output: torch.Tensor, stream: torch.Tensor, boundary, pre_norm_dtype=None):
    """(next attention input, new stream) of [unpooler + FFN boundary] with the unpooler sharded."""
    m = expert_output.shape[0]
    _log_once(("unpool", m), "Muse sharded unpooler active: rows=%d", m)
    return unpool_forward(_COMM, expert_output.contiguous(), moe.post_expert_proj.weight, stream, boundary,
                          pre_norm_dtype, exact=EXACT)  # fmt: skip


def unpool_forward(comm, x, w, stream, boundary, pre_norm_dtype=None, exact=False, max_spin=None):
    """The sharded unpooler of ``x`` [M, 4096] on the whole unpooler weight ``w`` + the FFN boundary: this rank's
    slice GEMM, then the boundary kernel that gathers the branch."""
    from sglang.srt.rocm_muse_spark import sharded_proj_gemm as sg

    boundary._ensure_cached_weights(torch.bfloat16)
    loc = sg.unpool_slice(x, w, comm.rank, exact, comm.world)
    if loc.dtype == torch.float32:
        return unpool_boundary_sharded(
            comm, loc, stream, boundary._cc_post_weight, boundary._cc_pre_weight, boundary._cc_alpha,
            boundary._cc_beta, boundary._post_norm.eps, boundary._pre_norm.eps,
            pre_bf16=pre_norm_dtype is torch.bfloat16, max_spin=max_spin,
            num_warps=UNPOOL_BOUNDARY_WARPS if exact else UNPOOL_BOUNDARY_WARPS_FAST,
        )  # fmt: skip
    return norm_residual_sharded(comm, loc, stream, boundary, pre_norm_dtype, max_spin=max_spin)
