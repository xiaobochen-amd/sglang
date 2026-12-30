"""DFlash2 draft selection on gfx1250 in five launches after the draft layers (SGLANG_MUSE_DRAFT_SELECT_GFX1250=1).

The stock gfx1250 chain is: lm_head shard GEMM -> local top-k (2 kernels) -> all-gather of the packed keys -> the
gather's permute copy -> merge -> the selector's hidden projection (hipBLASLt, 2 kernels) -> lattice scores (3
inductor kernels + a hipBLASLt bmm) -> uniforms -> walk -> 3 output copies. Here:

* ``lmhead_proj``: one launch computes the lm_head shard logits and the selector's hidden projection ``hp`` (the
  same rows of the draft hidden). The logits use the exact per-column code of ``lmhead_splitk_fp32._lmhead_partial``
  with the same config (bitwise equal); ``hp`` is an in-order FP32 K sum stored as BF16 (hipBLASLt's split-K order
  differs), deterministic and identical on every rank.
* local top-k (``dflash_candidates.topk_packed``) and the all-gather are unchanged, but the gather stays rank-major
  (dim 0), so there is no permute copy.
* ``select_walk``: one program per draft row merges the ranks' keys (the arithmetic of ``_merge_kernel``) and scores
  that slot's 16 x 16 lattice (``_score_edges``: bf16(pred_row * hp) . succ_row with FP32 accumulate, rounded to
  BF16, plus the unary logit; equal to the stock inductor + hipBLASLt bmm bit for bit); then the stock
  ``_selector_walk_kernel`` walks it straight into the caller's token / candidate / q buffers.

With ``SGLANG_MUSE_DRAFT_HEAD_FUSE`` (``topk_packed_keys`` and ``select_walk_fused``) the chain after ``lmhead_proj`` is
two top-k launches, the all-gather and one launch:

* ``topk_packed_keys``: ``dflash_candidates.topk_packed``'s two stages on one int32 key an element (the bf16 value's
  order in the high half, 0xFFFF - column in the low half, -0.0 keyed as +0.0 since ``==`` ties them): one max a
  pick instead of a max, a masked min and a select. Same picks in the same order (value descending, then the lowest
  id), same packed row; a zero value is stored as +0.0.
* ``select_walk_fused``: one program a request resolves its temperature / greedy flag from the sampling table
  (``_resolve_draft_params_by_slot_kernel``'s arithmetic, stored for the readers after the graph), merges all its
  slots' gathered keys at once (``_select_lattice_kernel``'s arithmetic), scores each slot's lattice with the same
  [K, R] x [R, K] dot, and walks it from registers (``_selector_walk_kernel``'s arithmetic, greedy and sampled
  picks both computed and selected: no branch between the slots, so the later slots' table gathers go out early).
  The walk reads a lattice row as a masked sum (a -0.0 score reads as +0.0, which no output can tell apart).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from sglang.kernels.ops.gemm.bf16_tiled_small_m_gemm import (
    flydsl_gemm,
    flydsl_gemm_applies,
)
from sglang.kernels.ops.gemm.lmhead_splitk_fp32 import CONFIGS as _LMHEAD_CONFIGS
from sglang.kernels.ops.gemm.lmhead_splitk_fp32 import _bm as _lmhead_bm

try:  # per-N head configs (TP4 head shard, N 50512): the same launch config as lmhead_fp32 for this shard
    from sglang.kernels.ops.gemm.lmhead_splitk_fp32 import _cfg as _lmhead_cfg
except ImportError:  # 12-15 file

    def _lmhead_cfg(m: int, n: int):
        return _LMHEAD_CONFIGS[_lmhead_bm(m)]


@triton.jit
def _lmhead_proj_partial(
    X,
    W,
    P,
    N,
    WP,
    PP,
    NP,
    M,
    TILES_N,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pn, pm = tl.program_id(0), tl.program_id(1)
    if pn < TILES_N:
        w_base = W
        p_base = P
        n_lim = N
        n0 = pn * BN
    else:
        w_base = WP
        p_base = PP
        n_lim = NP
        n0 = (pn - TILES_N) * BN
    # The body of lmhead_splitk_fp32._lmhead_partial at SK = 1.
    m = pm * BM + tl.arange(0, BM)
    n = n0 + tl.arange(0, BN)
    k = tl.arange(0, BK)
    ap = X + m[:, None] * K + k[None, :]
    bp = w_base + n[None, :] * K + k[:, None]
    acc = tl.zeros((BM, BN), tl.float32)
    for _ in range(K // BK):
        a = tl.load(ap, m[:, None] < M, other=0)
        b = tl.load(bp, n[None, :] < n_lim, other=0.0, cache_modifier=".cg")
        acc = tl.dot(a, b, acc)
        ap += BK
        bp += BK
    tl.store(
        p_base + m[:, None] * n_lim + n[None, :],
        acc,
        (m[:, None] < M) & (n[None, :] < n_lim),
    )


def lmhead_proj_applies(x: torch.Tensor, w: torch.Tensor, wp: torch.Tensor) -> bool:
    if not (
        x.dim() == 2
        and x.dtype == w.dtype == wp.dtype == torch.bfloat16
        and x.is_contiguous()
        and wp.is_contiguous()
        and w.stride(1) == 1
        and w.stride(0) == w.shape[1]
        and x.shape[1] == w.shape[1] == wp.shape[1]
    ):
        return False
    bm = _lmhead_bm(x.shape[0])
    if bm not in _LMHEAD_CONFIGS or x.shape[0] > 64:
        return False
    bn, bk, sk = _lmhead_cfg(x.shape[0], w.shape[0])[:3]
    return sk == 1 and x.shape[1] % bk == 0


def lmhead_proj(x: torch.Tensor, w: torch.Tensor, wp: torch.Tensor):
    """(x @ w.T, x @ wp.T), both BF16 from FP32 accumulate, in one launch. The first equals
    ``lmhead_fp32(x, w, out_dtype=torch.bfloat16)`` bit for bit."""
    m, k = x.shape
    n, npj = w.shape[0], wp.shape[0]
    cfg = _lmhead_cfg(m, n)
    bn, bk, sk, warps, stages = cfg[:5]
    assert sk == 1
    bm = cfg[5] if len(cfg) > 5 else min(_lmhead_bm(m), 64)
    y = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
    hp = torch.empty((m, npj), device=x.device, dtype=torch.bfloat16)
    tiles = triton.cdiv(n, bn)
    _lmhead_proj_partial[(tiles + triton.cdiv(npj, bn), triton.cdiv(m, bm), 1)](
        x, w, y, n, wp, hp, npj, m, tiles, k, bm, bn, bk, num_warps=warps, num_stages=stages
    )
    return y, hp


@triton.jit
def _select_lattice_kernel(
    G,
    HP,
    PRED_TAB,
    SUCC_TAB,
    ANCHOR,
    CAND,
    S,
    n_rows,
    multiplier,
    softcap,
    anchor_stride,
    GAMMA: tl.constexpr,
    K: tl.constexpr,
    TP: tl.constexpr,
    R: tl.constexpr,
    SOFTCAP: tl.constexpr,
):
    """One program a draft row (request b, slot e): merge rows e and e - 1 of the gathered keys (the arithmetic of
    dflash_candidates._merge_kernel), then score slot e's K x K lattice (_score_edges: predecessors are slot e - 1's
    candidates, the anchor for slot 0) into S [N, K, K] FP32."""
    row = tl.program_id(0)
    b = row // GAMMA
    e = row % GAMMA
    r2 = tl.arange(0, 2)  # 0: this row, 1: the previous slot's row
    c = tl.arange(0, TP * K)  # gathered key, rank-major
    kk = tl.arange(0, K)
    rr = tl.arange(0, R)
    src_row = row - r2
    ok = (r2 == 0) | (e > 0)
    src = G + ((c // K)[None, :] * n_rows + src_row[:, None]) * (2 * K) + (c % K)[None, :]
    lm = ok[:, None] & (c[None, :] >= 0)
    v = tl.load(src, mask=lm, other=float("-inf"))
    ids = tl.load(src + K, mask=lm, other=0.0)
    cand = tl.zeros((2, K), tl.int64)
    unary = tl.zeros((2, K), tl.float32)
    for t in tl.static_range(K):
        m = tl.max(v, axis=1)
        # Ties go to the lowest rank, then the earlier local rank.
        pos = tl.min(tl.where(v == m[:, None], c[None, :], TP * K), axis=1)
        sel = c[None, :] == pos[:, None]
        cid = tl.sum(tl.where(sel, ids, 0.0), axis=1)
        x = m * multiplier
        if SOFTCAP:
            x = libdevice.tanh(x / softcap) * softcap
        cand = tl.where(kk[None, :] == t, cid.to(tl.int64)[:, None], cand)
        unary = tl.where(kk[None, :] == t, x[:, None], unary)
        v = tl.where(sel, float("-inf"), v)
    mine = r2[:, None] == 0
    cand_e = tl.sum(tl.where(mine, cand, 0), axis=0)
    unary_e = tl.sum(tl.where(mine, unary, 0.0), axis=0)
    pred = tl.sum(tl.where(mine, 0, cand), axis=0)
    pred = tl.where(e == 0, tl.load(ANCHOR + b * anchor_stride).to(tl.int64), pred)
    tl.store(CAND + row * K + kk, cand_e)
    h = tl.load(HP + row * R + rr)
    pa = tl.load(PRED_TAB + pred[:, None] * R + rr[None, :])
    prod = (pa.to(tl.float32) * h.to(tl.float32)[None, :]).to(tl.bfloat16)
    sb = tl.load(SUCC_TAB + cand_e[:, None] * R + rr[None, :])
    s = tl.dot(prod, tl.trans(sb))  # [p, c]
    s = s.to(tl.bfloat16).to(tl.float32) + unary_e[None, :]
    tl.store(S + (row * K + kk[:, None]) * K + kk[None, :], s)


def select_walk(
    gathered: torch.Tensor,
    hp: torch.Tensor,
    pred_table: torch.Tensor,
    succ_table: torch.Tensor,
    anchor_ids: torch.Tensor,
    temperatures: torch.Tensor,
    greedy_mask: torch.Tensor,
    uniforms: torch.Tensor,
    *,
    gamma: int,
    k: int,
    multiplier: float,
    softcap,
    tokens_out: torch.Tensor,
    candidates_out: torch.Tensor,
    q_out: torch.Tensor,
    scores_out: torch.Tensor = None,
) -> torch.Tensor:
    """gathered [tp * N, 2k] FP32 (rank-major all-gather of ``topk_packed`` rows, N = bs * gamma), hp [N, R] BF16 ->
    tokens_out int64 [N], candidates_out int64 [bs, gamma, k], q_out FP32 [bs, gamma, k]; returns the lattice scores
    [bs, gamma, k, k] FP32. The walk is the stock ``_selector_walk_kernel``, launched on the caller's buffers."""
    from sglang.kernels.ops.speculative.dflash import _selector_walk_kernel

    n_rows = hp.shape[0]
    bs = n_rows // gamma
    tp = gathered.shape[0] // n_rows
    r = hp.shape[1]
    assert k == triton.next_power_of_2(k) and r == triton.next_power_of_2(r) and tp == triton.next_power_of_2(tp)
    assert gathered.is_contiguous() and gathered.shape[1] == 2 * k and hp.is_contiguous()
    assert pred_table.is_contiguous() and succ_table.is_contiguous() and pred_table.shape[1] == r
    assert uniforms.is_contiguous() and tokens_out.is_contiguous() and candidates_out.is_contiguous()
    assert q_out.is_contiguous()
    scores = scores_out
    if scores is None:
        scores = torch.empty((bs, gamma, k, k), device=hp.device, dtype=torch.float32)
    _select_lattice_kernel[(n_rows,)](
        gathered,
        hp,
        pred_table,
        succ_table,
        anchor_ids,
        candidates_out,
        scores,
        n_rows,
        float(multiplier),
        1.0 if softcap is None else float(softcap),
        anchor_ids.stride(0),
        gamma,
        k,
        tp,
        r,
        softcap is not None,
        num_warps=1,
    )
    _selector_walk_kernel[(bs,)](
        scores,
        candidates_out,
        uniforms,
        temperatures,
        greedy_mask,
        tokens_out,
        q_out,
        slots=gamma,
        top_k=k,
        num_warps=1,
    )
    return scores


# ---------------------------------------------------------------- SGLANG_MUSE_DRAFT_HEAD_FUSE
_KEY_MIN = tl.constexpr(-2147483648)


@triton.jit
def _bf16_key(u, col):
    """int32 key of bf16 bits ``u`` (0..0xFFFF) at column ``col`` (< 2**16): signed order = (value, -col)."""
    u = tl.where(u == 0x8000, 0, u)  # -0.0 ties with +0.0, as ``==`` has them
    o = tl.where((u & 0x8000) != 0, (~u) & 0xFFFF, u | 0x8000)
    return ((o - 0x8000) << 16) | (0xFFFF - col)


@triton.jit
def _key_value(key):
    o = (key >> 16) + 0x8000
    u = tl.where((o & 0x8000) != 0, o & 0x7FFF, (~o) & 0xFFFF)
    return (u << 16).to(tl.float32, bitcast=True)


@triton.jit
def _chunk_topk_key_kernel(L, CK, n_cols, row_stride, K: tl.constexpr, CH: tl.constexpr):
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    c = chunk * CH + tl.arange(0, CH)
    ok = c < n_cols
    u = tl.load(L + row.to(tl.int64) * row_stride + c, mask=ok, other=0).to(tl.int32) & 0xFFFF
    key = tl.where(ok, _bf16_key(u, c), _KEY_MIN)
    out = (row * tl.num_programs(1) + chunk) * K
    for t in tl.static_range(K):
        m = tl.max(key, axis=0)
        tl.store(CK + out + t, m)
        key = tl.where(key == m, _KEY_MIN, key)


@triton.jit
def _row_topk_key_kernel(CK, P, start, n_cand, K: tl.constexpr, CP: tl.constexpr):
    row = tl.program_id(0)
    c = tl.arange(0, CP)
    key = tl.load(CK + row * n_cand + c, mask=c < n_cand, other=_KEY_MIN)
    for t in tl.static_range(K):
        m = tl.max(key, axis=0)
        tl.store(P + row * 2 * K + t, _key_value(m))
        tl.store(P + row * 2 * K + K + t, ((0xFFFF - (m & 0xFFFF)).to(tl.int64) + start).to(tl.float32))
        key = tl.where(key == m, _KEY_MIN, key)


@triton.jit
def _lmhead_proj_tmax_kernel(
    X,
    W,
    P,
    N,
    WP,
    PP,
    NP,
    M,
    TILES_N,
    TM,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """``_lmhead_proj_partial`` plus, for a logits tile, each row's largest ``_bf16_key`` of the stored bf16 values
    into TM [M, TILES_N]."""
    pn, pm = tl.program_id(0), tl.program_id(1)
    if pn < TILES_N:
        w_base = W
        p_base = P
        n_lim = N
        n0 = pn * BN
    else:
        w_base = WP
        p_base = PP
        n_lim = NP
        n0 = (pn - TILES_N) * BN
    m = pm * BM + tl.arange(0, BM)
    n = n0 + tl.arange(0, BN)
    k = tl.arange(0, BK)
    ap = X + m[:, None] * K + k[None, :]
    bp = w_base + n[None, :] * K + k[:, None]
    acc = tl.zeros((BM, BN), tl.float32)
    for _ in range(K // BK):
        a = tl.load(ap, m[:, None] < M, other=0)
        b = tl.load(bp, n[None, :] < n_lim, other=0.0, cache_modifier=".cg")
        acc = tl.dot(a, b, acc)
        ap += BK
        bp += BK
    y = acc.to(tl.bfloat16)
    tl.store(p_base + m[:, None] * n_lim + n[None, :], y, (m[:, None] < M) & (n[None, :] < n_lim))
    if pn < TILES_N:
        u = y.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
        key = tl.where(n[None, :] < n_lim, _bf16_key(u, n[None, :]), _KEY_MIN)
        tl.store(TM + m * TILES_N + pn, tl.max(key, axis=1), mask=m < M)


@triton.jit
def _tile_select_kernel(
    L, TM, P, start, n_cols, n_tiles, row_stride, K: tl.constexpr, TP2: tl.constexpr, BN: tl.constexpr
):
    """One program a row: the K tiles with the largest maxima, then the top K keys of their K * BN columns."""
    row = tl.program_id(0)
    t = tl.arange(0, TP2)
    tk = tl.load(TM + row * n_tiles + t, mask=t < n_tiles, other=_KEY_MIN)
    kk = tl.arange(0, K)
    tiles = tl.zeros((K,), tl.int32)
    for i in tl.static_range(K):
        mx = tl.max(tk, axis=0)
        tiles = tl.where(kk == i, (0xFFFF - (mx & 0xFFFF)) // BN, tiles)
        tk = tl.where(tk == mx, _KEY_MIN, tk)
    c = tiles[:, None] * BN + tl.arange(0, BN)[None, :]
    ok = c < n_cols
    u = tl.load(L + row.to(tl.int64) * row_stride + c, mask=ok, other=0).to(tl.int32) & 0xFFFF
    key = tl.reshape(tl.where(ok, _bf16_key(u, c), _KEY_MIN), (K * BN,))
    for i in tl.static_range(K):
        mx = tl.max(key, axis=0)
        tl.store(P + row * 2 * K + i, _key_value(mx))
        tl.store(P + row * 2 * K + K + i, ((0xFFFF - (mx & 0xFFFF)).to(tl.int64) + start).to(tl.float32))
        key = tl.where(key == mx, _KEY_MIN, key)


def lmhead_proj_tmax(x: torch.Tensor, w: torch.Tensor, wp: torch.Tensor):
    """``(logits, hp, tile_max, bn)``: ``lmhead_proj(x, w, wp)`` bit for bit, and each row's maximum key
    (``_bf16_key``) of each ``bn``-column tile of the logits, int32 ``[m, tiles]``."""
    m, kd = x.shape
    n, npj = w.shape[0], wp.shape[0]
    cfg = _lmhead_cfg(m, n)
    bn, bk, sk, warps, stages = cfg[:5]
    assert sk == 1 and n <= 1 << 16
    bm = cfg[5] if len(cfg) > 5 else min(_lmhead_bm(m), 64)
    tiles = triton.cdiv(n, bn)
    y = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
    hp = torch.empty((m, npj), device=x.device, dtype=torch.bfloat16)
    tm = torch.empty((m, tiles), device=x.device, dtype=torch.int32)
    _lmhead_proj_tmax_kernel[(tiles + triton.cdiv(npj, bn), triton.cdiv(m, bm), 1)](
        x, w, y, n, wp, hp, npj, m, tiles, tm, kd, bm, bn, bk, num_warps=warps, num_stages=stages
    )
    return y, hp, tm, bn


def lmhead_proj_topk(x: torch.Tensor, w: torch.Tensor, wp: torch.Tensor, k: int, start: int):
    """``(logits, hp, packed)`` = ``lmhead_proj(x, w, wp)`` and ``topk_packed_keys(logits, k, start)`` bit for bit, in
    two launches: the GEMM keeps each row's tile maximum key, then one program a row takes the k tiles with the
    largest maxima and the top k keys of their columns. Keys are distinct, so those k tiles hold the row's top k:
    each of them holds a key >= the k-th largest tile maximum T, hence so does the k-th largest key, and a top-k key's
    tile has a maximum >= that key >= T."""
    m, n = x.shape[0], w.shape[0]
    assert k == triton.next_power_of_2(k)
    y, hp, tm, bn = lmhead_proj_tmax(x, w, wp)
    tiles = tm.shape[1]
    assert tiles >= k
    packed = torch.empty((m, 2 * k), device=x.device, dtype=torch.float32)
    # 4 warps measured fastest on gfx1250 at the TP4 shard (6.45 vs 7.05 / 8.17 us at 2 / 1); max picks: any warps
    # give the same keys.
    _tile_select_kernel[(m,)](
        y.view(torch.int16), tm, packed, start, n, tiles, y.stride(0), k, triton.next_power_of_2(tiles), bn,
        num_warps=4,
    )
    return y, hp, packed


def hidden_proj(x: torch.Tensor, wp: torch.Tensor) -> torch.Tensor:
    """``x @ wp.T`` in BF16, the selector's hidden projection on its own: for batches past ``lmhead_proj``'s rows."""
    if flydsl_gemm_applies(x, wp, torch.bfloat16):
        return flydsl_gemm(x, wp, torch.bfloat16)
    return torch.nn.functional.linear(x, wp)


def topk_packed_keys(logits: torch.Tensor, k: int, start: int, *, ch: int = 1024, row_warps: int = 1) -> torch.Tensor:
    """``dflash_candidates.topk_packed`` (``[N, 2k]`` FP32: the top-k values of the BF16 ``logits [N, V]`` in
    descending order, then their ids plus ``start``) on int32 keys; V < 2**16."""
    n, n_cols = logits.shape
    assert logits.dtype == torch.bfloat16 and logits.stride(1) == 1 and n_cols <= 1 << 16
    assert k == triton.next_power_of_2(k)
    n_chunks = triton.cdiv(n_cols, ch)
    cand = torch.empty((n, n_chunks * k), device=logits.device, dtype=torch.int32)
    _chunk_topk_key_kernel[(n, n_chunks)](
        logits.view(torch.int16), cand, n_cols, logits.stride(0), k, ch, num_warps=1
    )
    packed = torch.empty((n, 2 * k), device=logits.device, dtype=torch.float32)
    _row_topk_key_kernel[(n,)](
        cand, packed, start, n_chunks * k, k, triton.next_power_of_2(n_chunks * k), num_warps=row_warps
    )
    return packed


@triton.jit
def _select_walk_fused_kernel(
    G,
    HP,
    PRED_TAB,
    SUCC_TAB,
    ANCHOR,
    CAND,
    TOK,
    Q,
    S,
    UNI,
    TEMP,
    GREEDY,
    TABLE,
    SLOTS,
    FORCE,
    table_stride,
    num_slots,
    n_rows,
    multiplier,
    softcap,
    anchor_stride,
    GAMMA: tl.constexpr,
    GP: tl.constexpr,
    K: tl.constexpr,
    TP: tl.constexpr,
    R: tl.constexpr,
    SOFTCAP: tl.constexpr,
    WRITE_S: tl.constexpr,
    RESOLVE: tl.constexpr,
    TEMP_ROW: tl.constexpr,
    TOPK_ROW: tl.constexpr,
):
    b = tl.program_id(0)
    if RESOLVE:
        # _resolve_draft_params_by_slot_kernel for this request
        slot = tl.load(SLOTS + b).to(tl.int64)
        slot = tl.where(slot < 0, slot + num_slots, slot)
        valid = (slot >= 0) & (slot < num_slots)
        fg = tl.load(FORCE) != 0
        rs = tl.cast(table_stride, tl.int64)
        temperature = tl.load(TABLE + TEMP_ROW * rs + slot, mask=valid, other=0).to(tl.float32, bitcast=True)
        temperature = tl.where(temperature < 1e-5, 1e-5, temperature)
        temperature = tl.where(fg, 1.0, temperature)
        topk = tl.load(TABLE + TOPK_ROW * rs + slot, mask=valid, other=0)
        greedy = (topk <= 1) | fg
        tl.store(TEMP + b, temperature)
        tl.store(GREEDY + b, greedy)
    else:
        temperature = tl.load(TEMP + b)
        greedy = tl.load(GREEDY + b) != 0
    # the merge of every slot's gathered keys (_select_lattice_kernel's, GP rows at once)
    e_ = tl.arange(0, GP)
    c = tl.arange(0, TP * K)
    kk = tl.arange(0, K)
    rr = tl.arange(0, R)
    src_row = b * GAMMA + e_
    lm = (e_ < GAMMA)[:, None] & (c[None, :] >= 0)
    src = G + ((c // K)[None, :] * n_rows + src_row[:, None]) * (2 * K) + (c % K)[None, :]
    v = tl.load(src, mask=lm, other=float("-inf"))
    ids = tl.load(src + K, mask=lm, other=0.0)
    cand = tl.zeros((GP, K), tl.int64)
    unary = tl.zeros((GP, K), tl.float32)
    for t in tl.static_range(K):
        m = tl.max(v, axis=1)
        # Ties go to the lowest rank, then the earlier local rank.
        pos = tl.min(tl.where(v == m[:, None], c[None, :], TP * K), axis=1)
        sel = c[None, :] == pos[:, None]
        cid = tl.sum(tl.where(sel, ids, 0.0), axis=1)
        x = m * multiplier
        if SOFTCAP:
            x = libdevice.tanh(x / softcap) * softcap
        cand = tl.where(kk[None, :] == t, cid.to(tl.int64)[:, None], cand)
        unary = tl.where(kk[None, :] == t, x[:, None], unary)
        v = tl.where(sel, float("-inf"), v)
    anchor = tl.load(ANCHOR + b * anchor_stride).to(tl.int64)
    previous = 0
    for e in tl.static_range(GAMMA):
        row = b * GAMMA + e
        mine = e_[:, None] == e
        cand_e = tl.sum(tl.where(mine, cand, 0), axis=0)
        unary_e = tl.sum(tl.where(mine, unary, 0.0), axis=0)
        if e == 0:
            pred = tl.zeros((K,), tl.int64) + anchor
        else:
            pred = tl.sum(tl.where(e_[:, None] == e - 1, cand, 0), axis=0)
        tl.store(CAND + row * K + kk, cand_e)
        h = tl.load(HP + row * R + rr)
        pa = tl.load(PRED_TAB + pred[:, None] * R + rr[None, :])
        prod = (pa.to(tl.float32) * h.to(tl.float32)[None, :]).to(tl.bfloat16)
        sb = tl.load(SUCC_TAB + cand_e[:, None] * R + rr[None, :])
        s = tl.dot(prod, tl.trans(sb))  # [p, c]
        s = s.to(tl.bfloat16).to(tl.float32) + unary_e[None, :]
        if WRITE_S:
            tl.store(S + (row * K + kk[:, None]) * K + kk[None, :], s)
        # _selector_walk_kernel's step (both picks, then the request's)
        scores = tl.sum(tl.where(kk[:, None] == previous, s, 0.0), axis=0)
        is_nan = scores != scores
        best = tl.max(tl.where(is_nan, -float("inf"), scores), axis=0)
        has_nan = tl.max(is_nan.to(tl.int32), axis=0) > 0
        hit = tl.where(has_nan, is_nan, scores == best)
        g_index = tl.min(tl.where(hit, kk, K), axis=0)
        g_prob = tl.where(kk == g_index, 1.0, 0.0)
        scaled = scores / temperature
        exponentials = tl.exp(scaled - tl.max(scaled, axis=0))
        s_prob = exponentials / tl.sum(exponentials, axis=0)
        uniform = tl.load(UNI + row)
        s_index = tl.sum(tl.where(uniform >= tl.cumsum(s_prob, axis=0), 1, 0), axis=0)
        s_index = tl.minimum(s_index, K - 1)
        index = tl.where(greedy, g_index, s_index)
        probabilities = tl.where(greedy, g_prob, s_prob)
        tl.store(Q + row * K + kk, probabilities)
        tl.store(TOK + row, tl.sum(tl.where(kk == index, cand_e, 0), axis=0))
        previous = index


def select_walk_fused(
    gathered: torch.Tensor,
    hp: torch.Tensor,
    pred_table: torch.Tensor,
    succ_table: torch.Tensor,
    anchor_ids: torch.Tensor,
    temperatures: torch.Tensor,
    greedy_mask: torch.Tensor,
    uniforms: torch.Tensor,
    *,
    gamma: int,
    k: int,
    multiplier: float,
    softcap,
    tokens_out: torch.Tensor,
    candidates_out: torch.Tensor,
    q_out: torch.Tensor,
    scores_out: torch.Tensor = None,
    resolve=None,
) -> None:
    """``select_walk`` in one launch (one program a request). ``resolve``: None (``temperatures`` / ``greedy_mask``
    hold the rows' values), or (table values [rows, slots] int32, slots [bs], force_greedy [1] bool, temperature row,
    top-k row): the rows' values come from the sampling table, as ``resolve_greedy_rows_by_slot`` writes them, and
    are stored to ``temperatures`` / ``greedy_mask``. ``scores_out`` (optional): the lattice, as ``select_walk``'s."""
    n_rows = hp.shape[0]
    bs = n_rows // gamma
    tp = gathered.shape[0] // n_rows
    r = hp.shape[1]
    assert k == triton.next_power_of_2(k) and r == triton.next_power_of_2(r) and tp == triton.next_power_of_2(tp)
    assert gathered.is_contiguous() and gathered.shape[1] == 2 * k and hp.is_contiguous()
    assert pred_table.is_contiguous() and succ_table.is_contiguous() and pred_table.shape[1] == r
    assert uniforms.is_contiguous() and tokens_out.is_contiguous() and candidates_out.is_contiguous()
    assert q_out.is_contiguous() and temperatures.is_contiguous() and greedy_mask.is_contiguous()
    if resolve is not None:
        table, slots, force, temp_row, topk_row = resolve
        assert table.dtype == torch.int32 and table.stride(1) == 1 and slots.is_contiguous()
        assert force.dtype == torch.bool and force.numel() == 1
        table_stride, num_slots = table.stride(0), table.shape[1]
    else:
        table, slots, force, temp_row, topk_row = temperatures, temperatures, temperatures, 0, 0
        table_stride, num_slots = 0, 0
    _select_walk_fused_kernel[(bs,)](
        gathered,
        hp,
        pred_table,
        succ_table,
        anchor_ids,
        candidates_out,
        tokens_out,
        q_out,
        scores_out if scores_out is not None else q_out,
        uniforms,
        temperatures,
        greedy_mask,
        table,
        slots,
        force,
        table_stride,
        num_slots,
        n_rows,
        float(multiplier),
        1.0 if softcap is None else float(softcap),
        anchor_ids.stride(0),
        gamma,
        triton.next_power_of_2(gamma),
        k,
        tp,
        r,
        softcap is not None,
        scores_out is not None,
        resolve is not None,
        temp_row,
        topk_row,
        num_warps=1,
    )


@triton.jit
def _select_lattice_resolve_kernel(
    G,
    HP,
    PRED_TAB,
    SUCC_TAB,
    ANCHOR,
    CAND,
    S,
    TEMP,
    GREEDY,
    TABLE,
    SLOTS,
    FORCE,
    table_stride,
    num_slots,
    n_rows,
    multiplier,
    softcap,
    anchor_stride,
    GAMMA: tl.constexpr,
    K: tl.constexpr,
    TP: tl.constexpr,
    R: tl.constexpr,
    SOFTCAP: tl.constexpr,
    RESOLVE: tl.constexpr,
    TEMP_ROW: tl.constexpr,
    TOPK_ROW: tl.constexpr,
):
    """``_select_lattice_kernel`` (the same code a row), and (RESOLVE) each request's slot-0 program resolves the
    request's temperature / greedy flag from the sampling table (``_resolve_draft_params_by_slot_kernel``'s
    arithmetic) for the walk."""
    row = tl.program_id(0)
    b = row // GAMMA
    e = row % GAMMA
    if RESOLVE:
        if e == 0:
            slot = tl.load(SLOTS + b).to(tl.int64)
            slot = tl.where(slot < 0, slot + num_slots, slot)
            valid = (slot >= 0) & (slot < num_slots)
            fg = tl.load(FORCE) != 0
            rs = tl.cast(table_stride, tl.int64)
            temp = tl.load(TABLE + TEMP_ROW * rs + slot, mask=valid, other=0).to(tl.float32, bitcast=True)
            temp = tl.where(temp < 1e-5, 1e-5, temp)
            temp = tl.where(fg, 1.0, temp)
            topk = tl.load(TABLE + TOPK_ROW * rs + slot, mask=valid, other=0)
            tl.store(TEMP + b, temp)
            tl.store(GREEDY + b, (topk <= 1) | fg)
    r2 = tl.arange(0, 2)  # 0: this row, 1: the previous slot's row
    c = tl.arange(0, TP * K)  # gathered key, rank-major
    kk = tl.arange(0, K)
    rr = tl.arange(0, R)
    src_row = row - r2
    ok = (r2 == 0) | (e > 0)
    src = G + ((c // K)[None, :] * n_rows + src_row[:, None]) * (2 * K) + (c % K)[None, :]
    lm = ok[:, None] & (c[None, :] >= 0)
    v = tl.load(src, mask=lm, other=float("-inf"))
    ids = tl.load(src + K, mask=lm, other=0.0)
    cand = tl.zeros((2, K), tl.int64)
    unary = tl.zeros((2, K), tl.float32)
    for t in tl.static_range(K):
        m = tl.max(v, axis=1)
        # Ties go to the lowest rank, then the earlier local rank.
        pos = tl.min(tl.where(v == m[:, None], c[None, :], TP * K), axis=1)
        sel = c[None, :] == pos[:, None]
        cid = tl.sum(tl.where(sel, ids, 0.0), axis=1)
        x = m * multiplier
        if SOFTCAP:
            x = libdevice.tanh(x / softcap) * softcap
        cand = tl.where(kk[None, :] == t, cid.to(tl.int64)[:, None], cand)
        unary = tl.where(kk[None, :] == t, x[:, None], unary)
        v = tl.where(sel, float("-inf"), v)
    mine = r2[:, None] == 0
    cand_e = tl.sum(tl.where(mine, cand, 0), axis=0)
    unary_e = tl.sum(tl.where(mine, unary, 0.0), axis=0)
    pred = tl.sum(tl.where(mine, 0, cand), axis=0)
    pred = tl.where(e == 0, tl.load(ANCHOR + b * anchor_stride).to(tl.int64), pred)
    tl.store(CAND + row * K + kk, cand_e)
    h = tl.load(HP + row * R + rr)
    pa = tl.load(PRED_TAB + pred[:, None] * R + rr[None, :])
    prod = (pa.to(tl.float32) * h.to(tl.float32)[None, :]).to(tl.bfloat16)
    sb = tl.load(SUCC_TAB + cand_e[:, None] * R + rr[None, :])
    s = tl.dot(prod, tl.trans(sb))  # [p, c]
    s = s.to(tl.bfloat16).to(tl.float32) + unary_e[None, :]
    tl.store(S + (row * K + kk[:, None]) * K + kk[None, :], s)


@triton.jit
def _walk_preload_kernel(
    scores_ptr,
    candidate_ptr,
    uniforms_ptr,
    temperatures_ptr,
    greedy_ptr,
    tokens_ptr,
    q_ptr,
    slots: tl.constexpr,
    top_k: tl.constexpr,
):
    """``_selector_walk_kernel`` with the request's lattices, candidates and uniforms loaded up front (no load waits on
    the previous slot's pick): a slot's row is selected from its [K, K] lattice in registers. The lattice loads are
    kept one element a lane along the candidates (no vector loads), so the selected row sits as the served walk's
    loaded row does (element j in lane j): its reductions run in the same order."""
    row = tl.program_id(0)
    offsets = tl.arange(0, top_k)
    temperature = tl.load(temperatures_ptr + row)
    greedy = tl.load(greedy_ptr + row) != 0
    one = tl.where(offsets < top_k, offsets, 0)  # (not provably contiguous: one element a lane)
    lat = ()
    cands = ()
    for slot in tl.static_range(slots):
        base = (row * slots + slot) * top_k
        lat = lat + (tl.load(scores_ptr + (base + offsets[:, None]) * top_k + one[None, :]).to(tl.float32),)
        cands = cands + (tl.load(candidate_ptr + base + one),)
    previous = 0
    for slot in tl.static_range(slots):
        base = (row * slots + slot) * top_k
        scores = tl.sum(tl.where(offsets[:, None] == previous, lat[slot], 0.0), axis=0)
        if greedy:
            # Same pick as torch.argmax: the first NaN if any, else the first max.
            is_nan = scores != scores
            best = tl.max(tl.where(is_nan, -float("inf"), scores), axis=0)
            has_nan = tl.max(is_nan.to(tl.int32), axis=0) > 0
            hit = tl.where(has_nan, is_nan, scores == best)
            index = tl.min(tl.where(hit, offsets, top_k), axis=0)
            probabilities = tl.where(offsets == index, 1.0, 0.0)
        else:
            scaled = scores / temperature
            exponentials = tl.exp(scaled - tl.max(scaled, axis=0))
            probabilities = exponentials / tl.sum(exponentials, axis=0)
            uniform = tl.load(uniforms_ptr + row * slots + slot)
            index = tl.sum(
                tl.where(uniform >= tl.cumsum(probabilities, axis=0), 1, 0), axis=0
            )
            index = tl.minimum(index, top_k - 1)
        tl.store(q_ptr + base + offsets, probabilities)
        tl.store(tokens_ptr + row * slots + slot, tl.sum(tl.where(offsets == index, cands[slot], 0), axis=0))
        previous = index


def select_walk2(
    gathered: torch.Tensor,
    hp: torch.Tensor,
    pred_table: torch.Tensor,
    succ_table: torch.Tensor,
    anchor_ids: torch.Tensor,
    temperatures: torch.Tensor,
    greedy_mask: torch.Tensor,
    uniforms: torch.Tensor,
    *,
    gamma: int,
    k: int,
    multiplier: float,
    softcap,
    tokens_out: torch.Tensor,
    candidates_out: torch.Tensor,
    q_out: torch.Tensor,
    scores_out: torch.Tensor = None,
    resolve=None,
    preload: bool = True,
) -> torch.Tensor:
    """``select_walk`` in two launches: ``_select_lattice_resolve_kernel`` (``resolve`` as ``select_walk_fused``'s)
    and the walk (``preload``: ``_walk_preload_kernel``, else the stock walk). Returns the lattice."""
    from sglang.kernels.ops.speculative.dflash import _selector_walk_kernel

    n_rows = hp.shape[0]
    bs = n_rows // gamma
    tp = gathered.shape[0] // n_rows
    r = hp.shape[1]
    assert k == triton.next_power_of_2(k) and r == triton.next_power_of_2(r) and tp == triton.next_power_of_2(tp)
    assert gathered.is_contiguous() and gathered.shape[1] == 2 * k and hp.is_contiguous()
    assert pred_table.is_contiguous() and succ_table.is_contiguous() and pred_table.shape[1] == r
    assert uniforms.is_contiguous() and tokens_out.is_contiguous() and candidates_out.is_contiguous()
    assert q_out.is_contiguous() and temperatures.is_contiguous() and greedy_mask.is_contiguous()
    scores = scores_out
    if scores is None:
        scores = torch.empty((bs, gamma, k, k), device=hp.device, dtype=torch.float32)
    if resolve is not None:
        table, slots, force, temp_row, topk_row = resolve
        assert table.dtype == torch.int32 and table.stride(1) == 1 and slots.is_contiguous()
        assert force.dtype == torch.bool and force.numel() == 1
        table_stride, num_slots = table.stride(0), table.shape[1]
    else:
        table, slots, force, temp_row, topk_row = temperatures, temperatures, temperatures, 0, 0
        table_stride, num_slots = 0, 0
    _select_lattice_resolve_kernel[(n_rows,)](
        gathered,
        hp,
        pred_table,
        succ_table,
        anchor_ids,
        candidates_out,
        scores,
        temperatures,
        greedy_mask,
        table,
        slots,
        force,
        table_stride,
        num_slots,
        n_rows,
        float(multiplier),
        1.0 if softcap is None else float(softcap),
        anchor_ids.stride(0),
        gamma,
        k,
        tp,
        r,
        softcap is not None,
        resolve is not None,
        temp_row,
        topk_row,
        num_warps=1,
    )
    walk = _walk_preload_kernel if preload else _selector_walk_kernel
    walk[(bs,)](
        scores,
        candidates_out,
        uniforms,
        temperatures,
        greedy_mask,
        tokens_out,
        q_out,
        slots=gamma,
        top_k=k,
        num_warps=1,
    )
    return scores
