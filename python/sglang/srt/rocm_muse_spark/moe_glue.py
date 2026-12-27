"""gfx1250 A8W4 MoE glue at decode / verify widths (Muse Spark, aiter's grouped TDM MoE): fewer, wider launches around
the two expert GEMMs, the same arithmetic.

aiter's small-batch route (``fused_route_psum_remap``, one workgroup) and its input quant / routed-MX scatter run as
separate launches, plus the rank-local expert ids before them (or the routing-word unpack of a verify-SP gather).
Each is latency-bound at 8-256 rows. Here one launch does all of it: every program re-derives the per-expert counts
and tile-aligned starts of all routes in registers (at most 2048 routes), places its own routes, and quantizes (BF16
input, aiter's MX round-up FP8 rule) or copies (verify-SP packed MXFP8 rows) its rows' K chunk into every grouped
row its local routes map to, in the GEMM's preshuffled e8m0 order.

Rows within an expert are placed in route order (aiter's route kernel places them in atomic order). The GEMM rows
are independent and the finalize reads each route's row through ``topids_to_rows``, so the MoE output is the same.

The finalize (per-expert RMSNorm with input scale, route-weighted sum) issues all eight slots' loads up front instead
of one dependent chain per slot; each slot's arithmetic and its reduction are unchanged.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from sglang.srt.rocm_muse_spark.mxfp4_moe import _mx_ru_quant

DROPPED_ROUTE_ROW = -1  # aiter moe_route_maps.DROPPED_ROUTE_ROW
MAX_ROUTES = 2048  # aiter grouped_moe_gfx1250._FUSED_ROUTE_PSUM_MAX_NUMEL
TOPK = 8


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


# Launch shape of the routing launch (rows per program, K columns per program, warps): 2 / 1024 / 4 was the best or
# within noise of it at 8-256 rows on MI455X (1-8 rows, 256-4096 columns, 2-8 warps tried); env overrides for tuning.
_BT = _env_int("SGLANG_ROCM_MUSE_MOE_GLUE_BT", 0)
_KC = _env_int("SGLANG_ROCM_MUSE_MOE_GLUE_KC", 0)
_WARPS = _env_int("SGLANG_ROCM_MUSE_MOE_GLUE_WARPS", 0)
# Finalize: all slots' expert rows loaded up front (1) or each inside its slot step (0).
_FIN_HOIST_Y = os.environ.get("SGLANG_ROCM_MUSE_MOE_GLUE_FIN_HOIST_Y", "1") == "1"


def _launch_shape(tokens: int, k: int):
    bt = _BT or 2
    kc = min(_KC or 1024, k)
    warps = _WARPS or 4
    return bt, kc, warps


@triton.jit
def _glue_place(
    gid_all, live_all, gid_own, live_own, first, local_start,
    E: tl.constexpr, ALIGN: tl.constexpr, BN: tl.constexpr, R: tl.constexpr,
):  # fmt: skip
    """Grouped rows of this program's routes (route order within an expert), plus every expert's count and
    tile-aligned start. ``gid_all`` [BN]: all routes' global ids (``live_all`` marks real routes); ``gid_own`` [R]:
    this program's routes, starting at route ``first``."""
    e_all = gid_all - local_start
    v_all = live_all & (e_all >= 0) & (e_all < E)
    e_all = tl.where(v_all, e_all, 0)
    r_all = tl.arange(0, BN)
    cnt = tl.histogram(e_all, E, mask=v_all)
    before = tl.histogram(e_all, E, mask=v_all & (r_all < first))
    acnt = (cnt + (ALIGN - 1)) // ALIGN * ALIGN
    starts = tl.cumsum(acnt, 0) - acnt
    e_own = gid_own - local_start
    v_own = live_own & (e_own >= 0) & (e_own < E)
    e_own = tl.where(v_own, e_own, -1)
    ar_e = tl.arange(0, E)
    base = tl.sum(
        tl.where(e_own[:, None] == ar_e[None, :], (starts + before)[None, :], 0), axis=1
    )
    ri = tl.arange(0, R)
    same = (e_own[:, None] == e_own[None, :]) & (ri[None, :] < ri[:, None]) & v_own[None, :]
    rank = tl.sum(same.to(tl.int32), axis=1)
    d = tl.where(v_own, base + rank, -1)  # DROPPED_ROUTE_ROW
    return d, cnt, starts


@triton.jit
def _glue_store_rows(
    OUTP, OUTS, d, words, dws, pid_k,
    K: tl.constexpr, KC: tl.constexpr, BT: tl.constexpr, TOPK_: tl.constexpr, WMMA_REP: tl.constexpr,
):  # fmt: skip
    # payload words [BT, KC / 4] and e8m0 dwords [BT, KC / 128] of BT rows into each grouped row d [BT * TOPK]
    # (aiter's layout: payload row-major K bytes per row; e8m0 dword g of row d at
    # (d // (WMMA_REP * 16)) * (K / 128) * WMMA_REP * 16 + g * WMMA_REP * 16 + d % (WMMA_REP * 16))
    rpt: tl.constexpr = WMMA_REP * 16
    c = tl.arange(0, KC // 4)
    g = pid_k * (KC // 128) + tl.arange(0, KC // 128)
    d2 = tl.reshape(d, (BT, TOPK_))
    slot = tl.arange(0, TOPK_)
    for s in tl.static_range(TOPK_):
        ds = tl.sum(tl.where(slot[None, :] == s, d2, 0), axis=1).to(tl.int64)
        ok = ds >= 0
        tl.store(
            OUTP + ds[:, None] * (K // 4) + pid_k * (KC // 4) + c[None, :],
            words,
            mask=ok[:, None],
        )
        sbase = (ds // rpt) * ((K // 128) * rpt) + ds % rpt
        tl.store(OUTS + sbase[:, None] + g[None, :] * rpt, dws, mask=ok[:, None])


@triton.jit
def _moe_glue_route_quant_kernel(
    X, IDS, T2R, PSUM, CNT, OUTP, OUTS, tokens, local_start,
    K: tl.constexpr, TOPK_: tl.constexpr, E: tl.constexpr, ALIGN: tl.constexpr, WMMA_REP: tl.constexpr,
    BN: tl.constexpr, BT: tl.constexpr, KC: tl.constexpr,
):  # fmt: skip
    """BF16 expert input: local routing + MX round-up FP8 quant + scatter into the grouped rows."""
    pid_t = tl.program_id(0)
    pid_k = tl.program_id(1)
    R: tl.constexpr = BT * TOPK_
    t = pid_t * BT + tl.arange(0, BT)
    tmask = t < tokens
    kk = pid_k * KC + tl.arange(0, KC)
    x = tl.load(
        X + t.to(tl.int64)[:, None] * K + kk[None, :], mask=tmask[:, None], other=0.0
    ).to(tl.float32)
    n = tokens * TOPK_
    r = tl.arange(0, BN)
    gid_all = tl.load(IDS + r, mask=r < n, other=-1)
    first = pid_t * R
    q = first + tl.arange(0, R)
    gid_own = tl.load(IDS + q, mask=q < n, other=-1)
    d, cnt, starts = _glue_place(
        gid_all, r < n, gid_own, q < n, first, local_start, E, ALIGN, BN, R
    )
    if pid_k == 0:
        tl.store(T2R + q, d, mask=q < n)
        if pid_t == 0:
            ae = tl.arange(0, E)
            tl.store(PSUM + ae, starts + cnt)
            tl.store(CNT + ae, cnt)
    xq, e8 = _mx_ru_quant(tl.reshape(x, (BT * KC // 32, 32)))
    qb = tl.reshape(xq.to(tl.uint8, bitcast=True).to(tl.int32), (BT, KC // 4, 4))
    words = tl.sum(qb << (tl.arange(0, 4) * 8)[None, None, :], axis=2)
    eb = tl.reshape(e8, (BT, KC // 128, 4))
    dws = tl.sum(eb << (tl.arange(0, 4) * 8)[None, None, :], axis=2)
    _glue_store_rows(OUTP, OUTS, d, words, dws, pid_k, K, KC, BT, TOPK_, WMMA_REP)


@triton.jit
def _glue_side_words(SRC, live):
    # 32-bit words from their 0x01XX halves at SRC, SRC + 1 (sequence_parallel._side_words)
    lo = tl.load(SRC, mask=live, other=0)
    hi = tl.load(SRC + 1, mask=live, other=0)
    return (
        (lo & 0xFF)
        | (((lo >> 16) & 0xFF) << 8)
        | ((hi & 0xFF) << 16)
        | (((hi >> 16) & 0xFF) << 24)
    )


@triton.jit
def _moe_glue_route_scatter_mx_kernel(
    PACKED, IDS, SC, COUNT, T2R, PSUM, CNT, OUTP, OUTS, tokens, local_start,
    K: tl.constexpr, IDW: tl.constexpr, SCW: tl.constexpr, TOPK_: tl.constexpr, E: tl.constexpr,
    ALIGN: tl.constexpr, WMMA_REP: tl.constexpr, BN: tl.constexpr, BT: tl.constexpr, KC: tl.constexpr,
    HAS_COUNT: tl.constexpr,
):  # fmt: skip
    """Verify-SP gathered rows (sequence_parallel.sp_gather_routed_mx(mx=True) layout): routing-word unpack (ids,
    scores, expert-load count) + local routing + copy of the MXFP8 payload / e8m0 into the grouped rows."""
    pid_t = tl.program_id(0)
    pid_k = tl.program_id(1)
    R: tl.constexpr = BT * TOPK_
    width: tl.constexpr = K // 4 + K // 64 + 2 * IDW + 2 * SCW
    t = pid_t * BT + tl.arange(0, BT)
    tmask = t < tokens
    src = PACKED + t.to(tl.int64)[:, None] * width
    c = tl.arange(0, KC // 4)
    words = tl.load(src + pid_k * (KC // 4) + c[None, :], mask=tmask[:, None], other=0)
    g = pid_k * (KC // 128) + tl.arange(0, KC // 128)
    lo = tl.load(src + K // 4 + 2 * g[None, :], mask=tmask[:, None], other=0)
    hi = tl.load(src + K // 4 + 2 * g[None, :] + 1, mask=tmask[:, None], other=0)
    dws = (
        (lo & 0xFF)
        | (((lo >> 16) & 0xFF) << 8)
        | ((hi & 0xFF) << 16)
        | (((hi >> 16) & 0xFF) << 24)
    )
    n = tokens * TOPK_
    r = tl.arange(0, BN)
    gid_all = _glue_side_words(
        PACKED + (r // TOPK_).to(tl.int64) * width + K // 4 + K // 64 + 2 * (r % TOPK_),
        r < n,
    )
    first = pid_t * R
    q = first + tl.arange(0, R)
    qsrc = PACKED + (q // TOPK_).to(tl.int64) * width + K // 4 + K // 64
    gid_own = _glue_side_words(qsrc + 2 * (q % TOPK_), q < n)
    d, cnt, starts = _glue_place(
        gid_all, r < n, gid_own, q < n, first, local_start, E, ALIGN, BN, R
    )
    if pid_k == 0:
        tl.store(T2R + q, d, mask=q < n)
        tl.store(IDS + q, gid_own, mask=q < n)
        tl.store(SC + q, _glue_side_words(qsrc + 2 * IDW + 2 * (q % TOPK_), q < n), mask=q < n)
        if HAS_COUNT:
            tl.atomic_add(COUNT + gid_own, 1, mask=q < n, sem="relaxed")
        if pid_t == 0:
            ae = tl.arange(0, E)
            tl.store(PSUM + ae, starts + cnt)
            tl.store(CNT + ae, cnt)
    _glue_store_rows(OUTP, OUTS, d, words, dws, pid_k, K, KC, BT, TOPK_, WMMA_REP)


def route_quant_scatter(x, ids32, local_start, num_local, max_m, align_m, wmma_rep, t2r, psum, masked_m):
    """aiter's grouped FP8 GEMM-1 input (payload uint8 [1, max_m, K], preshuffled e8m0 [1, max_m / wmma_rep,
    K / 32 * wmma_rep]) from BF16 rows ``x`` [T, K] and their global top-8 ids, with the routing aiter's
    ``fused_route_psum_remap`` would produce for the rank-local ids: ``t2r`` [T * 8] grouped row per route (-1 not
    here), ``psum`` [E] each expert's end row, ``masked_m`` [E] its route count."""
    tokens, k = x.shape[-2], x.shape[-1]
    payload = torch.empty((1, max_m, k), dtype=torch.uint8, device=x.device)
    scale = torch.empty((1, max_m // wmma_rep, k // 32 * wmma_rep), dtype=torch.uint8, device=x.device)
    bt, kc, warps = _launch_shape(tokens, k)
    assert k % kc == 0 and kc % 128 == 0 and ids32.shape[-1] == TOPK
    _moe_glue_route_quant_kernel[(triton.cdiv(tokens, bt), k // kc)](
        x, ids32, t2r, psum, masked_m, payload.view(torch.int32), scale.view(torch.int32), tokens, local_start,
        k, TOPK, num_local, align_m, wmma_rep, max(triton.next_power_of_2(tokens * TOPK), 16), bt, kc,
        num_warps=warps,
    )  # fmt: skip
    return payload, scale


def route_scatter_mx(
    packed, idw, scw, ids32, scores32, count, local_start, num_local, max_m, align_m, wmma_rep, k, t2r, psum, masked_m
):  # fmt: skip
    """``route_quant_scatter`` for verify-SP gathered rows (int32 [T, width], ``sp_gather_routed_mx(mx=True)``):
    also writes the rows' global ids / scores (``ids32``, ``scores32`` [T, 8]) and adds their routes to ``count``
    (int32 per global expert, or None), as ``sp_gather_routed_mx``'s routing unpack does."""
    tokens = packed.shape[0]
    payload = torch.empty((1, max_m, k), dtype=torch.uint8, device=packed.device)
    scale = torch.empty((1, max_m // wmma_rep, k // 32 * wmma_rep), dtype=torch.uint8, device=packed.device)
    bt, kc, warps = _launch_shape(tokens, k)
    assert k % kc == 0 and kc % 128 == 0 and idw == TOPK and scw == TOPK
    _moe_glue_route_scatter_mx_kernel[(triton.cdiv(tokens, bt), k // kc)](
        packed, ids32, scores32.view(torch.int32), ids32 if count is None else count, t2r, psum, masked_m,
        payload.view(torch.int32), scale.view(torch.int32), tokens, local_start, k, idw, scw, TOPK, num_local,
        align_m, wmma_rep, max(triton.next_power_of_2(tokens * TOPK), 16), bt, kc, count is not None,
        num_warps=warps,
    )  # fmt: skip
    return payload, scale


@triton.jit
def _fin_route(rows_ptr, ids_ptr, scores_ptr, m, s: tl.constexpr, local_start, num_local, TOP_K: tl.constexpr):
    e = tl.load(ids_ptr + m * TOP_K + s)
    row = tl.load(rows_ptr + m * TOP_K + s).to(tl.int64)
    sc = tl.load(scores_ptr + m * TOP_K + s).to(tl.float32)
    loc = (e >= local_start) & (e < local_start + num_local) & (row >= 0)
    return loc, tl.where(loc, row, 0), sc


@triton.jit
def _fin_row(y_ptr, loc, row, offs, mask, stride_y, HOIST_Y: tl.constexpr):
    if HOIST_Y:
        yv = tl.load(y_ptr + row * stride_y + offs, mask=mask & loc, other=0.0)
    else:
        yv = offs  # unused: the slot step loads the row itself
    return yv


@triton.jit
def _fin_acc(acc, loc, row, sc, yv, y_ptr, stride_y, offs, mask, scale, H, eps, HOIST_Y: tl.constexpr):
    # mxfp4_moe._finalize_rows_kernel's slot step, unchanged
    if loc:
        if HOIST_Y:
            yf = yv.to(tl.float32)
        else:
            yf = tl.load(y_ptr + row * stride_y + offs, mask=mask, other=0.0).to(tl.float32)
        yf = (yf * scale).to(tl.bfloat16).to(tl.float32)
        inv = 1.0 / tl.sqrt(tl.sum(yf * yf, axis=0) / H + eps)
        acc += (sc * inv) * yf
    return acc


@triton.jit
def _moe_glue_finalize_kernel(
    y_ptr, rows_ptr, w_ptr, scores_ptr, ids_ptr, out_ptr, H, stride_y, local_start, num_local, eps, gain,
    slots_ptr, phase_stride, counter_ptr, shard_rows,
    TOP_K: tl.constexpr, BLOCK_H: tl.constexpr, PUSH: tl.constexpr, HOIST_Y: tl.constexpr,
):  # fmt: skip
    """mxfp4_moe._finalize_rows_kernel (top-8) with every slot's id / row / score (and expert row) loaded before the
    first slot's reduction: one memory round trip instead of a dependent chain per slot."""
    m = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    l0, r0, s0 = _fin_route(rows_ptr, ids_ptr, scores_ptr, m, 0, local_start, num_local, TOP_K)
    l1, r1, s1 = _fin_route(rows_ptr, ids_ptr, scores_ptr, m, 1, local_start, num_local, TOP_K)
    l2, r2, s2 = _fin_route(rows_ptr, ids_ptr, scores_ptr, m, 2, local_start, num_local, TOP_K)
    l3, r3, s3 = _fin_route(rows_ptr, ids_ptr, scores_ptr, m, 3, local_start, num_local, TOP_K)
    l4, r4, s4 = _fin_route(rows_ptr, ids_ptr, scores_ptr, m, 4, local_start, num_local, TOP_K)
    l5, r5, s5 = _fin_route(rows_ptr, ids_ptr, scores_ptr, m, 5, local_start, num_local, TOP_K)
    l6, r6, s6 = _fin_route(rows_ptr, ids_ptr, scores_ptr, m, 6, local_start, num_local, TOP_K)
    l7, r7, s7 = _fin_route(rows_ptr, ids_ptr, scores_ptr, m, 7, local_start, num_local, TOP_K)
    y0 = _fin_row(y_ptr, l0, r0, offs, mask, stride_y, HOIST_Y)
    y1 = _fin_row(y_ptr, l1, r1, offs, mask, stride_y, HOIST_Y)
    y2 = _fin_row(y_ptr, l2, r2, offs, mask, stride_y, HOIST_Y)
    y3 = _fin_row(y_ptr, l3, r3, offs, mask, stride_y, HOIST_Y)
    y4 = _fin_row(y_ptr, l4, r4, offs, mask, stride_y, HOIST_Y)
    y5 = _fin_row(y_ptr, l5, r5, offs, mask, stride_y, HOIST_Y)
    y6 = _fin_row(y_ptr, l6, r6, offs, mask, stride_y, HOIST_Y)
    y7 = _fin_row(y_ptr, l7, r7, offs, mask, stride_y, HOIST_Y)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0)
    scale = (w.to(tl.float32) + gain).to(w_ptr.dtype.element_ty).to(tl.float32)
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc = _fin_acc(acc, l0, r0, s0, y0, y_ptr, stride_y, offs, mask, scale, H, eps, HOIST_Y)
    acc = _fin_acc(acc, l1, r1, s1, y1, y_ptr, stride_y, offs, mask, scale, H, eps, HOIST_Y)
    acc = _fin_acc(acc, l2, r2, s2, y2, y_ptr, stride_y, offs, mask, scale, H, eps, HOIST_Y)
    acc = _fin_acc(acc, l3, r3, s3, y3, y_ptr, stride_y, offs, mask, scale, H, eps, HOIST_Y)
    acc = _fin_acc(acc, l4, r4, s4, y4, y_ptr, stride_y, offs, mask, scale, H, eps, HOIST_Y)
    acc = _fin_acc(acc, l5, r5, s5, y5, y_ptr, stride_y, offs, mask, scale, H, eps, HOIST_Y)
    acc = _fin_acc(acc, l6, r6, s6, y6, y_ptr, stride_y, offs, mask, scale, H, eps, HOIST_Y)
    acc = _fin_acc(acc, l7, r7, s7, y7, y_ptr, stride_y, offs, mask, scale, H, eps, HOIST_Y)
    if PUSH:
        # as mxfp4_moe._finalize_rows_kernel: Lamport payload into slot (owner, this rank) of the current phase
        owner = m // shard_rows
        phase = (tl.load(counter_ptr) >> 32) & 1
        base = (
            tl.load(slots_ptr + owner)
            + phase * phase_stride
            + (m - owner * shard_rows).to(tl.int64) * H * 2
        )
        v = tl.reshape(
            acc.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF,
            (BLOCK_H // 2, 2),
        )
        lo, hi = tl.split(v)
        word = lo | (hi << 16)
        word = tl.where(word == 0, 0x8000, word)
        half = tl.arange(0, BLOCK_H // 2)
        tl.store(base.to(tl.pointer_type(tl.int32)) + half, word, mask=half < H // 2)
    else:
        tl.store(out_ptr + m * H + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


def finalize_rows(y, rows, out, scores, ids, norm_weight, local_start, num_local, eps, gain, push=None):
    """mxfp4_moe._finalize_rows for top-8 routes (same arguments, same results)."""
    m, topk = ids.shape
    h = y.shape[-1]
    y = y.reshape(-1, h)
    assert topk == TOPK
    if push is not None:
        slots, phase_stride, counter, shard_rows = push
    else:
        slots, phase_stride, counter, shard_rows = out, 0, out, 1
    _moe_glue_finalize_kernel[(m,)](
        y, rows, norm_weight, scores, ids, out, h, y.stride(0), local_start, num_local, eps, float(gain),
        slots, phase_stride, counter, shard_rows, TOP_K=topk, BLOCK_H=triton.next_power_of_2(h),
        PUSH=push is not None, HOIST_Y=_FIN_HOIST_Y, num_warps=4,
    )  # fmt: skip
