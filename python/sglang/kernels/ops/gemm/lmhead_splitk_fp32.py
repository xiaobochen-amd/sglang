"""FP32-output LM head for small M on gfx1250: logits[M, N] = X_bf16 @ W_bf16.T with FP32 accumulate.

hipBLASLt picks a large-tile kernel for the Muse TP8 head (M <= 128, N 25256, K 8192, out_dtype fp32) that is
far from bandwidth-bound at decode widths. This split-K Triton GEMM masks N (25256 has no power-of-two tile), writes FP32 partials and
sums them in a fixed order; it differs from the hipBLASLt FP32 output only in the K summation order.
"""

import os

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

# SGLANG_MUSE_LMHEAD_NCFG: the TP8 shard's per-N config (_TP8_N_CONFIGS) for lmhead_fp32, lmhead_proj and
# lmhead_fp32_argmax's head. SGLANG_MUSE_LMHEAD_ARGMAX_SUB: lmhead_fp32_argmax's partials per 16-column group of the
# WMMA tile instead of per column tile, at the configs in ARGMAX_SUB_CONFIGS; the logits and the reduced (max, argmax)
# are the same bits. Both off: every launch as before.
_NCFG = os.environ.get("SGLANG_MUSE_LMHEAD_NCFG", "0") == "1"
_ARGMAX_SUB = os.environ.get("SGLANG_MUSE_LMHEAD_ARGMAX_SUB", "0") == "1"

from sglang.kernels.ops.gemm.tp4_flydsl_launches_gfx1250 import head_launch


@triton.jit
def _lmhead_partial(
    X,
    W,
    P,
    M,
    N,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SK: tl.constexpr,
):
    pn, pm, pk = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    m = pm * BM + tl.arange(0, BM)
    n = pn * BN + tl.arange(0, BN)
    k = pk * (K // SK) + tl.arange(0, BK)
    ap = X + m[:, None] * K + k[None, :]
    bp = W + n[None, :] * K + k[:, None]
    acc = tl.zeros((BM, BN), tl.float32)
    for _ in range(K // SK // BK):
        a = tl.load(ap, m[:, None] < M, other=0)
        b = tl.load(bp, n[None, :] < N, other=0.0, cache_modifier=".cg")
        acc = tl.dot(a, b, acc)
        ap += BK
        bp += BK
    tl.store(
        P + pk * M * N + m[:, None] * N + n[None, :],
        acc,
        (m[:, None] < M) & (n[None, :] < N),
    )


@triton.jit
def _lmhead_argmax(
    X,
    W,
    Y,
    PV,
    PI,
    M,
    N,
    NT,
    valid_width,
    scale,
    softcap,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    SUB: tl.constexpr = 0,
):
    # _lmhead_partial at SK = 1 (same loads, dots and order), then in the epilogue: the logit scale (the
    # ``logits.mul_(scale)`` that follows the head), the store, and softcap_row_argmax's partial step on the
    # stored values: per row, the softcapped max of this column tile and its lowest column -> PV / PI [M, NT].
    # SUB > 0: per row and SUB-column group of the tile instead -> PV / PI [M, NT * (BN // SUB)]. A max across the
    # whole tile costs ~5 us at 8 rows on gfx1250 (the cross-warp step); 16-column groups stay inside one warp.
    pn, pm = tl.program_id(0), tl.program_id(1)
    m = pm * BM + tl.arange(0, BM)
    n = pn * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    ap = X + m[:, None] * K + k[None, :]
    bp = W + n[None, :] * K + k[:, None]
    acc = tl.zeros((BM, BN), tl.float32)
    for _ in range(K // BK):
        a = tl.load(ap, m[:, None] < M, other=0)
        b = tl.load(bp, n[None, :] < N, other=0.0, cache_modifier=".cg")
        acc = tl.dot(a, b, acc)
        ap += BK
        bp += BK
    if HAS_SCALE:
        acc = acc * scale
    tl.store(
        Y + m[:, None] * N + n[None, :],
        acc,
        (m[:, None] < M) & (n[None, :] < N),
    )
    x = acc / softcap
    x = libdevice.tanh(x)
    x = x * softcap
    x = tl.where((n < valid_width)[None, :], x, -float("inf"))
    if SUB == 0:
        top = tl.max(x, axis=1)
        idx = tl.min(tl.where(x == top[:, None], n[None, :], 0x7FFFFFFF), axis=1)
        tl.store(PV + m * NT + pn, top, mask=m < M)
        tl.store(PI + m * NT + pn, idx, mask=m < M)
    else:
        G: tl.constexpr = BN // SUB
        x3 = tl.reshape(x, (BM, G, SUB))
        n3 = tl.reshape(tl.broadcast_to(n[None, :], (BM, BN)), (BM, G, SUB))
        top3 = tl.max(x3, axis=2)
        idx3 = tl.min(tl.where(x3 == top3[:, :, None], n3, 0x7FFFFFFF), axis=2)
        o = m[:, None] * (NT * G) + pn * G + tl.arange(0, G)[None, :]
        tl.store(PV + o, top3, mask=(m < M)[:, None])
        tl.store(PI + o, idx3, mask=(m < M)[:, None])


@triton.jit
def _lmhead_sum(P, Y, MN, SK: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < MN
    acc = tl.zeros((BLOCK,), tl.float32)
    for s in tl.static_range(SK):
        acc += tl.load(P + s * MN + i, mask=mask, other=0.0)
    tl.store(Y + i, acc, mask=mask)


# (BM-bucket) -> (BN, BK, SK, warps, stages); tuned on gfx1250 at the TP8 head shape.
CONFIGS = {
    16: (64, 128, 1, 4, 3),
    32: (64, 64, 1, 4, 3),
    64: (64, 128, 1, 4, 3),
    128: (64, 128, 1, 4, 3, 128),
}
# Per-N overrides of CONFIGS. TP4 head shard [50512, 8192] (target lm_head, FP32 out, and the DFlash candidate
# logits, BF16 out) at 17-64 rows: 128-column tiles with the row tile set to the bucket. Still SK 1, so the K order
# and the output are bitwise those of CONFIGS.
N_CONFIGS = {
    50512: {
        32: (128, 128, 1, 4, 3, 32),
        64: (128, 128, 1, 4, 3, 64),
    },
}
# SGLANG_MUSE_LMHEAD_NCFG: TP8 shard [25256, 8192] at <= 16 rows, BN 64 BK 128 w4 at 6 stages instead of 3. Still SK 1
# and BK 128, so the K order and every output are bitwise CONFIGS'. FFD L1b (MI455X, graph wall, 12-24): lmhead_fp32
# 36.64 -> 26.84 us at 8 rows, 37.46 -> 28.92 at 16; lmhead_proj 38.33 -> 29.90 / 39.91 -> 33.77.
_TP8_N_CONFIGS = {25256: {16: (64, 128, 1, 4, 6)}}
if _NCFG:
    N_CONFIGS.update(_TP8_N_CONFIGS)
# lmhead_fp32_argmax with SGLANG_MUSE_LMHEAD_ARGMAX_SUB: (N) -> {BM-bucket: (BN, BK, warps, stages, SUB)}. Measured on
# gfx1250 (MI455X), head + final reduce (graph replay). TP4 shard [50512, 8192]: 53.2 vs 54.8 us at 8 rows, 55.0 vs
# 57.1 at 16. TP8 shard [25256, 8192] (FFD L1b): 30.89 vs 40.65 at 8 rows, 32.78 vs 42.14 at 16; bitwise.
ARGMAX_SUB_CONFIGS = {
    50512: {16: (128, 128, 4, 3, 16)},
    25256: {16: (64, 128, 4, 6, 16)},
}
# [25256, 8192] per TP8 rank: a 128-row tile reads the weight once at 128 rows; there the head is BF16-compute-bound.
MAX_M = 128
# 129..512 rows (wide verify), FP32 out: aiter's FlyDSL gfx1250 a16w16 GEMM. For [25256, 8192] per TP8 rank it is
# far faster than hipBLASLt's FP32-out pick at 256 / 496 rows; the split-K Triton head is slower there. 272-column
# tiles cover a row tile in one wave of workgroups.
WIDE_MAX_M = 512
_WIDE_CONFIG = dict(
    tile_m=256,
    tile_n=272,
    tile_k=32,
    m_warp=4,
    n_warp=1,
    num_buffers=4,
    variant="bandwidth_bound",
)
# 65..128 rows without an explicit launch: the same FlyDSL GEMM with 128 x 192 tiles beats the split-K Triton head.
_MID_CONFIG = dict(
    tile_m=128,
    tile_n=192,
    tile_k=64,
    m_warp=1,
    n_warp=4,
    num_buffers=3,
    variant="compute_bound",
)
# FlyDSL launches by row range for the TP4 head [50512, 8192] per rank (vocab 202048 / 4) above MAX_M rows: the FP32
# target head and the BF16 DFlash candidate head (which otherwise falls back to hipBLASLt there). One row tile covers
# the verify width in each range, so the weight is read once (the 256 x 272 launch above, tuned for TP8, reads it
# twice past 256 rows). MI455X, CUDA-graph timed with rotating weights (opt/bench_lmhead_rows.py), target head vs that
# launch / candidate head vs hipBLASLt: 144..160 rows 106-108 vs 154 / 102-104 vs 145-158 us, 176..192 127-131 vs
# 158-161 / 123-127 vs 159-165, 208..256 152-160 vs 165-182 / 142-148 vs 176-221, 320 180 vs 328 / 179 vs 205,
# 352..384 (target only) 246-253 vs 327-336. (N, K) -> {out dtype: ((first row, last row, launch), ...)}.
_TILE_160 = dict(
    tile_m=160,
    tile_n=256,
    tile_k=64,
    m_warp=2,
    n_warp=4,
    num_buffers=3,
    variant="bandwidth_bound",
)
_TILE_192 = dict(
    tile_m=192,
    tile_n=256,
    tile_k=32,
    m_warp=2,
    n_warp=4,
    num_buffers=4,
    variant="bandwidth_bound",
)
_TILE_256 = dict(
    tile_m=256,
    tile_n=256,
    tile_k=64,
    m_warp=4,
    n_warp=1,
    num_buffers=4,
    variant="compute_bound",
)
_TILE_320 = dict(
    tile_m=320,
    tile_n=128,
    tile_k=64,
    m_warp=4,
    n_warp=2,
    num_buffers=4,
    variant="compute_bound",
)
# The BF16 candidate head on aiter's TDM GEMM (``gemm_a16w16_tdm``), whose waves take four quadrant tiles in opposite
# orders: 80.4 us at 192 rows and 122.7 at 256, vs 93.0 and 143.7 for the fastest FlyDSL launch above (12-30).
_TDM_192 = dict(
    block_m=192, block_n=256, block_k=64, m_waves=2, n_waves=4, stages=4, interleave=True
)
_TDM_256 = dict(
    block_m=128, block_n=256, block_k=128, m_waves=2, n_waves=4, stages=3, interleave=True
)
ROW_LAUNCHES = {
    (50512, 8192): {
        torch.float32: (
            (129, 160, _TILE_160),
            (161, 192, _TILE_192),
            (193, 256, _TILE_256),
            (257, 320, _TILE_320),
            (321, 384, _MID_CONFIG),
        ),
        torch.bfloat16: (
            (129, 160, _TILE_160),
            (161, 192, _TDM_192),
            (193, 256, _TDM_256),
            (257, 320, _TILE_320),
        ),
    },
}


def _row_launch(m: int, n: int, k: int, out_dtype: torch.dtype):
    for lo, hi, launch in ROW_LAUNCHES.get((n, k), {}).get(out_dtype, ()):
        if lo <= m <= hi:
            return launch
    return None


def _bm(m: int) -> int:
    return max(16, 1 << (m - 1).bit_length())


def _cfg(m: int, n: int):
    b = _bm(m)
    return N_CONFIGS.get(n, {}).get(b) or CONFIGS[b]


def applies(x: torch.Tensor, w: torch.Tensor) -> bool:
    return (
        x.dim() == 2
        and 0 < x.shape[0] <= MAX_M
        and x.dtype == w.dtype == torch.bfloat16
        and x.is_contiguous()
        and w.stride(1) == 1
        and w.stride(0) == w.shape[1]
        and x.shape[1] == w.shape[1]
        and _bm(x.shape[0]) in CONFIGS
        and w.shape[1] % (_cfg(x.shape[0], w.shape[0])[1] * _cfg(x.shape[0], w.shape[0])[2])
        == 0
    )


def wide_applies(x: torch.Tensor, w: torch.Tensor) -> bool:
    """Rows above ``MAX_M`` that ``lmhead_fp32`` serves with an FP32 output (BF16 operands only)."""
    return (
        x.dim() == 2
        and MAX_M < x.shape[0] <= WIDE_MAX_M
        and x.dtype == w.dtype == torch.bfloat16
        and x.is_contiguous()
        and w.stride(1) == 1
        and x.shape[1] == w.shape[1]
    )


def row_launch_applies(x: torch.Tensor, w: torch.Tensor, out_dtype: torch.dtype) -> bool:
    """Rows above ``MAX_M`` with a row-range launch (``ROW_LAUNCHES``) for this weight shape and output dtype."""
    return wide_applies(x, w) and _row_launch(x.shape[0], *w.shape, out_dtype) is not None


def lmhead_fp32(
    x: torch.Tensor, w: torch.Tensor, cfg=None, out_dtype=torch.float32
) -> torch.Tensor:
    """``x @ w.T`` with FP32 accumulate, stored as ``out_dtype`` (FP32 for the head, BF16 for the DFlash candidates)."""
    m, k = x.shape
    n = w.shape[0]
    # Above MAX_M rows the BF16 candidate head keeps ROW_LAUNCHES: these launches were checked there for FP32 only.
    own = cfg is None and (m <= MAX_M or out_dtype == torch.float32)
    launch = head_launch(m, n, k) if own else None
    if launch is not None:
        from aiter.ops.flydsl.gemm_a16w16_gfx1250 import gemm_a16w16

        return gemm_a16w16(x, w, dtype=out_dtype, **launch)
    if m > MAX_M:
        from aiter.ops.flydsl.gemm_a16w16_gfx1250 import gemm_a16w16

        launch = _row_launch(m, n, k, out_dtype)
        if launch is not None and "block_m" in launch:
            from aiter.ops.flydsl.gemm_a16w16_tdm import gemm_a16w16_tdm

            return gemm_a16w16_tdm(x, w.t(), **launch)
        if launch is not None:
            return gemm_a16w16(x, w, dtype=out_dtype, **launch)
        assert out_dtype == torch.float32 and wide_applies(x, w)
        return gemm_a16w16(x, w, dtype=torch.float32, **_WIDE_CONFIG)
    if cfg is None and m > 64:
        from aiter.ops.flydsl.gemm_a16w16_gfx1250 import gemm_a16w16

        return gemm_a16w16(x, w, dtype=out_dtype, **_MID_CONFIG)
    cfg = cfg or _cfg(m, n)
    bn, bk, sk, warps, stages = cfg[:5]
    # Row tile: optional 6th entry; 64 by default (larger M then re-reads the weight once per 64-row tile).
    bm = cfg[5] if len(cfg) > 5 else min(_bm(m), 64)
    if sk == 1:
        y = torch.empty((m, n), device=x.device, dtype=out_dtype)
        _lmhead_partial[(triton.cdiv(n, bn), triton.cdiv(m, bm), 1)](
            x, w, y, m, n, k, bm, bn, bk, 1, num_warps=warps, num_stages=stages
        )
        return y
    p = torch.empty((sk, m, n), device=x.device, dtype=torch.float32)
    _lmhead_partial[(triton.cdiv(n, bn), triton.cdiv(m, bm), sk)](
        x, w, p, m, n, k, bm, bn, bk, sk, num_warps=warps, num_stages=stages
    )
    y = torch.empty((m, n), device=x.device, dtype=out_dtype)
    _lmhead_sum[(triton.cdiv(m * n, 1024),)](p, y, m * n, sk, 1024, num_warps=4)
    return y


def argmax_applies(x: torch.Tensor, w: torch.Tensor) -> bool:
    """Rows ``lmhead_fp32`` serves with the split-K Triton head at SK = 1, where ``lmhead_fp32_argmax`` applies."""
    return applies(x, w) and x.shape[0] <= 64 and CONFIGS[_bm(x.shape[0])][2] == 1


def lmhead_fp32_argmax(
    x: torch.Tensor,
    w: torch.Tensor,
    *,
    scale,
    softcap: float,
    valid_width: int,
):
    """``lmhead_fp32(x, w)`` with ``logits.mul_(scale)`` (None: unscaled) and softcap_row_argmax's partial step
    folded into its epilogue. Returns ``(logits, part_val, part_idx)``: the FP32 logits bit for bit those of the
    head and the scale, and per row and column group the softcapped max and its lowest column (fp32 / int32
    ``[m, groups]``, columns at and past ``valid_width`` excluded); ``softcap_row_argmax_final_tiles`` reduces
    them to softcap_row_argmax's ``(max, first argmax + col_offset)``. Groups: the 64-column tiles, or with
    SGLANG_MUSE_LMHEAD_ARGMAX_SUB at an ``ARGMAX_SUB_CONFIGS`` shape SUB-column groups of the BN-column tiles."""
    assert argmax_applies(x, w) and softcap
    m, k = x.shape
    n = w.shape[0]
    # (the TP4 N_CONFIGS do not apply to this head; with SGLANG_MUSE_LMHEAD_NCFG the TP8 one does)
    cfg = (_TP8_N_CONFIGS.get(n, {}).get(_bm(m)) if _NCFG else None) or CONFIGS[_bm(m)]
    bn, bk, _, warps, stages = cfg[:5]
    sub = 0
    if _ARGMAX_SUB and _bm(m) in ARGMAX_SUB_CONFIGS.get(n, {}):
        bn, bk, warps, stages, sub = ARGMAX_SUB_CONFIGS[n][_bm(m)]
    bm = min(_bm(m), 64)
    nt = triton.cdiv(n, bn)
    groups = nt * (bn // sub) if sub else nt
    y = torch.empty((m, n), device=x.device, dtype=torch.float32)
    part_val = torch.empty((m, groups), device=x.device, dtype=torch.float32)
    part_idx = torch.empty((m, groups), device=x.device, dtype=torch.int32)
    has_scale = scale is not None and scale != 1.0  # apply_logit_scale's test
    _lmhead_argmax[(nt, triton.cdiv(m, bm))](
        x,
        w,
        y,
        part_val,
        part_idx,
        m,
        n,
        nt,
        int(valid_width),
        float(scale) if has_scale else 1.0,
        float(softcap),
        k,
        bm,
        bn,
        bk,
        has_scale,
        sub,
        num_warps=warps,
        num_stages=stages,
    )
    return y, part_val, part_idx
