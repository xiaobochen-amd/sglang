"""Rank-slice GEMMs of the Muse Spark pooler / unpooler for the gfx1250 sharded projections.

Each TP rank computes only its contiguous ``N / world`` block of output columns. Exact launches keep the per-element
K order of the replicated stock launch at that row count (same K split and K-start rotation; only BN / BK / warps /
stages / FlyDSL buffering change, which moves work between programs, not the order of a column's FP32 sum), so the
slice is bitwise the stock product's columns. Fast launches split K wider where the stock order is a long serial
chain (see the launch tables).

Pooler: the joint ``[pooler; router hi; router lo]`` GEMM on the rank's columns ``[pooler rows r; router]`` (1536
of the packed 4608 x 8192 weight); the router part stays replicated so the top-8 comes from identical logits on every
rank. Unpooler: rows ``r * 2048:(r + 1) * 2048`` of ``W_unpool``. The kernels read those rows of the whole replicated
weights in place through a row map (as an MI355X TP4 split-projection kernel does), so no copy is made.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.gemm.bf16_tiled_small_m_gemm import (
    ROW_MAJOR,
    ROW_MAJOR_ROT,
    _bm,
)


@triton.jit
def _slice_gemm(
    X,
    W,
    P,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SK: tl.constexpr,
    ROT: tl.constexpr,
    BN_STOCK: tl.constexpr,
    BK_STOCK: tl.constexpr,
    SEG: tl.constexpr,
    G0,
    G1,
    LDP: tl.constexpr,
    OUT_BF16: tl.constexpr,
):
    # The stock row-major split-K product (bf16_tiled_small_m_gemm._rowmajor_partial) on a column slice, in the
    # stock per-element K order at any BK: K split SK ways at the stock boundaries; with ROT the K walk of every
    # column starts at the stock rotated tile ((stock N-block * ROT) % tiles, in stock BK tiles) and wraps, so a
    # BK-wide step loads K positions (start + i * BK + kk) mod K/SK. Each tl.dot chains its 32-wide K steps into
    # the accumulator in order, so the per-element FP32 sum is the stock one. Local columns [0, SEG) are global
    # columns G0 + c, [SEG, N) are G1 + c - SEG (pooler slice + router rows of the packed joint weight); the global
    # column is also the weight row, so W is the whole (replicated) weight and no slice copy is made (the row map of
    # an MI355X TP4 split-projection kernel's). P: [SK, M, LDP] FP32 partials, or [M, LDP] BF16 when
    # OUT_BF16 (SK 1).
    pn, pk = tl.program_id(0), tl.program_id(1)
    KPS: tl.constexpr = K // SK
    m = tl.arange(0, BM)
    kk = tl.arange(0, BK)
    n = pn * BN + tl.arange(0, BN)
    wrow = tl.where(n < SEG, G0 + n, G1 + n - SEG).to(tl.int64)
    acc = tl.zeros((BM, BN), tl.float32)
    if ROT > 0:
        KT: tl.constexpr = KPS // BK_STOCK
        c0 = pn * BN
        g0 = tl.where(c0 < SEG, G0 + c0, G1 + c0 - SEG)
        start = (((g0 // BN_STOCK) * ROT) % KT) * BK_STOCK
        for i in range(KPS // BK):
            kpos = pk * KPS + (start + i * BK + kk) % KPS
            a = tl.load(X + m[:, None] * K + kpos[None, :], mask=m[:, None] < M, other=0.0)
            b = tl.load(W + wrow[None, :] * K + kpos[:, None], cache_modifier=".cg")
            acc = tl.dot(a, b, acc)
    else:
        for i in range(KPS // BK):
            kpos = pk * KPS + i * BK + kk
            a = tl.load(X + m[:, None] * K + kpos[None, :], mask=m[:, None] < M, other=0.0)
            b = tl.load(W + wrow[None, :] * K + kpos[:, None], cache_modifier=".cg")
            acc = tl.dot(a, b, acc)
    if OUT_BF16:
        tl.store(P + m[:, None] * LDP + n[None, :], acc.to(tl.bfloat16), mask=m[:, None] < M)
    else:
        tl.store(P + pk * M * LDP + m[:, None] * LDP + n[None, :], acc, mask=m[:, None] < M)


def slice_gemm(x, w, *, sk, bn, bk, warps, stages, rot=0, bn_stock=64, bk_stock=128, n=None, seg=None, g0=0, g1=0,
               out_bf16=False, out=None):  # fmt: skip
    """Launch ``_slice_gemm`` on the ``n`` output columns mapped to rows of ``w`` (column c < seg -> row g0 + c,
    else g1 + c - seg): FP32 partials ``[sk, M, n]`` or (``out_bf16``, sk 1) the BF16 ``[M, n]``."""
    m, k = x.shape
    n = w.shape[0] if n is None else n
    seg = n if seg is None else seg
    assert w.is_contiguous() and w.shape[1] == k and max(g0 + seg, g1 + n - seg) <= w.shape[0]
    assert n % bn == 0 and seg % bn == 0 and (k // sk) % bk == 0 and (not out_bf16 or sk == 1)
    if out is None:
        out = (
            torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
            if out_bf16
            else torch.empty((sk, m, n), device=x.device, dtype=torch.float32)
        )
    _slice_gemm[(n // bn, sk)](
        x, w, out, m, n, k, _bm(m), bn, bk, sk, rot, bn_stock, bk_stock, seg, g0, g1, out.stride(-2), out_bf16,
        num_warps=warps, num_stages=stages, matrix_instr_nonkdim=16,
    )  # fmt: skip
    return out


# ----------------------------------------------------------------------------------------------------------------
# per-row-count slice launches
# ----------------------------------------------------------------------------------------------------------------
POOL_N, POOL_K = 4608, 8192  # joint [pooler 4096; router high 256; router low 256] x hidden
UNPOOL_N, UNPOOL_K = 8192, 4096

# Launch per (bm, exact). "exact": the stock per-element K order (bitwise the stock columns; checked by the sharded-projection
# tests). Not exact ("fast", the default): a wider K split where the stock order is a long serial K chain that a
# quarter-width weight cannot stream fast (gfx1250 1-GPU sweeps): FP32 partials
# summed in order by the consumer; max |err| vs an FP64 product 6x below the stock launch's own (8e-7 vs 5e-6 at
# M 8). Entries: ("fly", FlyDSL launch) | ("tri", slice_gemm kwargs; sk None = the stock split / rotation).
_POOL_LAUNCH = {
    (16, True): ("fly", dict(tile_m=16, tile_n=16, tile_k=512, m_warp=1, n_warp=1, num_buffers=6)),
    (16, False): ("tri", dict(sk=16, bn=16, bk=256, warps=2, stages=2)),
    (32, True): ("tri", dict(sk=None, bn=32, bk=1024, warps=4, stages=2)),
    (32, False): ("tri", dict(sk=8, bn=32, bk=512, warps=4, stages=2)),
    (64, True): ("tri", dict(sk=None, bn=32, bk=512, warps=4, stages=3)),
    (128, True): ("tri", dict(sk=None, bn=32, bk=256, warps=4, stages=3)),
}
_UNPOOL_LAUNCH = {
    (16, True): ("tri", dict(sk=4, bn=16, bk=512, warps=2, stages=3)),  # the fused-boundary split, bitwise
    (32, True): ("tri", dict(sk=None, bn=16, bk=1024, warps=4, stages=3)),
    (32, False): ("tri", dict(sk=8, bn=32, bk=256, warps=4, stages=2)),
    (64, True): ("fly", dict(tile_m=32, tile_n=32, tile_k=128, m_warp=1, n_warp=2, num_buffers=6, split_k=2)),
    (64, False): ("tri", dict(sk=8, bn=32, bk=256, warps=4, stages=2)),
    (128, True): ("tri", dict(sk=None, bn=16, bk=256, warps=4, stages=3)),
    (128, False): ("tri", dict(sk=4, bn=32, bk=256, warps=4, stages=2)),
}


def _launch(table, bm, exact):
    return table.get((bm, exact)) or table[(bm, True)]


def pooler_slice_partials(x: torch.Tensor, packed: torch.Tensor, rank: int, exact: bool = False, packed_r=None,
                          world: int = 4):  # fmt: skip
    """FP32 joint partials ``[SK, M, block + 512]`` of this rank's columns [pooler block; router high; router low]
    of the whole joint weight ``packed`` [4608, 8192] (rows read in place). The exact FlyDSL launch (M <= 16) needs
    the contiguous copy ``packed_r`` of those rows."""
    m = x.shape[0]
    bm = _bm(m)
    blk = 4096 // world
    kind, cfg = _launch(_POOL_LAUNCH, bm, exact)
    if kind == "fly":
        from aiter.ops.flydsl.gemm_a16w16_gfx1250 import gemm_a16w16

        assert packed_r is not None, "the exact FlyDSL pooler slice needs the contiguous slice copy"
        return gemm_a16w16(x, packed_r, dtype=torch.float32, **cfg)[None]
    cfg = dict(cfg)
    if cfg["sk"] is None:  # the stock split + rotation (exact)
        bn_s, bk_s, sk_s, _, _ = ROW_MAJOR[(POOL_N, POOL_K, bm)]
        cfg.update(sk=sk_s, rot=ROW_MAJOR_ROT.get((POOL_N, POOL_K, bm), 0), bn_stock=bn_s, bk_stock=bk_s)
    return slice_gemm(x, packed, n=blk + 512, seg=blk, g0=rank * blk, g1=4096, **cfg)


def unpool_slice(x: torch.Tensor, w: torch.Tensor, rank: int, exact: bool = False, world: int = 4):
    """This rank's unpooler column block of the whole unpooler weight ``w`` [8192, 4096]: FP32 split-K partials
    ``[SK, M, block]`` (consumed by the fused unpool-boundary kernel) or, for the exact launches above 16 rows, the
    stock BF16 product ``[M, block]``."""
    m = x.shape[0]
    bm = _bm(m)
    blk = w.shape[0] // world
    kind, cfg = _launch(_UNPOOL_LAUNCH, bm, exact)
    if kind == "fly":
        from aiter.ops.flydsl.gemm_a16w16_gfx1250 import gemm_a16w16

        return gemm_a16w16(x, w[rank * blk : (rank + 1) * blk], dtype=torch.bfloat16, **cfg)
    cfg = dict(cfg)
    if cfg["sk"] is None:  # the stock row-major split + rotation, BF16 out when it has one split (exact)
        bn_s, bk_s, sk_s, _, _ = ROW_MAJOR[(UNPOOL_N, UNPOOL_K, bm)]
        cfg.update(sk=sk_s, rot=ROW_MAJOR_ROT.get((UNPOOL_N, UNPOOL_K, bm), 0), bn_stock=bn_s, bk_stock=bk_s,
                   out_bf16=sk_s == 1)  # fmt: skip
    return slice_gemm(x, w, n=blk, seg=blk, g0=rank * blk, g1=0, **cfg)
