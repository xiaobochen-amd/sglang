"""gfx1250: BF16 ``x [M, K] @ W[N, K].T`` at 17..128 rows as FP32 split-K partials (BF16 when K is not split),
weights streamed by the TDM.

Same products and FP32 accumulation as ``bf16_tiled_small_m_gemm._rowmajor_partial``; only the K summation order
differs. What is different is how the work is laid out:

* at most one workgroup per CU. ``SK`` need not divide the K tiles: split ``s`` runs K tiles
  ``[s * KT // SK, (s + 1) * KT // SK)``, so 36 N blocks take 7 splits (252 programs, 9 or 10 steps each) where
  8 equal splits (288 programs) leave 32 of the 256 CUs with twice the work.
* one tile of 128 weight rows shared by a 2 x 2 wave grid, so every activation / weight byte is read from LDS
  twice (by two waves) and fetched from L2 half as often as with 64-row weight tiles.
* the TDM fills the LDS buffers, up to ``buffers - 1`` K steps ahead. It pads and zero-fills missing rows
  (``M`` below the tile) itself, so no wave spends a store on them.
"""

import torch
import triton.experimental.gluon.language as gl
from triton.experimental import gluon

MAX_M = 128
# (N, K, BM) -> (BN, BK, SK, LDS buffers). BM is the row tile: M rounded up to a power of two.
LAUNCH = {
    # joint pooler + split router at TP4 (at 33..64 rows the row-major launch is as fast)
    (4608, 8192, 32): (128, 128, 7, 6),
    (4608, 8192, 128): (128, 128, 7, 4),
    # attention O projection: K stays whole (no sum kernel), 256 programs of 32 weight rows
    (8192, 2048, 64): (32, 256, 1, 6),
}
# The same for the fused QKV + gate projection at TP4, which has no launch of its own at 33..128 rows otherwise.
QKV_LAUNCH = {
    (4608, 8192, 32): (128, 128, 7, 6),
    (4608, 8192, 64): (128, 128, 7, 6),
    (4608, 8192, 128): (128, 128, 7, 4),
}
# LDS padding (elements) after each K row of a tile, against bank conflicts of the operand reads.
_PAD = 8


@gluon.jit
def _tdm_partial(
    X,
    W,
    P,
    M,
    N: gl.constexpr,
    K: gl.constexpr,
    BM: gl.constexpr,
    BN: gl.constexpr,
    BK: gl.constexpr,
    SK: gl.constexpr,
    BUFFERS: gl.constexpr,
    WARP_BASES: gl.constexpr,
    PAD: gl.constexpr,
):
    KT: gl.constexpr = K // BK
    A_LDS: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[BK, PAD]], [BM, BK], [1, 0]
    )
    B_LDS: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[BK, PAD]], [BN, BK], [1, 0]
    )
    WMMA: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3, transposed=True, warp_bases=WARP_BASES, instr_shape=[16, 16, 32]
    )
    A_REG: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=WMMA, k_width=8)
    B_REG: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=WMMA, k_width=8)

    pn, pk = gl.program_id(0), gl.program_id(1)
    first = pk * KT // SK
    steps = (pk + 1) * KT // SK - first
    k0 = first * BK
    a_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=X + k0,
        shape=(M, K - k0),
        strides=(K, 1),
        block_shape=(BM, BK),
        layout=A_LDS,
    )
    b_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=W + (pn * BN).to(gl.int64) * K + k0,
        shape=(BN, K - k0),
        strides=(K, 1),
        block_shape=(BN, BK),
        layout=B_LDS,
    )
    a_buf = gl.allocate_shared_memory(X.dtype.element_ty, [BUFFERS, BM, BK], A_LDS)
    b_buf = gl.allocate_shared_memory(W.dtype.element_ty, [BUFFERS, BN, BK], B_LDS)

    for i in gl.static_range(BUFFERS - 1):
        gl.amd.gfx1250.tdm.async_load(a_desc, [0, i * BK], a_buf.index(i))
        gl.amd.gfx1250.tdm.async_load(b_desc, [0, i * BK], b_buf.index(i))
    acc = gl.zeros((BM, BN), gl.float32, WMMA)
    gl.amd.gfx1250.tdm.async_wait((BUFFERS - 2) * 2)
    a = gl.amd.cdna4.async_copy.load_shared_relaxed(a_buf.index(0), A_REG)
    b = gl.amd.cdna4.async_copy.load_shared_relaxed(
        b_buf.index(0).permute([1, 0]), B_REG
    )
    # Step i multiplies tile i while tile i + 1 moves from LDS to registers and tile i + BUFFERS - 1 is on its way.
    for i in range(steps - (BUFFERS - 1)):
        fill = i + BUFFERS - 1
        gl.amd.gfx1250.tdm.async_load(
            a_desc, [0, fill * BK], a_buf.index(fill % BUFFERS)
        )
        gl.amd.gfx1250.tdm.async_load(
            b_desc, [0, fill * BK], b_buf.index(fill % BUFFERS)
        )
        acc = gl.amd.gfx1250.wmma(a, b, acc)
        gl.amd.gfx1250.tdm.async_wait((BUFFERS - 2) * 2)
        a = gl.amd.cdna4.async_copy.load_shared_relaxed(
            a_buf.index((i + 1) % BUFFERS), A_REG
        )
        b = gl.amd.cdna4.async_copy.load_shared_relaxed(
            b_buf.index((i + 1) % BUFFERS).permute([1, 0]), B_REG
        )
    done = steps - (BUFFERS - 1)
    for i in gl.static_range(BUFFERS - 2):
        acc = gl.amd.gfx1250.wmma(a, b, acc)
        gl.amd.gfx1250.tdm.async_wait((BUFFERS - 3 - i) * 2)
        a = gl.amd.cdna4.async_copy.load_shared_relaxed(
            a_buf.index((done + i + 1) % BUFFERS), A_REG
        )
        b = gl.amd.cdna4.async_copy.load_shared_relaxed(
            b_buf.index((done + i + 1) % BUFFERS).permute([1, 0]), B_REG
        )
    acc = gl.amd.gfx1250.wmma(a, b, acc)

    m = gl.arange(0, BM, layout=gl.SliceLayout(1, WMMA))
    n = gl.arange(0, BN, layout=gl.SliceLayout(0, WMMA))
    gl.store(
        P + pk * M * N + pn * BN + m[:, None] * N + n[None, :],
        acc.to(P.dtype.element_ty),
        mask=m[:, None] < M,
    )


def warp_bases(bm: int):
    """Four waves: 2 x 2 over (rows, weight rows), or 1 x 4 for a 16-row tile (one matrix instruction tall)."""
    return ((0, 1), (0, 2)) if bm < 32 else ((0, 1), (1, 0))


def tdm_partials(x, weight, bm, launch):
    """The products of one ``LAUNCH`` row: FP32 ``[sk, m, n]``, or BF16 ``[m, n]`` when K is not split."""
    m, n, sk = x.shape[0], weight.shape[0], launch[2]
    partials = (
        torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
        if sk == 1
        else torch.empty((sk, m, n), device=x.device, dtype=torch.float32)
    )
    return launch_tdm_partial(x, weight, partials, bm, *launch)


def launch_tdm_partial(x, weight, partials, bm, bn, bk, sk, buffers):
    """``partials [sk, m, n]`` (FP32, or BF16 at ``sk`` 1) of ``x [m <= bm, k] @ weight[n, k].T``."""
    m, k = x.shape
    n = weight.shape[0]
    assert m <= bm and n % bn == 0 and k % bk == 0 and 2 <= buffers <= k // bk // sk
    from sglang.srt.utils.muse_glue import say_switch

    say_switch("SGLANG_ROCM_MUSE_DENSE_TDM", "dense products with one workgroup a CU")
    _tdm_partial[(n // bn, sk)](
        x,
        weight,
        partials,
        m,
        n,
        k,
        bm,
        bn,
        bk,
        sk,
        buffers,
        warp_bases(bm),
        _PAD,
        num_warps=4,
    )
    return partials
