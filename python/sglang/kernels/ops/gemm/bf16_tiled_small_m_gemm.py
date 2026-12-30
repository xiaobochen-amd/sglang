"""BF16 GEMMs at 17..128 rows (row-major: from 1 row where tuned) on gfx950, split-K over programs that each
stream BN weight rows.

Tiled: ``W [N, K]`` is copied once at load into ``[N/BN, K/BK, BN, BK]`` so each program streams one contiguous
slab. Row-major: the same programs read the stored ``W`` (BN rows of BK contiguous elements per step), no copy.
Split-K partials are FP32 and summed by a second kernel. Same products and FP32 accumulation as a plain GEMM;
only the K summation order differs.

``LAYOUT`` / ``LAUNCH`` are the MI355X tuning data of the tiled path (Muse Spark TP8 shapes), kept only where it
beat the incumbent path at that width with HBM-resident weights: the attention O projection at 33-64 (6.5 vs
8.8 us), the DFlash draft gate/up and down at 17-64 (24.5 vs 26.2 / 29.8 vs 33.1, 14.4 vs 18.3 / 16.9 vs 19.9).
``ROW_MAJOR`` is the row-major path's (measured on MI355X, HBM-resident weights, vs hipBLASLt / the tiled copy):
the MoE pooler [4096, 8192] (15.6 vs 16.2 tiled at 32 rows, 17.8 vs 19.8 at 64, 21.7 vs 22.6 hipBLASLt at 96),
the MoE unpooler [8192, 4096] (16.6 vs 19.7 at 64, 20.7 vs 26.3 at 96), the TP4 attention O projection
[8192, 2048] (9.6 vs 12.3 at 64, 12.2 vs 17.6 at 96) and the joint pooler + split router [4608, 8192] at 64 rows
(23.4 us with the sum; one GEMM in place of the pooler and the FP32 router GEMV).
"""

import os
from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.gemm import tp4_flydsl_launches_gfx1250 as tp4_launches
from sglang.srt.environ import envs

MIN_M = 17
MAX_M = 64

# (N, K) -> (BN, BK) of the stored copy; (N, K, BM) -> (SK, warps).
LAYOUT = {
    (8192, 1024): (32, 256),
    (7168, 8192): (64, 128),
    (8192, 3584): (32, 256),
}
LAUNCH = {
    (8192, 1024, 64): (1, 8),
    (7168, 8192, 32): (4, 8),
    (7168, 8192, 64): (4, 8),
    (8192, 3584, 32): (2, 4),
    (8192, 3584, 64): (1, 4),
}
ROW_MAX_M = 128
# (N, K, BM) -> (BN, BK, SK, warps, stages) of the row-major path.
ROW_MAJOR = {
    (4096, 8192, 32): (64, 128, 8, 8, 2),
    (4096, 8192, 64): (64, 128, 8, 8, 2),
    (4096, 8192, 128): (64, 128, 4, 8, 3),
    (4608, 8192, 64): (128, 128, 4, 4, 3),
    # the joint pooler + split router at 65-128 rows (SGLANG_ROCM_MUSE_JOINT_ROUTER_MAX_ROWS)
    (4608, 8192, 128): (64, 128, 4, 8, 3),
    (8192, 4096, 64): (32, 256, 1, 4, 3),
    (8192, 4096, 128): (64, 128, 2, 8, 3),
    (8192, 2048, 64): (32, 256, 1, 4, 3),
    (8192, 2048, 128): (32, 128, 1, 8, 3),
    # TP8 O-proj (tune_tp8_shapes.py, 10-23)
    (8192, 1024, 32): (32, 256, 1, 8, 3),
    (8192, 1024, 64): (32, 256, 1, 4, 3),
    (8192, 1024, 128): (32, 128, 1, 4, 3),
    # TP4 DFlash draft (10-24, 1.5 GB of rotating weights per replay, vs aiter tgemm / hipBLASLt):
    # conv kernel projection [2048, 8192] (9.4 vs 12.8 at 16, 9.9 vs 12.8 at 32, 11.8 vs 18.3 at 64, 14.7 vs 20.5
    # at 128, with the sum),
    (2048, 8192, 16): (64, 128, 8, 4, 3),
    (2048, 8192, 32): (64, 128, 8, 4, 3),
    (2048, 8192, 64): (32, 256, 4, 4, 3),
    (2048, 8192, 128): (64, 128, 8, 4, 3),
    # QKV [2560, 8192] (12.6 vs 14.6 at 32, 15.4 vs 15.8 at 64, 20.1 vs 21.1 at 128); at 1 and 9..16 rows the
    # alternative is aiter's tuned FlyDSL split-K kernel, whose bf16 atomic adds make the draft run-to-run
    # nondeterministic (FP32 partials summed in order here),
    (2560, 8192, 16): (128, 128, 8, 8, 3),
    (2560, 8192, 32): (128, 128, 8, 8, 3),
    (2560, 8192, 64): (128, 128, 8, 8, 3),
    (2560, 8192, 128): (64, 128, 4, 4, 3),
    # MLP down [8192, 7168] (20.0 vs 25.0 at 8, 20.0 vs 23.3 at 16, 21.7 vs 23.3 at 32, 25.8 vs 30.0 at 64,
    # 35.2 vs 36.8 hipBLASLt at 128),
    (8192, 7168, 16): (32, 256, 1, 4, 3),
    (8192, 7168, 32): (32, 256, 1, 4, 3),
    (8192, 7168, 64): (32, 256, 1, 4, 3),
    (8192, 7168, 128): (128, 64, 4, 4, 3),
    # MLP gate/up [14336, 8192] up to 32 rows (40.4 vs 59.3 at 8, 40.4 vs 45.6 at 16, 40.1 vs 46.2 at 32; wider,
    # hipBLASLt is faster).
    (14336, 8192, 16): (64, 256, 1, 4, 3),
    (14336, 8192, 32): (64, 256, 1, 8, 3),
    # Qwen4-35B-A3B TP1 (tune_rowmajor.py, 12-01, 12 rotating weight copies, vs the aiter
    # Triton a16w16 / tgemm pick): the packed GDN in_proj_qkvz + in_proj_ba [12352, 2048]
    # (10.4 vs 13.2 + 4.4 separate at 8, 11.5 vs 13.6 + 4.7 at 32, 13.3 vs 16.7 + 5.7 at 64),
    (12352, 2048, 16): (64, 256, 1, 4, 3),
    (12352, 2048, 32): (64, 128, 1, 8, 3),
    (12352, 2048, 64): (64, 128, 1, 4, 3),
    # in_proj_qkvz alone [12288, 2048] (9.9 vs 13.2 at 8, 11.2 vs 13.6 at 32, 13.2 vs 16.7 at 64),
    (12288, 2048, 16): (64, 256, 1, 4, 3),
    (12288, 2048, 32): (64, 128, 1, 4, 3),
    (12288, 2048, 64): (64, 128, 1, 8, 3),
    # attention QKV [9216, 2048] (8.8 vs 11.5 at 4, 10.3 vs 12.7 at 32, 12.1 vs 16.0 at 64),
    (9216, 2048, 16): (64, 256, 1, 4, 3),
    (9216, 2048, 32): (64, 128, 1, 8, 3),
    (9216, 2048, 64): (64, 128, 1, 8, 3),
    # MoE router [256, 2048] (2.9 vs 4.4 at 8, 3.3 vs 4.9 at 32, 4.2 vs 5.8 at 64).
    (256, 2048, 16): (16, 256, 1, 2, 3),
    (256, 2048, 32): (16, 256, 1, 2, 3),
    (256, 2048, 64): (16, 256, 1, 4, 3),
}
# (N, K, BM) -> per-N-block K-start rotation stride (coprime to the per-split K-tile count, 16 or 32 here) of the
# long-K launches, so concurrent workgroups stream different K tiles; 0 or absent: the canonical in-order K loop.
# Measured per bucket over its M range: KT_PER <= 8 launches and every [8192, 7168] bucket lose with rotation.
ROW_MAJOR_ROT = {
    (8192, 4096, 64): 7,
    (8192, 4096, 128): 5,
    (8192, 2048, 128): 5,
    (4096, 8192, 128): 5,
    (4608, 8192, 64): 3,
    (4608, 8192, 128): 3,
    (2560, 8192, 128): 3,
    (14336, 8192, 16): 7,
    (14336, 8192, 32): 7,
}


# gfx1250 (wave32): row-major launches tuned at the Muse TP8 decode / verify shapes (M 8 / 32 / 64 / 128).
_GFX1250_ROW_MAJOR = {
    (8192, 4096, 16): (64, 256, 1, 4, 3),
    # TP4 decode / verify on MI455X (AgentX c24 sweeps, HBM-resident weights): the unpooler split two ways for the
    # FFN boundary kernel to sum at 17..32 rows (7.1 vs 11.8 us) and 33..64 rows (8.6 vs 12.2 us FlyDSL),
    (8192, 4096, 32): (32, 256, 2, 4, 3),
    (8192, 4096, 64): (64, 256, 2, 4, 3),
    # 65..128 rows (12.1 vs 24.3 us); the joint pooler + router at 17..32 / 33..64 / 65..128 rows (7.6 vs 10.4,
    # 9.6 vs 12.2, 16.4 vs 22.3 us, unrotated); the TP4 O projection [8192, 2048] at 17..32 rows (6.4 us).
    (8192, 4096, 128): (64, 256, 2, 4, 3),
    (4096, 8192, 16): (64, 128, 4, 4, 3),
    (4096, 8192, 32): (64, 128, 4, 4, 3),
    (4096, 8192, 64): (64, 128, 4, 4, 3),
    (4096, 8192, 128): (64, 128, 4, 4, 2),
    (4608, 8192, 16): (64, 128, 4, 4, 3),
    (4608, 8192, 32): (32, 256, 4, 4, 3),
    (4608, 8192, 64): (64, 128, 8, 4, 3),
    (4608, 8192, 128): (64, 128, 4, 4, 3),
    (8192, 2048, 32): (32, 256, 1, 4, 3),
    (8192, 1024, 16): (128, 256, 1, 8, 3),
    (8192, 1024, 32): (128, 256, 1, 4, 3),
    (8192, 1024, 64): (128, 256, 1, 4, 3),
    (8192, 1024, 128): (128, 128, 1, 4, 3),
    # DFlash draft shapes (attention [2560, 8192], down [8192, 7168], gate_up [14336, 8192]); the down projection
    # at 128 rows stays on hipBLASLt. The nn.Linear calls up to 64 rows see LINEAR_SKIP_ROW_MAJOR below; [2560, 8192]
    # also serves the TP4 stacked K/V of the 5 draft layers (fused_kv_materialize's context projection, whose
    # norm/RoPE kernel sums these partials).
    (2560, 8192, 16): (64, 128, 8, 4, 3),
    (2560, 8192, 32): (64, 256, 4, 8, 3),
    (2560, 8192, 64): (128, 256, 4, 4, 3),
    (2560, 8192, 128): (128, 256, 4, 4, 2),
    (8192, 7168, 16): (64, 256, 1, 4, 3),
    (8192, 7168, 32): (32, 256, 1, 4, 3),
    (8192, 7168, 64): (128, 256, 1, 4, 3),
    (14336, 8192, 16): (64, 128, 1, 4, 3),
    (14336, 8192, 32): (64, 128, 1, 4, 3),
    (14336, 8192, 64): (64, 128, 1, 4, 3),
    (14336, 8192, 128): (256, 128, 1, 4, 3),
    # DFlash draft context projection at TP8, faster than hipBLASLt at M 8 / 64 / 128: stacked K/V of the 5 layers
    # [1280, 8192] (also against hipBLASLt on the transposed copy) and this rank's fc slice [1024, 40960] (32 rows take
    # the 64-row launch).
    (1280, 8192, 16): (128, 256, 16, 8, 2),
    (1280, 8192, 32): (64, 128, 8, 4, 3),
    (1280, 8192, 64): (64, 128, 8, 4, 3),
    (1280, 8192, 128): (64, 256, 4, 4, 3),
    (1024, 40960, 16): (64, 128, 16, 4, 3),
    (1024, 40960, 32): (64, 128, 16, 4, 3),
    (1024, 40960, 64): (64, 128, 16, 4, 3),
}
# gfx1250 K-start rotations over the shared table (0: in-order K loop).
_GFX1250_ROW_MAJOR_ROT = {
    (8192, 4096, 32): 7,
    (8192, 4096, 64): 5,
    (8192, 4096, 128): 3,
    (8192, 2048, 32): 5,
    (4608, 8192, 32): 0,
    (4608, 8192, 64): 0,
    (4608, 8192, 128): 0,
}
# TP4 fc slice [2048, 40960] of the DFlash draft context projection (SGLANG_MUSE_FC_TP4_ROWMAJOR, default off; graph
# us vs hipBLASLt on MI455X: 14.2 vs 27.6 at 8 rows, 15.0 vs 27.8 at 16, 16.4 vs 28.5 at 32, 21.3 vs 33.8 at 64).
if os.environ.get("SGLANG_MUSE_FC_TP4_ROWMAJOR", "0") == "1":
    _GFX1250_ROW_MAJOR.update(
        {
            (2048, 40960, 16): (64, 256, 16, 4, 3),
            (2048, 40960, 32): (64, 256, 16, 4, 3),
            (2048, 40960, 64): (128, 128, 16, 4, 3),
        }
    )
# gfx1250: the DFlash draft QKV [2560, 8192], MLP down [8192, 7168] and gate/up [14336, 8192] up to 64 rows leave the
# row-major path (neither the gfx950 launches above nor gfx1250 retunes of them) for the layer's next choice, aiter's
# tgemm (gluon a16w16), which beats both at every M 8..64 (us per call, cold weights, one HIP graph per call, the
# gfx1250 retune -> tgemm: gate_up 31.0 -> 18.3 at 8 rows, 32.5 -> 20.7 at 32, 35.4 -> 27.2 at 64; down 16.9 -> 9.7,
# 16.8 -> 11.0, 28.5 -> 14.5; QKV 8.3 -> 7.1, 9.6 -> 9.4, 13.8 -> 11.8).
# The skip applies to nn.Linear call sites only (linear_rowmajor_applies, UnquantizedLinearMethod), and not where a
# FlyDSL launch is tuned for the shape (tp4_flydsl_launches_gfx1250), which the row-major path runs: the draft QKV shares
# its [2560, 8192] shape with the stacked K/V context projection, which keeps its row-major launch (on
# hipBLASLt instead it took 15.1 + 3.0 us vs 6.4 us per decode cycle and lost the split-K sum fold).
_GFX1250_TGEMM = frozenset(
    (n, k, bm)
    for n, k in ((2560, 8192), (8192, 7168), (14336, 8192))
    for bm in (16, 32, 64)
)
LINEAR_SKIP_ROW_MAJOR: frozenset = frozenset()
# gfx1250: aiter's FlyDSL a16w16 GEMM (TDM pipeline, split-K summed in-kernel in a fixed order) where it beats the
# incumbent, (N, K, BM) -> (out dtype, launch): the joint router / pooler [4608, 8192] with an FP32 output at 16 rows
# (one split for the epilogue to sum instead of eight), the unpooler [8192, 4096] at 16 rows, and the DFlash
# draft gate/up [7168, 8192] and down [8192, 3584] at 65..128 rows (vs aiter tgemm).
FLYDSL: dict = {}
_GFX1250_FLYDSL = {
    (4608, 8192, 16): (
        torch.float32,
        dict(tile_m=16, tile_n=64, tile_k=256, m_warp=1, n_warp=2, num_buffers=6),
    ),
    (8192, 4096, 16): (
        torch.bfloat16,
        dict(tile_m=16, tile_n=64, tile_k=128, m_warp=1, n_warp=4, num_buffers=6),
    ),
    (7168, 8192, 128): (
        torch.bfloat16,
        dict(tile_m=64, tile_n=160, tile_k=128, m_warp=1, n_warp=2, num_buffers=4),
    ),
    (8192, 3584, 128): (
        torch.bfloat16,
        dict(
            tile_m=64,
            tile_n=192,
            tile_k=128,
            m_warp=4,
            n_warp=2,
            num_buffers=3,
            variant="compute_bound",
        ),
    ),
}
# FlyDSL launches by row range, (N, K) -> ((first row, last row, out dtype, launch), ...), looked up before FLYDSL
# (one launch per power-of-two bucket there); ranges start above 128 rows, so the row-major split-K paths (pooler /
# unpooler / joint router, up to 128 rows) never see them.
FLYDSL_ROWS: dict = {}
# gfx1250, SGLANG_ROCM_MUSE_DENSE_TDM: tdm_partial_gemm_gfx1250.LAUNCH, which then serves its (N, K, BM) buckets of
# ROW_MAJOR with its own SK (not always a power of two), and QKV_LAUNCH for the fused QKV projection
# (qk_norm_rope_cache). Empty when the switch is off.
TDM: dict = {}
QKV_TDM: dict = {}
# gfx1250 TP4 verify / DFlash draft at the AgentX widths (M = 8 x bs; extend batches can have any width). Only the row
# ranges that measured faster than what ran there at every 8th width from 129 to 512 rows (aiter tgemm's untuned Triton
# default or hipBLASLt; CUDA-graph timed, >= 1.5 GB of rotating weights, opt/check_rows_noregress.py); the widths
# in between keep that path:
# * QKV + gate [4608, 8192]: the 64x64 split-K 2 launch at 129..192 rows (20.0-21.5 vs 20.8-24.3 us), the 128x128
#   one at 193..256 (23.5-24.2 vs 26.0-39.1; tgemm falls off from 232), 296..384 (27.3-28.2 vs 28.2-33.2) and
#   456..512 (43.0-43.7 vs 49.7-51.2); at 257..295 it is no faster and at 385..448 slower (43 vs 35-36), so those
#   keep tgemm,
# * O projection [8192, 2048] at 129..256 rows: 10.1-10.8 vs hipBLASLt 10.5-12.1 us (wider: hipBLASLt stays).
_QKV_GATE_128 = dict(
    tile_m=128,
    tile_n=128,
    tile_k=128,
    m_warp=2,
    n_warp=4,
    num_buffers=4,
    split_k=2,
    variant="compute_bound",
)


def _fly(tile_m, tile_n, tile_k, m_warp, n_warp, num_buffers, split_k=1):
    return dict(
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=tile_k,
        m_warp=m_warp,
        n_warp=n_warp,
        num_buffers=num_buffers,
        split_k=split_k,
        variant="compute_bound" if tile_m >= 128 else "bandwidth_bound",
    )


def _tdm_a16w16(block_m, block_n, block_k, m_waves, n_waves, stages, split_k=1):
    """A launch of aiter's BF16-out TDM GEMM (``gemm_a16w16_tdm``)."""
    return dict(
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        m_waves=m_waves,
        n_waves=n_waves,
        stages=stages,
        split_k=split_k,
    )


# The TP4 shapes of a verify step's draft and first / last layer at 129..256 rows (AgentX at 17..32 requests, where the
# tables above end at 128 rows): the fastest of 25..80 launches a shape at 192 and at 256 rows, one MI455X, graph
# replay, >= 3 GB of rotating weights. us per call vs hipBLASLt at 192 / 256 rows: fc slice [2048, 40960] 31.4 vs
# 41.2 / 38.2 vs 43.2; the draft's hidden projection [256, 8192] 5.6 vs 26.8 / 6.2 vs 31.5, convolution [2048, 8192]
# 10.9 vs 18.8 / 12.0 vs 18.4, QKV [2560, 8192] 11.6 vs 19.1 / 15.7 vs 22.1, gate/up [14336, 8192] 40.3 vs 48.8 /
# 44.0 vs 52.4, down [8192, 7168] 24.5 vs 43.2 / 27.5 vs 31.4; pooler [4096, 8192] 15.9 vs 24.3 / 17.5 vs 26.5,
# unpooler [8192, 4096] 15.5 vs 18.2 / 17.9 vs 20.9, joint router / pooler [4608, 8192] with an FP32 output 20.9 vs
# 475 / 26.8 vs 473.
_B, _F = torch.bfloat16, torch.float32
_GFX1250_FLYDSL_ROWS: dict = {
    (4608, 8192): (
        (129, 192, _B, dict(tile_m=64, tile_n=64, tile_k=128, m_warp=1, n_warp=2, num_buffers=4, split_k=2)),
        (193, 256, _B, _QKV_GATE_128),
        (296, 384, _B, _QKV_GATE_128),
        (456, 512, _B, _QKV_GATE_128),
        (129, 192, _F, _fly(64, 64, 256, 2, 4, 4)),
        (193, 256, _F, _fly(128, 128, 128, 2, 4, 4, 2)),
    ),
    (8192, 2048): ((129, 256, _B, _fly(64, 128, 128, 2, 4, 4)),),
    (8192, 7168): (
        (129, 192, _B, _fly(192, 128, 128, 4, 2, 3, 4)),
        (193, 256, _B, _fly(128, 128, 128, 2, 4, 4, 2)),
    ),
    (14336, 8192): (
        (129, 192, _B, _fly(96, 128, 128, 2, 4, 4)),
        (193, 256, _B, _fly(128, 128, 128, 2, 4, 4)),
    ),
    (8192, 4096): (
        (129, 192, _B, _fly(192, 64, 128, 4, 2, 4, 2)),
        (193, 256, _B, _fly(128, 64, 256, 4, 2, 3)),
    ),
    (4096, 8192): (
        (129, 192, _B, _fly(192, 64, 128, 4, 2, 4, 4)),
        (193, 256, _B, _fly(128, 128, 128, 2, 4, 4, 4)),
    ),
    (2560, 8192): (
        (129, 192, _B, _tdm_a16w16(64, 64, 256, 2, 4, 4, 2)),
        (193, 256, _B, _fly(128, 128, 128, 2, 4, 4, 4)),
    ),
    (2048, 8192): ((129, 256, _B, _tdm_a16w16(64, 64, 256, 2, 4, 4, 2)),),
    (2048, 40960): (
        (129, 192, _B, _fly(192, 64, 128, 4, 2, 4, 8)),
        (193, 256, _B, _fly(128, 128, 128, 2, 4, 4, 8)),
    ),
    (256, 8192): (
        (129, 192, _B, _fly(64, 32, 256, 2, 2, 4, 8)),
        (193, 256, _B, _fly(64, 64, 128, 2, 4, 4, 16)),
    ),
}
_on_gfx1250 = False
try:
    if (
        torch.cuda.is_available()
        and "gfx1250" in torch.cuda.get_device_properties(0).gcnArchName
    ):
        if tp4_launches.enabled():
            FLYDSL.update(
                (shape, (torch.bfloat16, launch))
                for shape, launch in tp4_launches.DRAFT_LAUNCHES.items()
            )
        ROW_MAJOR.update(_GFX1250_ROW_MAJOR)
        ROW_MAJOR_ROT.update(_GFX1250_ROW_MAJOR_ROT)
        # The TP4 attention O projection [8192, 2048] at 65..128 rows runs faster on aiter's tgemm (6.1-7.3 us)
        # than on this kernel (9.8 us at its best launch, 11.5 us at the MI355X one), so that bucket leaves the table.
        ROW_MAJOR.pop((8192, 2048, 128), None)
        LINEAR_SKIP_ROW_MAJOR = _GFX1250_TGEMM
        FLYDSL.update(_GFX1250_FLYDSL)
        FLYDSL_ROWS.update(_GFX1250_FLYDSL_ROWS)
        _on_gfx1250 = True
except Exception:
    pass


def _tdm_supported() -> bool:
    # This module is also imported by models that do not need Gluon.
    try:
        from triton.experimental.gluon import language as gl
        from triton.experimental.gluon.language.amd import gfx1250

        ops = (
            gfx1250.wmma,
            gfx1250.tdm.make_tensor_descriptor,
            gfx1250.tdm.async_load,
            gfx1250.tdm.async_wait,
            gl.amd.cdna4.async_copy.load_shared_relaxed,
            gl.PaddedSharedLayout.with_identity_for,
        )
    except (ImportError, AttributeError):
        return False
    return all(map(callable, ops))


if _on_gfx1250 and envs.SGLANG_ROCM_MUSE_DENSE_TDM.get() and _tdm_supported():
    from sglang.kernels.ops.gemm import tdm_partial_gemm_gfx1250 as _tdm

    TDM.update(_tdm.LAUNCH)
    QKV_TDM.update(_tdm.QKV_LAUNCH)


@triton.jit
def _tiled_partial(
    X,
    Wt,
    P,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SK: tl.constexpr,
):
    pn, pk = tl.program_id(0), tl.program_id(1)
    KT: tl.constexpr = K // BK
    KT_PER: tl.constexpr = KT // SK
    m = tl.arange(0, BM)
    kk = tl.arange(0, BK)
    nn = tl.arange(0, BN)
    bp = (
        Wt
        + (pn * KT + pk * KT_PER).to(tl.int64) * (BN * BK)
        + nn[None, :] * BK
        + kk[:, None]
    )
    ap = X + m[:, None] * K + (pk * KT_PER * BK + kk)[None, :]
    acc = tl.zeros((BM, BN), tl.float32)
    for _ in range(KT_PER):
        a = tl.load(ap, mask=m[:, None] < M, other=0.0)
        b = tl.load(bp, cache_modifier=".cg")
        acc = tl.dot(a, b, acc)
        ap += BK
        bp += BN * BK
    n = pn * BN + nn
    tl.store(
        P + pk * M * N + m[:, None] * N + n[None, :],
        acc.to(P.dtype.element_ty),
        mask=m[:, None] < M,
    )


@triton.jit
def _rowmajor_partial(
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
):
    pn, pk = tl.program_id(0), tl.program_id(1)
    KT_PER: tl.constexpr = K // BK // SK
    m = tl.arange(0, BM)
    kk = tl.arange(0, BK)
    n = pn * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    if ROT > 0:
        # Long K loops: rotate each N-block's K start so the workgroups do not all stream the same K tile at once.
        start = (pn * ROT) % KT_PER
        for i in range(KT_PER):
            kt = (start + i) % KT_PER
            k0 = (pk * KT_PER + kt) * BK
            a = tl.load(
                X + m[:, None] * K + (k0 + kk)[None, :], mask=m[:, None] < M, other=0.0
            )
            b = tl.load(
                W + n[None, :].to(tl.int64) * K + (k0 + kk)[:, None],
                cache_modifier=".cg",
            )
            acc = tl.dot(a, b, acc)
    else:
        bp = W + n[None, :].to(tl.int64) * K + (pk * KT_PER * BK + kk)[:, None]
        ap = X + m[:, None] * K + (pk * KT_PER * BK + kk)[None, :]
        for _ in range(KT_PER):
            a = tl.load(ap, mask=m[:, None] < M, other=0.0)
            b = tl.load(bp, cache_modifier=".cg")
            acc = tl.dot(a, b, acc)
            ap += BK
            bp += BK
    tl.store(
        P + pk * M * N + m[:, None] * N + n[None, :],
        acc.to(P.dtype.element_ty),
        mask=m[:, None] < M,
    )


@triton.jit
def _sum_partials(P, Y, MN, SK: tl.constexpr, B: tl.constexpr):
    # Flat 1-D reduction: each thread owns contiguous elements, all SK partial loads are independent and in flight.
    i = tl.program_id(0) * B + tl.arange(0, B)
    msk = i < MN
    acc = tl.load(P + i, mask=msk, other=0.0)
    for s in tl.static_range(1, SK):
        acc += tl.load(P + s * MN + i, mask=msk, other=0.0)
    tl.store(Y + i, acc.to(Y.dtype.element_ty), mask=msk)


def _sum_block(mn: int):
    """(elements per program, warps) of the partial sum: 4 FP32 per thread (one 16 B load per partial); one-wave
    programs below 64K elements so small products still spread over the CUs."""
    return (1024, 4) if mn >= 1 << 16 else (256, 1)


@torch.no_grad()
def prepare_tiled_weight(weight: torch.Tensor):
    """Tile-contiguous copy of a [N, K] BF16 weight, or None when the shape has no tuned layout."""
    n, k = weight.shape
    layout = LAYOUT.get((n, k))
    if layout is None or weight.dtype != torch.bfloat16:
        return None
    bn, bk = layout
    return weight.view(n // bn, bn, k // bk, bk).permute(0, 2, 1, 3).contiguous()


def _bm(m: int) -> int:
    return max(16, 1 << (m - 1).bit_length())


def tiled_gemm_applies(x: torch.Tensor, tiled) -> bool:
    """Whether ``tiled_gemm(x, tiled, ...)`` covers these operands (tuned launch for this row count)."""
    if (
        tiled is None
        or x.dim() != 2
        or not x.is_contiguous()
        or not MIN_M <= x.shape[0] <= MAX_M
    ):
        return False
    n = tiled.shape[0] * tiled.shape[2]
    k = tiled.shape[1] * tiled.shape[3]
    return (n, k, _bm(x.shape[0])) in LAUNCH


def tiled_gemm(x: torch.Tensor, tiled: torch.Tensor, n: int, k: int) -> torch.Tensor:
    """``x @ W.T`` (BF16 out) from the tile-contiguous copy of ``W [n, k]``."""
    m = x.shape[0]
    bm = _bm(m)
    bn, bk = LAYOUT[(n, k)]
    sk, warps = LAUNCH[(n, k, bm)]
    y = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
    p = y if sk == 1 else torch.empty((sk, m, n), device=x.device, dtype=torch.float32)
    _tiled_partial[(n // bn, sk)](
        x,
        tiled,
        p,
        m,
        n,
        k,
        bm,
        bn,
        bk,
        sk,
        num_warps=warps,
        num_stages=2,
        matrix_instr_nonkdim=16,
    )
    if sk > 1:
        _sum_partials[(triton.cdiv(m * n, 256),)](p, y, m * n, sk, 256, num_warps=4)
    return y


def rowmajor_gemm_applies(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether ``rowmajor_gemm(x, weight)`` covers these operands (tuned launch for this shape and row count)."""
    return (
        x.dim() == 2
        and x.is_contiguous()
        and weight.is_contiguous()
        and x.dtype == weight.dtype == torch.bfloat16
        and 0 < x.shape[0] <= ROW_MAX_M
        and (*weight.shape, _bm(x.shape[0])) in ROW_MAJOR
        and weight.shape[1] == x.shape[1]
    )


def _flydsl_entry(m: int, n: int, k: int, out_dtype: torch.dtype):
    """The FlyDSL GEMM's launch for ``m`` rows of an ``[n, k]`` weight with this output dtype, or None. (One shape can
    have both: [4608, 8192] is the QKV + gate weight, BF16 out, and the joint router / pooler, FP32 out.)"""
    for lo, hi, dtype, launch in FLYDSL_ROWS.get((n, k), ()):
        if lo <= m <= hi and dtype == out_dtype:
            return launch
    dtype, launch = FLYDSL.get((n, k, _bm(m)), (None, None))
    return launch if dtype == out_dtype else None


def linear_rowmajor_applies(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """rowmajor_gemm_applies for an nn.Linear call site: also off where the layer's next choice wins
    (LINEAR_SKIP_ROW_MAJOR), unless ``rowmajor_gemm`` runs a tuned FlyDSL launch there."""
    return rowmajor_gemm_applies(x, weight) and (
        (*weight.shape, _bm(x.shape[0])) not in LINEAR_SKIP_ROW_MAJOR
        or flydsl_gemm_applies(x, weight, torch.bfloat16)
    )


def flydsl_gemm_applies(
    x: torch.Tensor, weight: torch.Tensor, out_dtype: torch.dtype
) -> bool:
    """Whether ``flydsl_gemm(x, weight)`` has a tuned launch with this output dtype."""
    return (
        x.dim() == 2
        and _flydsl_entry(x.shape[0], *weight.shape, out_dtype) is not None
        and x.is_contiguous()
        and weight.is_contiguous()
        and x.dtype == weight.dtype == torch.bfloat16
        and weight.shape[1] == x.shape[1]
    )


def flydsl_gemm(
    x: torch.Tensor, weight: torch.Tensor, out_dtype: Optional[torch.dtype] = None
) -> torch.Tensor:
    """``x @ W.T`` with FP32 accumulate on the tuned FlyDSL launch (``flydsl_gemm_applies``). ``out_dtype`` None: the
    launch the shape has (BF16 out where it has both)."""
    from aiter.ops.flydsl.gemm_a16w16_gfx1250 import gemm_a16w16

    if out_dtype is None:
        out_dtype = next(
            d
            for d in (torch.bfloat16, torch.float32)
            if _flydsl_entry(x.shape[0], *weight.shape, d) is not None
        )
    launch = _flydsl_entry(x.shape[0], *weight.shape, out_dtype)
    if "block_m" in launch:
        from aiter.ops.flydsl.gemm_a16w16_tdm import gemm_a16w16_tdm

        return gemm_a16w16_tdm(x, weight.t(), **launch)
    return gemm_a16w16(x, weight, dtype=out_dtype, **launch)


def rowmajor_gemm_split_k(x: torch.Tensor, weight: torch.Tensor) -> int:
    """K partitions of the row-major kernel ``rowmajor_gemm(x, weight)`` runs (more than one: FP32 partials, then
    the sum kernel), or 0 when it runs the FlyDSL GEMM instead. For operands ``rowmajor_gemm_applies`` covers."""
    if flydsl_gemm_applies(x, weight, torch.bfloat16):
        return 0
    return rowmajor_gemm_partials_split(x.shape[0], *weight.shape)


def rowmajor_gemm(
    x: torch.Tensor, weight: torch.Tensor, out: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """``x @ W.T`` (BF16 out) reading the stored row-major ``W [n, k]``; with ``out`` (a contiguous BF16 ``[m, n]``)
    the split-K sum writes there (same kernels, same bits)."""
    if out is not None:
        assert out.shape == (x.shape[0], weight.shape[0]) and out.dtype == torch.bfloat16 and out.is_contiguous()
    if rowmajor_gemm_split_k(x, weight) == 0:
        y = flydsl_gemm(x, weight)
        return y if out is None else out.copy_(y)
    p = rowmajor_gemm_partials(x, weight)
    if p.dtype == torch.bfloat16:
        return p if out is None else out.copy_(p)
    m, n = p.shape[1:]
    y = torch.empty((m, n), device=x.device, dtype=torch.bfloat16) if out is None else out
    b, w = _sum_block(m * n)
    _sum_partials[(triton.cdiv(m * n, b),)](p, y, m * n, p.shape[0], b, num_warps=w)
    return y


def rowmajor_gemm_partials_split(m: int, n: int, k: int) -> int:
    """K partitions (SK) of the tuned row-major launch for ``m`` rows of an ``[n, k]`` weight (one if untuned)."""
    key = (n, k, _bm(m))
    cfg = TDM.get(key) or ROW_MAJOR.get(key)
    return cfg[2] if cfg else 1


def rowmajor_gemm_partials(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """FP32 split-K partials ``[SK, m, n]`` of ``x @ W.T`` for a consumer that sums them itself, or the BF16
    product ``[m, n]`` when the tuned launch does not split K."""
    m, k = x.shape
    n = weight.shape[0]
    bm = _bm(m)
    if (n, k, bm) in TDM:
        from sglang.kernels.ops.gemm.tdm_partial_gemm_gfx1250 import tdm_partials

        return tdm_partials(x, weight, bm, TDM[(n, k, bm)])
    bn, bk, sk, warps, stages = ROW_MAJOR[(n, k, bm)]
    p = (
        torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
        if sk == 1
        else torch.empty((sk, m, n), device=x.device, dtype=torch.float32)
    )
    _rowmajor_partial[(n // bn, sk)](
        x,
        weight,
        p,
        m,
        n,
        k,
        bm,
        bn,
        bk,
        sk,
        ROW_MAJOR_ROT.get((n, k, bm), 0),
        num_warps=warps,
        num_stages=stages,
        matrix_instr_nonkdim=16,
    )
    return p
