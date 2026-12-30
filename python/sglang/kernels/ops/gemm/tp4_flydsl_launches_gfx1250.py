"""gfx1250 launches of aiter's FlyDSL a16w16 GEMM for the largest BF16 weights a TP4 Muse Spark decode step reads
outside the target layers: the target and draft-candidate LM head [50512, 8192] and the DFlash draft's gate/up
[14336, 8192], down [8192, 7168], QKV [2560, 8192] and context fc slice [2048, 40960]
(SGLANG_ROCM_MUSE_GFX1250_TP4_HEAD_MLP_GEMM).

The launches they replace were tuned at the TP8 shapes. At TP4 the 192-column head tile makes 264 workgroups for 256
CUs, so eight of them start after the rest finished, and the 64-column one makes 790; the gate/up tile at 65..128
rows leaves 200 CUs idle, and at fewer rows its programs wait for two loads in flight. Here every weight row is in
one N tile, no head or MLP launch has more workgroups than CUs and the TDM keeps 2..7 K tiles in flight per workgroup.

Heads and MLP: K is not split and runs in order. One MI455X, HBM-resident weights, us per call at 32 / 64 / 128 rows,
before and with the first tiles of this table: head 71 -> 50, 92 -> 63, 114 -> 85; gate/up 35 -> 19, 37 -> 22,
83 -> 32; down 19 -> 14, 29 -> 17, 27 -> 20.

QKV and fc slice: K is split 4 / 8 ways into FP32 partials that the last workgroup of a tile to finish adds in split
order (no workgroup waits for another), so a result does not depend on the arrival order: QKV 10 -> 9, 14 -> 10,
23 -> 15; fc 29 -> 17, 32 -> 17, 35 -> 30. The stacked K/V weights of the draft's five layers have the QKV's shape,
so its KV append runs this launch too.
"""

from __future__ import annotations

from typing import Optional

from sglang.srt.environ import envs


def _launch(
    tile_m, tile_n, tile_k, m_warp, n_warp, num_buffers, bandwidth=False, split_k=1
):
    return dict(
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=tile_k,
        m_warp=m_warp,
        n_warp=n_warp,
        num_buffers=num_buffers,
        split_k=split_k,
        variant="bandwidth_bound" if bandwidth else "compute_bound",
    )


# Up to 16 rows the Triton head already reads the weight at the memory's rate.
HEAD_MIN_ROWS = 17
# Weight rows these tiles spread over at most 256 workgroups, K, and (largest row count, launch).
HEAD_COLS, HEAD_K = range(256 * 192 + 1, 256 * 208 + 1), 8192
HEAD_LAUNCHES = (
    (32, _launch(32, 256, 128, 1, 4, 4)),
    (64, _launch(64, 224, 64, 2, 2, 5)),
    (96, _launch(96, 224, 64, 2, 2, 5, bandwidth=True)),
    (128, _launch(128, 224, 64, 2, 2, 4)),
    (192, _launch(192, 256, 64, 4, 4, 4)),
    (256, _launch(128, 256, 128, 2, 4, 3)),
)
# (N, K, largest row count of the bucket) -> launch.
DRAFT_LAUNCHES = {
    (14336, 8192, 32): _launch(32, 64, 256, 1, 2, 6, bandwidth=True),
    (14336, 8192, 64): _launch(64, 64, 256, 4, 2, 4),
    (14336, 8192, 128): _launch(64, 128, 128, 2, 2, 6),
    (8192, 7168, 32): _launch(32, 32, 256, 1, 2, 8, bandwidth=True),
    (8192, 7168, 64): _launch(64, 32, 256, 2, 1, 6, bandwidth=True),
    (8192, 7168, 128): _launch(64, 64, 256, 4, 2, 4),
    **{
        (n, k, rows): _launch(64, 64, 256, 4, 2, 4, split_k=split_k)
        for n, k, split_k in ((2560, 8192, 4), (2048, 40960, 8))
        for rows in (32, 64, 128)
    },
}


def enabled() -> bool:
    return envs.SGLANG_ROCM_MUSE_GFX1250_TP4_HEAD_MLP_GEMM.get()


def head_launch(m: int, n: int, k: int) -> Optional[dict]:
    """The launch for ``m`` rows of an ``[n, k]`` LM head shard, or None to keep the caller's own."""
    if not enabled() or k != HEAD_K or n not in HEAD_COLS or m < HEAD_MIN_ROWS:
        return None
    return next((launch for rows, launch in HEAD_LAUNCHES if m <= rows), None)
