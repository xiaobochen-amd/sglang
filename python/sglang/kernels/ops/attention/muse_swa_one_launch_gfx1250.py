"""Sliding-layer target verify of Muse Spark in one launch on gfx1250 (TP4, 4 KV heads per rank): attention, per-head
RMSNorm and sigmoid gate.

The split-KV kernels cut the 2047-key window into 4 to 16 programs per 2 tokens and KV head, store FP32 partials and leave the
merge to a second launch. Here one program holds the whole window for 2 verify tokens x 8 query heads. Each of its 8 warps
scores 256 keys against the 16 rows, sums their values, and leaves maximum, denominator and sum in LDS; behind one barrier
every warp merges, normalizes and gates two rows. The idea of one warp per slice is that of the public ROCm/plasm engine.

What keeps it short: K goes straight to registers in the order the matrix product takes, V arrives in LDS by asynchronous loads
while the scores are computed, everything that waits for nothing (Q, gate) is asked for first, and the start value of a score
hides its key, so that short contexts need no path of their own. The four programs of a (request, KV head) read the same
keys and run on one XCD.

The model passes the gate, so a call waits as ``SwaOneLaunch`` in the verify deferral until ``verify_reduce_norm_gate``.
"""

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from sglang.kernels.ops.attention.verify_reduce_norm_gate import SwaOneLaunch

QL = gl.constexpr(8)  # verify tokens per request
GQA = gl.constexpr(8)
D = gl.constexpr(64)
PAGE = gl.constexpr(16)
WINDOW = gl.constexpr(2047)
WARPS = gl.constexpr(8)
# keys per warp: two neighbouring tokens see WINDOW + 1 = 8 x 256 different keys
SLICE = gl.constexpr(256)
ROWS = gl.constexpr(16)  # 2 tokens x 8 heads
LOG2E = gl.constexpr(1.4426950408889634)
HIDDEN = gl.constexpr(-(2.0**100))
# gfx1250: before the first read of a v_exp, v_rcp or v_rsq result (llvm/llvm-project#252731)
WAIT_VALU = "s_wait_alu depctr_va_vdst(0)"
MAX_SEQS = 16  # 16 programs per request, a program fills a compute unit


@gluon.constexpr_function
def _bits(rank, *pairs):
    """Rows of a linear layout: (dim, bit) per row, dim None for a lane bit that repeats the data."""
    return [[1 << bit if i == dim else 0 for i in range(rank)] for dim, bit in pairs]


@gluon.constexpr_function
def _wmma_layout():
    # [slices, M, N], a slice per warp. A lane holds 8 consecutive M; lanes 0-15 = N, lane bit 4 = M bit 3
    return gl.amd.AMDWMMALayout(
        3, False, [[1, 0, 0], [2, 0, 0], [4, 0, 0]], [], [16, 16, 32], rank=3
    )


@gluon.constexpr_function
def _page_layout():
    # [slices, 16 keys of a page, 16 pages]: a lane has the same key of every page, so 4 table entries are one load
    return gl.DistributedLinearLayout(
        _bits(3, (2, 0), (2, 1), (2, 2), (2, 3)),
        _bits(3, (1, 0), (1, 1), (1, 2), (1, 3), (None, 0)),
        _bits(3, (0, 0), (0, 1), (0, 2)),
        [],
        [8, 16, 16],
    )


@gluon.constexpr_function
def _key_layout():
    # [slices, keys, D]: 16 consecutive bytes of a key per lane, lane bit 4 = the next 16; two loads per key
    return gl.DistributedLinearLayout(
        _bits(
            3, (2, 0), (2, 1), (2, 2), (2, 3), (2, 5), (1, 4), (1, 5), (1, 6), (1, 7)
        ),
        _bits(3, (1, 0), (1, 1), (1, 2), (1, 3), (2, 4)),
        _bits(3, (0, 0), (0, 1), (0, 2)),
        [],
        [8, 256, 64],
    )


@gluon.constexpr_function
def _unary_asm(op, outputs, inputs):
    return "\n\t".join(
        [f"{op} {y}, {x}" for y, x in zip(outputs[0], inputs[0])] + [WAIT_VALU]
    )


@gluon.constexpr_function
def _exp_asm(outputs, inputs):
    return _unary_asm("v_exp_f32", outputs, inputs)


@gluon.constexpr_function
def _rcp_asm(outputs, inputs):
    return _unary_asm("v_rcp_f32", outputs, inputs)


@gluon.constexpr_function
def _rsq_asm(outputs, inputs):
    return _unary_asm("v_rsq_f32", outputs, inputs)


@gluon.constexpr_function
def _in_place(elements):
    return ",".join(["=v"] * elements + [str(i) for i in range(elements)])


@gluon.jit
def _exp2(x, ELEMENTS: gl.constexpr):
    """2 ** x in the registers of x; ELEMENTS of x per thread."""
    return gl.inline_asm(_exp_asm, _in_place(ELEMENTS), [x], x.type, is_pure=True)


@gluon.jit
def _rcp(x):
    return gl.inline_asm(_rcp_asm, ("=&v", "v"), [x], x.type, is_pure=True)


@gluon.jit
def _rsq(x):
    return gl.inline_asm(_rsq_asm, ("=&v", "v"), [x], x.type, is_pure=True)


@gluon.jit
def _muse_swa_one_launch(
    Q, K, V, SEQ, TABLE, K_SCALE, V_SCALE, G, Y, whole, eps, q_s0, q_s1, table_stride, g_s0, g_s1,
    KV_S0: gl.constexpr, KV_S1: gl.constexpr, HEADS: gl.constexpr, HEADS_PER_GROUP: gl.constexpr,
    KV_HEADS: gl.constexpr, SCALE: gl.constexpr,
):  # fmt: skip
    W3: gl.constexpr = _wmma_layout()
    A: gl.constexpr = gl.DotOperandLayout(0, W3, 8)
    B: gl.constexpr = gl.DotOperandLayout(1, W3, 8)
    LP: gl.constexpr = _page_layout()
    LK: gl.constexpr = _key_layout()
    # The merge: [rows, slices, D] with two rows per warp, [rows, D] and [rows, slices]
    LM: gl.constexpr = gl.BlockedLayout([1, 8, 4], [2, 1, 16], [8, 1, 1], [2, 1, 0])
    LR: gl.constexpr = gl.SliceLayout(1, LM)
    LS: gl.constexpr = gl.SliceLayout(2, LM)
    BY_D: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    BY_ROW: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0, 1])

    vbuf = gl.allocate_shared_memory(gl.float8e4nv, [WARPS, SLICE, D], BY_D)
    obuf = gl.allocate_shared_memory(gl.float32, [WARPS, ROWS, D], BY_D)
    mbuf = gl.allocate_shared_memory(gl.float32, [WARPS, ROWS], BY_ROW)
    lbuf = gl.allocate_shared_memory(gl.float32, [WARPS, ROWS], BY_ROW)

    # Workgroups go to the 8 XCDs in turn. The four programs of a (request, KV head) read the same keys: they share one L2
    xcd = gl.program_id(0) % 8
    slot = gl.program_id(0) // 8
    if slot < whole:
        group = slot // 4 * 8 + xcd
        part = slot % 4
    else:  # an odd number of requests leaves four groups, two programs of each to an XCD
        group = whole * 2 + xcd // 2
        part = xcd % 2 * 2 + slot % 2
    seq = group // KV_HEADS
    kv_head = group % KV_HEADS
    kvlen = gl.load(SEQ + seq).to(gl.int32)
    # The last and the first key that token 2 * part of the request sees; the next token sees one more behind and one less in
    # front. first is negative in a context shorter than the window
    last = kvlen - QL + 2 * part
    first = last - (WINDOW - 1)
    ks = gl.load(K_SCALE) * (SCALE * LOG2E)
    vs = gl.load(V_SCALE)

    # Q as [D, rows], the same in every slice. Bits 3 and 4 of D are swapped here and in K, so that K loads 16 bytes at once
    dq = gl.arange(0, D, layout=gl.SliceLayout(0, gl.SliceLayout(2, B)))
    dq = (dq & 39) + ((dq & 8) << 1) + ((dq & 16) >> 1)
    rq = gl.arange(0, ROWS, layout=gl.SliceLayout(0, gl.SliceLayout(1, B)))
    sq = gl.arange(0, WARPS, layout=gl.SliceLayout(1, gl.SliceLayout(2, B)))
    q_at = (seq * QL + part * 2 + rq // GQA) * q_s0 + (kv_head * GQA + rq % GQA) * q_s1
    q = gl.load(Q + q_at[None, None, :] + dq[None, :, None] + (sq * 0)[:, None, None])

    # The gate is used last and waits for nothing
    row = gl.arange(0, ROWS, layout=gl.SliceLayout(1, LR))
    dr = gl.arange(0, D, layout=gl.SliceLayout(0, LR))
    token = seq * QL + part * 2 + row // GQA
    head = kv_head * GQA + row % GQA
    g_at = (
        token * g_s0 + (head // HEADS_PER_GROUP) * g_s1 + (head % HEADS_PER_GROUP) * D
    )
    g = gl.load(G + g_at[:, None] + dr[None, :])

    # Offsets of the 2048 keys. A full window has one table entry per page, and a lane takes the same row of every page
    entry = TABLE + seq * table_stride
    if first >= 0:
        lo = gl.arange(0, PAGE, layout=gl.SliceLayout(0, gl.SliceLayout(2, LP)))
        pg = gl.arange(
            0, SLICE // PAGE, layout=gl.SliceLayout(0, gl.SliceLayout(1, LP))
        )
        sp = gl.arange(0, WARPS, layout=gl.SliceLayout(1, gl.SliceLayout(2, LP)))
        at = first % PAGE + lo
        pages = (
            first // PAGE
            + (at // PAGE)[None, :, None]
            + (sp * (SLICE // PAGE))[:, None, None]
            + pg[None, None, :]
        )
        off = gl.load(entry + pages) * KV_S0 + (at % PAGE * KV_S1)[None, :, None]
        off = off.permute([0, 2, 1]).reshape([WARPS, SLICE])
        off = gl.convert_layout(off, gl.SliceLayout(2, LK), assert_trivial=True)
    else:  # a short context: a key behind its end reads the last written one, never unwritten memory
        kp = gl.arange(0, SLICE, layout=gl.SliceLayout(0, gl.SliceLayout(2, LK)))
        sk = gl.arange(0, WARPS, layout=gl.SliceLayout(1, gl.SliceLayout(2, LK)))
        read = gl.maximum(gl.minimum(sk[:, None] * SLICE + kp[None, :], kvlen - 1), 0)
        off = gl.load(entry + read // PAGE) * KV_S0 + read % PAGE * KV_S1
    dk = gl.arange(0, D, layout=gl.SliceLayout(0, gl.SliceLayout(1, LK)))
    kv_at = (
        off[:, :, None]
        + kv_head * D
        + (dk // 16 % 2 * 16)[None, None, :]
        + (dk % 16 + dk // 32 * 32)[None, None, :]
    )

    # Everything is asked for before the first wait, K first: the scores are computed while V arrives
    k = gl.load(K + kv_at)
    gl.amd.hint.sched_barrier()
    gl.amd.gfx1250.async_copy.global_to_shared(vbuf, V + kv_at)
    gl.amd.gfx1250.async_copy.commit_group()
    gl.amd.hint.sched_barrier()
    k = (
        k.reshape([WARPS, SLICE, 2, 2, 2, 8])
        .permute([0, 1, 2, 4, 3, 5])
        .reshape([WARPS, SLICE, D])
    )
    k = gl.convert_layout(k, A)

    # Scores [slices, keys, rows]. A hidden key starts from HIDDEN instead of 0: every key behind the last one a token sees, and
    # for the second token of a full window the first key. HIDDEN is a power of two, so that in a slice without any visible key
    # (score - maximum) * ks is exactly 0 and its weight in the merge 0
    key = gl.arange(0, SLICE, layout=gl.SliceLayout(0, gl.SliceLayout(2, W3)))
    rs = gl.arange(0, ROWS, layout=gl.SliceLayout(0, gl.SliceLayout(1, W3)))
    sl = gl.arange(0, WARPS, layout=gl.SliceLayout(1, gl.SliceLayout(2, W3)))
    lane = ((sl * SLICE)[:, None] + (key // 8 % 2 * 8)[None, :]).to(gl.float32)
    lane = lane - gl.minimum(last, WINDOW - 1).to(gl.float32)
    behind = lane[:, :, None] - (rs // GQA).to(gl.float32)[None, None, :]
    behind = behind + (key % 8 + key // 16 * 16).to(gl.float32)[None, :, None]
    s = gl.minimum(gl.maximum(behind, 0.0), 1.0) * HIDDEN
    before = (
        (sl == 0)[:, None, None]
        & (key == 0)[None, :, None]
        & (rs >= GQA)[None, None, :]
        & (first >= 0)
    )
    s = gl.where(before, HIDDEN, s)
    s = gl.amd.gfx1250.wmma(k.to(gl.bfloat16), q, s)
    # The two stores below keep the work on K in front of the wait for V
    m = gl.max(s, axis=1)
    mbuf.store(m)
    p = _exp2(
        gl.fma(
            s,
            gl.full([WARPS, SLICE, ROWS], 1.0, gl.float32, W3) * ks,
            (m * -ks)[:, None, :],
        ),
        SLICE // 2,
    )
    lbuf.store(gl.sum(p, axis=1))
    p = gl.convert_layout(p.to(gl.bfloat16), B, assert_trivial=True)
    gl.amd.gfx1250.async_copy.wait_group(0)
    v = vbuf.permute([0, 2, 1]).load(A)
    o = gl.amd.gfx1250.wmma(
        v.to(gl.bfloat16), p, gl.zeros([WARPS, D, ROWS], gl.float32, W3)
    )
    obuf.store(o.permute([0, 2, 1]))

    # Merge, BF16 rounding of the merged row (as the merge launch stores it), RMSNorm, gate
    gl.barrier()
    o = obuf.permute([1, 0, 2]).load(LM)
    m = mbuf.permute([1, 0]).load(LS)
    norm = lbuf.permute([1, 0]).load(LS)
    w = _exp2((m - gl.max(m, axis=1)[:, None]) * ks, WARPS)
    total = gl.convert_layout(
        gl.sum(norm * w, axis=1), gl.SliceLayout(1, LR), assert_trivial=True
    )
    x = gl.sum(o * w[:, :, None], axis=1)
    x = (x * (_rcp(total) * vs)[:, None]).to(gl.bfloat16).to(gl.float32)
    x = x * _rsq(gl.sum(x * x, axis=1) / D + eps)[:, None]
    x = x * _rcp(1.0 + _exp2(g.to(gl.float32) * -LOG2E, 4))
    gl.store(Y + ((token * HEADS + head) * D)[:, None] + dr[None, :], x.to(gl.bfloat16))


def muse_swa_one_launch_applies(call: SwaOneLaunch) -> bool:
    """1..16 requests of 8 verify tokens, 32 query and 4 KV heads of 64, FP8 cache in 16-token pages below 2 GB."""
    q, k, v, seqused_k, block_table, _, k_descale, v_descale = call
    return (
        0 < seqused_k.numel() <= MAX_SEQS
        and q.shape[1:] == (32, 64)
        and q.shape[0] == seqused_k.numel() * 8
        and q.dtype == torch.bfloat16
        and q.stride(2) == 1
        and k.shape[1:] == v.shape[1:] == (16, 4, 64)
        and k.dtype == v.dtype == torch.float8_e4m3fn
        and k.is_contiguous()
        and v.is_contiguous()
        and k.data_ptr() % 16 == v.data_ptr() % 16 == 0
        and max(k.numel(), v.numel()) < 2**31  # offsets are signed 32-bit words
        and block_table.dtype == torch.int32
        and block_table.stride(1) == 1
        and seqused_k.stride(0) == 1
        and k_descale is not None
        and v_descale is not None
    )


def muse_swa_one_launch(
    call: SwaOneLaunch, gate: torch.Tensor, eps: float
) -> torch.Tensor:
    """Attention output ``[tokens, 2048]`` BF16 of a deferred ``call``, normalized per head and gated with the grouped
    ``[tokens, groups, heads per group * 64]`` view ``gate``."""
    q, k = call.q, call.k
    n, heads = call.seqused_k.numel(), q.shape[1]
    assert gate is not None and gate.stride(2) == 1 and gate.dtype == torch.bfloat16
    y = torch.empty((n * 8, heads * 64), device=q.device, dtype=torch.bfloat16)
    _muse_swa_one_launch[(n * heads // 2,)](
        q, k, call.v, call.seqused_k, call.block_table, call.k_descale, call.v_descale, gate, y, n // 2 * 4, eps,
        q.stride(0), q.stride(1), call.block_table.stride(0), gate.stride(0), gate.stride(1), k.stride(0), k.stride(1),
        heads, gate.shape[2] // 64, k.shape[2], float(call.softmax_scale), num_warps=8,
    )  # fmt: skip
    return y
