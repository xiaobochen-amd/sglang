"""Full-layer target verify with a length-balanced split-KV work list, Triton only (gfx1250, 4 KV heads per rank).

``gqa_verify_splitkv_2kv`` gives every request the same number of splits, so in a batch of uneven contexts the
longest request sets the time while the programs of the short requests finish early. Here, as in
``muse_verify_balanced`` (gfx950, FlyDSL partials), a tiny planning kernel cuts the batch's total key tiles into
equal segments (each request gets ``ceil(tiles / segment)`` of them; a request without keys gets none and its
output rows are 0), the partials kernel runs one segment per (program, KV-head pair) and writes the segment's
slot, and the merge reads each request's own slots.
Everything stays on the device: no host read of the lengths, fixed launch grids for a given number of requests, so
the step is graph-capturable.

The tile math is ``_vv2_tile`` of ``gqa_verify_splitkv_2kv`` with the same Q prologue, page-id prefetch and
interior / masked tile split, so a segment gives the partials that kernel gives for the same key range in the same
mode (``fp8``: per-row FP8 Q on the FP8 K, FP8 P for P.V; else BF16 QK / PV).

Plan unit: one key tile of ``bn`` keys, counted from key 0 of each request. Plan row ``p`` = (request, first tile,
end tile, slot); idle rows (``p`` >= segments in use) hold slot ``segments`` and their programs return at once.
A decode graph is captured for fewer batch sizes than occur, so a batch can hold padded request slots: the server
fills them with 8 + 8 keys (seq_lens padded with the draft-token count, one page of request-pool row 0), which
is one tile, so a padded slot costs one single-tile segment; its rows are computed like any 16-key request's.
Partials: ``[segments + 1, 8, heads, 64]`` FP32 with max / denom ``[segments + 1, 8, heads]`` (log2 domain), the
layout of ``muse_verify_balanced``; the last slot is the spare one of that layout and is neither written nor read.

No FlyDSL / aiter import: this module and its merge are all a gfx1250 server needs for the path.
"""

import os

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.gqa_verify_splitkv_2kv import GQA, HD, QL, _vv2_tile

# plan rows per planning program, and requests the plan holds (fixed: neither depends on the batch, so every batch
# size shares one compiled plan kernel)
PLAN_BLOCK_P = 64
MAX_REQUESTS = 64

# gfx1250 TP4 launches: (min_seqs, max_seqs) -> (segments, bn, min_tiles, num_warps, num_stages). Programs per call
# = segments x 2 KV-head pairs; ``min_tiles`` is the shortest segment (a segment pays a fixed Q prologue and a
# 32 KB epilogue). Only ``bn``, warps and stages are compile-time: the segment count and the floor are run-time
# arguments, so ranges can differ without another compile. Tiles and warps are those of the unbalanced kernel's tuned
# launches.
# Measured per layer call with the merge, other kernels in between as in a decode step, on context lengths of requests
# that decoded together on AgentX (us, unbalanced launch -> this one; all keys, longest request):
#   requests   less uneven                      more uneven
#   4          470K, 171K         74 ->  81     342K, 156K         66 ->  74
#   6          1.1M, 280K        105 -> 103     1.3M, 673K        177 -> 114
#   8          1.5M, 471K        171 -> 120     1.6M, 673K        220 -> 124
#   12         2.6M, 713K        202 -> 176     2.2M, 722K        196 -> 155
#   16         2.0M, 471K        155 -> 145     2.6M, 713K        211 -> 178
#   20         3.7M, 711K        260 -> 245     2.5M, 716K        227 -> 177
# Below 5 requests the planning kernel costs more than the balance gives. 256 segments beat 128 at 5 to 8 requests and
# 512 at 5 to 7 and 16 to 24.
# 26 and more, with the merge, against the unbalanced launch run longest request first, on context lengths of AgentX
# requests at concurrency 64 (us, mean of 3 batches):
#   requests   unbalanced   256 segments   512
#   26         333          278            302
#   32         367          291            322
#   36         368          283            314
#   40         533          459            472
#   48         547          456            472
#   56         667          586            572
#   64         667          599            561
# The two tables above are 3-stage launches. 2 stages against 3 with the merge, same output bits (us, mean of 4 batches,
# alternating runs):
#   requests      5    8    12   16   20   24   26   32   40   48   56 (512)   64 (512)
#   3 stages    101  127   150  167  229  266  295  342  419  442        610        649
#   2 stages     79  106   129  144  209  253  280  327  398  423        626        671
GFX1250_BAL_TP4 = (
    ((5, 48), (256, 128, 4, 4, 2)),
    ((49, 64), (512, 128, 4, 4, 3)),
)
# merge launch: (segments per load block, (token, head) rows per program, warps)
REDUCE_LAUNCH = (32, 1, 1)


def _parse_launch_table(text, default):
    """``"3-8:256,128,4,4,3;9-24:512,128,4,4,3"`` -> launch table (``SGLANG_ROCM_MUSE_VERIFY_BAL_LAUNCH``)."""
    text = text.strip()
    if not text:
        return default
    table = []
    for item in text.split(";"):
        span, values = item.split(":")
        lo, hi = (int(x) for x in span.split("-"))
        segments, bn, min_tiles, warps, stages = (int(x) for x in values.split(","))
        if not 2 <= lo <= hi:
            raise ValueError(
                f"balanced verify launch: requests {span} (need 2 <= lo <= hi)"
            )
        if warps not in (1, 2, 4, 8, 16) or stages < 1:
            raise ValueError(
                f"balanced verify launch: warps={warps} stages={stages} (need warps 1 / 2 / 4 / 8 / 16, stages >= 1)"
            )
        _check_launch(hi, segments, bn, min_tiles)
        table.append(((lo, hi), (segments, bn, min_tiles, warps, stages)))
    return tuple(table)


def _check_launch(num_seqs, segments, bn, min_tiles):
    if not (
        0 < num_seqs <= MAX_REQUESTS
        and segments % PLAN_BLOCK_P == 0
        and segments >= 2 * num_seqs
        and bn in (32, 64, 128, 256)
        and min_tiles >= 1
    ):
        raise ValueError(
            f"balanced verify launch: requests={num_seqs} segments={segments} bn={bn} min_tiles={min_tiles} "
            f"(need 1..{MAX_REQUESTS} requests, segments a multiple of {PLAN_BLOCK_P} and >= 2 x requests, "
            "bn 32 / 64 / 128 / 256, min_tiles >= 1)"
        )


# bench / tuning override; the server default is the table above
_LAUNCH_TABLE = _parse_launch_table(
    os.environ.get("SGLANG_ROCM_MUSE_VERIFY_BAL_LAUNCH", ""), GFX1250_BAL_TP4
)


def launch_for(num_seqs: int):
    """(segments, bn, min_tiles, num_warps, num_stages) of this batch size, or None outside the balanced range."""
    for (lo, hi), launch in _LAUNCH_TABLE:
        if lo <= num_seqs <= hi:
            return launch
    return None


def use_balanced_2kv(num_seqs: int, kv_heads: int) -> bool:
    # tuned shape: 4 KV heads per rank (TP4); 1 request has nothing to balance
    return kv_heads == 4 and launch_for(num_seqs) is not None


@triton.jit(do_not_specialize=["num_seqs", "segments", "bn", "min_tiles"])
def _bal_plan(
    SEQ_LENS,
    PLAN,
    SEG_START,
    SEG_COUNT,
    num_seqs,
    segments,
    bn,
    min_tiles,
    BLOCK_R: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    # ``_plan_kernel`` of muse_verify_balanced in key tiles, with the batch size, segment count, tile size and floor
    # as run-time arguments: every program recomputes the per-request counts and fills BLOCK_P plan rows
    r = tl.arange(0, BLOCK_R)
    rmask = r < num_seqs
    lens = tl.load(SEQ_LENS + r, mask=rmask, other=0).to(tl.int32)
    tiles = (lens + bn - 1) // bn
    total = tl.sum(tiles, axis=0)
    # segment length: the total over the segments left after one per request, never below the floor
    budget = tl.maximum(segments - num_seqs, 1)
    seg = tl.maximum((total + budget - 1) // budget, min_tiles)
    # a request without keys gets no segment: the merge writes 0 for its rows
    count = tl.where(rmask, (tiles + seg - 1) // seg, 0)
    # first slot of each request: the counts of the requests before it
    start = tl.sum(tl.where(r[None, :] < r[:, None], count[None, :], 0), axis=1)
    if tl.program_id(0) == 0:
        tl.store(SEG_START + r, start, mask=rmask)
        tl.store(SEG_COUNT + r, count, mask=rmask)
    used = tl.sum(count, axis=0)
    p = tl.program_id(0) * BLOCK_P + tl.arange(0, BLOCK_P)
    # owner request of row p: the last request whose first slot is <= p (requests without segments share the first
    # slot of the next one, which is the last of them)
    owner = (
        tl.sum(((start[None, :] <= p[:, None]) & rmask[None, :]).to(tl.int32), axis=1)
        - 1
    )
    owner = tl.maximum(owner, 0)
    own = r[None, :] == owner[:, None]
    own_start = tl.sum(tl.where(own, start[None, :], 0), axis=1)
    own_tiles = tl.sum(tl.where(own, tiles[None, :], 0), axis=1)
    i = p - own_start
    busy = p < used
    tl.store(PLAN + p * 4, tl.where(busy, owner, 0))
    tl.store(PLAN + p * 4 + 1, tl.where(busy, i * seg, 0))
    tl.store(PLAN + p * 4 + 2, tl.where(busy, tl.minimum(i * seg + seg, own_tiles), 0))
    # idle rows name the spare slot
    tl.store(PLAN + p * 4 + 3, tl.where(busy, p, segments))


def verify_plan(seqused_k, segments, bn, min_tiles):
    """(plan [segments, 4] int32 rows (request, first tile, end tile, slot), seg_start [n], seg_count [n])."""
    n = seqused_k.numel()
    _check_launch(n, segments, bn, min_tiles)
    dev = seqused_k.device
    plan = torch.empty((segments, 4), dtype=torch.int32, device=dev)
    seg_start = torch.empty(n, dtype=torch.int32, device=dev)
    seg_count = torch.empty(n, dtype=torch.int32, device=dev)
    _bal_plan[(segments // PLAN_BLOCK_P,)](
        seqused_k, plan, seg_start, seg_count, n, segments, bn, min_tiles, MAX_REQUESTS, PLAN_BLOCK_P,
        num_warps=2,
    )  # fmt: skip
    return plan, seg_start, seg_count


@triton.jit(do_not_specialize=["q_stride_0", "q_stride_1", "table_stride", "segments"])
def _bal_partials(
    Q,
    K,
    V,
    SEQ,
    TABLE,
    PLAN,
    PARTIAL,
    MAXIMUM,
    DENOM,
    K_SCALE,
    q_stride_0,
    q_stride_1,
    kv_s0: tl.constexpr,
    kv_s1: tl.constexpr,
    table_stride,
    segments,
    HEADS: tl.constexpr,
    PAGE: tl.constexpr,
    SCALE: tl.constexpr,
    BN: tl.constexpr,
    QF8: tl.constexpr,
    PVF8: tl.constexpr,
    QSPLIT: tl.constexpr,
    TPF: tl.constexpr,
):
    # ``_vv2_partials`` (full layers) over the plan row's tiles [begin, end) of its request, written to its slot
    row, pair = tl.program_id(0), tl.program_id(1)
    seq = tl.load(PLAN + row * 4)
    begin = tl.load(PLAN + row * 4 + 1)
    end = tl.load(PLAN + row * 4 + 2)
    slot = tl.load(PLAN + row * 4 + 3)
    if slot >= segments:
        # idle row: nothing reads the spare slot
        return
    K += pair * 128
    V += pair * 128
    kvlen = tl.load(SEQ + seq).to(tl.int32)
    context = kvlen - 8
    mr = tl.arange(0, 64)
    d = tl.arange(0, 64)
    nr = tl.arange(0, BN)
    qrel = mr // 8
    qrow = seq * 8 + qrel
    head0 = pair * 16 + mr % 8
    head1 = 8 + head0
    q0 = tl.load(
        Q + qrow[:, None] * q_stride_0 + head0[:, None] * q_stride_1 + d[None, :]
    ).to(tl.float32)
    q1 = tl.load(
        Q + qrow[:, None] * q_stride_0 + head1[:, None] * q_stride_1 + d[None, :]
    ).to(tl.float32)
    scale = SCALE * 1.4426950408889634
    if K_SCALE is not None:
        scale *= tl.load(K_SCALE)
    if QF8:
        qs0 = tl.maximum(tl.max(tl.abs(q0), axis=1), 1e-20) / 448.0
        qs1 = tl.maximum(tl.max(tl.abs(q1), axis=1), 1e-20) / 448.0
        q0s = q0 / qs0[:, None]
        q1s = q1 / qs1[:, None]
        q0c = q0s.to(tl.float8e4nv)
        q1c = q1s.to(tl.float8e4nv)
        if QSPLIT:
            q0l = (q0s - q0c.to(tl.float32)).to(tl.float8e4nv)
            q1l = (q1s - q1c.to(tl.float32)).to(tl.float8e4nv)
        else:
            q0l = q0c
            q1l = q1c
        c0 = qs0 * scale
        c1 = qs1 * scale
    else:
        q0c = q0.to(tl.bfloat16)
        q1c = q1.to(tl.bfloat16)
        q0l = q0c
        q1l = q1c
        c0 = tl.full((64,), 1.0, tl.float32) * scale
        c1 = tl.full((64,), 1.0, tl.float32) * scale
    # tiles below (context + 1) // BN hold only keys every query sees: no mask there
    interior_end = tl.minimum(end, (context + 1) // BN)
    m0 = tl.full((64,), float("-inf"), tl.float32)
    m1 = tl.full((64,), float("-inf"), tl.float32)
    l0 = tl.zeros((64,), tl.float32)
    l1 = tl.zeros((64,), tl.float32)
    acc0 = tl.zeros((64, 64), tl.float32)
    acc1 = tl.zeros((64, 64), tl.float32)
    table_row = TABLE + seq * table_stride
    # page ids are software-pipelined one tile ahead of the KV loads, as in _vv2_partials
    pos0 = begin * BN + nr
    nxt_blocks = tl.load(table_row + pos0 // PAGE, mask=pos0 < kvlen, other=0)
    for tile in range(begin, interior_end):
        blocks = nxt_blocks
        if TPF:
            pos1 = (tile + 1) * BN + nr
            nxt_blocks = tl.load(table_row + pos1 // PAGE, mask=pos1 < kvlen, other=0)
        else:
            blocks = tl.load(table_row + (tile * BN + nr) // PAGE)
        acc0, acc1, m0, m1, l0, l1 = _vv2_tile(
            acc0, acc1, m0, m1, l0, l1, q0c, q1c, q0l, q1l, c0, c1, K, V, blocks, tile, kv_s0, kv_s1, nr, d,
            context, kvlen, 0, qrel, BN, PAGE, False, 0, QF8, PVF8, QSPLIT,
        )  # fmt: skip
    for tile in range(tl.maximum(begin, interior_end), end):
        pos1 = tile * BN + nr
        blocks = tl.load(table_row + pos1 // PAGE, mask=pos1 < kvlen, other=0)
        acc0, acc1, m0, m1, l0, l1 = _vv2_tile(
            acc0, acc1, m0, m1, l0, l1, q0c, q1c, q0l, q1l, c0, c1, K, V, blocks, tile, kv_s0, kv_s1, nr, d,
            context, kvlen, 0, qrel, BN, PAGE, True, 0, QF8, PVF8, QSPLIT,
        )  # fmt: skip
    i0 = (slot * 8 + qrel) * HEADS + head0
    i1 = (slot * 8 + qrel) * HEADS + head1
    tl.store(MAXIMUM + i0, m0)
    tl.store(MAXIMUM + i1, m1)
    tl.store(DENOM + i0, l0)
    tl.store(DENOM + i1, l1)
    tl.store(PARTIAL + i0[:, None] * 64 + d[None, :], acc0)
    tl.store(PARTIAL + i1[:, None] * 64 + d[None, :], acc1)


@triton.jit(
    do_not_specialize=["N", "H", "y_stride_t", "y_stride_h", "stride_g0", "stride_g1"]
)
def _bal_reduce(
    PARTIAL,
    MAXIMUM,
    DENOM,
    SEG_START,
    SEG_COUNT,
    V_SCALE,
    G,
    W,
    Y,
    eps,
    N,
    H,
    y_stride_t,
    y_stride_h,
    stride_g0,
    stride_g1,
    HEADS_PER_GROUP: tl.constexpr,
    QL_: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_M: tl.constexpr,
    NORM: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_GATE: tl.constexpr,
):
    # ``_seg_reduce`` of muse_verify_balanced (same math and layout). BLOCK_M (token, head) rows per program; row =
    # token * H + head; token = request * QL + t; a row merges the slots [start, start + count) of its request.
    # count 0 (a request without keys): nothing is read, the row is 0 (with the norm: 0 as long as eps > 0).
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < N
    token = rows // H
    head = rows % H
    req = token // QL_
    t = token % QL_
    s0 = tl.load(SEG_START + req, mask=row_mask, other=0)
    cnt = tl.load(SEG_COUNT + req, mask=row_mask, other=0)
    d = tl.arange(0, 64)
    s = tl.arange(0, BLOCK_S)
    gmax = tl.full((BLOCK_M,), float("-inf"), tl.float32)
    for base in range(0, tl.max(cnt, axis=0), BLOCK_S):
        valid = (base + s[None, :]) < cnt[:, None]
        index = ((s0[:, None] + base + s[None, :]) * QL_ + t[:, None]) * H + head[
            :, None
        ]
        m = tl.load(MAXIMUM + index, mask=valid, other=float("-inf"))
        l = tl.load(DENOM + index, mask=valid, other=0.0)
        gmax = tl.maximum(gmax, tl.max(tl.where(l > 0, m, float("-inf")), axis=1))
    gmax = tl.where(gmax > float("-inf"), gmax, 0.0)
    total = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, 64), tl.float32)
    for base in range(0, tl.max(cnt, axis=0), BLOCK_S):
        valid = (base + s[None, :]) < cnt[:, None]
        index = ((s0[:, None] + base + s[None, :]) * QL_ + t[:, None]) * H + head[
            :, None
        ]
        m = tl.load(MAXIMUM + index, mask=valid, other=float("-inf"))
        l = tl.load(DENOM + index, mask=valid, other=0.0)
        w = tl.where(l > 0, tl.exp2(m - gmax[:, None]), 0.0)
        total += tl.sum(l * w, axis=1)
        part = tl.load(
            PARTIAL + index[:, :, None] * 64 + d[None, None, :],
            mask=valid[:, :, None],
            other=0.0,
        )
        acc += tl.sum(part * w[:, :, None], axis=1)
    inverse = tl.where(total > 0, 1.0 / total, 0.0)
    if V_SCALE is not None:
        inverse *= tl.load(V_SCALE)
    x = acc * inverse[:, None]
    if NORM:
        # the merged row is rounded to BF16, as the merge kernel stores it, before the norm
        x = x.to(tl.bfloat16).to(tl.float32)
        rstd = 1.0 / tl.sqrt(tl.sum(x * x, axis=1) / 64 + eps)
        x = x * rstd[:, None]
        if HAS_WEIGHT:
            x = x * tl.load(W + d).to(tl.float32)[None, :]
        if HAS_GATE:
            offset = (head // HEADS_PER_GROUP) * stride_g1 + (
                head % HEADS_PER_GROUP
            ) * 64
            g = tl.load(
                G + token[:, None] * stride_g0 + offset[:, None] + d[None, :],
                mask=row_mask[:, None],
                other=0.0,
            )
            x = x * tl.sigmoid(g.to(tl.float32))
    tl.store(
        Y + token[:, None] * y_stride_t + head[:, None] * y_stride_h + d[None, :],
        x,
        mask=row_mask[:, None],
    )


def _launch_reduce(
    partial, maximum, denom, segs, v_scale, y, y_stride_t, y_stride_h, norm,
    gate=None, eps=0.0, weight=None,
):  # fmt: skip
    seg_start, seg_count, (block_s, block_m, warps) = segs
    heads = maximum.shape[2]
    n = seg_start.numel() * QL * heads
    if gate is None:
        stride_g0 = stride_g1 = 0
        heads_per_group = heads
    else:
        heads_per_group = gate.shape[-1] // HD
        stride_g0, stride_g1 = gate.stride(0), gate.stride(1)
    _bal_reduce[(triton.cdiv(n, block_m),)](
        partial, maximum, denom, seg_start, seg_count, v_scale, gate, weight, y, eps, n, heads,
        y_stride_t, y_stride_h, stride_g0, stride_g1, heads_per_group, QL, block_s, block_m,
        norm, weight is not None, gate is not None, num_warps=warps,
    )  # fmt: skip
    return y


def segmented_reduce_norm_gate(state, out_shape, out_dtype, gate, eps, weight=None):
    """``verify_reduce_norm_gate`` for the deferred state of ``gqa_verify_balanced_2kv``:
    (partial, maximum, denom, (seg_start, seg_count, reduce launch), v_descale)."""
    partial, maximum, denom, segs, v_scale = state
    y = torch.empty(out_shape, device=partial.device, dtype=out_dtype)
    heads = maximum.shape[2]
    return _launch_reduce(
        partial, maximum, denom, segs, v_scale, y, heads * HD, HD, True, gate, eps, weight
    )  # fmt: skip


def gqa_verify_balanced_2kv(
    q,
    k,
    v,
    out,
    seqused_k,
    block_table,
    softmax_scale,
    k_descale,
    v_descale,
    *,
    defer_reduce=False,
    fp8=False,
    segments=None,
    bn=None,
    min_tiles=None,
    num_warps=None,
    num_stages=None,
):
    """Full-attention verify (8 tokens x GQA 8 per request, 2 or 4 KV heads per rank) with the length-balanced work
    list; ``fp8`` as in ``gqa_verify_splitkv_2kv``. Launch arguments default to the table entry of the batch size.
    Deferred: returns (partial, maximum, denom, (seg_start, seg_count, reduce launch)) for
    ``verify_reduce_norm_gate``."""
    num_seqs = seqused_k.numel()
    heads, kv_heads = q.shape[1], k.shape[2]
    pairs = kv_heads // 2
    assert q.dtype == torch.bfloat16 and k.dtype == v.dtype
    assert q.shape[-1] == HD and kv_heads in (2, 4) and heads == GQA * kv_heads
    assert k.shape[1] == v.shape[1] and k.shape[1] in (16, 32, 64, 128)
    assert (
        q.shape[0] == num_seqs * QL
        and k.stride() == v.stride()
        and k.stride(2) == 64
        and k.stride(3) == 1
    )
    table = launch_for(num_seqs) or GFX1250_BAL_TP4[0][1]
    segments = segments or table[0]
    bn = bn or table[1]
    min_tiles = min_tiles or table[2]
    plan, seg_start, seg_count = verify_plan(seqused_k, segments, bn, min_tiles)
    state_shape = (segments + 1, QL, heads)
    partial = torch.empty((*state_shape, HD), dtype=torch.float32, device=q.device)
    maximum = torch.empty(state_shape, dtype=torch.float32, device=q.device)
    denom = torch.empty(state_shape, dtype=torch.float32, device=q.device)
    _bal_partials[(segments, pairs)](
        q, k, v, seqused_k, block_table, plan, partial, maximum, denom, k_descale,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), block_table.stride(0), segments,
        heads, k.shape[1], float(softmax_scale), bn, fp8, fp8, False, fp8,
        num_warps=num_warps or table[3], num_stages=num_stages or table[4], matrix_instr_nonkdim=16,
    )  # fmt: skip
    segs = (seg_start, seg_count, REDUCE_LAUNCH)
    if defer_reduce:
        # the caller merges the partials itself (verify_reduce_norm_gate)
        return partial, maximum, denom, segs
    return _launch_reduce(
        partial, maximum, denom, segs, v_descale, out, out.stride(0), out.stride(1), False
    )  # fmt: skip
