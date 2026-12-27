"""One-launch QKV + output-gate projection with QK RMSNorm / RoPE / FP8 KV-cache store for Muse Spark on gfx1250.

Replaces the two launches of ``qkv_proj_qk_norm_rope_cache`` (split-K partials + ``_qkv_epilogue``) for 1-64 rows
at the TP4 shape (x [M, 8192] @ W[4608, 8192]^T, 72 heads of 64 = 32 Q, 4 K, 4 V, 32 gate).

Split-K streaming GEMM over 256 CTAs: CTA ``pid`` owns K slice ``s = pid % 8`` (the 8 x 1024 K partition of the
Triton partials) and lane ``pid // 8``. Its x slice [M, 1024] is TDM-loaded into LDS once; its weight tiles stream
through a ring of TDM buffers in 3 steps of 4 16-row tiles (warp w = tile w): steps 0 and 1 are the whole heads
lane and lane + 32, step 2 is one of the 32 remaining tiles (heads 64-71; warp 0 only). WMMA 16x16x32 chains run
in increasing k, so each FP32 partial is bit-identical to ``_dense_partial``.

After the stream the CTA stores its partials (tile-major [8, tile, M, 16] workspace, device-scope write-through
stores), waits for their acknowledgement, and counts them on their heads with ONE atomic instruction (thread st
adds 4 / 1 to the step-st head's counter). The arrival that brings a head's count to a multiple of 32 (8 splits x
4 tiles) is the last one: that CTA reads the head's 8 partials (device-scope loads, all its completed heads in one
round trip), reduces them in the tree of ``_qkv_epilogue`` and applies the head's epilogue: gate store; Q
norm/scale/RoPE; K norm/RoPE + FP8 cache store; V store + FP8 cache store. No CTA ever waits on another CTA and
no cache-wide fence (global_wb / global_inv) is needed. Counters only grow (a multiple of 32 after every complete
launch, int32 wrap-around safe), so graph replays need no reset; they are per device and assume one launch in
flight per device (one stream).

Precision: the partial sum tree, BF16 round trips, RMSNorm reduction tree and RoPE math are those of
``_qkv_epilogue`` (layouts chosen to match its compiled layouts), so outputs are bitwise equal to the stock
two-launch path.
"""

import os

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

# SGLANG_MUSE_QKV_FUSED: 1 (default) = measured routing on gfx1250: 17-32 rows take this kernel's one-pass
# streaming partials (``qkv_partials``) ahead of the stock epilogue launch, other row counts stay stock (the
# one-launch kernel measured slower than stock at every row count); 2 = the one-launch kernel for 1-64 rows;
# 0 = stock everywhere.
QKV_FUSED_MODE = int(os.environ.get("SGLANG_MUSE_QKV_FUSED", "1"))
MAX_ROWS = 64
PARTIALS_ROWS = (17, 32)  # rows served by qkv_partials in mode 1
SPLIT_K = 8
D = 64
_CNT_STRIDE = 32  # int32 words between head counters (128 B, one cache line each)
_LANES = 32  # CTAs per K slice (grid 256 / SPLIT_K 8) in every FUSED_LAUNCH config

# (max rows, (grid, warps (= tiles in flight per CTA), MPAD, K chunk, ring slots, K sub-tile, epilogue rows a pass))
FUSED_LAUNCH = (
    (8, (256, 4, 16, 256, 7, 128, 8)),
    (16, (256, 4, 16, 256, 7, 128, 16)),
    (32, (256, 4, 32, 256, 6, 128, 32)),
    (64, (256, 4, 64, 256, 4, 64, 32)),
)

_state = {}


@gluon.constexpr_function
def _wmma_layout(wp):
    bases = []
    b = 1
    while b < wp:
        bases.append([0, b])
        b *= 2
    return gl.amd.AMDWMMALayout(3, True, bases, [], [16, 16, 32])


@gluon.constexpr_function
def _part_layout(wp):
    # [rows, SK, D] partial tile: 4 consecutive columns a thread, 16 lanes across D, the SK partials split over
    # lane bit 4 (splits h, h+2, h+4, h+6 in registers): the compiled layout of _qkv_epilogue's [SK, D] tile,
    # which fixes its partial-sum tree ((s0+s2)+(s4+s6))+((s1+s3)+(s5+s7)) and its RMS-sum tree.
    return gl.BlockedLayout([1, 1, 4], [1, 2, 16], [wp, 1, 1], [2, 1, 0])


@gluon.jit
def _head_load(P, M, head, r0, ok, N: gl.constexpr, SK: gl.constexpr, WP: gl.constexpr, RE: gl.constexpr):
    """The SK FP32 partials [RE, SK, D] of ``head`` for rows r0..r0+RE (device-scope loads; nothing if not ok).
    P is tile-major, P[s, tile, m, 16]: each tile's [M, 16] partial is one contiguous block."""
    D: gl.constexpr = 64
    L3: gl.constexpr = _part_layout(WP)
    r3 = gl.arange(0, RE, layout=gl.SliceLayout(1, gl.SliceLayout(2, L3)))
    s3 = gl.arange(0, SK, layout=gl.SliceLayout(0, gl.SliceLayout(2, L3)))
    c3 = gl.arange(0, D, layout=gl.SliceLayout(0, gl.SliceLayout(1, L3)))
    rows3 = gl.minimum(r0 + r3, M - 1)  # rows past M re-read row M - 1 (never stored): whole 16 B loads
    offs = (s3[None, :, None] * (M * N) + ((head * 4 + c3 // 16)[None, None, :] * M + rows3[:, None, None]) * 16
            + (c3 % 16)[None, None, :])
    return gl.amd.gfx1250.buffer_load(P, offs, mask=(offs >= 0) & ok, other=0.0, cache=".cg")


@gluon.jit
def _head_finish(
    part, KCACHE, VCACHE, QO, KO, VO, GO, ksc, vsc, cs_buf, slot_buf, M, head, r0,
    HQ: gl.constexpr, HK: gl.constexpr, WP: gl.constexpr, EPS: gl.constexpr, SCALE: gl.constexpr,
    ROPE: gl.constexpr, RE: gl.constexpr,
):
    """Epilogue of ``head`` for rows r0..r0+RE from its partials: the math and trees of ``_qkv_epilogue``."""
    D: gl.constexpr = 64
    L3: gl.constexpr = _part_layout(WP)
    LV: gl.constexpr = gl.SliceLayout(1, L3)  # [rows, D] after the split reduction
    # [rows, D] with each RoPE pair in one thread
    LR: gl.constexpr = gl.BlockedLayout([1, 2], [1, 32], [WP, 1], [1, 0])
    LR3: gl.constexpr = gl.BlockedLayout([1, 1, 2], [1, 32, 1], [WP, 1, 1], [2, 1, 0])
    LP: gl.constexpr = gl.SliceLayout(2, LR3)  # [rows, D // 2]
    rv = gl.arange(0, RE, layout=gl.SliceLayout(1, LV))
    cv = gl.arange(0, D, layout=gl.SliceLayout(0, LV))
    QH: gl.constexpr = HQ
    KH: gl.constexpr = HQ + HK
    VH: gl.constexpr = HQ + 2 * HK

    proj = gl.sum(part, axis=1).to(gl.bfloat16)  # [RE, D] in LV
    rows = r0 + rv
    rmask = rows < M
    if head < KH:
        # Q or K head: RMSNorm (+ query scale) + interleaved RoPE
        f = proj.to(gl.float32)
        inv = gl.rsqrt(gl.sum(f * f, axis=1) / D + EPS)
        value = (f * inv[:, None]).to(gl.bfloat16).to(gl.float32)
        if head < QH:
            value = (value * SCALE).to(gl.bfloat16).to(gl.float32)
        if ROPE:
            pv = gl.convert_layout(value, LR)
            even, odd = gl.split(gl.reshape(pv, [RE, D // 2, 2]))
            csp = cs_buf.index(r0 // RE)
            cosine = csp.slice(0, D // 2, 1).load(LP)
            sine = csp.slice(D // 2, D // 2, 1).load(LP)
            e_first = (even * cosine).to(gl.bfloat16).to(gl.float32)
            e_second = ((-odd) * sine).to(gl.bfloat16).to(gl.float32)
            o_first = (odd * cosine).to(gl.bfloat16).to(gl.float32)
            o_second = (even * sine).to(gl.bfloat16).to(gl.float32)
            out = gl.reshape(gl.join(e_first + e_second, o_first + o_second), [RE, D])
            out = gl.convert_layout(out.to(gl.bfloat16), LV)
        else:
            out = value.to(gl.bfloat16)
        if head < QH:
            gl.store(QO + rows[:, None] * (HQ * D) + (head * D + cv)[None, :], out, mask=rmask[:, None])
        else:
            kh = head - QH
            gl.store(KO + rows[:, None] * (HK * D) + (kh * D + cv)[None, :], out, mask=rmask[:, None])
            slot = slot_buf.index(r0 // RE).load(gl.SliceLayout(1, LV))
            ok = rmask & (slot >= 0)
            kq = (out.to(gl.float32) / ksc).to(gl.float8e4nv)
            gl.store(KCACHE + slot[:, None] * (HK * D) + (kh * D + cv)[None, :], kq, mask=ok[:, None])
    elif head < VH:
        vh = head - KH
        gl.store(VO + rows[:, None] * (HK * D) + (vh * D + cv)[None, :], proj, mask=rmask[:, None])
        slot = slot_buf.index(r0 // RE).load(gl.SliceLayout(1, LV))
        ok = rmask & (slot >= 0)
        vq = (proj.to(gl.float32) / vsc).to(gl.float8e4nv)
        gl.store(VCACHE + slot[:, None] * (HK * D) + (vh * D + cv)[None, :], vq, mask=ok[:, None])
    else:
        gh = head - VH
        gl.store(GO + rows[:, None] * (HQ * D) + (gh * D + cv)[None, :], proj, mask=rmask[:, None])


@gluon.jit
def _step_tiles(st: gl.constexpr, lane0, widx, CPS: gl.constexpr, SF: gl.constexpr):
    """Weight tile of each warp in step ``st`` and whether it exists. Steps < SF: CTA lane0 owns the whole head
    lane0 + CPS * st (warp w = its tile w); step SF (tail): one tile per CTA lane, on warp 0."""
    if st < SF:
        tile = 4 * (lane0 + CPS * st) + widx
        valid = widx >= 0
    else:
        tile = 4 * CPS * SF + lane0 + CPS * widx
        valid = widx == 0
    return tile, valid


@gluon.jit
def _step_head(st, lane0, CPS: gl.constexpr, SF: gl.constexpr):
    """The head of this CTA's tiles in step ``st`` (a whole head in full steps, one tile of it in the tail)."""
    return gl.where(st < SF, lane0 + CPS * st, CPS * SF + lane0 // 4)


@gluon.jit
def _store_partial(acc, P, s, lane0, M, st: gl.constexpr, N: gl.constexpr, WP: gl.constexpr, MPAD: gl.constexpr,
                   CPS: gl.constexpr, SF: gl.constexpr, WMMA: gl.constexpr, EPI: gl.constexpr):
    """FP32 partials [M, 16] of step st's tiles -> P. One launch (EPI >= 1): tile-major P[s, tile, m, 16] with
    device-scope write-through stores. Partials only (EPI 0): plain stores to P[s, m, n], the layout of
    ``bf16_splitk_gemm_partials`` (the next launch reads them)."""
    rows = gl.arange(0, MPAD, layout=gl.SliceLayout(1, WMMA))
    cols = gl.arange(0, WP * 16, layout=gl.SliceLayout(0, WMMA))
    ctile, cvalid = _step_tiles(st, lane0, cols // 16, CPS, SF)
    mask = (rows < M)[:, None] & cvalid[None, :]
    if EPI >= 1:
        offs = s * (M * N) + (ctile[None, :] * M + rows[:, None]) * 16 + (cols % 16)[None, :]
        gl.amd.gfx1250.buffer_store(acc, P, offs, mask=mask, cache=".cg")
    else:
        offs = s * (M * N) + rows[:, None] * N + (ctile * 16 + cols % 16)[None, :]
        gl.amd.gfx1250.buffer_store(acc, P, offs, mask=mask)


@gluon.jit
def _arrive(CNT, lane0, tid, ARR: gl.constexpr, CNT_STRIDE: gl.constexpr, CPS: gl.constexpr, SF: gl.constexpr):
    """Count this CTA's tiles of every step on their heads (4 in full steps, 1 in the tail): ONE atomic
    instruction, thread st for step st (distinct addresses, so no serializing uniform-address rewrite).
    Returns bit st set if this arrival completed the step-st head."""
    STEPS: gl.constexpr = SF + 1
    head = gl.where(tid < SF, lane0 + CPS * tid, CPS * SF + lane0 // 4)
    inc = gl.where(tid < SF, 4, 1)
    old = gl.atomic_add(CNT + head * CNT_STRIDE, inc, mask=tid < STEPS, sem="relaxed", scope="gpu")
    done = (tid < STEPS) & (((old + inc) & (ARR - 1)) == 0)
    return gl.sum(gl.where(done, 1 << tid, 0), axis=0)


@gluon.jit
def _load_chunk(desc_h, desc_t, w_buf, c: gl.constexpr, lane0, CPS: gl.constexpr, SF: gl.constexpr,
                KCH: gl.constexpr, KC: gl.constexpr, NB: gl.constexpr):
    st: gl.constexpr = c // KCH
    if st < SF:
        gl.amd.gfx1250.tdm.async_load(desc_h, [4 * (lane0 + CPS * st), 0, (c % KCH) * KC], w_buf.index(c % NB))
    else:
        gl.amd.gfx1250.tdm.async_load(desc_t, [0, 0, (c % KCH) * KC], w_buf.index(c % NB))


@gluon.jit
def _cos_rows(COS, pos, cc, COS_STRIDE: gl.constexpr):
    """cos | sin row (FP32, 64 values) of each row's position."""
    return gl.load(COS + pos.to(gl.int64)[:, None] * COS_STRIDE + cc[None, :])


@gluon.jit
def _stamp(TS, pid, k: gl.constexpr):
    """Profiling (PROF=1 only): TS[pid, k] = device realtime clock (100 MHz)."""
    t = gl.inline_asm("s_sendmsg_rtn_b64 $0, sendmsg(MSG_RTN_GET_REALTIME)\n\ts_wait_kmcnt 0x0", "=s", [],
                      gl.int64, is_pure=False)
    gl.store(TS + pid * 16 + k, t)


@gluon.jit
def _qkv_fused_kernel(
    X, W, P, CNT, POS, COS, LOC, MAP, KCACHE, VCACHE, QO, KO, VO, GO, KS, VS, TS, M,
    N: gl.constexpr, K: gl.constexpr, HQ: gl.constexpr, HK: gl.constexpr, SK: gl.constexpr,
    G: gl.constexpr, WP: gl.constexpr, MPAD: gl.constexpr, KC: gl.constexpr, NB: gl.constexpr,
    KSUB: gl.constexpr, RE: gl.constexpr,
    EPS: gl.constexpr, SCALE: gl.constexpr, ROPE: gl.constexpr, HAS_MAP: gl.constexpr,
    COS_STRIDE: gl.constexpr, CNT_STRIDE: gl.constexpr, EPI: gl.constexpr, HOLD: gl.constexpr,
    PROF: gl.constexpr,
):
    """EPI 2: the whole op (one launch). EPI 1: stream + partials + arrivals (timing). EPI 0: partials only, plain
    stores in the [SK, M, N] layout of ``bf16_splitk_gemm_partials`` (``qkv_partials``). HOLD: keep every step's
    accumulator to the end of the stream and store them then (else at each step's end)."""
    D: gl.constexpr = 64
    NT: gl.constexpr = N // 16  # 16-row weight tiles
    CPS: gl.constexpr = G // SK  # CTAs per K slice
    SF: gl.constexpr = (N // D) // CPS  # full-head steps (a whole head per CTA)
    STEPS: gl.constexpr = SF + 1  # + the tail step: the remaining heads' tiles, one per CTA
    KSL: gl.constexpr = K // SK
    KCH: gl.constexpr = KSL // KC
    TOTAL: gl.constexpr = STEPS * KCH
    ARR: gl.constexpr = SK * (D // 16)  # arrivals per head: SK splits x 4 tiles
    NPASS: gl.constexpr = MPAD // RE
    gl.static_assert(WP == 4)
    gl.static_assert(SF == 2)  # TP4: 72 heads = 2 x 32 whole heads + 32 tail tiles
    gl.static_assert(NT - 4 * CPS * SF == CPS)  # exactly one tail tile per CTA lane
    gl.static_assert(G % SK == 0)
    gl.static_assert(KSL % KC == 0)
    gl.static_assert(KC % KSUB == 0)
    gl.static_assert(MPAD % RE == 0)
    gl.static_assert(NPASS <= 2)
    gl.static_assert((ARR & (ARR - 1)) == 0)

    WMMA: gl.constexpr = _wmma_layout(WP)
    OPA: gl.constexpr = gl.DotOperandLayout(0, WMMA, 8)
    OPB: gl.constexpr = gl.DotOperandLayout(1, WMMA, 8)
    SHA3: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[KC, 8]], [KCH, MPAD, KC], [2, 1, 0])
    SHB3: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[KC, 8]], [WP, 16, KC], [2, 1, 0])
    LW: gl.constexpr = gl.BlockedLayout([1], [32], [WP], [0])
    LC: gl.constexpr = gl.BlockedLayout([1, 4], [2, 16], [WP, 1], [1, 0])
    LS: gl.constexpr = gl.BlockedLayout([1], [32], [WP], [0])

    pid = gl.program_id(0)
    if PROF:
        _stamp(TS, pid, 0)
    s = pid % SK
    lane0 = pid // SK

    # per-row epilogue inputs that need no earlier load: issued first, used after the stream
    rc = gl.arange(0, RE, layout=gl.SliceLayout(1, LC))
    cc = gl.arange(0, D, layout=gl.SliceLayout(0, LC))
    rs = gl.arange(0, RE, layout=LS)
    if EPI == 2:
        ksc = gl.load(KS)
        vsc = gl.load(VS)
        loc0 = gl.load(LOC + rs, mask=rs < M, other=-1).to(gl.int64)
        pos0 = gl.load(POS + rc, mask=rc < M, other=0)
        if NPASS == 2:
            loc1 = gl.load(LOC + RE + rs, mask=RE + rs < M, other=-1).to(gl.int64)
            pos1 = gl.load(POS + RE + rc, mask=RE + rc < M, other=0)

    # x slice [M, KSL] as [KCH, M, KC] (one TDM op); the weight tiles of a step as [WP, 16, KC] chunks:
    # full steps from the head-major tile view, the tail step from this lane's tail tile (tiles 1-3 out of bounds)
    x_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=X + s * KSL, shape=(KCH, M, KC), strides=(KC, K, 1), block_shape=(KCH, MPAD, KC), layout=SHA3)
    desc_h = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=W + s * KSL, shape=(4 * CPS * SF, 16, KSL), strides=(16 * K, K, 1), block_shape=(WP, 16, KC),
        layout=SHB3)
    desc_t = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=W + (4 * CPS * SF + lane0) * 16 * K + s * KSL, shape=(1, 16, KSL), strides=(16 * K, K, 1),
        block_shape=(WP, 16, KC), layout=SHB3)
    x_buf = gl.allocate_shared_memory(gl.bfloat16, [KCH, MPAD, KC], SHA3)
    w_buf = gl.allocate_shared_memory(gl.bfloat16, [NB, WP, 16, KC], SHB3)
    gl.amd.gfx1250.tdm.async_load(x_desc, [0, 0, 0], x_buf)
    x2 = x_buf.reshape([KCH * MPAD, KC])
    for c0 in gl.static_range(NB - 1):
        _load_chunk(desc_h, desc_t, w_buf, c0, lane0, CPS, SF, KCH, KC, NB)
    if PROF:
        _stamp(TS, pid, 1)

    # weight stream: 3 steps x KCH chunks, statically unrolled (one accumulator per step)
    acc0 = gl.zeros([MPAD, WP * 16], gl.float32, WMMA)
    acc1 = gl.zeros([MPAD, WP * 16], gl.float32, WMMA)
    acc2 = gl.zeros([MPAD, WP * 16], gl.float32, WMMA)
    for c in gl.static_range(TOTAL):
        if c + NB - 1 < TOTAL:
            _load_chunk(desc_h, desc_t, w_buf, c + NB - 1, lane0, CPS, SF, KCH, KC, NB)
            gl.amd.gfx1250.tdm.async_wait(NB - 1)
        else:
            gl.amd.gfx1250.tdm.async_wait(TOTAL - 1 - c)
        wtile = w_buf.index(c % NB).reshape([WP * 16, KC])
        for ks in gl.static_range(KC // KSUB):
            a = x2.slice((c % KCH) * MPAD, MPAD, 0).slice(ks * KSUB, KSUB, 1).load(OPA)
            b = wtile.slice(ks * KSUB, KSUB, 1).permute([1, 0]).load(OPB)
            if c // KCH == 0:
                acc0 = gl.amd.gfx1250.wmma(a, b, acc0)
            elif c // KCH == 1:
                acc1 = gl.amd.gfx1250.wmma(a, b, acc1)
            else:
                acc2 = gl.amd.gfx1250.wmma(a, b, acc2)
        if c % KCH == KCH - 1:
            if PROF:
                _stamp(TS, pid, 2 + c // KCH)
            if not HOLD:
                if c // KCH == 0:
                    _store_partial(acc0, P, s, lane0, M, 0, N, WP, MPAD, CPS, SF, WMMA, EPI)
                elif c // KCH == 1:
                    _store_partial(acc1, P, s, lane0, M, 1, N, WP, MPAD, CPS, SF, WMMA, EPI)
                else:
                    _store_partial(acc2, P, s, lane0, M, 2, N, WP, MPAD, CPS, SF, WMMA, EPI)

    if EPI == 2:
        # cos | sin and cache slots of the rows (for the heads this CTA may complete): issued with the last partial
        # stores, so their latency hides under the store acknowledgements
        SHC: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
        SHS: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
        cs_buf = gl.allocate_shared_memory(gl.float32, [NPASS, RE, D], SHC)
        slot_buf = gl.allocate_shared_memory(gl.int64, [NPASS, RE], SHS)
        if ROPE:
            cs0 = _cos_rows(COS, pos0, cc, COS_STRIDE)
            if NPASS == 2:
                cs1 = _cos_rows(COS, pos1, cc, COS_STRIDE)
        sl0 = loc0
        if HAS_MAP:
            sl0 = gl.load(MAP + loc0, mask=(rs < M) & (loc0 >= 0), other=-1).to(gl.int64)
        if NPASS == 2:
            sl1 = loc1
            if HAS_MAP:
                sl1 = gl.load(MAP + loc1, mask=(RE + rs < M) & (loc1 >= 0), other=-1).to(gl.int64)
    if HOLD:
        _store_partial(acc0, P, s, lane0, M, 0, N, WP, MPAD, CPS, SF, WMMA, EPI)
        _store_partial(acc1, P, s, lane0, M, 1, N, WP, MPAD, CPS, SF, WMMA, EPI)
        _store_partial(acc2, P, s, lane0, M, 2, N, WP, MPAD, CPS, SF, WMMA, EPI)
    if PROF:
        _stamp(TS, pid, 5)

    if EPI >= 1:
        # all four warps' partial stores have landed (write-through, acknowledged) -> count them on their heads
        gl.inline_asm("s_wait_storecnt 0x0")
        gl.barrier()
        if PROF:
            _stamp(TS, pid, 6)
        done = _arrive(CNT, lane0, gl.arange(0, 32 * WP, layout=LW), ARR, CNT_STRIDE, CPS, SF)
        if EPI == 2:
            last0 = done & 1
            last1 = (done >> 1) & 1
            last2 = (done >> 2) & 1
            if PROF:
                _stamp(TS, pid, 7)
            if done > 0:
                h0 = _step_head(0, lane0, CPS, SF)
                h1 = _step_head(1, lane0, CPS, SF)
                h2 = _step_head(2, lane0, CPS, SF)
                if ROPE:
                    cs_buf.index(0).store(cs0.to(gl.bfloat16).to(gl.float32))
                    if NPASS == 2:
                        cs_buf.index(1).store(cs1.to(gl.bfloat16).to(gl.float32))
                slot_buf.index(0).store(sl0)
                if NPASS == 2:
                    slot_buf.index(1).store(sl1)
                gl.barrier()
                for r0 in range(0, M, RE):
                    # the partials of every head this CTA completed in one memory round trip, then their epilogues
                    p0 = _head_load(P, M, h0, r0, last0 > 0, N, SK, WP, RE)
                    p1 = _head_load(P, M, h1, r0, last1 > 0, N, SK, WP, RE)
                    p2 = _head_load(P, M, h2, r0, last2 > 0, N, SK, WP, RE)
                    if PROF:
                        _stamp(TS, pid, 8)
                    for k in range(3):
                        lk = gl.where(k == 0, last0, gl.where(k == 1, last1, last2))
                        if lk > 0:
                            part = gl.where(k == 0, p0, gl.where(k == 1, p1, p2))
                            _head_finish(part, KCACHE, VCACHE, QO, KO, VO, GO, ksc, vsc, cs_buf, slot_buf, M,
                                         _step_head(k, lane0, CPS, SF), r0, HQ, HK, WP, EPS, SCALE, ROPE, RE)
    if PROF:
        _stamp(TS, pid, 15)


def launch_config(m: int):
    return next(cfg for rows, cfg in FUSED_LAUNCH if m <= rows)


def _counters(device) -> torch.Tensor:
    """Per-device arrival counters, one cache line a head. They only grow and stay a multiple of 32 between
    launches, so they are zeroed once (if that happens inside a graph capture, the memset is part of the graph
    and runs before the first fused launch of each replay, which keeps that invariant)."""
    key = ("cnt", device)
    cnt = _state.get(key)
    if cnt is None:
        cnt = torch.zeros(512 * _CNT_STRIDE, device=device, dtype=torch.int32)
        _state[key] = cnt
    return cnt


def _gfx1250(x) -> bool:
    if not x.is_cuda:
        return False
    key = ("gfx1250", x.device)
    if key not in _state:
        _state[key] = "gfx1250" in torch.cuda.get_device_properties(x.device).gcnArchName
    return _state[key]


def _tp4_shape(x, weight, n) -> bool:
    return (
        x.ndim == 2
        and x.shape[1] == 8192
        and tuple(weight.shape) == (n, 8192)
        and (n // D) % _LANES == _LANES // 4  # tile map: whole heads per CTA lane + one tail tile per lane
        and n // D <= 512
        and x.dtype == weight.dtype == torch.bfloat16
        and x.is_contiguous()
        and weight.is_contiguous()
    )


def enabled(x) -> bool:
    """True when the one-launch kernel serves tensors like ``x`` (SGLANG_MUSE_QKV_FUSED=2, gfx1250 device)."""
    return QKV_FUSED_MODE == 2 and _gfx1250(x)


def applies(x, weight, num_heads, num_kv_heads) -> bool:
    """True when the one-launch kernel serves this call (mode 2, gfx1250, 1-64 rows, TP4 head layout)."""
    n = (2 * num_heads + 2 * num_kv_heads) * D
    return enabled(x) and _tp4_shape(x, weight, n) and 0 < x.shape[0] <= MAX_ROWS


def partials_apply(x, weight) -> bool:
    """True when ``qkv_partials`` replaces ``bf16_splitk_gemm_partials`` (mode 1, gfx1250, 17-32 rows, N 4608)."""
    return (
        QKV_FUSED_MODE == 1
        and _gfx1250(x)
        and _tp4_shape(x, weight, 4608)
        and PARTIALS_ROWS[0] <= x.shape[0] <= PARTIALS_ROWS[1]
    )


def qkv_partials(x, weight, partials, *, config=None, hold=None):
    """``partials[s] = x @ weight[:, s * 1024:(s + 1) * 1024].T`` (FP32 [8, M, N]) for M <= 32 at the TP4 shape:
    the streaming GEMM of the one-launch kernel without its epilogue. Bit-identical to
    ``bf16_splitk_gemm_partials`` (same K slices, WMMA chains in increasing k) but one pass over the weight for
    17-32 rows (the Triton kernel reads it once per 16-row block)."""
    m, k = x.shape
    n = weight.shape[0]
    assert 0 < m <= 32 and k == 8192 and n == 4608 and weight.shape == (n, k)
    assert x.dtype == weight.dtype == torch.bfloat16 and x.is_contiguous() and weight.is_contiguous()
    assert partials.shape == (SPLIT_K, m, n) and partials.dtype == torch.float32 and partials.is_contiguous()
    grid, wp, mpad, kc, nb, ksub, re = config or launch_config(m)
    if hold is None:
        hold = False
    _qkv_fused_kernel[(grid,)](
        x, weight, partials, partials, x, partials, x, x, x, x, x, x, x, x, partials, partials, x, m,
        n, k, 32, 4, SPLIT_K, grid, wp, mpad, kc, nb, ksub, re,
        1e-6, 1.0, False, False, D, _CNT_STRIDE, 0, int(bool(hold)), False, num_warps=wp,
    )
    return partials


def qkv_proj_qk_norm_rope_cache_fused(
    x, weight, positions, cos_sin, cache_k, cache_v, locations, mapping, eps, q_scale, k_scale, v_scale,
    *, num_heads, num_kv_heads, config=None, epilogue=2, hold=False, partials=None, stamps=None,
):
    """Same contract as ``qkv_proj_qk_norm_rope_cache`` (M <= 64): returns (Q, K, V, gate) BF16 and writes K/V to
    the FP8 cache, in one launch. ``config`` / ``epilogue`` / ``hold`` / ``partials`` / ``stamps`` are for tests
    and timing."""
    m, k = x.shape
    hq, hk = num_heads, num_kv_heads
    n = (2 * hq + 2 * hk) * D
    assert 0 < m <= MAX_ROWS and k == 8192 and weight.shape == (n, k)
    assert x.dtype == weight.dtype == torch.bfloat16 and x.is_contiguous() and weight.is_contiguous()
    assert cache_k.dtype == cache_v.dtype == torch.float8_e4m3fn
    assert cache_k.is_contiguous() and cache_v.is_contiguous()
    grid, wp, mpad, kc, nb, ksub, re = config or launch_config(m)
    assert m <= mpad and (n // D) % (grid // SPLIT_K) == grid // SPLIT_K // 4
    if partials is None:  # tests pass a poisoned buffer to catch reads of partials that are not yet visible
        partials = torch.empty((SPLIT_K, m, n), device=x.device, dtype=torch.float32)
    assert partials.shape == (SPLIT_K, m, n) and partials.dtype == torch.float32 and partials.is_contiguous()
    qo = torch.empty((m, hq * D), device=x.device, dtype=torch.bfloat16)
    ko = torch.empty((m, hk * D), device=x.device, dtype=torch.bfloat16)
    vo = torch.empty_like(ko)
    go = torch.empty_like(qo)
    _qkv_fused_kernel[(grid,)](
        x, weight, partials, _counters(x.device), positions, cos_sin, locations, mapping, cache_k, cache_v,
        qo, ko, vo, go, k_scale, v_scale, stamps if stamps is not None else qo, m,
        n, k, hq, hk, SPLIT_K, grid, wp, mpad, kc, nb, ksub, re,
        float(eps), float(q_scale), cos_sin is not None, mapping is not None,
        cos_sin.stride(0) if cos_sin is not None else D, _CNT_STRIDE, int(epilogue), int(bool(hold)),
        stamps is not None, num_warps=wp,
    )
    return qo, ko, vo, go
