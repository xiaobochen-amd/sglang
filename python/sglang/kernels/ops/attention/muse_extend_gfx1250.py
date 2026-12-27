"""Muse Spark extend (prefill) attention for gfx1250, Triton: FP8 Q (per-tensor scale), paged FP8 KV
(page 16), head dim 64, 8 query heads per KV head, causal full layers and the 2047-key sliding window.

Targeted port of the gfx950 Gluon kernel (muse_extend_gluon.py): one program per (KV head, BLOCK_Q-token query
block); the BLOCK_Q tokens x GQA heads that share a KV head form one BM-row Q tile, so every K / V tile is read once
for all 8 heads. S = Q K^T and O += P V run as FP8 dots (WMMA on gfx1250); P = 448 * exp2(s * c - m) keeps the
probabilities in the FP8 E4M3 range (numerator and denominator scale alike). Key tiles are split into the masked
sliding head (keys some queries of the block no longer see), the unmasked interior and the masked causal tail, as
in the Gluon kernel; the interior loop is software pipelined by Triton (num_stages).
"""

import numpy as np
import torch
import triton
import triton.language as tl

LOG2E = 1.4426950408889634
LOG2_448 = 8.807354922057604


@triton.jit
def _find_seq(cu_q, q_block, num_seqs, BLOCK_Q: tl.constexpr):
    # request owning q-block q_block in the grid's upper-bound numbering (cu_q[s] // BLOCK_Q + s)
    lo = 0
    hi = num_seqs
    while lo < hi:
        mid = (lo + hi) // 2
        if tl.load(cu_q + mid) // BLOCK_Q + mid <= q_block:
            lo = mid + 1
        else:
            hi = mid
    return lo - 1


@triton.jit
def _tile(
    q,
    m_i,
    l_i,
    acc,
    j,
    K,
    V,
    bt,
    kvh,
    seq_len,
    lo,
    q_pos,
    c,
    k_s0,
    k_s1,
    k_s2,
    v_s0,
    v_s1,
    v_s2,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    TILE: tl.constexpr,
    MASKED: tl.constexpr,
    WINDOW: tl.constexpr,
    FP8_DOT: tl.constexpr,
):
    kpos = j * TILE + tl.arange(0, TILE)
    d = tl.arange(0, D)
    if MASKED:
        live = (kpos < seq_len) & (kpos >= lo)
        page = tl.load(bt + kpos // PAGE, mask=live, other=0).to(tl.int64)
    else:
        page = tl.load(bt + kpos // PAGE).to(tl.int64)
    off = kpos % PAGE
    # 64-bit head offset: on a head-major pool the head stride is slots * D, so kvh * k_s2 passes 2^31 above
    # ~11.2M slots (2^31 / (3 * 64)); the int32 product would wrap. Same addresses below that, so bitwise.
    kvh64 = kvh.to(tl.int64)
    kp = K + page[:, None] * k_s0 + off[:, None] * k_s1 + kvh64 * k_s2 + d[None, :]
    vp = V + page[:, None] * v_s0 + off[:, None] * v_s1 + kvh64 * v_s2 + d[None, :]
    if MASKED:
        k = tl.load(kp, mask=live[:, None], other=0.0)
        v = tl.load(vp, mask=live[:, None], other=0.0)
    else:
        k = tl.load(kp)
        v = tl.load(vp)
    if FP8_DOT:
        s = tl.dot(q, tl.trans(k))
    else:
        s = tl.dot(q.to(tl.bfloat16), tl.trans(k.to(tl.bfloat16)))
    if MASKED:
        ok = (kpos[None, :] <= q_pos[:, None]) & (kpos < seq_len)[None, :]
        if WINDOW > 0:
            ok = ok & (kpos[None, :] > q_pos[:, None] - WINDOW)
        s = tl.where(ok, s, float("-inf"))
    m_new = tl.maximum(m_i, tl.max(s, axis=1) * c)
    p = tl.exp2(s * c - (m_new - 8.807354922057604)[:, None])
    alpha = tl.exp2(m_i - m_new)
    l_i = l_i * alpha + tl.sum(p, axis=1)
    acc = acc * alpha[:, None]
    if FP8_DOT:
        acc = tl.dot(p.to(tl.float8e4nv), v, acc)
    else:
        acc = tl.dot(p.to(tl.bfloat16), v.to(tl.bfloat16), acc)
    return m_new, l_i, acc


@triton.jit
def _muse_extend_gfx1250_kernel(
    OUT,
    Q,
    K,
    V,
    BT,
    SEQ_LENS,
    CU_Q,
    QD,
    KD,
    VD,
    scale,
    num_seqs,
    bt_stride,
    q_stride0,
    o_stride0,
    k_s0,
    k_s1,
    k_s2,
    v_s0,
    v_s1,
    v_s2,
    GQA: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    TILE: tl.constexpr,
    WINDOW: tl.constexpr,
    FP8_DOT: tl.constexpr,
    STAGES: tl.constexpr,
    BLOCKS=None,
):
    BM: tl.constexpr = BLOCK_Q * GQA
    kvh = tl.program_id(0)
    qb = tl.program_id(1)
    if BLOCKS is not None:
        # grid slot -> query block (upper-bound numbering) in dispatch order, heaviest first
        qb = tl.load(BLOCKS + qb)
    seq = _find_seq(CU_Q, qb, num_seqs, BLOCK_Q)
    q_start = tl.load(CU_Q + seq)
    q_len = tl.load(CU_Q + seq + 1) - q_start
    local = qb - (q_start // BLOCK_Q + seq)
    if local * BLOCK_Q < q_len:
        seq_len = tl.load(SEQ_LENS + seq).to(tl.int32)
        ctx = seq_len - q_len
        c = scale * 1.4426950408889634 * tl.load(QD) * tl.load(KD)
        r = tl.arange(0, BM)
        tok = local * BLOCK_Q + r // GQA
        head = kvh * GQA + r % GQA
        d = tl.arange(0, D)
        q = tl.load(
            Q
            + (q_start + tok).to(tl.int64)[:, None] * q_stride0
            + head[:, None] * D
            + d[None, :],
            mask=(tok < q_len)[:, None],
            other=0.0,
        )
        q_pos = ctx + tok
        bt = BT + seq * bt_stride
        m_i = tl.full([BM], -1.0e30 if WINDOW > 0 else float("-inf"), tl.float32)
        l_i = tl.zeros([BM], tl.float32)
        acc = tl.zeros([BM, D], tl.float32)
        # tiles below `interior` are seen in full by every query of the block
        interior = (ctx + local * BLOCK_Q + 1) // TILE
        n_tiles = tl.cdiv(ctx + tl.minimum(local * BLOCK_Q + BLOCK_Q, q_len), TILE)
        if WINDOW > 0:
            lo = tl.maximum(ctx + local * BLOCK_Q - WINDOW + 1, 0)
            j0 = lo // TILE
            q_hi = ctx + tl.minimum(local * BLOCK_Q + BLOCK_Q, q_len) - 1
            full_lo = tl.minimum(
                tl.cdiv(tl.maximum(q_hi - WINDOW + 1, 0), TILE), interior
            )
            full_lo = tl.maximum(full_lo, j0)
            for j in range(j0, full_lo):
                m_i, l_i, acc = _tile(
                    q,
                    m_i,
                    l_i,
                    acc,
                    j,
                    K,
                    V,
                    bt,
                    kvh,
                    seq_len,
                    lo,
                    q_pos,
                    c,
                    k_s0,
                    k_s1,
                    k_s2,
                    v_s0,
                    v_s1,
                    v_s2,
                    D,
                    PAGE,
                    TILE,
                    True,
                    WINDOW,
                    FP8_DOT,
                )
        else:
            lo = 0
            full_lo = 0
        for j in tl.range(full_lo, interior, num_stages=STAGES):
            m_i, l_i, acc = _tile(
                q,
                m_i,
                l_i,
                acc,
                j,
                K,
                V,
                bt,
                kvh,
                seq_len,
                lo,
                q_pos,
                c,
                k_s0,
                k_s1,
                k_s2,
                v_s0,
                v_s1,
                v_s2,
                D,
                PAGE,
                TILE,
                False,
                WINDOW,
                FP8_DOT,
            )
        for j in range(tl.maximum(interior, full_lo), n_tiles):
            m_i, l_i, acc = _tile(
                q,
                m_i,
                l_i,
                acc,
                j,
                K,
                V,
                bt,
                kvh,
                seq_len,
                lo,
                q_pos,
                c,
                k_s0,
                k_s1,
                k_s2,
                v_s0,
                v_s1,
                v_s2,
                D,
                PAGE,
                TILE,
                True,
                WINDOW,
                FP8_DOT,
            )
        o = acc * (tl.load(VD) / l_i)[:, None]
        tl.store(
            OUT
            + (q_start + tok).to(tl.int64)[:, None] * o_stride0
            + head[:, None] * D
            + d[None, :],
            o.to(OUT.dtype.element_ty),
            mask=(tok < q_len)[:, None],
        )


# (BLOCK_Q, TILE, num_warps, STAGES, waves_per_eu, FP8_DOT)
CONFIG = dict(BLOCK_Q=16, TILE=64, num_warps=4, STAGES=3, waves_per_eu=2, FP8_DOT=True)
CONFIG_WINDOW = dict(STAGES=2)
# MI455X TP4 (4 KV heads per rank), AgentX c64 prefill: 16K-token chunks of 1-6 requests on 30K..150K-token cached
# prefixes. From this many query tokens a call runs 32-token query blocks (256-row Q tiles read every K / V tile for
# twice the rows): 17-34% faster on full layers (16K tokens on a 131K prefix: 10.6 -> 8.1 ms; 4 x 4K on 100K:
# 8.9 -> 5.8 ms) and 10-12% on sliding ones, same results bit for bit. Below it the 32-token grid no longer fills
# the GPU: full layers keep 16-token blocks with 128-key tiles instead (512 tokens on a 150K prefix: 1.17 -> 1.00 ms).
CONFIG_LARGE_MIN_TOKENS = 4096
CONFIG_LARGE = dict(BLOCK_Q=32)
CONFIG_SMALL_FULL = dict(TILE=128)


def _launch_config(n_tokens: int, window: int, cfg=None) -> dict:
    out = dict(CONFIG)
    if window and window > 0:
        out.update(CONFIG_WINDOW)
    if n_tokens >= CONFIG_LARGE_MIN_TOKENS:
        out.update(CONFIG_LARGE)
    elif not (window and window > 0):
        out.update(CONFIG_SMALL_FULL)
    out.update(cfg or {})
    return out


def extend_block_order(prefix_lens, q_lens, kv_heads, num_cus, window=0, cfg=None):
    """Host-side dispatch order of a causal extend's query blocks, heaviest (most keys) first: int32 numpy array for
    ``muse_extend_attention_gfx1250(blocks=...)``, or None when batch order already is or when the grid's
    ``kv_heads`` x slots programs all fit on the ``num_cus`` CUs at once (nothing trails; up to +3% from the extra
    load on such small chunks). The upper-bound numbering's spare slots (past a request's last block) go last."""
    q = np.asarray(q_lens, dtype=np.int64)
    bs = q.size
    if bs < 2:
        return None
    bq = _launch_config(int(q.sum()), window, cfg)["BLOCK_Q"]
    cu = np.zeros(bs + 1, dtype=np.int64)
    np.cumsum(q, out=cu[1:])
    slots = int(cu[-1]) // bq + bs
    if kv_heads * slots <= num_cus:
        return None
    first = cu[:-1] // bq + np.arange(bs)
    slot = np.arange(slots)
    seq = np.searchsorted(first, slot, side="right") - 1
    local = slot - first[seq]
    keys = np.asarray(prefix_lens, dtype=np.int64)[seq] + np.minimum((local + 1) * bq, q[seq])
    valid = local * bq < q[seq]
    if np.all(np.diff(keys[valid]) <= 0):
        return None
    keys[~valid] = -1
    return np.argsort(-keys, kind="stable").astype(np.int32)


@triton.jit
def _q_absmax_kernel(
    Q, AMAX, n_rows, stride_q, W: tl.constexpr, BW: tl.constexpr, BLOCK_R: tl.constexpr
):
    r = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    c = tl.arange(0, BW)
    q = tl.load(
        Q + r[:, None] * stride_q + c[None, :],
        mask=(r < n_rows)[:, None] & (c < W)[None, :],
        other=0.0,
    )
    tl.atomic_max(AMAX, tl.max(tl.max(tl.abs(q.to(tl.float32)), axis=1), axis=0))


@triton.jit
def _q_fp8_kernel(
    Q,
    AMAX,
    OUT,
    DESCALE,
    n_rows,
    stride_q,
    W: tl.constexpr,
    BW: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid = tl.program_id(0)
    # torch divides by a Python scalar as a multiply by its fp32 reciprocal
    descale = tl.maximum(tl.load(AMAX) * (1.0 / 448.0), 1e-12)
    if pid == 0:
        tl.store(DESCALE, descale)
    r = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    c = tl.arange(0, BW)
    mask = (r < n_rows)[:, None] & (c < W)[None, :]
    q = tl.load(Q + r[:, None] * stride_q + c[None, :], mask=mask, other=0.0).to(
        tl.float32
    )
    q = tl.math.div_rn(q, descale).to(tl.float8e4nv, fp_downcast_rounding="rtne")
    tl.store(OUT + r[:, None] * W + c[None, :], q, mask=mask)


def quantize_q_fp8(q: torch.Tensor, heads: int, block_rows: int = 8):
    """Per-tensor FP8 E4M3 of the extend query ``q`` [tokens, heads * head_dim] (rows may be strided): returns
    ([tokens, heads, head_dim] FP8, descale [1] fp32), equal to ``(q.abs().amax().float() / 448).clamp_min(1e-12)``
    and ``(q.float() / descale).to(fp8)`` in two passes instead of six torch kernels and a contiguous copy."""
    n, w = q.shape
    amax = torch.zeros(1, dtype=torch.float32, device=q.device)
    descale = torch.empty(1, dtype=torch.float32, device=q.device)
    out = torch.empty((n, w), dtype=torch.float8_e4m3fn, device=q.device)
    grid = (triton.cdiv(n, block_rows),)
    bw = triton.next_power_of_2(w)
    _q_absmax_kernel[grid](q, amax, n, q.stride(0), W=w, BW=bw, BLOCK_R=block_rows)
    _q_fp8_kernel[grid](
        q, amax, out, descale, n, q.stride(0), W=w, BW=bw, BLOCK_R=block_rows
    )
    return out.view(n, heads, w // heads), descale


def muse_extend_gfx1250_applies(q: torch.Tensor, k_cache: torch.Tensor) -> bool:
    """FP8 Q [tokens, 8 * KV heads, 64] over a paged FP8 KV cache [pages, page, KV heads, 64]."""
    return (
        q.dim() == 3
        and k_cache.dim() == 4
        and q.shape[2] == k_cache.shape[3] == 64
        and k_cache.shape[1] in (16, 32, 64, 128)
        and q.shape[1] == 8 * k_cache.shape[2]
        and q.dtype == k_cache.dtype == torch.float8_e4m3fn
    )


def muse_extend_attention_gfx1250(
    q,
    k_cache,
    v_cache,
    out,
    cu_seqlens_q,
    seq_lens,
    block_table,
    q_descale,
    k_descale,
    v_descale,
    scale,
    window=0,
    cfg=None,
    blocks=None,
):
    """Same contract as muse_extend_gluon.muse_extend_attention: ``out [tokens, heads, 64]`` (BF16) from FP8 ``q``
    and the paged FP8 cache; ``window`` > 0 = sliding (key visible when q - window < key <= q). ``cfg`` overrides
    the launch picked by the number of query tokens (``_launch_config``). ``blocks`` = int32 permutation of the
    grid's tokens // BLOCK_Q + bs query-block slots (``extend_block_order``) dispatches slot i as query block
    ``blocks[i]``; same results, and one of another size is ignored."""
    n = q.shape[0]
    cfg = _launch_config(n, window, cfg)
    hk = k_cache.shape[2]
    bs = seq_lens.numel()
    bq = cfg["BLOCK_Q"]
    if blocks is not None and blocks.numel() != n // bq + bs:
        blocks = None
    _muse_extend_gfx1250_kernel[(hk, n // bq + bs)](
        out,
        q,
        k_cache,
        v_cache,
        block_table,
        seq_lens,
        cu_seqlens_q,
        q_descale,
        k_descale,
        v_descale,
        scale,
        bs,
        block_table.stride(0),
        q.stride(0),
        out.stride(0),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        GQA=q.shape[1] // hk,
        D=q.shape[2],
        PAGE=k_cache.shape[1],
        BLOCK_Q=bq,
        TILE=cfg["TILE"],
        WINDOW=window,
        FP8_DOT=cfg["FP8_DOT"],
        STAGES=cfg["STAGES"],
        BLOCKS=blocks,
        num_warps=cfg["num_warps"],
        waves_per_eu=cfg["waves_per_eu"],
    )
    return out
