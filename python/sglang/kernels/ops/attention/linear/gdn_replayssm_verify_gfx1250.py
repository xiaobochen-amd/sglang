"""ReplaySSM verify of GDN for gfx1250, in Gluon: ``gdn_replayssm_spec_circular_kernel``.

One wave a (request, value head). Its checkpoint tile streams into LDS through the Tensor
Data Mover while the wave normalizes q / k and inverts the window's 4 x 4 system. The keys,
their low parts and the queries form one 16-row block, so one WMMA chain projects the state
on all of them.

Covers full windows of four tokens, bf16 states of 128 x 128 a head and 16-record rings
with low parts. The committed history is added in fp32, low parts included; the Triton
kernel adds it in bf16.
"""

from typing import Optional

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as ttgl
from triton.experimental.gluon.language.amd import cdna5

WINDOW = 4
RING = 16
HEAD_DIM = 128


def supports(
    *,
    q: torch.Tensor,
    v: torch.Tensor,
    checkpoint_state: torch.Tensor,
    d_cache: torch.Tensor,
    k_cache: torch.Tensor,
    d_low_cache: Optional[torch.Tensor],
    k_low_cache: Optional[torch.Tensor],
    beta_cache: Optional[torch.Tensor],
    query_start_loc: torch.Tensor,
    max_spec_len: int,
    use_qk_l2norm_in_kernel: bool,
) -> bool:
    return (
        # As many tokens as the windows can hold: every window is full.
        max_spec_len == WINDOW
        and q.shape[0] == (query_start_loc.shape[0] - 1) * WINDOW
        and v.shape[1] % q.shape[1] == 0
        and q.dtype == checkpoint_state.dtype == torch.bfloat16
        and checkpoint_state.shape[-2:] == (HEAD_DIM, HEAD_DIM)
        and d_cache.shape[-2] == RING
        and d_cache.dtype == k_cache.dtype == torch.bfloat16
        and d_low_cache is not None
        and k_low_cache is not None
        and beta_cache is None
        and use_qk_l2norm_in_kernel
    )


@gluon.jit
def _column(x, i, axis: ttgl.constexpr):
    """Row or column ``i`` of a matrix whose ``axis`` lies within a thread."""
    idx = ttgl.arange(
        0, x.shape[axis], layout=ttgl.SliceLayout(1 - axis, x.type.layout)
    )
    picked = idx[:, None] == i if axis == 0 else idx[None, :] == i
    return ttgl.sum(ttgl.where(picked, x, 0.0), axis=axis)


@gluon.jit
def _gram(m_buf, rows, S: ttgl.constexpr, SMALL: ttgl.constexpr):
    """k . k^T and k . q^T from the products of the [k high, q, k low] block."""
    hi = m_buf.slice(rows, S)
    lo = m_buf.slice(rows + 2 * S, S)
    k_hi = hi.slice(0, S, dim=1).load(layout=SMALL)
    k_mid = hi.slice(2 * S, S, dim=1).load(layout=SMALL)
    k_mid += lo.slice(0, S, dim=1).load(layout=SMALL)
    k_lo = lo.slice(2 * S, S, dim=1).load(layout=SMALL)
    kq = hi.slice(S, S, dim=1).load(layout=SMALL)
    kq += lo.slice(S, S, dim=1).load(layout=SMALL)
    return k_hi + (k_mid + k_lo), kq


@gluon.jit
def _projections(buf, S: ttgl.constexpr, ROWS: ttgl.constexpr):
    """The products with k (both parts) and with q, token rows first."""
    hw_k = buf.slice(0, S, dim=1).permute([1, 0]).load(layout=ROWS)
    hw_k += buf.slice(2 * S, S, dim=1).permute([1, 0]).load(layout=ROWS)
    return hw_k, buf.slice(S, S, dim=1).permute([1, 0]).load(layout=ROWS)


@gluon.jit
def _project_history(
    records,
    record_decay,
    scores,
    N: ttgl.constexpr,
    S: ttgl.constexpr,
    P: ttgl.constexpr,
    ACC_F32: ttgl.constexpr,
    ROWS: ttgl.constexpr,
):
    """sum over the records of update x decay x (key . k, key . q), in fp32."""
    PLAIN: ttgl.constexpr = ttgl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    f32: ttgl.constexpr = ttgl.float32
    rows_buf = ttgl.allocate_shared_memory(f32, [P, N], PLAIN)
    rows_buf.store(records.to(f32) * record_decay[:, None])
    acc = cdna5.wmma(
        rows_buf.permute([1, 0]).load(layout=ttgl.DotOperandLayout(0, ACC_F32, 2)),
        scores.slice(0, P).load(layout=ttgl.DotOperandLayout(1, ACC_F32, 2)),
        ttgl.zeros([N, scores.shape[1]], f32, ACC_F32),
    )
    projected = ttgl.allocate_shared_memory(f32, acc.shape, PLAIN)
    projected.store(acc)
    return _projections(projected, S, ROWS)


@gluon.jit
def _verify_kernel(
    q,
    k,
    v,
    a,
    b,
    A_log,
    dt_bias,
    o,
    h0,
    d_cache,
    k_cache,
    g_cache,
    d_low_cache,
    k_low_cache,
    query_start_loc,
    state_indices,
    replay_indices,
    write_pos,
    cache_base,
    is_flush,
    scale,
    stride_q: ttgl.constexpr,
    stride_k: ttgl.constexpr,
    stride_v: ttgl.constexpr,
    stride_a: ttgl.constexpr,
    stride_b: ttgl.constexpr,
    stride_o: ttgl.constexpr,
    stride_state: ttgl.constexpr,
    stride_d: ttgl.constexpr,
    stride_k_cache: ttgl.constexpr,
    stride_g: ttgl.constexpr,
    stride_d_low: ttgl.constexpr,
    stride_k_low: ttgl.constexpr,
    stride_query_start: ttgl.constexpr,
    stride_indices: ttgl.constexpr,
    stride_replay_indices: ttgl.constexpr,
    stride_write_pos: ttgl.constexpr,
    stride_cache_base: ttgl.constexpr,
    stride_is_flush: ttgl.constexpr,
    R: ttgl.constexpr,
    N: ttgl.constexpr,
    S: ttgl.constexpr,
    L: ttgl.constexpr,
    SOFTPLUS_THRESHOLD: ttgl.constexpr,
    NULL_BLOCK_ID: ttgl.constexpr,
):
    # Layouts are built here and not passed in: each launch would hash them again.
    f32: ttgl.constexpr = ttgl.float32
    dt: ttgl.constexpr = h0.dtype.element_ty
    HALF: ttgl.constexpr = N // 2
    # The commit folds a ring that could not take two more windows.
    P: ttgl.constexpr = L - 2 * S
    BLOCK: ttgl.constexpr = 16
    PLAIN: ttgl.constexpr = ttgl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    STATE_SMEM: ttgl.constexpr = ttgl.PaddedSharedLayout.with_identity_for(
        [[N, 8]], [N, N], [1, 0]
    )
    ACC: ttgl.constexpr = ttgl.amd.AMDWMMALayout(3, True, [], [], [16, 16, 32])
    ACC_F32: ttgl.constexpr = ttgl.amd.AMDWMMALayout(3, False, [], [], [16, 16, 4])
    LHS: ttgl.constexpr = ttgl.DotOperandLayout(0, ACC, 8)
    RHS: ttgl.constexpr = ttgl.DotOperandLayout(1, ACC, 8)
    # Half a token's row over eight threads; a thread holds the whole small matrices and
    # four columns of every value row.
    KEYS: ttgl.constexpr = ttgl.BlockedLayout([1, 8], [S, 8], [1, 1], [1, 0])
    ROWS: ttgl.constexpr = ttgl.BlockedLayout([S, 4], [1, 32], [1, 1], [1, 0])
    RECORDS: ttgl.constexpr = ttgl.BlockedLayout([P, 4], [1, 32], [1, 1], [1, 0])
    SMALL: ttgl.constexpr = ttgl.BlockedLayout([S, S], [1, 32], [1, 1], [1, 0])
    TOKEN: ttgl.constexpr = ttgl.SliceLayout(1, ROWS)
    SMALL_ROW: ttgl.constexpr = ttgl.SliceLayout(1, SMALL)
    SMALL_COL: ttgl.constexpr = ttgl.SliceLayout(0, SMALL)

    i_n = ttgl.program_id(0)
    i_hv = ttgl.program_id(1)
    i_h = i_hv // R
    bos = ttgl.load(query_start_loc + i_n * stride_query_start).to(ttgl.int64)
    state_idx = ttgl.load(state_indices + i_n * stride_indices).to(ttgl.int64)
    replay_idx = ttgl.load(replay_indices + i_n * stride_replay_indices).to(ttgl.int64)
    token = bos + ttgl.arange(0, S, layout=TOKEN)
    o_v = ttgl.arange(0, N, layout=ttgl.SliceLayout(0, ROWS))
    p_o = o + (token * stride_o + i_hv * N)[:, None] + o_v[None, :]
    if state_idx <= NULL_BLOCK_ID:
        ttgl.store(p_o, ttgl.zeros([S, N], o.dtype.element_ty, ROWS))
        return

    p_state = h0 + state_idx * stride_state + i_hv * N * N
    state_desc = cdna5.tdm.make_tensor_descriptor(
        base=p_state,
        shape=(N, N),
        strides=(N, 1),
        block_shape=(N, N),
        layout=STATE_SMEM,
    )
    state_buf = ttgl.allocate_shared_memory(dt, [N, N], STATE_SMEM)
    cdna5.tdm.async_load(state_desc, [0, 0], state_buf)
    if ttgl.load(is_flush + replay_idx * stride_is_flush) != 0:
        cdna5.tdm.async_wait(0)
        return
    n_history = ttgl.load(write_pos + replay_idx * stride_write_pos).to(ttgl.int32)
    base = ttgl.load(cache_base + replay_idx * stride_cache_base).to(ttgl.int32)

    key_token = bos + ttgl.arange(0, S, layout=ttgl.SliceLayout(1, KEYS))
    o_k = ttgl.arange(0, HALF, layout=ttgl.SliceLayout(0, KEYS))
    p_q = q + (key_token * stride_q + i_h * N)[:, None] + o_k[None, :]
    p_k = k + (key_token * stride_k + i_h * N)[:, None] + o_k[None, :]
    q_0 = ttgl.load(p_q).to(f32)
    k_0 = ttgl.load(p_k).to(f32)
    q_1 = ttgl.load(p_q + HALF).to(f32)
    k_1 = ttgl.load(p_k + HALF).to(f32)
    b_v = ttgl.load(v + (token * stride_v + i_hv * N)[:, None] + o_v[None, :]).to(f32)
    b_a = ttgl.load(a + token * stride_a + i_hv).to(f32)
    b_b = ttgl.load(b + token * stride_b + i_hv).to(f32)
    b_A = ttgl.load(A_log + i_hv).to(f32)
    b_dt = ttgl.load(dt_bias + i_hv).to(f32)

    q_norm = ttgl.sum(q_0 * q_0, axis=1) + ttgl.sum(q_1 * q_1, axis=1)
    k_norm = ttgl.sum(k_0 * k_0, axis=1) + ttgl.sum(k_1 * k_1, axis=1)
    q_scale = (1.0 / ttgl.sqrt(q_norm + 1e-6) * scale)[:, None]
    k_scale = (1.0 / ttgl.sqrt(k_norm + 1e-6))[:, None]
    k_0 *= k_scale
    k_1 *= k_scale
    k_hi_0 = k_0.to(dt)
    k_hi_1 = k_1.to(dt)
    k_lo_0 = (k_0 - k_hi_0.to(f32)).to(dt)
    k_lo_1 = (k_1 - k_hi_1.to(f32)).to(dt)
    # Rows [k high, q, k low, unused] of each half; the last ones reach no result.
    keys = ttgl.allocate_shared_memory(dt, [2, BLOCK, HALF], PLAIN)
    keys.index(0).slice(0, S).store(k_hi_0)
    keys.index(0).slice(S, S).store((q_0 * q_scale).to(dt))
    keys.index(0).slice(2 * S, S).store(k_lo_0)
    keys.index(1).slice(0, S).store(k_hi_1)
    keys.index(1).slice(S, S).store((q_1 * q_scale).to(dt))
    keys.index(1).slice(2 * S, S).store(k_lo_1)
    products = ttgl.allocate_shared_memory(f32, [BLOCK, BLOCK], PLAIN)
    acc = ttgl.zeros([BLOCK, BLOCK], f32, ACC)
    for i in ttgl.static_range(2):
        rhs = keys.index(i).permute([1, 0]).load(layout=RHS)
        acc = cdna5.wmma(keys.index(i).load(layout=LHS), rhs, acc)
    products.store(acc)

    # Gates of the window and (I + A)^-1, A strictly lower.
    x = b_a + b_dt
    softplus = ttgl.where(x <= SOFTPLUS_THRESHOLD, ttgl.log(1.0 + ttgl.exp(x)), x)
    g = -ttgl.exp(b_A) * softplus
    beta = 1.0 / (1.0 + ttgl.exp(-b_b))
    o_s = ttgl.arange(0, S, layout=TOKEN)
    G = ttgl.zeros([S], f32, TOKEN)
    for j in ttgl.static_range(S):
        G = ttgl.where(o_s >= j, G + ttgl.sum(ttgl.where(o_s == j, g, 0.0), axis=0), G)
    exp_G = ttgl.exp(G)
    row = ttgl.arange(0, S, layout=SMALL_ROW)
    col = ttgl.arange(0, S, layout=SMALL_COL)
    kk, kq = _gram(products, 0, S, SMALL)
    G_row = ttgl.convert_layout(G, SMALL_ROW)[:, None]
    G_col = ttgl.convert_layout(G, SMALL_COL)[None, :]
    beta_row = ttgl.convert_layout(beta, SMALL_ROW)[:, None]
    neg_A = -ttgl.where(
        row[:, None] > col[None, :], beta_row * ttgl.exp(G_row - G_col) * kk, 0.0
    )
    inv = neg_A
    for i in ttgl.static_range(2, S):
        x_i = ttgl.where(col < i, _column(neg_A, i, 0), 0.0)
        x_r = ttgl.convert_layout(x_i, SMALL_ROW)[:, None]
        x_i += ttgl.sum(x_r * ttgl.where((row < i)[:, None], inv, 0.0), axis=0)
        inv = ttgl.where((row == i)[:, None], x_i[None, :], inv)
    inv += (row[:, None] == col[None, :]).to(f32)
    F = ttgl.where(row[:, None] <= col[None, :], ttgl.exp(G_col - G_row) * kq, 0.0)

    # The committed history, records in logical order: those past it are read but not used.
    records = ttgl.zeros([P, N], dt, RECORDS)
    record_decay = ttgl.zeros([P], f32, ttgl.SliceLayout(1, RECORDS))
    decay = ttgl.zeros([], f32)
    scores = ttgl.allocate_shared_memory(f32, [BLOCK, BLOCK], PLAIN)
    if n_history > 0:
        rec = ttgl.arange(0, BLOCK, layout=ttgl.SliceLayout(1, LHS)) & (P - 1)
        rec_k = ttgl.arange(0, HALF, layout=ttgl.SliceLayout(0, LHS))
        off_k = ((i_h * L + ((base + rec) & (L - 1))) * N)[:, None] + rec_k[None, :]
        p_past = k_cache + replay_idx * stride_k_cache + off_k
        past_k = (ttgl.load(p_past), ttgl.load(p_past + HALF))
        rec = ttgl.arange(0, P, layout=ttgl.SliceLayout(1, RECORDS))
        rec_v = ttgl.arange(0, N, layout=ttgl.SliceLayout(0, RECORDS))
        slot = i_hv * L + ((base + rec) & (L - 1))
        records = ttgl.load(
            d_cache + replay_idx * stride_d + (slot * N)[:, None] + rec_v[None, :]
        )
        past_g = ttgl.load(g_cache + replay_idx * stride_g + slot)
        past_g = ttgl.where(rec < n_history, past_g, 0.0)
        log_decay = ttgl.zeros([P], f32, ttgl.SliceLayout(1, RECORDS))
        for i in ttgl.static_range(P - 1, -1, -1):
            log_decay = ttgl.where(rec == i, decay, log_decay)
            decay += ttgl.sum(ttgl.where(rec == i, past_g, 0.0), axis=0)
        decay = ttgl.exp(decay)
        record_decay = ttgl.exp(log_decay)
        records = ttgl.where((rec < n_history)[:, None], records, 0.0)
        acc = ttgl.zeros([BLOCK, BLOCK], f32, ACC)
        for i in ttgl.static_range(2):
            rhs = keys.index(i).permute([1, 0]).load(layout=RHS)
            acc = cdna5.wmma(past_k[i], rhs, acc)
        used = ttgl.arange(0, BLOCK, layout=ttgl.SliceLayout(1, ACC)) < n_history
        scores.store(ttgl.where(used[:, None], acc, 0.0))

    cdna5.tdm.async_wait(0)
    acc = ttgl.zeros([N, BLOCK], f32, ACC)
    for i in ttgl.static_range(2):
        rhs = keys.index(i).permute([1, 0]).load(layout=RHS)
        lhs = state_buf.slice(i * HALF, HALF, dim=1).load(layout=LHS)
        acc = cdna5.wmma(lhs, rhs, acc)
    projected = ttgl.allocate_shared_memory(f32, [N, BLOCK], PLAIN)
    projected.store(acc)
    hw_k, hw_q = _projections(projected, S, ROWS)
    if n_history > 0:
        add_k, add_q = _project_history(
            records, record_decay, scores, N, S, P, ACC_F32, ROWS
        )
        hw_k = decay * hw_k + add_k
        hw_q = decay * hw_q + add_q

    r = beta[:, None] * (b_v - exp_G[:, None] * hw_k)
    d = ttgl.zeros([S, N], f32, ROWS)
    out = ttgl.zeros([S, N], f32, ROWS)
    for j in ttgl.static_range(S):
        inv_j = ttgl.convert_layout(_column(inv, j, 1), TOKEN)[:, None]
        r_j = _column(r, j, 0)[None, :]
        d = ttgl.where((o_s >= j)[:, None], ttgl.fma(r_j, inv_j, d), d)
    for j in ttgl.static_range(S):
        F_j = ttgl.convert_layout(_column(F, j, 0), TOKEN)[:, None]
        d_j = _column(d, j, 0)[None, :]
        out = ttgl.where((o_s >= j)[:, None], ttgl.fma(d_j, F_j, out), out)
    out += exp_G[:, None] * hw_q

    # No masks from here on: a masked store waits for the address of the one before.
    ttgl.store(p_o, out.to(o.dtype.element_ty))
    d_hi = d.to(dt)
    d_lo = (d - d_hi.to(f32)).to(dt)
    slot = i_hv * L + ((base + n_history + o_s) & (L - 1))
    off_v = (slot * N)[:, None] + o_v[None, :]
    p_d = d_cache + replay_idx * stride_d + off_v
    p_d_low = d_low_cache + replay_idx * stride_d_low + off_v
    p_g = g_cache + replay_idx * stride_g + slot
    key_slot = i_h * L + (
        (base + n_history + ttgl.arange(0, S, layout=ttgl.SliceLayout(1, KEYS)))
        & (L - 1)
    )
    off_k = (key_slot * N)[:, None] + o_k[None, :]
    p_hi = k_cache + replay_idx * stride_k_cache + off_k
    p_lo = k_low_cache + replay_idx * stride_k_low + off_k
    # The commit folds early enough for the window to fit.
    if n_history + S <= L:
        ttgl.store(p_d, d_hi)
        ttgl.store(p_d_low, d_lo)
        ttgl.store(p_g, g)
        if i_hv == i_h * R:
            ttgl.store(p_hi, k_hi_0)
            ttgl.store(p_hi + HALF, k_hi_1)
            ttgl.store(p_lo, k_lo_0)
            ttgl.store(p_lo + HALF, k_lo_1)


def launch(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    out: torch.Tensor,
    checkpoint_state: torch.Tensor,
    d_cache: torch.Tensor,
    k_cache: torch.Tensor,
    g_cache: torch.Tensor,
    d_low_cache: torch.Tensor,
    k_low_cache: torch.Tensor,
    query_start_loc: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    replay_indices: torch.Tensor,
    write_pos: torch.Tensor,
    cache_base: torch.Tensor,
    is_flush: torch.Tensor,
    scale: float,
    null_block_id: int,
) -> None:
    value_heads = v.shape[1]
    _verify_kernel[(query_start_loc.shape[0] - 1, value_heads)](
        q,
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        out,
        checkpoint_state,
        d_cache,
        k_cache,
        g_cache,
        d_low_cache,
        k_low_cache,
        query_start_loc,
        ssm_state_indices,
        replay_indices,
        write_pos,
        cache_base,
        is_flush,
        scale,
        q.stride(0),
        k.stride(0),
        v.stride(0),
        a.stride(0),
        b.stride(0),
        out.stride(0),
        checkpoint_state.stride(0),
        d_cache.stride(0),
        k_cache.stride(0),
        g_cache.stride(0),
        d_low_cache.stride(0),
        k_low_cache.stride(0),
        query_start_loc.stride(0),
        ssm_state_indices.stride(0),
        replay_indices.stride(0),
        write_pos.stride(0),
        cache_base.stride(0),
        is_flush.stride(0),
        R=value_heads // k.shape[1],
        N=HEAD_DIM,
        S=WINDOW,
        L=RING,
        SOFTPLUS_THRESHOLD=20.0,
        NULL_BLOCK_ID=null_block_id,
        num_warps=1,
    )
