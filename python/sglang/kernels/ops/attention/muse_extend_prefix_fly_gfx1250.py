"""Full-layer FP8 extend over a cached prefix on sglang's gfx1250 FlyDSL m32x8 kernel (muse_extend_fly_gfx1250,
Muse P numerics: P biased 2^8, rescale threshold 0).

That kernel is varlen-only (contiguous K/V), so each request's keys [0, seq_len) are first gathered from the paged
FP8 cache [pages, page, KV heads, 64] into contiguous FP8 copies (one Triton pass, ~2 x 256 B per key; at a 250K
prefix ~0.1 ms of the ~14 ms layer). Causal masking is bottom-right per request (the query block sits at the end of
its keys), as in the served Triton extend.
"""
import torch
import triton
import triton.language as tl


# The int arguments that vary with the batch are not specialized, so one compile serves every batch (and a warm-up
# compiles it); they only enter index arithmetic, so the results are the same either way. The cache is addressed by
# its strides, so a head-major pool (storage [KV heads][slots][D] seen as the [pages, page, KV heads, D] view, head
# stride slots * D) gathers the same bytes as the NHD pool; on NHD the addresses equal the old slot * KW + c ones.
@triton.jit(do_not_specialize=["pt_stride"])
def _gather_kv_kernel(
    KC,
    VC,
    KO,
    VO,
    PT,
    SEQ,
    CU_K,
    pt_stride,
    k_s0,
    k_s1,
    k_s2,
    v_s0,
    v_s1,
    v_s2,
    KW: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    b = tl.program_id(1)
    pid = tl.program_id(0)
    n = tl.load(SEQ + b)
    if pid * BLOCK_T >= n:
        return
    base = tl.load(CU_K + b)
    t = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    live = t < n
    page = tl.load(PT + b * pt_stride + t // PAGE, mask=live, other=0).to(tl.int64)
    off = (t % PAGE).to(tl.int64)
    c = tl.arange(0, KW)
    h = (c // D).to(tl.int64)
    dd = c % D
    ksrc = page[:, None] * k_s0 + off[:, None] * k_s1 + (h * k_s2 + dd)[None, :]
    vsrc = page[:, None] * v_s0 + off[:, None] * v_s1 + (h * v_s2 + dd)[None, :]
    dst = (base + t).to(tl.int64)[:, None] * KW + c[None, :]
    tl.store(KO + dst, tl.load(KC + ksrc, mask=live[:, None]), mask=live[:, None])
    tl.store(VO + dst, tl.load(VC + vsrc, mask=live[:, None]), mask=live[:, None])


def gather_paged_kv(k_paged, v_paged, page_table, seq_lens, cu_k, total_k, max_k, block_t=64):
    """Contiguous [total_k, KV heads, D] copies of every request's keys / values [0, seq_lens[b]) from the paged
    cache [pages, page, KV heads, D] (any strides with a unit D stride: NHD or head-major); request b lands at rows
    [cu_k[b], cu_k[b + 1])."""
    _, page, hk, d = k_paged.shape
    assert k_paged.stride(3) == 1 and v_paged.stride(3) == 1
    ko = torch.empty((total_k, hk, d), dtype=k_paged.dtype, device=k_paged.device)
    vo = torch.empty_like(ko)
    grid = (triton.cdiv(max_k, block_t), seq_lens.numel())
    _gather_kv_kernel[grid](
        k_paged,
        v_paged,
        ko,
        vo,
        page_table,
        seq_lens,
        cu_k,
        page_table.stride(0),
        k_paged.stride(0),
        k_paged.stride(1),
        k_paged.stride(2),
        v_paged.stride(0),
        v_paged.stride(1),
        v_paged.stride(2),
        KW=hk * d,
        D=d,
        PAGE=page,
        BLOCK_T=block_t,
        num_warps=4,
    )
    return ko, vo


def muse_extend_prefix_fly_gfx1250(
    fly,
    q8,
    k_paged,
    v_paged,
    out,
    cu_seqlens_q,
    page_table,
    seq_lens,
    cu_seqlens_k,
    total_k,
    max_q,
    max_k,
    q_descale,
    k_descale,
    v_descale,
    scale,
):
    """``fly``: the imported sglang.kernels.ops.attention.muse_extend_fly_gfx1250 module. ``q8 [tokens, heads, 64]``
    FP8 (per-tensor ``q_descale``), ``seq_lens`` / ``cu_seqlens_k`` int32 on the device, host ``total_k`` / ``max_q``
    / ``max_k``. Writes ``out [tokens, heads, 64]``."""
    ko, vo = gather_paged_kv(k_paged, v_paged, page_table, seq_lens, cu_seqlens_k, total_k, max_k)
    fly.flash_attn_varlen_a8w8_m32x8(
        q8,
        ko,
        vo,
        cu_seqlens_q,
        cu_seqlens_k,
        max_q,
        max_k,
        softmax_scale=scale,
        causal=True,
        window_size=(-1, -1),
        out=out,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
    )
    return out


# ---- Split-KV variant for short extends over long prefixes ----------------------------------------------------------
# With few new tokens the varlen kernel has few query tiles per KV head (q * 8 / 256 per head), so a 512-token extend
# over a 250K prefix runs 64 workgroups on 256 CUs, each streaming the whole prefix. Split each request's keys into
# segments: the prefix-only segments run as extra non-causal virtual batches (the request's queries repeated per
# segment), the last segment (prefix tail + the new keys) as the causal batch, both returning the natural-log LSE,
# then one combine pass merges the BF16 partial outputs in FP32. Requests are separated by zero-query dummy batches
# so every virtual batch indexes the one gathered key buffer.


def plan_split(seqs, qs, target_wg=512, min_seg=8192, block_m=256, gqa=8, kv_heads=4):
    """Host plan from host sequence / new-token lengths, or None when splitting would not add parallelism. Returns
    (segments per request, nc_q_index, cu_q_nc, cu_k_nc, cu_q_c, cu_k_c, row_base, row_stride, row_nseg, rows_nc,
    max_q, max_k_nc, max_k_c)."""
    wg = [-(-q * gqa // block_m) * kv_heads for q in qs]
    total = sum(wg)
    if total >= target_wg:
        return None
    factor = -(-target_wg // max(total, 1))
    nseg = []
    for s, q in zip(seqs, qs):
        p = s - q
        nseg.append(max(1, min(factor, p // min_seg)))
    if max(nseg) == 1:
        return None
    cu_k = [0]
    for s in seqs:
        cu_k.append(cu_k[-1] + s)
    cu_q = [0]
    for q in qs:
        cu_q.append(cu_q[-1] + q)
    nc_idx, cu_q_nc, cu_k_nc, cu_q_c, cu_k_c = [], [0], [0], [0], [0]
    row_base, row_stride, row_nseg = [], [], []
    rows_nc = 0
    max_k_nc = 1
    max_k_c = 1
    for b, (s, q, n) in enumerate(zip(seqs, qs, nseg)):
        p = s - q
        seg = -(-p // n)
        seg = -(-seg // 128) * 128
        tail_start = (n - 1) * seg  # causal batch: keys [tail_start, s)
        assert tail_start <= p
        # non-causal pieces [j*seg, min((j+1)*seg, tail_start)) for j < n-1, then a dummy up to the request's end
        for j in range(n - 1):
            lo, hi = j * seg, min((j + 1) * seg, tail_start)
            cu_k_nc.append(cu_k[b] + hi)
            cu_q_nc.append(cu_q_nc[-1] + q)
            nc_idx.extend(range(cu_q[b], cu_q[b] + q))
            max_k_nc = max(max_k_nc, hi - lo)
        if cu_k_nc[-1] != cu_k[b + 1]:
            cu_k_nc.append(cu_k[b + 1])
            cu_q_nc.append(cu_q_nc[-1])
        # causal: dummy [prev end, cu_k[b] + tail_start), then the real batch [cu_k[b] + tail_start, cu_k[b+1])
        if tail_start > 0:
            cu_k_c.append(cu_k[b] + tail_start)
            cu_q_c.append(cu_q_c[-1])
        cu_k_c.append(cu_k[b + 1])
        cu_q_c.append(cu_q_c[-1] + q)
        max_k_c = max(max_k_c, s - tail_start)
        row_base.extend([rows_nc + t for t in range(q)])
        row_stride.extend([q] * q)
        row_nseg.extend([n - 1] * q)
        rows_nc += (n - 1) * q
    return dict(nseg=nseg, nc_idx=nc_idx, cu_q_nc=cu_q_nc, cu_k_nc=cu_k_nc, cu_q_c=cu_q_c, cu_k_c=cu_k_c,
                row_base=row_base, row_stride=row_stride, row_nseg=row_nseg, rows_nc=rows_nc,
                max_q=max(qs), max_k_nc=max_k_nc, max_k_c=max_k_c, total_k=cu_k[-1], cu_k=cu_k, max_seq=max(seqs))


def plan_to_device(plan, device):
    """The plan's index arrays as one int32 device copy (sliced views). Every slice starts 16-byte aligned: Triton
    specializes pointer arguments on 16-byte alignment, so unaligned slices would compile extra kernel variants on
    first use (after the warm-up)."""
    keys = ("cu_k", "nc_idx", "cu_q_nc", "cu_k_nc", "cu_q_c", "cu_k_c", "row_base", "row_stride", "row_nseg")
    flat, offs = [], {}
    for k in keys:
        flat.extend([0] * (-len(flat) % 4))
        offs[k] = (len(flat), len(plan[k]))
        flat.extend(plan[k])
    t = torch.tensor(flat, dtype=torch.int32).to(device, non_blocking=True)
    dev = {k: t[o : o + n] for k, (o, n) in offs.items()}
    dev["nc_idx"] = dev["nc_idx"].long()
    return dev


@triton.jit(do_not_specialize=["n_rows", "n_rows_nc"])
def _combine_kernel(
    OC,
    LC,
    ONC,
    LNC,
    OUT,
    BASE,
    STRIDE,
    NSEG,
    n_rows,
    n_rows_nc,
    H: tl.constexpr,
    D: tl.constexpr,
):
    r = tl.program_id(0)
    h = tl.arange(0, H)
    d = tl.arange(0, D)
    off = r.to(tl.int64) * H * D + h[:, None] * D + d[None, :]
    lse = tl.load(LC + h * n_rows + r)
    acc = tl.load(OC + off).to(tl.float32)
    m = lse
    den = tl.full([H], 1.0, tl.float32)
    base = tl.load(BASE + r)
    stride = tl.load(STRIDE + r)
    nseg = tl.load(NSEG + r)
    for j in range(0, nseg):
        rr = base + j * stride
        l2 = tl.load(LNC + h * n_rows_nc + rr)
        o2 = tl.load(ONC + rr.to(tl.int64) * H * D + h[:, None] * D + d[None, :]).to(tl.float32)
        m_new = tl.maximum(m, l2)
        a = tl.exp(m - m_new)
        b = tl.exp(l2 - m_new)
        acc = acc * a[:, None] + o2 * b[:, None]
        den = den * a + b
        m = m_new
    tl.store(OUT + off, (acc / den[:, None]).to(OUT.dtype.element_ty))


def muse_extend_prefix_fly_split_gfx1250(
    fly, q8, k_paged, v_paged, out, page_table, seq_lens, plan, dev, q_descale, k_descale, v_descale, scale,
    partial_dtype=torch.bfloat16,
):
    """Split-KV form of ``muse_extend_prefix_fly_gfx1250`` for a ``plan_split`` plan (``dev`` = ``plan_to_device``).
    ``partial_dtype`` FP32 needs a ``fly`` module whose varlen entry stores FP32 O."""
    tq, hq, d = q8.shape
    ko, vo = gather_paged_kv(k_paged, v_paged, page_table, seq_lens, dev["cu_k"], plan["total_k"], plan["max_seq"])
    o_c = torch.empty((tq, hq, d), dtype=partial_dtype, device=out.device)
    lse_c = torch.empty((hq, tq), dtype=torch.float32, device=out.device)
    fly.flash_attn_varlen_a8w8_m32x8(q8, ko, vo, dev["cu_q_c"], dev["cu_k_c"], plan["max_q"], plan["max_k_c"],
                                     softmax_scale=scale, causal=True, window_size=(-1, -1), out=o_c,
                                     return_lse=True, lse=lse_c, q_descale=q_descale, k_descale=k_descale,
                                     v_descale=v_descale)
    rows_nc = plan["rows_nc"]
    q_nc = q8.index_select(0, dev["nc_idx"])
    o_nc = torch.empty((rows_nc, hq, d), dtype=partial_dtype, device=out.device)
    lse_nc = torch.empty((hq, rows_nc), dtype=torch.float32, device=out.device)
    fly.flash_attn_varlen_a8w8_m32x8(q_nc, ko, vo, dev["cu_q_nc"], dev["cu_k_nc"], plan["max_q"],
                                     plan["max_k_nc"], softmax_scale=scale, causal=False, window_size=(-1, -1),
                                     out=o_nc, return_lse=True, lse=lse_nc, q_descale=q_descale,
                                     k_descale=k_descale, v_descale=v_descale)
    _combine_kernel[(tq,)](o_c, lse_c, o_nc, lse_nc, out, dev["row_base"], dev["row_stride"], dev["row_nseg"], tq,
                           rows_nc, H=hq, D=d, num_warps=4)
    return out


def warmup(fly, device, heads, kv_heads, head_dim, page, q_dtype, kv_dtype, partial_dtypes=()):
    """Compile every launch this module makes before the first real extend: the gather, the unsplit causal varlen
    kernel, and (for each split partial dtype) the split causal and non-causal launches with LSE plus the combine.
    The varlen kernel's variants depend on the query tile (128 rows when the grid fits one wave, else 256: small
    vs large extends) and on whether one KV tile covers the keys (never here: min 8192 keys), so the cases below
    cover small and large extends, unsplit and split. Zero inputs; nothing is read back."""
    ones = torch.ones(1, dtype=torch.float32, device=device)
    unsplit = [(16384, 256), (16384, 4096)]
    split = [(16384, 256), (65536, 1024)] if partial_dtypes else []
    for p, n in unsplit + split:
        seq = p + n
        npages = -(-seq // page)
        k = torch.zeros((npages, page, kv_heads, head_dim), dtype=kv_dtype, device=device)
        v = torch.zeros_like(k)
        pt = torch.arange(npages, dtype=torch.int32, device=device).view(1, -1)
        q8 = torch.zeros((n, heads, head_dim), dtype=q_dtype, device=device)
        out = torch.empty((n, heads, head_dim), dtype=torch.bfloat16, device=device)
        seq_dev = torch.tensor([seq], dtype=torch.int32, device=device)
        if (p, n) in unsplit:
            cu_q = torch.tensor([0, n], dtype=torch.int32, device=device)
            cu_k = torch.tensor([0, seq], dtype=torch.int32, device=device)
            muse_extend_prefix_fly_gfx1250(fly, q8, k, v, out, cu_q, pt, seq_dev, cu_k, seq, n, seq, ones, ones, ones,
                                           head_dim ** -0.5)
        if (p, n) in split:
            plan = plan_split([seq], [n], gqa=heads // kv_heads, kv_heads=kv_heads)
            if plan is None:
                continue
            dev = plan_to_device(plan, device)
            for pdt in partial_dtypes:
                muse_extend_prefix_fly_split_gfx1250(fly, q8, k, v, out, pt, seq_dev, plan, dev, ones, ones, ones,
                                                     head_dim ** -0.5, partial_dtype=pdt)
    torch.cuda.synchronize(device)
