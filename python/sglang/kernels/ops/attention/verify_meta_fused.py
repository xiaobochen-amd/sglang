"""Unified target-verify replay metadata in one launch (SGLANG_MUSE_VERIFY_META_FOLD).

The aiter backend's verify replay prep issues qo_indptr = arange(0, (bs + 1) * D, D) (arange + copy into the static
buffer), the req_to_token -> block page table scatter (full + SWA), and, with SGLANG_ROCM_MUSE_REUSE_VERIFY_LENGTHS,
seqlen_k = seq_lens + D (add) and its int32 copy (cast): five launches between the draft and the verify graphs.
This kernel writes the same five outputs from one launch: the scatter body is
``scatter_req_to_token_to_page_table_kernel``'s, block 0 of each row also writes its KV length, and row 0 / block 0
writes qo_indptr. Integer arithmetic only, so the outputs are bitwise those of the five launches.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _verify_meta_fused_kernel(
    req_to_token_ptr,
    req_pool_indices_ptr,
    seq_lens_ptr,
    page_table_ptr,
    req_to_token_stride,
    page_table_stride,
    sw_page_table_ptr,
    swa_slot_mapping_ptr,
    qo_indptr_ptr,
    seqlen_k_ptr,
    seqlen_k_i32_ptr,
    bs,
    DRAFT_NUM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HAS_SWA: tl.constexpr,
    QO_BLOCK: tl.constexpr,
    HAS_SEQLEN_K: tl.constexpr,
):
    pid = tl.program_id(0)
    block_id = tl.program_id(1)

    seq_len = tl.load(seq_lens_ptr + pid).to(tl.int64)
    kv_len = seq_len + DRAFT_NUM

    if block_id == 0:
        if pid == 0:
            o = tl.arange(0, QO_BLOCK)
            tl.store(qo_indptr_ptr + o, (o * DRAFT_NUM).to(tl.int32), mask=o < bs + 1)
        if HAS_SEQLEN_K:
            tl.store(seqlen_k_ptr + pid, kv_len.to(seqlen_k_ptr.dtype.element_ty))
            tl.store(seqlen_k_i32_ptr + pid, kv_len.to(tl.int32))

    num_blocks = (kv_len + PAGE_SIZE - 1) // PAGE_SIZE
    offsets = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    if block_id * BLOCK_SIZE >= num_blocks:
        return
    mask = offsets < num_blocks

    rp = tl.load(req_pool_indices_ptr + pid).to(tl.int64)
    token_idx = offsets.to(tl.int64) * PAGE_SIZE
    vals = tl.load(
        req_to_token_ptr + rp * req_to_token_stride + token_idx,
        mask=mask,
        other=0,
    )
    block_vals = vals // PAGE_SIZE
    tl.store(
        page_table_ptr + pid.to(tl.int64) * page_table_stride + offsets,
        block_vals,
        mask=mask,
    )

    if HAS_SWA:
        sw_vals = tl.load(swa_slot_mapping_ptr + vals)
        block_vals = sw_vals // PAGE_SIZE
        tl.store(
            sw_page_table_ptr + pid.to(tl.int64) * page_table_stride + offsets,
            block_vals,
            mask=mask,
        )


def verify_meta_fused(
    *,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    bs: int,
    draft_num: int,
    page_size: int,
    max_blocks: int,
    page_table: torch.Tensor,
    qo_indptr: torch.Tensor,
    swa_page_table=None,
    swa_slot_mapping=None,
    seqlen_k=None,
    seqlen_k_i32=None,
) -> None:
    """One launch for qo_indptr[:bs + 1], page_table[:bs] (+ SWA) and, when given, seqlen_k[:bs] / its int32 copy."""
    block = 1024
    has_k = seqlen_k is not None
    _verify_meta_fused_kernel[(bs, triton.cdiv(max(max_blocks, 1), block))](
        req_to_token,
        req_pool_indices,
        seq_lens,
        page_table,
        req_to_token.stride(0),
        page_table.stride(0),
        swa_page_table,
        swa_slot_mapping,
        qo_indptr,
        seqlen_k if has_k else qo_indptr,
        seqlen_k_i32 if has_k else qo_indptr,
        bs,
        DRAFT_NUM=draft_num,
        PAGE_SIZE=page_size,
        BLOCK_SIZE=block,
        HAS_SWA=swa_slot_mapping is not None,
        QO_BLOCK=triton.next_power_of_2(bs + 1),
        HAS_SEQLEN_K=has_k,
    )


FILL_MAX = 16  # tokens a folded slot copy holds


@triton.jit
def _verify_meta_fill_kernel(
    fill_srcs,
    fill_dsts,
    fill_sizes,
    req_to_token_ptr,
    req_pool_indices_ptr,
    seq_lens_ptr,
    page_table_ptr,
    req_to_token_stride,
    sw_page_table_ptr,
    swa_slot_mapping_ptr,
    qo_indptr_ptr,
    seqlen_k_ptr,
    seqlen_k_i32_ptr,
    loc_ptr,
    swa_loc_out_ptr,
    num_loc,
    swa_slot_mapping_len,
    N_FILL: tl.constexpr,
    FILL_BLOCK: tl.constexpr,
    DRAFT_NUM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HOIST: tl.constexpr = False,
):
    block_id = tl.program_id(0)
    kv_len = tl.load(seq_lens_ptr).to(tl.int64) + DRAFT_NUM
    if block_id == 0:
        o = tl.arange(0, FILL_BLOCK)
        if HOIST:
            # (SGLANG_MUSE_VFOLD & 1) every source loaded before the first store: no source is a slot this launch
            # writes (``fill_source``), so the copies wait one load round trip instead of one each; the same values
            vals = ()
            for i in tl.static_range(N_FILL):
                vals = vals + (tl.load(fill_srcs[i] + o, mask=o < fill_sizes[i], other=0),)
            for i in tl.static_range(N_FILL):
                tl.store(fill_dsts[i] + o, vals[i], mask=o < fill_sizes[i])
        else:
            for i in tl.static_range(N_FILL):
                m = o < fill_sizes[i]
                tl.store(fill_dsts[i] + o, tl.load(fill_srcs[i] + o, mask=m, other=0), mask=m)
        ml = o < num_loc
        loc = tl.load(loc_ptr + o, mask=ml, other=0).to(tl.int64)
        # (a negative id indexes from the end, as the served fancy index does)
        loc = tl.where(loc < 0, loc + swa_slot_mapping_len, loc)
        tl.store(swa_loc_out_ptr + o, tl.load(swa_slot_mapping_ptr + loc, mask=ml, other=0), mask=ml)
        tl.store(qo_indptr_ptr, 0)
        tl.store(qo_indptr_ptr + 1, DRAFT_NUM)
        tl.store(seqlen_k_ptr, kv_len.to(seqlen_k_ptr.dtype.element_ty))
        tl.store(seqlen_k_i32_ptr, kv_len.to(tl.int32))

    num_blocks = (kv_len + PAGE_SIZE - 1) // PAGE_SIZE
    offsets = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    if block_id * BLOCK_SIZE >= num_blocks:
        return
    mask = offsets < num_blocks
    rp = tl.load(req_pool_indices_ptr).to(tl.int64)
    vals = tl.load(
        req_to_token_ptr + rp * req_to_token_stride + offsets.to(tl.int64) * PAGE_SIZE, mask=mask, other=0
    )
    tl.store(page_table_ptr + offsets, vals // PAGE_SIZE, mask=mask)
    sw_vals = tl.load(swa_slot_mapping_ptr + vals)
    tl.store(sw_page_table_ptr + offsets, sw_vals // PAGE_SIZE, mask=mask)


def fill_folds(fill) -> bool:
    """Whether these (slot, source) copies fit the folded launch: a few dense int64 vectors."""
    return 0 < len(fill) <= 8 and all(
        d.dtype == torch.int64
        and s.dtype == torch.int64
        and d.ndim == 1
        and s.ndim == 1
        and d.shape == s.shape
        and 0 < d.numel() <= FILL_MAX
        and d.is_contiguous()
        and s.is_contiguous()
        and d.device == s.device
        for d, s in fill
    )


def fill_source(fill, t: torch.Tensor) -> torch.Tensor:
    """``t``, or the pending copy's source when ``t`` is (the head of) a slot the launch is about to fill."""
    for d, s in fill:
        if d.data_ptr() == t.data_ptr():
            if d.numel() < t.numel():
                raise ValueError("verify_meta_fill_fused: a slot's copy is shorter than its reader")
            return s[: t.numel()]
    return t


def verify_meta_fill_fused(
    *,
    fill,
    out_cache_loc: torch.Tensor,
    swa_out_cache_loc: torch.Tensor,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    draft_num: int,
    page_size: int,
    max_blocks: int,
    page_table: torch.Tensor,
    qo_indptr: torch.Tensor,
    swa_page_table: torch.Tensor,
    swa_slot_mapping: torch.Tensor,
    seqlen_k: torch.Tensor,
    seqlen_k_i32: torch.Tensor,
    hoist: bool = False,
) -> None:
    """(SGLANG_MUSE_GLUE_FOLD & 8) One request: ``verify_meta_fused``, the verify graph's pending input-slot copies
    ``fill`` [(slot, source)] and ``swa_out_cache_loc = swa_slot_mapping[out_cache_loc]`` in one launch. Every input that
    is itself a pending slot is read from its source, so no program reads another's stores. Bitwise."""
    block = 1024
    _verify_meta_fill_kernel[(triton.cdiv(max(max_blocks, 1), block),)](
        tuple(s for _, s in fill),
        tuple(d for d, _ in fill),
        tuple(int(s.numel()) for _, s in fill),
        req_to_token,
        fill_source(fill, req_pool_indices),
        fill_source(fill, seq_lens),
        page_table,
        req_to_token.stride(0),
        swa_page_table,
        swa_slot_mapping,
        qo_indptr,
        seqlen_k,
        seqlen_k_i32,
        fill_source(fill, out_cache_loc),
        swa_out_cache_loc,
        int(out_cache_loc.numel()),
        int(swa_slot_mapping.shape[0]),
        N_FILL=len(fill),
        FILL_BLOCK=FILL_MAX,
        DRAFT_NUM=draft_num,
        PAGE_SIZE=page_size,
        BLOCK_SIZE=block,
        **({"HOIST": True} if hoist else {}),
    )