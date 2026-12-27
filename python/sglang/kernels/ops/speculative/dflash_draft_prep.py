"""DFlash decode draft prep in one launch (SGLANG_MUSE_DRAFT_PREP_ONE).

The decode step's draft prep issues three launches ahead of the draft graph: the block prep
(``_prepare_dflash_draft_block_contig_kernel``: block ids, positions, verify cache locs), the noise embedding
(``index_select`` of the block ids from the gathered full table into the draft graph's input_embeds slot) and the
compact rebuild (``rebuild_compact_draft_req_to_token_fused``: compact lengths + the draft req->token row). This
kernel writes the same outputs from one launch, grid ``(bs, 1 + block_size + chunks)``:

- program 0 of a row: the block prep, the same loads, arithmetic and stores;
- programs 1 .. block_size: one embedding row each, a copy of the table row of that block id (raw 16-bit words);
- the rest: one compact-rebuild column chunk each. The verify block slots it stores are the block prep's cache locs,
  read from ``req_to_token`` here rather than from the block prep's output, with the block prep's validity mask
  (``seq + j < width``, else 0), so no program reads another's stores.

Integer arithmetic and copies only: every output is bitwise the three launches'.
"""

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _dflash_draft_prep_kernel(
    bonus_tokens_ptr,
    prefix_lens_ptr,
    req_pool_indices_ptr,
    req_to_token_ptr,
    block_ids_out_ptr,
    positions_out_ptr,
    cache_loc_out_ptr,
    table_ptr,
    embeds_out_ptr,
    draft_req_to_token_ptr,
    draft_lens_out_ptr,
    full_to_swa_ptr,
    req_to_token_row_stride,
    req_to_token_width,
    table_row_stride,
    embeds_row_stride,
    draft_pool_len,
    window,
    mask_token_id,
    BLOCK: tl.constexpr,
    BLOCK_P2: tl.constexpr,
    HIDDEN: tl.constexpr,
    HBLOCK: tl.constexpr,
    PAGE: tl.constexpr,
    HAS_FULL_TO_SWA: tl.constexpr,
    RBLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    task = tl.program_id(1)
    if task == 0:
        # _prepare_dflash_draft_block_contig_kernel (contiguous [bs, BLOCK] outputs)
        cols = tl.arange(0, BLOCK_P2)
        row_mask = cols < BLOCK
        pfx = tl.load(prefix_lens_ptr + row)
        req_idx = tl.load(req_pool_indices_ptr + row)
        bonus_token = tl.load(bonus_tokens_ptr + row)
        logical_pos = pfx.to(tl.int64) + cols
        valid = row_mask & (logical_pos < req_to_token_width)
        req_row_ptr = req_to_token_ptr + req_idx * req_to_token_row_stride
        slot_ids = tl.load(req_row_ptr + logical_pos, mask=valid, other=0)
        block_ids = tl.full((BLOCK_P2,), mask_token_id, tl.int64)
        block_ids = tl.where(cols == 0, bonus_token.to(tl.int64), block_ids)
        tl.store(block_ids_out_ptr + row * BLOCK + cols, block_ids, mask=row_mask)
        tl.store(positions_out_ptr + row * BLOCK + cols, logical_pos, mask=row_mask)
        tl.store(cache_loc_out_ptr + row * BLOCK + cols, slot_ids.to(tl.int64), mask=row_mask)
    elif task <= BLOCK:
        # (names differ between branches: Triton requires a name bound in two branches to keep one type)
        # index_select(table, 0, block_ids) row (row * BLOCK + task - 1): the bonus token's row, else the mask's
        j = task - 1
        tok = tl.full((), mask_token_id, tl.int64)
        if j == 0:
            tok = tl.load(bonus_tokens_ptr + row).to(tl.int64)
        erow = table_ptr + tok * table_row_stride
        edst = embeds_out_ptr + (row * BLOCK + j).to(tl.int64) * embeds_row_stride
        for h0 in tl.static_range(0, HIDDEN, HBLOCK):
            h = h0 + tl.arange(0, HBLOCK)
            m = h < HIDDEN
            tl.store(edst + h, tl.load(erow + h, mask=m), mask=m)
    else:
        # rebuild_compact_draft_req_to_token_fused, column chunk (task - 1 - BLOCK)
        chunk = task - 1 - BLOCK
        seq = tl.load(prefix_lens_ptr + row)
        visible = tl.minimum(seq.to(tl.int32), window)
        if PAGE > 1:
            seq64 = seq.to(tl.int64)
            visible_start = seq64 - visible.to(tl.int64)
            aligned_start = visible_start - visible_start % PAGE
            prefix_len32 = (seq64 - aligned_start).to(tl.int32)
        else:
            prefix_len32 = visible
        if chunk == 0:
            tl.store(draft_lens_out_ptr + row, prefix_len32)
        prefix_len = prefix_len32.to(tl.int64)
        start = seq.to(tl.int64) - prefix_len
        total = prefix_len + BLOCK

        req = tl.load(req_pool_indices_ptr + row).to(tl.int64)
        src_row = req_to_token_ptr + req * req_to_token_row_stride
        dst_row = draft_req_to_token_ptr + req * draft_pool_len

        col = chunk * RBLOCK + tl.arange(0, RBLOCK).to(tl.int64)
        in_prefix = col < prefix_len
        in_block = (col >= prefix_len) & (col < total)
        src = tl.load(src_row + start + col, mask=in_prefix, other=0)
        # the block prep's cache loc of column j = col - prefix_len: req_to_token[req, seq + j] where in range, else 0
        blk_pos = seq.to(tl.int64) + (col - prefix_len)
        blk = tl.load(src_row + blk_pos, mask=in_block & (blk_pos < req_to_token_width), other=0).to(tl.int64)
        val = tl.where(in_prefix, src, blk)
        if HAS_FULL_TO_SWA:
            val = tl.load(full_to_swa_ptr + val.to(tl.int64), mask=in_prefix | in_block, other=0)
        tl.store(dst_row + col, val, mask=in_prefix | in_block)


def dflash_draft_prep(
    *,
    bonus_tokens: torch.Tensor,
    prefix_lens: torch.Tensor,
    req_pool_indices: torch.Tensor,
    req_to_token: torch.Tensor,
    block_ids_out: torch.Tensor,
    positions_out: torch.Tensor,
    cache_loc_out: torch.Tensor,
    mask_token_id: int,
    table: torch.Tensor,
    embeds_out: torch.Tensor,
    draft_req_to_token: torch.Tensor,
    window: int,
    page_size: int,
    full_to_swa: Optional[torch.Tensor] = None,
    draft_lens_out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """The block prep, the noise embedding and the compact rebuild in one launch; returns the int32 compact
    draft lengths (``rebuild_compact_draft_req_to_token_fused_func``'s), in ``draft_lens_out`` when given.

    Same contract as the three it replaces: ``_prepare_dflash_draft_block_unchecked`` (contiguous ``[bs, block]``
    outputs, row-major ``req_to_token``), ``torch.index_select(table, 0, block_ids.reshape(-1), out=embeds_out)``
    and ``rebuild_compact_draft_req_to_token_fused_func(seq_lens=prefix_lens, verify_out_cache_loc_2d=cache_loc_out)``.
    """
    bs = int(bonus_tokens.numel())
    block = int(block_ids_out.shape[1])
    if draft_lens_out is None:
        draft_lens_out = torch.empty(bs, dtype=torch.int32, device=prefix_lens.device)
    if bs == 0:
        return draft_lens_out
    for name, t in (
        ("block_ids_out", block_ids_out),
        ("positions_out", positions_out),
        ("cache_loc_out", cache_loc_out),
    ):
        if not (t.ndim == 2 and t.is_contiguous() and t.shape == (bs, block) and t.dtype == torch.int64):
            raise ValueError(f"dflash_draft_prep: {name} must be a contiguous int64 [bs, block]")
    if req_to_token.ndim != 2 or not req_to_token.is_contiguous():
        # (the block prep indexes rows by stride(0), the rebuild by shape[1]: one stride serves both when contiguous)
        raise ValueError("dflash_draft_prep: req_to_token must be contiguous")
    if draft_req_to_token.ndim != 2 or not draft_req_to_token.is_contiguous():
        raise ValueError("dflash_draft_prep: draft_req_to_token must be contiguous")
    if (
        table.ndim != 2
        or table.stride(1) != 1
        or embeds_out.ndim != 2
        or embeds_out.stride(1) != 1
        or embeds_out.shape != (bs * block, table.shape[1])
        or embeds_out.dtype != table.dtype
        or table.element_size() != 2
    ):
        raise ValueError("dflash_draft_prep: embeds_out must be a [bs * block, hidden] 16-bit view of table's dtype")
    for t in (bonus_tokens, prefix_lens, req_pool_indices):
        if t.ndim != 1 or not t.is_contiguous():
            raise ValueError("dflash_draft_prep: bonus_tokens / prefix_lens / req_pool_indices must be contiguous 1-D")
    hidden = int(table.shape[1])
    page = int(page_size) if page_size > 1 else 1
    rblock = 256
    chunks = triton.cdiv(int(window) + page - 1 + block, rblock)
    _dflash_draft_prep_kernel[(bs, 1 + block + chunks)](
        bonus_tokens,
        prefix_lens,
        req_pool_indices,
        req_to_token,
        block_ids_out,
        positions_out,
        cache_loc_out,
        table.view(torch.int16),
        embeds_out.view(torch.int16),
        draft_req_to_token,
        draft_lens_out,
        full_to_swa if full_to_swa is not None else draft_req_to_token,
        req_to_token.stride(0),
        int(req_to_token.shape[1]),
        table.stride(0),
        embeds_out.stride(0),
        int(draft_req_to_token.shape[1]),
        int(window),
        int(mask_token_id),
        BLOCK=block,
        BLOCK_P2=triton.next_power_of_2(block),
        HIDDEN=hidden,
        HBLOCK=min(2048, triton.next_power_of_2(hidden)),
        PAGE=page,
        HAS_FULL_TO_SWA=full_to_swa is not None,
        RBLOCK=rblock,
        num_warps=4,
    )
    return draft_lens_out
