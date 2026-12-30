"""``dflash_draft_prep`` plus the draft replay's own prep in one launch (GLUE_DRAFT).

On top of ``dflash_draft_prep``'s outputs (same tasks, same arithmetic) this kernel writes:

- the draft pool's write ids: ``full_to_swa[verify cache loc]`` (``translate_loc_from_full_to_swa``), to ``swa_loc_out``
  and to the draft graph's ``out_cache_loc`` slot;
- the draft graph's ``input_ids`` / ``positions`` / ``req_pool_indices`` / ``seq_lens`` slots (the replay's copies);
- for one request, the draft attention's verify metadata (``fill_draft_verify_metadata``): its read indices are the
  compact row this launch builds, so they come from the same values, not from the row another program is writing.

Integer arithmetic and copies only: bitwise the launches it replaces.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _dflash_draft_prep_full_kernel(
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
    swa_loc_out_ptr,
    slot_input_ids_ptr,
    slot_positions_ptr,
    slot_cache_loc_ptr,
    slot_rpi_ptr,
    slot_seq_lens_ptr,
    qo_indptr_ptr,
    kv_indptr_ptr,
    kv_indices_ptr,
    mask_indptr_ptr,
    w_indptr_ptr,
    w_indices_ptr,
    w_offsets_ptr,
    full_to_swa_len,
    req_to_token_row_stride,
    req_to_token_width,
    table_row_stride,
    embeds_row_stride,
    draft_pool_len,
    window,
    mask_token_id,
    attn_window,
    BLOCK: tl.constexpr,
    BLOCK_P2: tl.constexpr,
    HIDDEN: tl.constexpr,
    HBLOCK: tl.constexpr,
    PAGE: tl.constexpr,
    HAS_WINDOW: tl.constexpr,
    RBLOCK: tl.constexpr,
    META: tl.constexpr,
):
    r = tl.program_id(0)
    task = tl.program_id(1)
    seq = tl.load(prefix_lens_ptr + r).to(tl.int64)
    req = tl.load(req_pool_indices_ptr + r).to(tl.int64)
    visible = tl.minimum(seq.to(tl.int32), window)
    if PAGE > 1:
        visible_start = seq - visible.to(tl.int64)
        aligned_start = visible_start - visible_start % PAGE
        prefix_len32 = (seq - aligned_start).to(tl.int32)
    else:
        prefix_len32 = visible
    prefix_len = prefix_len32.to(tl.int64)
    if HAS_WINDOW:
        wl = tl.minimum(prefix_len, attn_window)
        w_off = prefix_len - wl
    src_row = req_to_token_ptr + req * req_to_token_row_stride

    if task == 0:
        cols = tl.arange(0, BLOCK_P2)
        row_mask = cols < BLOCK
        logical_pos = seq + cols
        valid = row_mask & (logical_pos < req_to_token_width)
        slot_ids = tl.load(src_row + logical_pos, mask=valid, other=0).to(tl.int64)
        block_ids = tl.full((BLOCK_P2,), mask_token_id, tl.int64)
        block_ids = tl.where(cols == 0, tl.load(bonus_tokens_ptr + r).to(tl.int64), block_ids)
        # (a negative id indexes from the end, as the served fancy index does)
        swa_at = tl.where(slot_ids < 0, slot_ids + full_to_swa_len, slot_ids)
        swa_loc = tl.load(full_to_swa_ptr + swa_at, mask=row_mask, other=0)
        tl.store(block_ids_out_ptr + r * BLOCK + cols, block_ids, mask=row_mask)
        tl.store(positions_out_ptr + r * BLOCK + cols, logical_pos, mask=row_mask)
        tl.store(cache_loc_out_ptr + r * BLOCK + cols, slot_ids, mask=row_mask)
        tl.store(swa_loc_out_ptr + r * BLOCK + cols, swa_loc.to(swa_loc_out_ptr.dtype.element_ty), mask=row_mask)
        tl.store(slot_input_ids_ptr + r * BLOCK + cols, block_ids, mask=row_mask)
        tl.store(slot_positions_ptr + r * BLOCK + cols, logical_pos, mask=row_mask)
        tl.store(slot_cache_loc_ptr + r * BLOCK + cols, swa_loc.to(slot_cache_loc_ptr.dtype.element_ty), mask=row_mask)
        tl.store(slot_rpi_ptr + r, req)
        tl.store(slot_seq_lens_ptr + r, prefix_len)
        tl.store(draft_lens_out_ptr + r, prefix_len32)
        if META:
            tl.store(qo_indptr_ptr, 0)
            tl.store(qo_indptr_ptr + 1, BLOCK)
            tl.store(kv_indptr_ptr, 0)
            tl.store(kv_indptr_ptr + 1, prefix_len32)
            tl.store(mask_indptr_ptr, 0)
            tl.store(mask_indptr_ptr + 1, (BLOCK * (prefix_len + BLOCK)).to(mask_indptr_ptr.dtype.element_ty))
        if HAS_WINDOW:
            tl.store(w_indptr_ptr, 0)
            tl.store(w_indptr_ptr + 1, wl.to(tl.int32))
            tl.store(w_offsets_ptr, w_off.to(tl.int32))
    elif task <= BLOCK:
        j = task - 1
        tok = tl.full((), mask_token_id, tl.int64)
        if j == 0:
            tok = tl.load(bonus_tokens_ptr + r).to(tl.int64)
        erow = table_ptr + tok * table_row_stride
        edst = embeds_out_ptr + (r * BLOCK + j).to(tl.int64) * embeds_row_stride
        for h0 in tl.static_range(0, HIDDEN, HBLOCK):
            h = h0 + tl.arange(0, HBLOCK)
            m = h < HIDDEN
            tl.store(edst + h, tl.load(erow + h, mask=m), mask=m)
    else:
        chunk = task - 1 - BLOCK
        start = seq - prefix_len
        total = prefix_len + BLOCK
        dst_row = draft_req_to_token_ptr + req * draft_pool_len
        col = chunk * RBLOCK + tl.arange(0, RBLOCK).to(tl.int64)
        in_prefix = col < prefix_len
        in_block = (col >= prefix_len) & (col < total)
        src = tl.load(src_row + start + col, mask=in_prefix, other=0)
        blk_pos = seq + (col - prefix_len)
        blk = tl.load(src_row + blk_pos, mask=in_block & (blk_pos < req_to_token_width), other=0).to(tl.int64)
        val = tl.where(in_prefix, src, blk)
        val = tl.load(full_to_swa_ptr + val.to(tl.int64), mask=in_prefix | in_block, other=0)
        tl.store(dst_row + col, val, mask=in_prefix | in_block)
        rd = val.to(draft_req_to_token_ptr.dtype.element_ty).to(tl.int64)
        if META:
            tl.store(kv_indices_ptr + col, rd, mask=in_prefix)
        if HAS_WINDOW:
            in_w = in_prefix & (col >= w_off)
            tl.store(w_indices_ptr + (col - w_off), rd, mask=in_w)


def dflash_draft_prep_full(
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
    full_to_swa: torch.Tensor,
    draft_lens_out: torch.Tensor,
    swa_loc_out: torch.Tensor,
    slots: dict,
    meta: dict | None,
) -> torch.Tensor:
    """The draft prep of all requests and the draft replay's prep. ``slots``: the draft graph's five input slots by name;
    ``meta``: ``TritonAttnBackend.muse_draft_meta_buffers`` for one request, None where nothing reads them. Returns
    ``draft_lens_out``."""
    bs, block = (int(n) for n in block_ids_out.shape)
    int64s = {
        "block_ids": block_ids_out, "positions": positions_out, "cache_loc": cache_loc_out, "slot input_ids": slots["input_ids"],
        "slot positions": slots["positions"], "slot req_pool_indices": slots["req_pool_indices"], "slot seq_lens": slots["seq_lens"],
        **({} if meta is None else {"kv_indices": meta["kv_indices"]}),
    }
    rows = (block_ids_out, positions_out, cache_loc_out, swa_loc_out, slots["input_ids"], slots["positions"], slots["out_cache_loc"])
    checks = {
        "a token a request, metadata for one only": bonus_tokens.numel() == bs and (meta is None or bs == 1),
        "dense prefix_lens / req_pool_indices": prefix_lens.is_contiguous() and req_pool_indices.is_contiguous(),
        **{f"{k}: dense int64": t.dtype == torch.int64 and t.is_contiguous() for k, t in int64s.items()},
        "a block of tokens a slot": all(t.numel() == bs * block for t in rows),
        "dense out_cache_loc / req_to_token": all(t.is_contiguous() for t in (slots["out_cache_loc"], req_to_token, draft_req_to_token)),
        "16-bit embedding rows": (
            table.stride(1) == 1
            and embeds_out.stride(1) == 1
            and embeds_out.shape == (bs * block, table.shape[1])
            and embeds_out.dtype == table.dtype
            and table.element_size() == 2
        ),
        "dense full_to_swa": full_to_swa.ndim == 1 and full_to_swa.is_contiguous(),
        "int32 lengths": draft_lens_out.dtype == torch.int32 and (meta is None or meta["kv_indptr"].dtype == torch.int32),
    }
    bad = [k for k, ok in checks.items() if not ok]
    if bad:
        raise ValueError(f"dflash_draft_prep_full: not the served layout ({', '.join(bad)})")
    hidden = int(table.shape[1])
    page = int(page_size) if page_size > 1 else 1
    rblock = 256
    chunks = triton.cdiv(int(window) + page - 1 + block, rblock)
    has_meta = meta is not None
    has_window = has_meta and meta["window"] > 0
    if not has_meta:  # (stand-ins: the kernel does not touch them)
        meta = dict.fromkeys(("qo_indptr", "kv_indptr", "kv_indices", "mask_indptr"), draft_lens_out) | {"window": 0}
    _dflash_draft_prep_full_kernel[(bs, 1 + block + chunks)](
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
        full_to_swa,
        swa_loc_out,
        slots["input_ids"],
        slots["positions"],
        slots["out_cache_loc"],
        slots["req_pool_indices"],
        slots["seq_lens"],
        meta["qo_indptr"],
        meta["kv_indptr"],
        meta["kv_indices"],
        meta["mask_indptr"],
        meta["window_kv_indptr"] if has_window else meta["kv_indptr"],
        meta["window_kv_indices"] if has_window else meta["kv_indices"],
        meta["window_kv_offsets"] if has_window else meta["kv_indptr"],
        int(full_to_swa.shape[0]),
        req_to_token.stride(0),
        int(req_to_token.shape[1]),
        table.stride(0),
        embeds_out.stride(0),
        int(draft_req_to_token.shape[1]),
        int(window),
        int(mask_token_id),
        int(meta["window"]),
        BLOCK=block,
        BLOCK_P2=triton.next_power_of_2(block),
        HIDDEN=hidden,
        HBLOCK=min(2048, triton.next_power_of_2(hidden)),
        PAGE=page,
        HAS_WINDOW=has_window,
        RBLOCK=rblock,
        META=has_meta,
        num_warps=4,
    )
    return draft_lens_out