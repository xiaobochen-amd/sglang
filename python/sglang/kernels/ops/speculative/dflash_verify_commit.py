"""DFlash greedy verify commit in one launch: the cross-rank argmax merge of the vocab-shard row maxima
(``merge_row_argmax_shards``), the block accept / bonus (``_dflash_accept_bonus_contig_kernel``) and, when the
FutureMap adopted relay buffers, the publish / stash scatters of the new sequence length and the bonus token into
them (``FutureMap.publish`` / ``FutureMap.stash``). Integer / max / min logic only, so every output is bitwise the
unfused chain's. With ``fc_gathered`` / ``fc_out`` (SGLANG_MUSE_ONE_GATHER: the draft fc slices ride the argmax
all-gather), extra programs of the same launch also unpack the rank-major fc slices into the feature-major projection
(the copy ``GroupCoordinator.all_gather(dim=-1)`` makes)."""

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _dflash_verify_commit_kernel(
    gathered_ptr,
    candidates_ptr,
    prefix_lens_ptr,
    future_indices_ptr,
    target_out_ptr,
    accept_lens_out_ptr,
    commit_lens_out_ptr,
    bonus_ids_out_ptr,
    out_tokens_ptr,
    new_seq_lens_out_ptr,
    relay_seq_lens_ptr,
    relay_tokens_ptr,
    num_rows,
    world,
    candidates_row_stride,
    out_tokens_row_stride,
    block_size,
    rank_stride,
    num_commit,
    fc_src_ptr,
    fc_dst_ptr,
    fc_cols,
    fc_rank_stride,
    fc_total,
    BLOCK_SIZE: tl.constexpr,
    WORLD_P2: tl.constexpr,
    HAS_RELAY: tl.constexpr,
    HAS_FC: tl.constexpr,
    FC_BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    if HAS_FC:
        if b >= num_commit:
            # fc unpack: out[row, w * C + c] = gathered_fc[w, row, c], one FC_BLOCK run of c per program
            # (FC_BLOCK divides C; the program's (row, w, run) from scalar arithmetic)
            t = b - num_commit
            runs = fc_cols // FC_BLOCK
            row = t // (world * runs)
            rem = t - row * (world * runs)
            w = rem // runs
            c0 = (rem - w * runs) * FC_BLOCK
            c = tl.arange(0, FC_BLOCK)
            src = fc_src_ptr + w.to(tl.int64) * fc_rank_stride + row.to(tl.int64) * fc_cols + c0 + c
            dst = fc_dst_ptr + row.to(tl.int64) * (world * fc_cols) + w * fc_cols + c0 + c
            tl.store(dst, tl.load(src))
            return
    cols = tl.arange(0, BLOCK_SIZE)
    row_mask = cols < block_size
    draft_mask = cols < (block_size - 1)

    # merge_row_argmax_shards, all rows of this request at once: rank-major [world, rows, 2]; equal maxima
    # resolve to the lowest index (lowest rank).
    rows = b.to(tl.int64) * block_size + cols
    r = tl.arange(0, WORLD_P2)
    m2 = row_mask[:, None] & (r < world)[None, :]
    base = gathered_ptr + r.to(tl.int64)[None, :] * rank_stride + rows[:, None] * 2
    val = tl.load(base, mask=m2, other=-float("inf"))
    idx = tl.load(base + 1, mask=m2, other=float("inf"))
    top = tl.max(val, axis=1)
    best = tl.min(tl.where(val == top[:, None], idx, float("inf")), axis=1)
    target = tl.where(row_mask, best, 0.0).to(tl.int64)
    tl.store(target_out_ptr + rows, target, mask=row_mask)

    # _dflash_accept_bonus_contig_kernel on the in-register targets.
    candidate_row_ptr = candidates_ptr + b * candidates_row_stride
    candidate_tail = tl.load(candidate_row_ptr + cols + 1, mask=draft_mask, other=0)
    accept_len = tl.full((), 0, tl.int32)
    prefix_live = tl.full((), 1, tl.int32)
    for col in range(BLOCK_SIZE - 1):
        in_range = col < (block_size - 1)
        candidate_id = tl.load(candidate_row_ptr + (col + 1), mask=in_range, other=0)
        target_id = tl.sum(tl.where(cols == col, target, 0), axis=0)
        target_id = tl.where(in_range, target_id, 0)
        match_i32 = (candidate_id == target_id).to(tl.int32)
        keep = in_range & (prefix_live != 0) & (match_i32 != 0)
        accept_len += keep.to(tl.int32)
        prefix_live = tl.where(in_range, prefix_live & match_i32, prefix_live)

    commit_len = accept_len + 1
    bonus_id = tl.sum(tl.where(cols == accept_len, target, 0), axis=0)
    new_seq_len = tl.load(prefix_lens_ptr + b) + commit_len

    tl.store(accept_lens_out_ptr + b, accept_len)
    tl.store(commit_lens_out_ptr + b, commit_len)
    tl.store(bonus_ids_out_ptr + b, bonus_id)
    tl.store(new_seq_lens_out_ptr + b, new_seq_len)
    out_val = tl.where(draft_mask, candidate_tail, 0)
    out_val = tl.where(cols == accept_len, bonus_id, out_val)
    tl.store(out_tokens_ptr + b * out_tokens_row_stride + cols, out_val, mask=row_mask)

    if HAS_RELAY:
        req = tl.load(future_indices_ptr + b).to(tl.int64)
        tl.store(relay_seq_lens_ptr + req, new_seq_len.to(tl.int64))
        tl.store(relay_tokens_ptr + req, bonus_id.to(tl.int64))


def dflash_verify_commit(
    *,
    gathered: torch.Tensor,
    candidates: torch.Tensor,
    prefix_lens: torch.Tensor,
    target_out: torch.Tensor,
    num_correct_drafts_out: torch.Tensor,
    num_accept_tokens_out: torch.Tensor,
    bonus_tokens_out: torch.Tensor,
    out_tokens: torch.Tensor,
    new_seq_lens_out: torch.Tensor,
    future_indices: Optional[torch.Tensor] = None,
    relay_seq_lens: Optional[torch.Tensor] = None,
    relay_tokens: Optional[torch.Tensor] = None,
    fc_gathered: Optional[torch.Tensor] = None,
    fc_out: Optional[torch.Tensor] = None,
) -> None:
    """``gathered`` [world, bs * block, 2] fp32 (the all-gathered softcap_row_argmax rows), ``candidates`` /
    ``out_tokens`` [bs, block] int64 row-major, ``target_out`` [bs * block] int64; the accept outputs are the
    ``_compute_dflash_accept_bonus_triton_unchecked`` ones. With ``relay_*``: also
    ``relay_seq_lens[future_indices] = new_seq_lens`` and ``relay_tokens[future_indices] = bonus``. ``gathered`` may
    be a rank-strided view (rows of 2 contiguous). With ``fc_gathered`` [world, bs * block, C] (rank-strided, rows
    contiguous): also ``fc_out`` [bs * block, world * C] = the feature-major concatenation of the rank slices."""
    bs, block_size = candidates.shape
    if bs == 0:
        return
    world, num_rows, _ = gathered.shape
    assert num_rows == bs * block_size and gathered.stride(2) == 1 and gathered.stride(1) == 2
    has_fc = fc_gathered is not None
    if has_fc:
        fw, frows, fc_cols = fc_gathered.shape
        assert fw == world and frows == num_rows and fc_gathered.stride(2) == 1
        assert fc_gathered.stride(1) == fc_cols and fc_out.is_contiguous()
        assert fc_out.shape == (num_rows, world * fc_cols) and fc_out.dtype == fc_gathered.dtype
        fc_total = fc_out.numel()
    else:
        fc_cols, fc_total = 0, 0
    assert candidates.stride(1) == 1 and out_tokens.stride(1) == 1
    for t in (prefix_lens, target_out, num_correct_drafts_out, num_accept_tokens_out, bonus_tokens_out,
              new_seq_lens_out):
        assert t.is_contiguous()
    has_relay = relay_seq_lens is not None
    fc_block = 1024
    while fc_cols % fc_block:
        fc_block //= 2
    _dflash_verify_commit_kernel[(bs + triton.cdiv(fc_total, fc_block),)](
        gathered,
        candidates,
        prefix_lens,
        future_indices if has_relay else prefix_lens,
        target_out,
        num_correct_drafts_out,
        num_accept_tokens_out,
        bonus_tokens_out,
        out_tokens,
        new_seq_lens_out,
        relay_seq_lens if has_relay else new_seq_lens_out,
        relay_tokens if has_relay else bonus_tokens_out,
        num_rows,
        world,
        candidates.stride(0),
        out_tokens.stride(0),
        block_size,
        gathered.stride(0),
        bs,
        fc_gathered if has_fc else gathered,
        fc_out if has_fc else gathered,
        fc_cols,
        fc_gathered.stride(0) if has_fc else 0,
        fc_total,
        BLOCK_SIZE=triton.next_power_of_2(block_size),
        WORLD_P2=triton.next_power_of_2(world),
        HAS_RELAY=has_relay,
        HAS_FC=has_fc,
        FC_BLOCK=fc_block,
        num_warps=1,
    )
