"""Greedy token selection over (optionally softcapped) logits of a vocab shard."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from sglang.srt.utils.device import is_hip


@triton.jit
def _softcap_row_argmax_kernel(
    logits_ptr,
    out_ptr,
    row_stride,
    valid_width,
    col_offset,
    softcapping_value,
    HAS_SOFTCAP: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    best_val = -float("inf")
    best_idx = 0
    for start in range(0, valid_width, BLOCK_SIZE):
        cols = start + tl.arange(0, BLOCK_SIZE)
        mask = cols < valid_width
        x = tl.load(logits_ptr + row * row_stride + cols, mask=mask, other=0.0)
        x = x.to(tl.float32)
        if HAS_SOFTCAP:
            x = x / softcapping_value
            x = libdevice.tanh(x)
            x = x * softcapping_value
        x = tl.where(mask, x, -float("inf"))
        block_val, block_idx = tl.max(
            x, axis=0, return_indices=True, return_indices_tie_break_left=True
        )
        take = block_val > best_val
        best_idx = tl.where(take, start + block_idx, best_idx)
        best_val = tl.where(take, block_val, best_val)
    tl.store(out_ptr + row * 2, best_val)
    tl.store(out_ptr + row * 2 + 1, (best_idx + col_offset).to(tl.float32))


@triton.jit
def _softcap_row_argmax_partial_kernel(
    logits_ptr,
    part_val_ptr,
    part_idx_ptr,
    row_stride,
    valid_width,
    softcapping_value,
    NSPLIT: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # One vocab chunk of one row: (softcapped max, lowest column attaining it).
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    cols = split * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < valid_width
    x = tl.load(logits_ptr + row * row_stride + cols, mask=mask, other=0.0)
    x = x / softcapping_value
    x = libdevice.tanh(x)
    x = x * softcapping_value
    x = tl.where(mask, x, -float("inf"))
    top = tl.max(x, axis=0)
    idx = tl.min(tl.where(x == top, cols, 0x7FFFFFFF), axis=0)
    tl.store(part_val_ptr + row * NSPLIT + split, top)
    tl.store(part_idx_ptr + row * NSPLIT + split, idx)


@triton.jit
def _softcap_row_argmax_final_kernel(
    part_val_ptr,
    part_idx_ptr,
    out_ptr,
    col_offset,
    NSPLIT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    s = tl.arange(0, NSPLIT)
    val = tl.load(part_val_ptr + row * NSPLIT + s)
    idx = tl.load(part_idx_ptr + row * NSPLIT + s)
    top = tl.max(val, axis=0)
    best = tl.min(tl.where(val == top, idx, 0x7FFFFFFF), axis=0)
    tl.store(out_ptr + row * 2, top)
    tl.store(out_ptr + row * 2 + 1, (best + col_offset).to(tl.float32))


@triton.jit
def _softcap_row_argmax_final_tiles_kernel(
    part_val_ptr,
    part_idx_ptr,
    out_ptr,
    col_offset,
    nt,
    NT_P2: tl.constexpr,
):
    # _softcap_row_argmax_final_kernel over nt (not a power of two) column tiles of the fused lm_head
    row = tl.program_id(0).to(tl.int64)
    s = tl.arange(0, NT_P2)
    mask = s < nt
    val = tl.load(part_val_ptr + row * nt + s, mask=mask, other=-float("inf"))
    idx = tl.load(part_idx_ptr + row * nt + s, mask=mask, other=0x7FFFFFFF)
    top = tl.max(val, axis=0)
    best = tl.min(tl.where(val == top, idx, 0x7FFFFFFF), axis=0)
    tl.store(out_ptr + row * 2, top)
    tl.store(out_ptr + row * 2 + 1, (best + col_offset).to(tl.float32))


@triton.jit
def _softcap_row_argmax_final_sum_kernel(
    part_val_ptr,
    part_idx_ptr,
    out_ptr,
    col_offset,
    P,
    Y,
    MN,
    num_sum_programs,
    NSPLIT: tl.constexpr,
    SK: tl.constexpr,
    B: tl.constexpr,
):
    # The first num_sum_programs programs: the split-K partial sum of an unrelated FP32 [SK, MN] product into Y
    # (bf16_tiled_small_m_gemm._sum_partials, same adds in the same order); the rest: the final argmax launch above.
    pid = tl.program_id(0)
    if pid < num_sum_programs:
        i = pid * B + tl.arange(0, B)
        msk = i < MN
        acc = tl.load(P + i, mask=msk, other=0.0)
        for s in tl.static_range(1, SK):
            acc += tl.load(P + s * MN + i, mask=msk, other=0.0)
        tl.store(Y + i, acc.to(Y.dtype.element_ty), mask=msk)
    else:
        row = (pid - num_sum_programs).to(tl.int64)
        s = tl.arange(0, NSPLIT)
        val = tl.load(part_val_ptr + row * NSPLIT + s)
        idx = tl.load(part_idx_ptr + row * NSPLIT + s)
        top = tl.max(val, axis=0)
        best = tl.min(tl.where(val == top, idx, 0x7FFFFFFF), axis=0)
        tl.store(out_ptr + row * 2, top)
        tl.store(out_ptr + row * 2 + 1, (best + col_offset).to(tl.float32))


@triton.jit
def _merge_row_argmax_shards_kernel(
    gathered_ptr,
    out_ptr,
    num_rows,
    world,
    WORLD_P2: tl.constexpr,
):
    # Rank-major [world, rows, 2]; ranks own increasing vocab ranges, so the
    # lowest index among the tied maxima is the lowest rank's.
    row = tl.program_id(0).to(tl.int64)
    r = tl.arange(0, WORLD_P2)
    mask = r < world
    base = gathered_ptr + (r.to(tl.int64) * num_rows + row) * 2
    val = tl.load(base, mask=mask, other=-float("inf"))
    idx = tl.load(base + 1, mask=mask, other=float("inf"))
    top = tl.max(val, axis=0)
    best = tl.min(tl.where(val == top, idx, float("inf")), axis=0)
    tl.store(out_ptr + row, best.to(tl.int64))


def merge_row_argmax_shards(gathered):
    """Global argmax ``[rows]`` int64 from the rank-major ``[world, rows, 2]``
    all-gather of softcap_row_argmax. Equal maxima resolve to the lowest rank,
    hence the lowest vocab index, as torch.argmax over the gathered row does."""
    world, num_rows, _ = gathered.shape
    if not gathered.is_cuda:
        best_rank = gathered[..., 0].argmax(dim=0, keepdim=True)
        return gathered[..., 1].gather(0, best_rank).squeeze(0).long()
    assert gathered.is_contiguous()
    out = torch.empty(num_rows, dtype=torch.int64, device=gathered.device)
    _merge_row_argmax_shards_kernel[(num_rows,)](
        gathered,
        out,
        num_rows,
        world,
        WORLD_P2=triton.next_power_of_2(world),
        num_warps=1,
    )
    return out


def softcap_row_argmax(logits, final_logit_softcapping, valid_width, col_offset, out=None):
    """Per row of a vocab shard: ``(max, first argmax + col_offset)`` of the
    (optionally softcapped) logits over the first ``valid_width`` columns, as fp32 ``[rows, 2]``
    (written into ``out`` when given: a contiguous fp32 ``[rows, 2]``)."""
    assert logits.dtype in (torch.float32, torch.bfloat16, torch.float16)
    assert logits.stride(1) == 1
    assert col_offset + logits.shape[1] < 2**24
    num_rows = logits.shape[0]
    if out is not None:
        assert out.shape == (num_rows, 2) and out.dtype == torch.float32 and out.is_contiguous()
    if not softcap_row_argmax_split(logits, final_logit_softcapping):
        if out is None:
            out = torch.empty(num_rows, 2, dtype=torch.float32, device=logits.device)
        _softcap_row_argmax_kernel[(num_rows,)](
            logits,
            out,
            logits.stride(0),
            valid_width,
            col_offset,
            final_logit_softcapping or 1.0,
            HAS_SOFTCAP=bool(final_logit_softcapping),
            BLOCK_SIZE=4096,
            num_warps=8,
        )
        return out
    part_val, part_idx = softcap_row_argmax_partials(logits, final_logit_softcapping, valid_width)
    if out is None:
        out = torch.empty(num_rows, 2, dtype=torch.float32, device=logits.device)
    softcap_row_argmax_final(part_val, part_idx, out, col_offset)
    return out


def softcap_row_argmax_split(logits, final_logit_softcapping) -> bool:
    """Whether softcap_row_argmax takes its two-launch path (partials, then softcap_row_argmax_final)."""
    return bool(is_hip() and final_logit_softcapping and logits.dtype == torch.float32)


def softcap_row_argmax_partials(logits, final_logit_softcapping, valid_width):
    """First launch of softcap_row_argmax's two-launch path (``softcap_row_argmax_split``): per row and vocab chunk
    the softcapped max and its lowest column, fp32 / int32 ``[rows, nsplit]``."""
    assert softcap_row_argmax_split(logits, final_logit_softcapping)
    assert logits.stride(1) == 1
    # ROCm, softcapped fp32 logits: a verify has only bs x block rows; spreading each over
    # chunks fills the GPU.
    num_rows = logits.shape[0]
    block = 4096
    nsplit = triton.next_power_of_2(max(1, triton.cdiv(valid_width, block)))
    part_val = torch.empty(num_rows, nsplit, dtype=torch.float32, device=logits.device)
    part_idx = torch.empty(num_rows, nsplit, dtype=torch.int32, device=logits.device)
    _softcap_row_argmax_partial_kernel[(num_rows, nsplit)](
        logits,
        part_val,
        part_idx,
        logits.stride(0),
        valid_width,
        final_logit_softcapping,
        NSPLIT=nsplit,
        BLOCK_SIZE=block,
        num_warps=8,
    )
    return part_val, part_idx


def softcap_row_argmax_final(part_val, part_idx, out, col_offset, sum_partials=None, sum_out=None):
    """Second launch: ``(max, first argmax + col_offset)`` per row into ``out`` (contiguous fp32 ``[rows, 2]``).
    With ``sum_partials`` (contiguous FP32 split-K partials ``[SK, m, n]``) the same launch also writes their sum
    into ``sum_out`` (contiguous ``[m, n]``), the bits of bf16_tiled_small_m_gemm's partial-sum launch."""
    num_rows, nsplit = part_val.shape
    assert out.shape == (num_rows, 2) and out.dtype == torch.float32 and out.is_contiguous()
    if sum_partials is None:
        _softcap_row_argmax_final_kernel[(num_rows,)](
            part_val, part_idx, out, col_offset, NSPLIT=nsplit, num_warps=1
        )
        return out
    sk, m, n = sum_partials.shape
    assert sum_partials.dtype == torch.float32 and sum_partials.is_contiguous()
    assert sum_out.shape == (m, n) and sum_out.is_contiguous()
    mn = m * n
    b, w = (1024, 4) if mn >= 1 << 16 else (256, 1)  # bf16_tiled_small_m_gemm._sum_block
    num_sum = triton.cdiv(mn, b)
    _softcap_row_argmax_final_sum_kernel[(num_sum + num_rows,)](
        part_val,
        part_idx,
        out,
        col_offset,
        sum_partials,
        sum_out,
        mn,
        num_sum,
        NSPLIT=nsplit,
        SK=sk,
        B=b,
        num_warps=w,
    )
    return out


def softcap_row_argmax_final_tiles(part_val, part_idx, num_rows, col_offset, out=None):
    """softcap_row_argmax's ``(max, first argmax + col_offset)`` fp32 ``[num_rows, 2]`` (into ``out`` when given) from
    the per-tile partials of ``lmhead_splitk_fp32.lmhead_fp32_argmax`` (``[m >= num_rows, nt]``). A row's max and
    its lowest column do not depend on how its columns are split, so this is the two-launch path's result."""
    m, nt = part_val.shape
    assert num_rows <= m and part_idx.shape == (m, nt)
    assert part_val.is_contiguous() and part_idx.is_contiguous() and part_idx.dtype == torch.int32
    if out is None:
        out = torch.empty(num_rows, 2, dtype=torch.float32, device=part_val.device)
    assert out.shape == (num_rows, 2) and out.dtype == torch.float32 and out.is_contiguous()
    if num_rows == 0:
        return out
    _softcap_row_argmax_final_tiles_kernel[(num_rows,)](
        part_val, part_idx, out, col_offset, nt, NT_P2=triton.next_power_of_2(nt), num_warps=4
    )
    return out
