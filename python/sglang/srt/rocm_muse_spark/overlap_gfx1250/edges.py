"""The launches at the two edges of a verify step's overlapping block (SGLANG_ROCM_MUSE_OVERLAP_EDGES=1, default off).

Into the block the stock layer's BF16 rows become MXFP8 and the step's marks are reset; out of it the last stream is
normed for what is behind (the last stock layer, or the head) and the captured streams become the draft's BF16 context. As torch operations that is
about 35 launches of 2 to 11 us a step on one stream; here it is one launch each.
"""

import os

import torch
import triton
import triton.language as tl

from sglang.srt.rocm_muse_spark.mxfp4_moe import _mx_ru_quant

ENABLED = os.environ.get("SGLANG_ROCM_MUSE_OVERLAP_EDGES", "0") == "1"
_FILL = 8192
_PART = 2048


@triton.jit
def _fill_many_kernel(PTRS, FIRST, WORDS, VALUES, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    for r in tl.static_range(len(PTRS)):
        part = pid - FIRST[r]
        if (part >= 0) & (part * BLOCK < WORDS[r]):
            at = part * BLOCK + offs
            tl.store(
                PTRS[r] + at, tl.full((BLOCK,), VALUES[r], tl.int32), mask=at < WORDS[r]
            )


def fill_many(regions: list[tuple[torch.Tensor, int]]) -> None:
    """Every 32-bit word of each contiguous tensor := its value, in one launch."""
    words = [t.contiguous().view(-1).view(torch.int32) for t, _ in regions]
    assert all(w.data_ptr() == t.data_ptr() for w, (t, _) in zip(words, regions))
    first, total = [], 0
    for w in words:
        first.append(total)
        total += triton.cdiv(w.numel(), _FILL)
    _fill_many_kernel[(total,)](
        tuple(words),
        tuple(first),
        tuple(w.numel() for w in words),
        tuple(v for _, v in regions),
        BLOCK=_FILL,
        num_warps=4,
    )


@triton.jit
def _mxfp8_rows_kernel(X, CODES, POWERS, K: tl.constexpr, BLOCK: tl.constexpr):
    row, part = tl.program_id(0), tl.program_id(1)
    c = part * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + row * K + c).to(tl.float32)
    codes, power = _mx_ru_quant(tl.reshape(x, (BLOCK // 32, 32)))
    tl.store(CODES + row * K + c, tl.reshape(codes, (BLOCK,)))
    b = part * (BLOCK // 32) + tl.arange(0, BLOCK // 32)
    tl.store(POWERS + row * (K // 32) + b, power.to(tl.uint8))


def mxfp8_rows(x: torch.Tensor) -> torch.Tensor:
    """``kernels.runtime.mxfp8_rows``: [M, K] BF16 as MXFP8 in one block of bytes, all codes, then all exponents."""
    m, k = x.shape
    assert x.dtype == torch.bfloat16 and x.is_contiguous() and k % _PART == 0
    out = torch.empty(m * k + m * k // 32, dtype=torch.uint8, device=x.device)
    _mxfp8_rows_kernel[(m, k // _PART)](
        x,
        out[: m * k].view(torch.float8_e4m3fn),
        out[m * k :],
        K=k,
        BLOCK=_PART,
        num_warps=4,
    )
    return out


@triton.jit
def _leave_kernel(
    STREAM, TAPS, WEIGHT, NORMED, CONTEXT, eps, H: tl.constexpr, NT: tl.constexpr
):
    row, part = tl.program_id(0), tl.program_id(1)
    c = tl.arange(0, H)
    if part == 0:
        # F.rms_norm(stream, weight, eps), then the cast
        x = tl.load(STREAM + row * H + c)
        w = tl.load(WEIGHT + c).to(tl.float32)
        r = tl.rsqrt(tl.sum(x * x, axis=0) / H + eps)
        tl.store(NORMED + row * H + c, (x * r * w).to(tl.bfloat16))
    for t in tl.static_range(NT):
        if part == t + 1:
            x = tl.load(TAPS[t] + row * H + c)
            tl.store(CONTEXT + (row * NT + t) * H + c, x.to(tl.bfloat16))


def leave(stream: torch.Tensor, taps: list[torch.Tensor], norm):
    """(``norm(stream)`` in BF16, the taps in BF16 side by side [M, len(taps) * H]) from FP32 streams [M, H], or None
    where the launch does not fit."""
    weight = norm._get_effective_weight()
    m, h = stream.shape
    if not (
        taps
        and weight is not None
        and h == triton.next_power_of_2(h)
        and all(t.dtype == torch.float32 and t.is_contiguous() for t in (stream, *taps))
        and all(t.shape == stream.shape for t in taps)
    ):
        return None
    normed = torch.empty(m, h, dtype=torch.bfloat16, device=stream.device)
    context = torch.empty(m, len(taps) * h, dtype=torch.bfloat16, device=stream.device)
    _leave_kernel[(m, len(taps) + 1)](
        stream,
        tuple(taps),
        weight,
        normed,
        context,
        norm.eps,
        H=h,
        NT=len(taps),
        num_warps=4,
    )
    return normed, context
