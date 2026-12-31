"""DFLASH sampled verify on each row's top-k support, from the target's vocab shards.

With a top-k, only the top-k tokens of a verify row carry target mass. The dense
selector verify still all-gathers the fp32 logits of every row, softcaps them, runs
a radix top-k, scatters p and the selector's q into dense vocab-sized tensors and
scans the vocabulary in the chain sampler. Here instead:

1. ``pack_shard_topk``: each TP rank packs the top-``W`` (``W >= max top_k``) of
   its raw logits shard as int32 (value bits, global id) pairs, which the caller
   all-gathers rank-major;
2. ``merge_shard_topk``: softcap the ``world * W`` candidates as
   ``gathered_softcap_logits`` does, sort by (value desc, id asc) and keep the
   first ``max_top_k``;
3. ``sparse_chain_speculative_sampling``: the accept rule and residual resample of
   ``chain_speculative_sampling_triton`` (token by token, or block verification) with
   p the softmax over the row's kept top-k and q looked up in the selector's candidates.

Off the support p = 0, so the support holds the whole residual. The final CDF is
walked in token-id order, the order the dense kernel scans the vocabulary, so both
pick the same token for the same coin up to fp32 summation order.
"""

from __future__ import annotations

import ctypes
import logging
import os
import subprocess
from typing import Tuple

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from sglang.kernels.ops.sampling.topk import radix_topk

logger = logging.getLogger(__name__)

# radix_topk is torch.topk on HIP (several launches); dflash_sparse_pack.hip takes one launch per call.
_SPARSE_PACK_HIP = (
    torch.version.hip is not None
    and os.environ.get("SGLANG_OPT_DFLASH_SPARSE_PACK_HIP", "0") == "1"
)
_EXACT_WIDTH = bool(int(os.environ.get("SGLANG_MUSE_GLUE_FOLD", "0")) & 64)
_PACK_HIP_SRC = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "dflash_sparse_pack.hip"
)
_PACK_HIP_ARCHS = ("gfx1250",)  # the kernel is wave32; measured on MI455X only
_PACK_HIP_THREADS = 1024  # kThreads in dflash_sparse_pack.hip
# kMaxCpt of each kernel in the file: the narrowest one that holds the shard serves.
_PACK_HIP_MAX_CPT = {"dflash_sparse_pack_topk": 32, "dflash_sparse_pack_topk_wide": 52}
# The HipKernels by columns per lane once built; False after a build or load failure (the torch.topk path then serves).
_pack_hip_kernels = None
_pack_hip_misfit_logged = False


class _PackHipArgs(ctypes.Structure):
    _fields_ = (
        [("logits", ctypes.c_void_p), ("out", ctypes.c_void_p)]
        + [
            (n, ctypes.c_int32)
            for n in ("n_cols", "row_stride", "col_offset", "w", "cpt")
        ]
        + [("scale", ctypes.c_float)]
    )


# Bit 31 of every packed id: a push-plane all-gather rewrites 32-bit words of zero (id 0), so none is one.
ID_TAG = tl.constexpr(-2147483648)


def shard_topk_width(max_top_k: int) -> int:
    """Per-shard top-k width. The 16 extra slots keep logits tied with the k-th one,
    common with bf16 logits; the merge keeps the lowest ids among ties, a valid
    exactly-k truncation whose tied ids may differ from torch.topk's.
    SGLANG_MUSE_GLUE_FOLD & 64 (the HIP pack only: it takes the lowest ids among ties itself): no extra slots."""
    return triton.next_power_of_2(
        max_top_k + (0 if _EXACT_WIDTH and _SPARSE_PACK_HIP else 16)
    )


@triton.jit
def _pack_shard_topk_kernel(
    vals_ptr,
    ids_ptr,
    out_ptr,
    vals_row_stride,
    ids_row_stride,
    col_offset,
    W: tl.constexpr,
):
    # out[row] = [float bits of the W values | W global ids + ID_TAG], int32.
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, W)
    v = tl.load(vals_ptr + row * vals_row_stride + offs)
    i = tl.load(ids_ptr + row * ids_row_stride + offs).to(tl.int32) + col_offset
    base = out_ptr + row * (2 * W)
    tl.store(base + offs, v.to(tl.int32, bitcast=True))
    tl.store(base + W + offs, i | ID_TAG)


@triton.jit
def _merge_support_kernel(
    gathered_ptr,  # [world, rows, 2W] int32
    sup_vals_ptr,  # [rows, K_BLOCK] fp32, softcapped, sorted desc
    sup_ids_ptr,  # [rows, K_BLOCK] int32
    num_rows,
    softcap,
    W: tl.constexpr,
    WORLD: tl.constexpr,
    N_BLOCK: tl.constexpr,  # next_power_of_2(WORLD * W)
    K_BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, N_BLOCK)
    valid = offs < WORLD * W
    r = (offs // W).to(tl.int64)
    c = (offs % W).to(tl.int64)
    base = gathered_ptr + (r * num_rows + row) * (2 * W)
    bits = tl.load(base + c, mask=valid, other=0)
    ids = tl.load(base + W + c, mask=valid, other=0) & 0x7FFFFFFF
    x = bits.to(tl.float32, bitcast=True)
    # gathered_softcap_logits' formula, so kept values match the dense row bit for bit.
    x = x / softcap
    x = libdevice.tanh(x)
    x = x * softcap
    # Padding lanes sort last: -inf below every finite logit.
    x = tl.where(valid, x, float("-inf"))
    ids = tl.where(valid, ids, 0x7FFFFFFF)
    # Order-preserving signed int32 of the float, then (value desc, id asc) in one
    # int64 key: the low half holds 0x7FFFFFFF - id, which never touches the sign.
    xb = x.to(tl.int32, bitcast=True)
    ordered = tl.where(xb >= 0, xb, xb ^ 0x7FFFFFFF)
    key = (ordered.to(tl.int64) << 32) | (0x7FFFFFFF - ids).to(tl.int64)
    key = tl.sort(key, descending=True)
    out_ids = (0x7FFFFFFF - (key & 0xFFFFFFFF)).to(tl.int32)
    hi = (key >> 32).to(tl.int32)
    out_bits = tl.where(hi >= 0, hi, hi ^ 0x7FFFFFFF)
    out_vals = out_bits.to(tl.float32, bitcast=True)
    keep = offs < K_BLOCK
    tl.store(sup_vals_ptr + row * K_BLOCK + offs, out_vals, mask=keep)
    tl.store(sup_ids_ptr + row * K_BLOCK + offs, out_ids, mask=keep)


@triton.jit
def _support_probs(
    sup_vals_ptr,
    row,
    offs,
    kept,
    temperature,
    K_BLOCK: tl.constexpr,
):
    # softmax over the kept top-k of (logit / temperature), the dense path's
    # masked F.softmax(topk_logits) restricted to the support.
    z = tl.load(sup_vals_ptr + row * K_BLOCK + offs)
    z = z / temperature
    z = tl.where(kept, z, float("-inf"))
    e = tl.where(kept, tl.exp(z - tl.max(z, axis=0)), 0.0)
    return e / tl.sum(e, axis=0)


@triton.jit
def _draft_probs_on_support(
    ids,
    q_ids_ptr,
    q_vals_ptr,
    ks,
    ks_mask,
):
    # q at each support id: the selector's candidate ids are distinct per
    # row, so the matching entry is the scattered dense q.
    qi = tl.load(q_ids_ptr + ks, mask=ks_mask, other=-1).to(tl.int32)
    qv = tl.load(q_vals_ptr + ks, mask=ks_mask, other=0.0).to(tl.float32)
    q_sup = tl.sum(tl.where(ids[:, None] == qi[None, :], qv[None, :], 0.0), axis=1)
    return tl.where((q_sup >= 0.0) & (q_sup <= 1.0), q_sup, 0.0)


@triton.jit
def _block_accept_on_support(
    sup_vals_ptr,
    sup_ids_ptr,
    candidates_ptr,  # this request's, as all that follow
    q_ids_ptr,
    q_ids_stride_s,
    q_vals_ptr,
    q_vals_stride_s,
    uni_ptr,
    first_row,
    offs,
    kept,
    ks,
    ks_mask,
    temperature,
    NUM_SLOTS: tl.constexpr,
    K_BLOCK: tl.constexpr,
):
    """The rule of ``reject_sampling._block_accept``: ``prefix_prob`` is the clipped likelihood
    ratio of the first ``step`` drafts, and the longest prefix whose coin falls below its accept
    probability wins. Off the support ``prefix_prob * p - q`` is not positive. Returns the accepted
    length and the scale of p in the residual."""
    num_correct = 0
    residual_scale = 1.0
    prefix_prob = 1.0
    ids = tl.load(sup_ids_ptr + first_row * K_BLOCK + offs)
    probs = _support_probs(sup_vals_ptr, first_row, offs, kept, temperature, K_BLOCK)
    for step in tl.static_range(1, NUM_SLOTS):
        draft_token = tl.load(candidates_ptr + step).to(tl.int32)
        p = tl.sum(tl.where(kept & (ids == draft_token), probs, 0.0), axis=0)
        qi = tl.load(
            q_ids_ptr + (step - 1) * q_ids_stride_s + ks, mask=ks_mask, other=-1
        )
        qv = tl.load(
            q_vals_ptr + (step - 1) * q_vals_stride_s + ks, mask=ks_mask, other=0.0
        )
        q = tl.sum(
            tl.where(qi.to(tl.int32) == draft_token, qv.to(tl.float32), 0.0), axis=0
        )
        q_is_prob = (q > 0.0) & (q <= 1.0)
        prefix_prob = tl.where(q_is_prob, tl.minimum(prefix_prob * p / q, 1.0), 0.0)
        accept_prob = prefix_prob
        if step < NUM_SLOTS - 1:
            ids = tl.load(sup_ids_ptr + (first_row + step) * K_BLOCK + offs)
            probs = _support_probs(
                sup_vals_ptr, first_row + step, offs, kept, temperature, K_BLOCK
            )
            q_sup = _draft_probs_on_support(
                ids,
                q_ids_ptr + step * q_ids_stride_s,
                q_vals_ptr + step * q_vals_stride_s,
                ks,
                ks_mask,
            )
            if (prefix_prob > 0.0) & (prefix_prob < 1.0):
                rest = tl.maximum(prefix_prob * probs - q_sup, 0.0)
                mass = tl.sum(tl.where(kept, rest, 0.0), axis=0)
                accept_prob = mass / (mass + 1.0 - prefix_prob)
        coin = tl.load(uni_ptr + (step - 1))
        if coin < accept_prob:
            num_correct = step
            residual_scale = prefix_prob
    return num_correct, residual_scale


@triton.jit
def _sparse_chain_accept_kernel(
    sup_vals_ptr,  # [bs * NUM_SLOTS, K_BLOCK] fp32
    sup_ids_ptr,  # [bs * NUM_SLOTS, K_BLOCK] int32
    temps_ptr,  # [bs, 1] fp32
    temps_stride,
    top_ks_ptr,  # [bs] int
    candidates_ptr,  # [bs, NUM_SLOTS] int64
    cand_stride,
    q_ids_ptr,  # [bs, NUM_SLOTS - 1, KS] int64 (selector candidate ids)
    q_ids_stride_b,
    q_ids_stride_s,
    q_vals_ptr,  # [bs, NUM_SLOTS - 1, KS] fp32 (selector q)
    q_vals_stride_b,
    q_vals_stride_s,
    uni_ptr,  # [bs, NUM_SLOTS - 1] fp32
    uni_stride,
    uni_final_ptr,  # [bs] fp32
    correct_len_ptr,  # [bs] int32
    bonus_ptr,  # [bs] int64
    max_top_k,
    vocab_size,
    NUM_SLOTS: tl.constexpr,
    K_BLOCK: tl.constexpr,
    KS: tl.constexpr,
    KS_BLOCK: tl.constexpr,
    BLOCK_VERIFICATION: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, K_BLOCK)
    ks = tl.arange(0, KS_BLOCK)
    ks_mask = ks < KS
    temperature = tl.load(temps_ptr + pid * temps_stride).to(tl.float32)
    top_k = tl.load(top_ks_ptr + pid).to(tl.int32)
    top_k = tl.minimum(tl.maximum(top_k, 1), vocab_size)
    top_k = tl.minimum(top_k, max_top_k)
    kept = offs < top_k

    residual_scale = 1.0
    if BLOCK_VERIFICATION:
        num_correct, residual_scale = _block_accept_on_support(
            sup_vals_ptr,
            sup_ids_ptr,
            candidates_ptr + pid * cand_stride,
            q_ids_ptr + pid * q_ids_stride_b,
            q_ids_stride_s,
            q_vals_ptr + pid * q_vals_stride_b,
            q_vals_stride_s,
            uni_ptr + pid * uni_stride,
            pid * NUM_SLOTS,
            offs,
            kept,
            ks,
            ks_mask,
            temperature,
            NUM_SLOTS,
            K_BLOCK,
        )
        cur_row = num_correct
        go = tl.where(num_correct == NUM_SLOTS - 1, 1, 0)
    else:
        num_correct = 0
        cur_row = 0
        step = 1
        go = 1
        while (step < NUM_SLOTS) and (go == 1):
            draft_token = tl.load(candidates_ptr + pid * cand_stride + step).to(
                tl.int32
            )
            row = pid * NUM_SLOTS + cur_row
            ids = tl.load(sup_ids_ptr + row * K_BLOCK + offs)
            probs = _support_probs(sup_vals_ptr, row, offs, kept, temperature, K_BLOCK)
            p = tl.sum(tl.where(kept & (ids == draft_token), probs, 0.0), axis=0)
            qi = tl.load(
                q_ids_ptr + pid * q_ids_stride_b + cur_row * q_ids_stride_s + ks,
                mask=ks_mask,
                other=-1,
            ).to(tl.int32)
            qv = tl.load(
                q_vals_ptr + pid * q_vals_stride_b + cur_row * q_vals_stride_s + ks,
                mask=ks_mask,
                other=0.0,
            ).to(tl.float32)
            q = tl.sum(tl.where(qi == draft_token, qv, 0.0), axis=0)
            coin = tl.load(uni_ptr + pid * uni_stride + (step - 1))
            q_is_prob = (q > 0.0) & (q <= 1.0)
            if q_is_prob & (coin * q < p):
                num_correct += 1
                cur_row = step
                step += 1
            else:
                go = 0

    tl.store(correct_len_ptr + pid, num_correct.to(tl.int32))

    row = pid * NUM_SLOTS + cur_row
    ids = tl.load(sup_ids_ptr + row * K_BLOCK + offs)
    p_val = _support_probs(sup_vals_ptr, row, offs, kept, temperature, K_BLOCK)
    if go == 1:
        # Every draft accepted: sample the bonus from p of the last row.
        val = p_val
    else:
        q_sup = _draft_probs_on_support(
            ids,
            q_ids_ptr + pid * q_ids_stride_b + cur_row * q_ids_stride_s,
            q_vals_ptr + pid * q_vals_stride_b + cur_row * q_vals_stride_s,
            ks,
            ks_mask,
        )
        if BLOCK_VERIFICATION:
            p_val = residual_scale * p_val
        diff = p_val - q_sup
        val = tl.where(diff > 0.0, diff, 0.0)
    val = tl.where(kept, val, 0.0)
    norm_sum = tl.sum(val, axis=0)
    # A degenerate residual (q >= p on the whole support) falls back to p, where the
    # dense kernel emits token vocab_size - 1.
    if norm_sum <= 0.0:
        val = tl.where(kept, p_val, 0.0)
        norm_sum = tl.sum(val, axis=0)

    # CDF in token-id order, as the dense kernel scans the vocabulary:
    # sort (id << 32 | value bits); val >= 0, so its bits stay in the low half.
    sid = tl.where(kept, ids, 2147483647).to(tl.int64)
    keys = tl.sort((sid << 32) | val.to(tl.int32, bitcast=True).to(tl.int64))
    sorted_ids = (keys >> 32).to(tl.int32)
    sorted_val = (keys & 0xFFFFFFFF).to(tl.int32).to(tl.float32, bitcast=True)
    cdf = tl.cumsum(sorted_val, axis=0)
    target_u = tl.load(uni_final_ptr + pid) * norm_sum
    final_token = tl.min(tl.where(cdf > target_u, sorted_ids, 2147483647), axis=0)
    if final_token == 2147483647:
        # Rounding left target_u at the top of the CDF: the last token with mass.
        final_token = tl.max(tl.where(sorted_val > 0.0, sorted_ids, -1), axis=0)
    tl.store(bonus_ptr + pid, final_token.to(tl.int64))


def _pack_hip_cpt(logits_shard: torch.Tensor, w: int) -> int:
    """Columns per lane for dflash_sparse_pack.hip, or 0 where its layout does not fit."""
    rows, n_cols = logits_shard.shape
    cpt = -(-triton.cdiv(n_cols, _PACK_HIP_THREADS) // 4) * 4
    fits = (
        0 < rows
        and w <= n_cols
        and n_cols % 4 == 0
        and logits_shard.stride(0) % 4 == 0
        and logits_shard.data_ptr() % 16 == 0
        and cpt <= max(_PACK_HIP_MAX_CPT.values())
        # At least w lanes own a column: the kernel's threshold comes from the lane maxima.
        and triton.cdiv(n_cols, cpt) >= w
    )
    return cpt if fits else 0


def _pack_hip(cpt: int):
    """The built HipKernel for ``cpt`` columns per lane, or None (other arch, build failure, or first use under graph capture)."""
    global _pack_hip_kernels
    if _pack_hip_kernels is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        from sglang.kernels.arch import current_arch
        from sglang.kernels.jit.utils.hipcc import HipKernel, build_hip_module

        arch = current_arch().hip.gcn_arch
        if arch not in _PACK_HIP_ARCHS:
            _pack_hip_kernels = False
            logger.warning(
                "DFLASH sparse pack HIP kernel disabled: %s is not wave32 gfx1250", arch
            )
            return None
        try:
            mod = build_hip_module(_PACK_HIP_SRC, "sglang_dflash_sparse_pack_", arch)
            _pack_hip_kernels = {
                most: HipKernel(mod, name) for name, most in _PACK_HIP_MAX_CPT.items()
            }
        except (OSError, subprocess.CalledProcessError, RuntimeError) as e:
            _pack_hip_kernels = False
            detail = e.stderr if isinstance(e, subprocess.CalledProcessError) else e
            logger.warning("DFLASH sparse pack HIP kernel disabled: %s", detail)
            return None
        logger.info(
            "DFLASH sparse pack: HIP top-k kernel built for %s (one launch per verify step)",
            arch,
        )
    if not _pack_hip_kernels:
        return None
    return _pack_hip_kernels[min(most for most in _pack_hip_kernels if most >= cpt)]


def _log_pack_misfit(rows: int, n_cols: int, w: int) -> None:
    global _pack_hip_misfit_logged
    if not _pack_hip_misfit_logged:
        _pack_hip_misfit_logged = True
        logger.warning(
            "DFLASH sparse pack: the HIP top-k kernel does not take %d rows of %d columns at width %d; torch.topk serves",
            rows, n_cols, w,
        )  # fmt: skip


def pack_shard_topk(
    logits_shard: torch.Tensor,
    *,
    max_top_k: int,
    col_offset: int,
    scale: float = 1.0,
) -> torch.Tensor:
    """``[rows, 2W]`` int32 of the top ``shard_topk_width(max_top_k)`` raw logits of
    a contiguous fp32 vocab shard: their float bits, then their global ids with bit 31 set. ``scale``: a logit scale the
    shard does not have yet (positive)."""
    assert logits_shard.dtype == torch.float32 and logits_shard.is_contiguous()
    rows, n_cols = logits_shard.shape
    w = shard_topk_width(max_top_k)
    out = torch.empty((rows, 2 * w), dtype=torch.int32, device=logits_shard.device)
    cpt = _pack_hip_cpt(logits_shard, w) if _SPARSE_PACK_HIP else 0
    kernel = _pack_hip(cpt) if cpt else None
    if _SPARSE_PACK_HIP and not cpt:
        _log_pack_misfit(rows, n_cols, w)
    if kernel is not None:
        args = _PackHipArgs(
            logits_shard.data_ptr(),
            out.data_ptr(),
            n_cols,
            logits_shard.stride(0),
            col_offset,
            w,
            cpt,
            scale,
        )
        kernel.launch(
            rows,
            args,
            torch.cuda.current_stream(logits_shard.device).cuda_stream,
            block=_PACK_HIP_THREADS,
        )
        return out
    if scale != 1.0:
        logits_shard = logits_shard * scale
    vals, ids = radix_topk(logits_shard, w, sorted=False)
    _pack_shard_topk_kernel[(rows,)](
        vals,
        ids,
        out,
        vals.stride(0),
        ids.stride(0),
        col_offset,
        W=w,
    )
    return out


def merge_shard_topk(
    gathered: torch.Tensor, *, world: int, softcap: float, max_top_k: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Top-``max_top_k`` support of the full softcapped rows from the rank-major
    all-gather ``[world * rows, 2W]`` of ``pack_shard_topk``.

    Returns ``(sup_vals [rows, K] fp32 sorted desc, sup_ids [rows, K] int32)``;
    columns ``>= max_top_k`` are padding.
    """
    rows = gathered.shape[0] // world
    w = gathered.shape[1] // 2
    k_block = max(16, triton.next_power_of_2(max_top_k))
    sup_vals = torch.empty((rows, k_block), dtype=torch.float32, device=gathered.device)
    sup_ids = torch.empty((rows, k_block), dtype=torch.int32, device=gathered.device)
    _merge_support_kernel[(rows,)](
        gathered,
        sup_vals,
        sup_ids,
        rows,
        softcap,
        W=w,
        WORLD=world,
        N_BLOCK=triton.next_power_of_2(world * w),
        K_BLOCK=k_block,
    )
    return sup_vals, sup_ids


def sparse_chain_speculative_sampling(
    *,
    sup_vals: torch.Tensor,
    sup_ids: torch.Tensor,
    candidates: torch.Tensor,
    q_ids: torch.Tensor,
    q_vals: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    max_top_k: int,
    vocab_size: int,
    uniform_samples: torch.Tensor,
    uniform_samples_final: torch.Tensor,
    block_verification: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Chain rejection sample, or block verification, on the support: ``(correct_len int32 [bs], bonus int64 [bs])``."""
    bs, num_slots = candidates.shape
    k_block = sup_vals.shape[-1]
    ks = q_ids.shape[-1]
    assert sup_vals.is_contiguous() and sup_ids.is_contiguous()
    assert q_ids.stride(-1) == 1 and q_vals.stride(-1) == 1
    assert uniform_samples.stride(-1) == 1
    temps = temperatures.reshape(bs, -1)
    correct_len = torch.empty((bs,), dtype=torch.int32, device=candidates.device)
    bonus = torch.empty((bs,), dtype=torch.int64, device=candidates.device)
    _sparse_chain_accept_kernel[(bs,)](
        sup_vals,
        sup_ids,
        temps,
        temps.stride(0),
        top_ks,
        candidates,
        candidates.stride(0),
        q_ids,
        q_ids.stride(0),
        q_ids.stride(1),
        q_vals,
        q_vals.stride(0),
        q_vals.stride(1),
        uniform_samples,
        uniform_samples.stride(0),
        uniform_samples_final,
        correct_len,
        bonus,
        max_top_k,
        vocab_size,
        NUM_SLOTS=num_slots,
        K_BLOCK=k_block,
        KS=ks,
        KS_BLOCK=triton.next_power_of_2(ks),
        BLOCK_VERIFICATION=block_verification,
    )
    return correct_len, bonus
