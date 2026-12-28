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
   ``chain_speculative_sampling_triton`` with p the softmax over the row's kept
   top-k and q looked up in the selector's candidates.

Off the support p = 0, so the support holds the whole residual. The final CDF is
walked in token-id order, the order the dense kernel scans the vocabulary, so both
pick the same token for the same coin up to fp32 summation order.

With ``--speculative-use-block-verification`` the accept is block verification
(``_block_row_terms`` per row, ``_block_verify_select``, ``_block_verify_bonus``): the same support, the same draws,
the dense kernel's rule.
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
_PACK_HIP_MAX_CPT = 32  # kMaxCpt
# HipKernel once built; False after a build or load failure (the torch.topk path then serves).
_pack_hip_kernel = None


class _PackHipArgs(ctypes.Structure):
    _fields_ = [("logits", ctypes.c_void_p), ("out", ctypes.c_void_p)] + [
        (n, ctypes.c_int32)
        for n in ("n_cols", "row_stride", "col_offset", "w", "cpt", "pad")
    ]


def shard_topk_width(max_top_k: int) -> int:
    """Per-shard top-k width. The 16 extra slots keep logits tied with the k-th one,
    common with bf16 logits; the merge keeps the lowest ids among ties, a valid
    exactly-k truncation whose tied ids may differ from torch.topk's.
    SGLANG_MUSE_GLUE_FOLD & 64 (the HIP pack only: it takes the lowest ids among ties itself): no extra slots."""
    return triton.next_power_of_2(max_top_k + (0 if _EXACT_WIDTH and _SPARSE_PACK_HIP else 16))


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
    # out[row] = [float bits of the W values | W global ids], int32.
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, W)
    v = tl.load(vals_ptr + row * vals_row_stride + offs)
    i = tl.load(ids_ptr + row * ids_row_stride + offs).to(tl.int32) + col_offset
    base = out_ptr + row * (2 * W)
    tl.store(base + offs, v.to(tl.int32, bitcast=True))
    tl.store(base + W + offs, i)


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
    ids = tl.load(base + W + c, mask=valid, other=0)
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
def _block_row_terms(ids, p_val, kept, draft_token, qi, qv):
    """One verify row's block-verification terms, the chain accept's own arithmetic on that row: p and q at the row's
    draft token (p is 0 off the support), and the selector's q at each support id (the ids are distinct per row),
    guarded as the dense residual guards q."""
    p_d = tl.sum(tl.where(kept & (ids == draft_token), p_val, 0.0), axis=0)
    q_d = tl.sum(tl.where(qi == draft_token, qv, 0.0), axis=0)
    match = ids[:, None] == qi[None, :]
    q_sup = tl.sum(tl.where(match, qv[None, :], 0.0), axis=1)
    q_sup = tl.where((q_sup >= 0.0) & (q_sup <= 1.0), q_sup, 0.0)
    return p_d, q_d, q_sup


@triton.jit
def _block_verify_select(p2, q2, p_d, q_d, kept, coins, NUM_SLOTS: tl.constexpr, SLOTS_BLOCK: tl.constexpr):
    """Block verification's accept (Sun et al. 2024, arXiv:2403.10444, Algorithm 2), the rule of
    ``speculative_sampling_classic_kernel`` with ``BLOCK_VERIFICATION`` on the support: row s of ``p2`` / ``q2`` holds p and
    the guarded q of verify row s on its kept top-k, lane s of ``p_d`` / ``q_d`` p and q at draft s + 1, lane i of
    ``coins`` prefix i's coin (the coin of draft i). Off the support p = 0, so every residual mass lives on it.
    Returns (tau = accepted drafts, r_tau, the residual's normalizer or -1)."""
    rows = tl.arange(0, SLOTS_BLOCK)
    # prefix weights r_i = min(r_{i-1} * p_i / q_i, 1) (0 where q is not a probability), the dense kernel's serial
    # arithmetic; lane i holds r_i (r_0 = 1)
    r = 1.0
    r_vec = tl.where(rows == 0, 1.0, 0.0)
    for step in tl.static_range(1, NUM_SLOTS):
        ps = tl.sum(tl.where(rows == step - 1, p_d, 0.0), axis=0)
        qs = tl.sum(tl.where(rows == step - 1, q_d, 0.0), axis=0)
        q_is_prob = (qs > 0.0) & (qs <= 1.0)
        r = tl.where(q_is_prob, tl.minimum(r * ps / qs, 1.0), 0.0)
        r_vec = tl.where(rows == step, r, r_vec)
    # every prefix i at once (lane i): the residual mass R_i = sum(max(r_i * p_i - q_i, 0)) for 1 <= i <= NUM_SLOTS - 2
    # and 0 < r_i < 1, h_i = R_i / (R_i + 1 - r_i) there and h_i = r_i otherwise; the prefix passes when its coin is
    # below r_i and below h_i. The dense kernel walks the prefixes from the longest down and takes the first that
    # passes: the largest passing i.
    mass = tl.sum(tl.where(kept[None, :], tl.maximum(r_vec[:, None] * p2 - q2, 0.0), 0.0), axis=1)
    inner = (rows >= 1) & (rows < NUM_SLOTS - 1) & (r_vec > 0.0) & (r_vec < 1.0)
    h = tl.where(inner, mass / (mass + 1.0 - r_vec), r_vec)
    passes = (rows >= 1) & (rows < NUM_SLOTS) & (coins < r_vec) & (coins < h)
    tau = tl.max(tl.where(passes, rows, 0), axis=0)
    sel = rows == tau
    scale = tl.sum(tl.where(sel, r_vec, 0.0), axis=0)  # r_tau (1 for tau = 0)
    # the dense kernel reuses R_tau as the residual's normalizer where it computed one (-1: none)
    norm_sum = tl.sum(tl.where(sel, tl.where(inner, mass, -1.0), 0.0), axis=0)
    return tau, scale, norm_sum


@triton.jit
def _block_verify_bonus(p2, q2, kept, tau, scale, norm_sum, ids_row, u_final, NUM_SLOTS: tl.constexpr,
                        SLOTS_BLOCK: tl.constexpr):
    """The bonus token: p of the last row if every draft is accepted, else the residual max(r_tau * p - q, 0) of row
    tau, sampled with the final coin over the support walked in token-id order, as the dense kernel scans the
    vocabulary. ``ids_row`` is row tau's support ids."""
    rows = tl.arange(0, SLOTS_BLOCK)
    at = rows[:, None] == tau
    p_row = tl.sum(tl.where(at, p2, 0.0), axis=0)
    q_row = tl.sum(tl.where(at, q2, 0.0), axis=0)
    if tau == NUM_SLOTS - 1:
        val = p_row
    else:
        diff = scale * p_row - q_row
        val = tl.where(diff > 0.0, diff, 0.0)
    val = tl.where(kept, val, 0.0)
    if norm_sum < 0.0:
        norm_sum = tl.sum(val, axis=0)
    # A degenerate residual falls back to p, as the chain's sparse accept does.
    if norm_sum <= 0.0:
        val = tl.where(kept, p_row, 0.0)
        norm_sum = tl.sum(val, axis=0)
    # val >= +0, so its bits stay in the low half
    sid = tl.where(kept, ids_row, 2147483647).to(tl.int64)
    keys = tl.sort((sid << 32) | val.to(tl.int32, bitcast=True).to(tl.int64))
    sorted_ids = (keys >> 32).to(tl.int32)
    sorted_val = (keys & 0xFFFFFFFF).to(tl.int32).to(tl.float32, bitcast=True)
    cdf = tl.cumsum(sorted_val, axis=0)
    target_u = u_final * norm_sum
    final_token = tl.min(tl.where(cdf > target_u, sorted_ids, 2147483647), axis=0)
    if final_token == 2147483647:
        final_token = tl.max(tl.where(sorted_val > 0.0, sorted_ids, -1), axis=0)
    return final_token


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
    BLOCK_VERIFICATION: tl.constexpr = False,  # passed only when on: the off kernel is the served one
    SLOTS_BLOCK: tl.constexpr = 8,  # next_power_of_2(NUM_SLOTS), block verification only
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

    if BLOCK_VERIFICATION:
        # every verify row's terms (the row-parallel work of the one-launch commit), then the accept and the bonus
        lanes = tl.arange(0, SLOTS_BLOCK)
        p2 = tl.zeros((SLOTS_BLOCK, K_BLOCK), dtype=tl.float32)
        q2 = tl.zeros((SLOTS_BLOCK, K_BLOCK), dtype=tl.float32)
        p_d = tl.zeros((SLOTS_BLOCK,), dtype=tl.float32)
        q_d = tl.zeros((SLOTS_BLOCK,), dtype=tl.float32)
        for srow in tl.static_range(0, NUM_SLOTS):
            row = pid * NUM_SLOTS + srow
            ids = tl.load(sup_ids_ptr + row * K_BLOCK + offs)
            p_val = _support_probs(sup_vals_ptr, row, offs, kept, temperature, K_BLOCK)
            p2 = tl.where((lanes == srow)[:, None], p_val[None, :], p2)
            if srow < NUM_SLOTS - 1:
                draft_token = tl.load(candidates_ptr + pid * cand_stride + (srow + 1)).to(tl.int32)
                qi = tl.load(
                    q_ids_ptr + pid * q_ids_stride_b + srow * q_ids_stride_s + ks,
                    mask=ks_mask,
                    other=-1,
                ).to(tl.int32)
                qv = tl.load(
                    q_vals_ptr + pid * q_vals_stride_b + srow * q_vals_stride_s + ks,
                    mask=ks_mask,
                    other=0.0,
                ).to(tl.float32)
                pd_s, qd_s, q_sup = _block_row_terms(ids, p_val, kept, draft_token, qi, qv)
                q2 = tl.where((lanes == srow)[:, None], q_sup[None, :], q2)
                p_d = tl.where(lanes == srow, pd_s, p_d)
                q_d = tl.where(lanes == srow, qd_s, q_d)
        coins = tl.load(uni_ptr + pid * uni_stride + (lanes - 1), mask=(lanes >= 1) & (lanes < NUM_SLOTS), other=1.0)
        tau, scale, norm_sum = _block_verify_select(p2, q2, p_d, q_d, kept, coins, NUM_SLOTS, SLOTS_BLOCK)
        ids_row = tl.load(sup_ids_ptr + (pid * NUM_SLOTS + tau) * K_BLOCK + offs)
        final_token = _block_verify_bonus(
            p2, q2, kept, tau, scale, norm_sum, ids_row, tl.load(uni_final_ptr + pid), NUM_SLOTS, SLOTS_BLOCK
        )
        tl.store(correct_len_ptr + pid, tau.to(tl.int32))
        tl.store(bonus_ptr + pid, final_token.to(tl.int64))
    else:
        num_correct = 0
        cur_row = 0
        step = 1
        go = 1
        while (step < NUM_SLOTS) and (go == 1):
            draft_token = tl.load(candidates_ptr + pid * cand_stride + step).to(tl.int32)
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
            # q at each support id: the selector's candidate ids are distinct per
            # row, so the matching entry is the scattered dense q.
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
            match = ids[:, None] == qi[None, :]
            q_sup = tl.sum(tl.where(match, qv[None, :], 0.0), axis=1)
            q_sup = tl.where((q_sup >= 0.0) & (q_sup <= 1.0), q_sup, 0.0)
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
        and cpt <= _PACK_HIP_MAX_CPT
        # At least w lanes own a column: the kernel's threshold comes from the lane maxima.
        and triton.cdiv(n_cols, cpt) >= w
    )
    return cpt if fits else 0


def _pack_hip():
    """The built HipKernel, or None (other arch, build failure, or first use under graph capture)."""
    global _pack_hip_kernel
    if _pack_hip_kernel is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        from sglang.kernels.arch import current_arch
        from sglang.kernels.jit.utils.hipcc import HipKernel, build_hip_module

        arch = current_arch().hip.gcn_arch
        if arch not in _PACK_HIP_ARCHS:
            _pack_hip_kernel = False
            logger.warning(
                "DFLASH sparse pack HIP kernel disabled: %s is not wave32 gfx1250", arch
            )
            return None
        try:
            mod = build_hip_module(_PACK_HIP_SRC, "sglang_dflash_sparse_pack_", arch)
            _pack_hip_kernel = HipKernel(mod, "dflash_sparse_pack_topk")
        except (OSError, subprocess.CalledProcessError, RuntimeError) as e:
            _pack_hip_kernel = False
            detail = e.stderr if isinstance(e, subprocess.CalledProcessError) else e
            logger.warning("DFLASH sparse pack HIP kernel disabled: %s", detail)
            return None
        logger.info(
            "DFLASH sparse pack: HIP top-k kernel built for %s (one launch per verify step)",
            arch,
        )
    return _pack_hip_kernel or None


def pack_shard_topk(
    logits_shard: torch.Tensor, *, max_top_k: int, col_offset: int
) -> torch.Tensor:
    """``[rows, 2W]`` int32 of the top ``shard_topk_width(max_top_k)`` raw logits of
    a contiguous fp32 vocab shard: their float bits, then their global ids."""
    assert logits_shard.dtype == torch.float32 and logits_shard.is_contiguous()
    rows, n_cols = logits_shard.shape
    w = shard_topk_width(max_top_k)
    out = torch.empty((rows, 2 * w), dtype=torch.int32, device=logits_shard.device)
    cpt = _pack_hip_cpt(logits_shard, w) if _SPARSE_PACK_HIP else 0
    kernel = _pack_hip() if cpt else None
    if kernel is not None:
        args = _PackHipArgs(
            logits_shard.data_ptr(),
            out.data_ptr(),
            n_cols,
            logits_shard.stride(0),
            col_offset,
            w,
            cpt,
            0,
        )
        kernel.launch(
            rows,
            args,
            torch.cuda.current_stream(logits_shard.device).cuda_stream,
            block=_PACK_HIP_THREADS,
        )
        return out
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
    """Chain rejection sample on the support: ``(correct_len int32 [bs], bonus int64 [bs])``. With
    ``block_verification``, the dense block-verification rule on the support (same draws, same outputs)."""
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
        **(
            {"BLOCK_VERIFICATION": True, "SLOTS_BLOCK": triton.next_power_of_2(num_slots)}
            if block_verification
            else {}
        ),
    )
    return correct_len, bonus
