"""R6K PA1: the DFLASH sparse sampled accept and its commit in one launch (SGLANG_MUSE_R6K_PA1).

The served chain after the support all-gather is five launches: ``_merge_support_kernel`` (one program a verify
row), ``_sparse_chain_accept_kernel`` (one program a request, a serial walk over the rows), ``torch.zeros_like``
(the cutoff trims), ``dflash_commit_block`` and, with the FutureMap's adopted relay buffers, the publish scatter.
Here one program a verify row merges its row (``_merge_support_kernel``'s code), then runs the accept kernel's work
for that row: the accept bit of the step that reads it, and the final sample the chain draws if it stops there. It
stores both device-scope, waits for its stores and takes a ticket; the request's last program to arrive takes the
first rejecting row (the serial walk's stop) and its sample, then the commit and the relay scatters
(``dflash_verify_commit``'s rule), and resets the ticket. No program waits on another: there is no poll.

Every output is bitwise the chain's: the merge is a total-order sort (ids break ties) plus the same elementwise
softcap, and each row's accept work is the reference kernel's arithmetic on that row at the same ``num_warps``, so
its fp32 sums keep their reduction shapes. The serial walk reads row s only after accepting rows 0..s-1, so its
result is the first reject's: the same values, computed for every row in parallel.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
from triton.language.random import philox_impl

from sglang.kernels.ops.speculative.dflash_sparse_verify import (
    _block_row_terms,
    _block_verify_bonus,
    _block_verify_select,
)

# _merge_support_kernel and _sparse_chain_accept_kernel launch with Triton's default.
_NUM_WARPS = 4

# The in-kernel draw's scalar args carry bit 62, so they are int64 at every value and a new step never recompiles.
_RNG_BIAS = 1 << 62
# torch's grid-stride distribution kernel: one block of 256 threads, curand_uniform4 per thread, for numel <= 256.
_TORCH_DIST_BLOCK = 256


@triton.jit
def _torch_uniform(seed_lo_b, seed_hi_b, off4_b, idx):
    """torch.Tensor.uniform_(0, 1) of element ``idx`` of a contiguous CUDA/HIP fp32 tensor of at most 256 elements,
    drawn at the default generator's (seed, offset = 4 * off4): curand_init(seed, subsequence=idx, offset), the x lane
    of curand_uniform4 (rocrand: 2^-32 + v * 2^-32), then torch's reversal of 1.0 to 0.0."""
    m32 = 0xFFFFFFFF
    k0 = (seed_lo_b & m32).to(tl.uint32)
    k1 = (seed_hi_b & m32).to(tl.uint32)
    off4 = off4_b & 0x3FFFFFFFFFFFFFFF  # drops _RNG_BIAS (bit 62)
    zero = idx.to(tl.uint32) * 0
    c0 = zero + (off4 & m32).to(tl.uint32)
    c1 = zero + ((off4 >> 32) & m32).to(tl.uint32)
    r0, _, _, _ = philox_impl(c0, c1, idx.to(tl.uint32), zero, k0, k1, 10)
    u = r0.to(tl.float32) * 2.3283064365386963e-10 + 2.3283064365386963e-10
    return tl.where(u == 1.0, 0.0, u)


@triton.jit(do_not_specialize=["seed_lo_b", "seed_hi_b", "off4_b"])
def _torch_uniform_fill_kernel(out_ptr, n, seed_lo_b, seed_hi_b, off4_b, BLOCK: tl.constexpr):
    j = tl.arange(0, BLOCK)
    tl.store(out_ptr + j, _torch_uniform(seed_lo_b, seed_hi_b, off4_b, j), mask=j < n)


def torch_uniform_draw(numel: int, device: torch.device) -> Optional[Tuple[int, int, int]]:
    """Advance ``device``'s default generator exactly as ``uniform_`` on a contiguous ``numel``-element fp32 tensor there
    would, and return that draw's args for ``_torch_uniform`` (None where this form does not hold: more than 256
    elements, another current device, or a stream capture, whose draws the graph's own offsets serve)."""
    if numel > _TORCH_DIST_BLOCK or device.type != "cuda" or torch.cuda.is_current_stream_capturing():
        return None
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index != torch.cuda.current_device():
        return None
    gen = torch.cuda.default_generators[index]
    seed = gen.initial_seed()
    offset = gen.get_offset()
    # calc_execution_policy: one block, one curand_uniform4 per thread -> the philox offset advances by 4.
    gen.set_offset(offset + 4)
    return (seed & 0xFFFFFFFF) | _RNG_BIAS, (seed >> 32) | _RNG_BIAS, (offset // 4) | _RNG_BIAS


def torch_uniform_fill(out: torch.Tensor, draw: Tuple[int, int, int]) -> None:
    """``out`` (contiguous fp32, at most 256 elements) := the values ``uniform_`` drew at ``draw`` (gate / tests)."""
    n = out.numel()
    _torch_uniform_fill_kernel[(1,)](out, n, *draw, BLOCK=triton.next_power_of_2(max(n, 16)), num_warps=1)


@triton.jit
def _support_probs_dev(
    sup_vals_ptr,
    row,
    offs,
    kept,
    temperature,
    K_BLOCK: tl.constexpr,
):
    # dflash_sparse_verify._support_probs with a device-scope load (a sibling program stored the row).
    z = tl.load(sup_vals_ptr + row * K_BLOCK + offs, cache_modifier=".cg")
    z = z / temperature
    z = tl.where(kept, z, float("-inf"))
    e = tl.where(kept, tl.exp(z - tl.max(z, axis=0)), 0.0)
    return e / tl.sum(e, axis=0)


@triton.jit(do_not_specialize=["rng_seed_lo", "rng_seed_hi", "rng_off4"])
def _sparse_commit_kernel(
    gathered_ptr,  # [WORLD, num_rows, 2W] int32 (the pack's all-gather, rank-major)
    sup_vals_ptr,  # [num_rows, K_BLOCK] fp32 out
    sup_ids_ptr,  # [num_rows, K_BLOCK] int32 out
    temps_ptr,  # [bs, 1] fp32
    temps_stride,
    top_ks_ptr,  # [bs] int
    candidates_ptr,  # [bs, NUM_SLOTS] int64
    cand_stride,
    q_ids_ptr,  # [bs, NUM_SLOTS - 1, KS] int64
    q_ids_stride_b,
    q_ids_stride_s,
    q_vals_ptr,  # [bs, NUM_SLOTS - 1, KS] fp32
    q_vals_stride_b,
    q_vals_stride_s,
    uni_ptr,  # [bs, NUM_SLOTS - 1] fp32
    uni_stride,
    uni_final_ptr,  # [bs] fp32
    correct_len_ptr,  # [bs] int32 out
    bonus_ptr,  # [bs] int64 out
    cap_trim_ptr,  # [bs] int32 out (zeros)
    prefix_lens_ptr,  # [bs]
    prefix_lens_stride,
    out_tokens_ptr,  # [bs, NUM_SLOTS] int64 out
    out_tokens_row_stride,
    accept_lens_ptr,  # [bs] int32 out
    accept_lens_stride,
    new_seq_lens_ptr,  # [bs] int64 out
    new_seq_lens_stride,
    future_indices_ptr,  # [bs] (HAS_RELAY)
    relay_seq_lens_ptr,  # [req_pool] int64 (HAS_RELAY)
    relay_tokens_ptr,  # [req_pool] int64 (HAS_RELAY)
    ticket_ptr,  # [>= bs] int32, zero at rest
    accept_bits_ptr,  # [num_rows] int32 scratch: row s's accept bit (step s + 1)
    stop_bonus_ptr,  # [num_rows] int64 scratch: the final token if the chain stops at row s
    num_rows,
    softcap,
    max_top_k,
    vocab_size,
    pool_ptr,  # [2 * NUM_SLOTS - 1] fp32 out (RNG_IN): the draft block's coins, then the accept's
    rng_seed_lo,
    rng_seed_hi,
    rng_off4,
    W: tl.constexpr,
    WORLD: tl.constexpr,
    N_BLOCK: tl.constexpr,  # next_power_of_2(WORLD * W)
    K_BLOCK: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
    BLOCK: tl.constexpr,  # next_power_of_2(NUM_SLOTS)
    KS: tl.constexpr,
    KS_BLOCK: tl.constexpr,
    HAS_RELAY: tl.constexpr,
    RNG_IN: tl.constexpr,  # one request: the pool's uniform_ drawn here (torch's philox), not loaded
    HOIST: tl.constexpr = False,
    BLOCK_VERIFICATION: tl.constexpr = False,  # passed only when on: the off kernel is the served one
):
    mrow = tl.program_id(0).to(tl.int64)
    if HOIST:
        # (SGLANG_MUSE_VFOLD & 8) every input the accept and the commit read, loaded before the merge: none is written by
        # this launch, so their round trips overlap the merge's instead of following its barrier (the same values)
        h_pid = mrow // NUM_SLOTS
        h_s = mrow - h_pid * NUM_SLOTS
        h_live = h_s < NUM_SLOTS - 1
        h_ks = tl.arange(0, KS_BLOCK)
        h_cols = tl.arange(0, BLOCK)
        h_temp = tl.load(temps_ptr + h_pid * temps_stride)
        h_topk = tl.load(top_ks_ptr + h_pid)
        h_draft = tl.load(candidates_ptr + h_pid * cand_stride + (h_s + 1), mask=h_live, other=0)
        h_qi = tl.load(q_ids_ptr + h_pid * q_ids_stride_b + h_s * q_ids_stride_s + h_ks, mask=(h_ks < KS) & h_live, other=-1)
        h_qv = tl.load(q_vals_ptr + h_pid * q_vals_stride_b + h_s * q_vals_stride_s + h_ks, mask=(h_ks < KS) & h_live, other=0.0)
        if not RNG_IN:
            h_coin = tl.load(uni_ptr + h_pid * uni_stride + h_s, mask=h_live, other=0.0)
            h_ufin = tl.load(uni_final_ptr + h_pid)
        h_prefix = tl.load(prefix_lens_ptr + h_pid * prefix_lens_stride)
        h_drafts = tl.load(candidates_ptr + h_pid * cand_stride + (h_cols + 1), mask=h_cols < NUM_SLOTS - 1, other=0)
        if HAS_RELAY:
            h_req = tl.load(future_indices_ptr + h_pid)
    # ---- _merge_support_kernel at this program's verify row
    moffs = tl.arange(0, N_BLOCK)
    valid = moffs < WORLD * W
    r = (moffs // W).to(tl.int64)
    c = (moffs % W).to(tl.int64)
    mbase = gathered_ptr + (r * num_rows + mrow) * (2 * W)
    bits = tl.load(mbase + c, mask=valid, other=0)
    mids = tl.load(mbase + W + c, mask=valid, other=0)
    x = bits.to(tl.float32, bitcast=True)
    x = x / softcap
    x = libdevice.tanh(x)
    x = x * softcap
    x = tl.where(valid, x, float("-inf"))
    mids = tl.where(valid, mids, 0x7FFFFFFF)
    xb = x.to(tl.int32, bitcast=True)
    ordered = tl.where(xb >= 0, xb, xb ^ 0x7FFFFFFF)
    key = (ordered.to(tl.int64) << 32) | (0x7FFFFFFF - mids).to(tl.int64)
    key = tl.sort(key, descending=True)
    out_ids = (0x7FFFFFFF - (key & 0xFFFFFFFF)).to(tl.int32)
    hi = (key >> 32).to(tl.int32)
    out_bits = tl.where(hi >= 0, hi, hi ^ 0x7FFFFFFF)
    out_vals = out_bits.to(tl.float32, bitcast=True)
    keep = moffs < K_BLOCK
    # Device-scope stores: the request's last program, maybe on another XCD, reads them.
    tl.store(sup_vals_ptr + mrow * K_BLOCK + moffs, out_vals, mask=keep, cache_modifier=".cg")
    tl.store(sup_ids_ptr + mrow * K_BLOCK + moffs, out_ids, mask=keep, cache_modifier=".cg")

    # Own stores before own loads (the accept's [K_BLOCK] layout is not the merge's): s_wait_storecnt 0 + barrier.
    tl.debug_barrier()
    pid = mrow // NUM_SLOTS
    s = mrow - pid * NUM_SLOTS

    # ---- _sparse_chain_accept_kernel's work at cur_row = s, for every row at once: the step that reads row s
    # (its accept bit) and the final sample if the chain stops at row s; each value is the reference's arithmetic.
    offs = tl.arange(0, K_BLOCK)
    ks = tl.arange(0, KS_BLOCK)
    ks_mask = ks < KS
    if RNG_IN:
        # the pool's uniform_ (draw_with_accept): element j of [2 * NUM_SLOTS - 1]; the accept's coins sit at
        # NUM_SLOTS - 1 + s, its final draw last. Each pick is one nonzero lane plus zeros: exact.
        pj = tl.arange(0, 2 * BLOCK)
        pool_u = _torch_uniform(rng_seed_lo, rng_seed_hi, rng_off4, pj)
        if mrow == 0:
            tl.store(pool_ptr + pj, pool_u, mask=pj < 2 * NUM_SLOTS - 1)
        coin_rng = tl.sum(tl.where(pj == NUM_SLOTS - 1 + s, pool_u, 0.0), axis=0)
        final_rng = tl.sum(tl.where(pj == 2 * NUM_SLOTS - 2, pool_u, 0.0), axis=0)
    if HOIST:
        temperature = h_temp.to(tl.float32)
        top_k = h_topk.to(tl.int32)
    else:
        temperature = tl.load(temps_ptr + pid * temps_stride).to(tl.float32)
        top_k = tl.load(top_ks_ptr + pid).to(tl.int32)
    top_k = tl.minimum(tl.maximum(top_k, 1), vocab_size)
    top_k = tl.minimum(top_k, max_top_k)
    kept = offs < top_k
    if BLOCK_VERIFICATION:
        # this row's block-verification terms (the chain accept's per-row arithmetic), stored device-scope in the
        # accept scratch, one row of [p (K_BLOCK) | q at the support ids (K_BLOCK) | p, q at the draft] as fp32 bits;
        # the request's last program runs the accept on them (below)
        ids = tl.load(sup_ids_ptr + mrow * K_BLOCK + offs, cache_modifier=".cg")
        p_val = _support_probs_dev(sup_vals_ptr, mrow, offs, kept, temperature, K_BLOCK)
        b_row = accept_bits_ptr + mrow * (2 * K_BLOCK + 2)
        tl.store(b_row + offs, p_val.to(tl.int32, bitcast=True), cache_modifier=".cg")
        if s < NUM_SLOTS - 1:
            if HOIST:
                draft_token = h_draft.to(tl.int32)
                qi = h_qi.to(tl.int32)
                qv = h_qv.to(tl.float32)
            else:
                draft_token = tl.load(candidates_ptr + pid * cand_stride + (s + 1)).to(tl.int32)
                qi = tl.load(
                    q_ids_ptr + pid * q_ids_stride_b + s * q_ids_stride_s + ks,
                    mask=ks_mask,
                    other=-1,
                ).to(tl.int32)
                qv = tl.load(
                    q_vals_ptr + pid * q_vals_stride_b + s * q_vals_stride_s + ks,
                    mask=ks_mask,
                    other=0.0,
                ).to(tl.float32)
            p_d, q_d, q_sup = _block_row_terms(ids, p_val, kept, draft_token, qi, qv)
        else:
            p_d = tl.full((), 0.0, tl.float32)
            q_d = tl.full((), 0.0, tl.float32)
            q_sup = tl.zeros((K_BLOCK,), dtype=tl.float32)
        tl.store(b_row + K_BLOCK + offs, q_sup.to(tl.int32, bitcast=True), cache_modifier=".cg")
        tl.store(b_row + 2 * K_BLOCK, p_d.to(tl.int32, bitcast=True), cache_modifier=".cg")
        tl.store(b_row + 2 * K_BLOCK + 1, q_d.to(tl.int32, bitcast=True), cache_modifier=".cg")
    else:
        ids = tl.load(sup_ids_ptr + mrow * K_BLOCK + offs, cache_modifier=".cg")
        p_val = _support_probs_dev(sup_vals_ptr, mrow, offs, kept, temperature, K_BLOCK)
        accept = tl.full((), 0, tl.int32)
        if s < NUM_SLOTS - 1:
            # the walk's step s + 1 (cur_row = s): accept iff q is a probability and coin * q < p
            if HOIST:
                draft_token = h_draft.to(tl.int32)
            else:
                draft_token = tl.load(candidates_ptr + pid * cand_stride + (s + 1)).to(tl.int32)
            p = tl.sum(tl.where(kept & (ids == draft_token), p_val, 0.0), axis=0)
            if HOIST:
                qi = h_qi.to(tl.int32)
                qv = h_qv.to(tl.float32)
            else:
                qi = tl.load(
                    q_ids_ptr + pid * q_ids_stride_b + s * q_ids_stride_s + ks,
                    mask=ks_mask,
                    other=-1,
                ).to(tl.int32)
                qv = tl.load(
                    q_vals_ptr + pid * q_vals_stride_b + s * q_vals_stride_s + ks,
                    mask=ks_mask,
                    other=0.0,
                ).to(tl.float32)
            q = tl.sum(tl.where(qi == draft_token, qv, 0.0), axis=0)
            if RNG_IN:
                coin = coin_rng
            elif HOIST:
                coin = h_coin
            else:
                coin = tl.load(uni_ptr + pid * uni_stride + s)
            q_is_prob = (q > 0.0) & (q <= 1.0)
            accept = (q_is_prob & (coin * q < p)).to(tl.int32)
            # the walk stopped here (go == 0): the residual of p and the selector's q at row s
            match = ids[:, None] == qi[None, :]
            q_sup = tl.sum(tl.where(match, qv[None, :], 0.0), axis=1)
            q_sup = tl.where((q_sup >= 0.0) & (q_sup <= 1.0), q_sup, 0.0)
            diff = p_val - q_sup
            val = tl.where(diff > 0.0, diff, 0.0)
        else:
            # every draft accepted (go == 1): p of the last row
            val = p_val
        val = tl.where(kept, val, 0.0)
        norm_sum = tl.sum(val, axis=0)
        if norm_sum <= 0.0:
            val = tl.where(kept, p_val, 0.0)
            norm_sum = tl.sum(val, axis=0)
        sid = tl.where(kept, ids, 2147483647).to(tl.int64)
        keys = tl.sort((sid << 32) | val.to(tl.int32, bitcast=True).to(tl.int64))
        sorted_ids = (keys >> 32).to(tl.int32)
        sorted_val = (keys & 0xFFFFFFFF).to(tl.int32).to(tl.float32, bitcast=True)
        cdf = tl.cumsum(sorted_val, axis=0)
        if RNG_IN:
            target_u = final_rng * norm_sum
        elif HOIST:
            target_u = h_ufin * norm_sum
        else:
            target_u = tl.load(uni_final_ptr + pid) * norm_sum
        final_token = tl.min(tl.where(cdf > target_u, sorted_ids, 2147483647), axis=0)
        if final_token == 2147483647:
            final_token = tl.max(tl.where(sorted_val > 0.0, sorted_ids, -1), axis=0)
        # Device-scope stores: the request's last program, maybe on another XCD, reads them.
        tl.store(stop_bonus_ptr + mrow, final_token.to(tl.int64), cache_modifier=".cg")
        tl.store(accept_bits_ptr + mrow, accept, cache_modifier=".cg")

    # The barrier waits for this program's stores before the ticket's atomic is issued.
    tl.debug_barrier()
    arrived = tl.atomic_add(ticket_ptr + pid, 1, sem="relaxed")
    if arrived == NUM_SLOTS - 1:
        cols = tl.arange(0, BLOCK)
        if BLOCK_VERIFICATION:
            # every row's terms are stored: block verification over the request's rows (dflash_sparse_verify's
            # _block_verify_select / _block_verify_bonus, the chain kernel's arithmetic)
            b_base = accept_bits_ptr + (pid * NUM_SLOTS) * (2 * K_BLOCK + 2)
            b_live = cols < NUM_SLOTS
            b_off = cols[:, None] * (2 * K_BLOCK + 2) + offs[None, :]
            p2 = tl.load(b_base + b_off, mask=b_live[:, None], other=0, cache_modifier=".cg").to(tl.float32, bitcast=True)
            q2 = tl.load(b_base + K_BLOCK + b_off, mask=b_live[:, None], other=0, cache_modifier=".cg").to(
                tl.float32, bitcast=True
            )
            b_pd = tl.load(
                b_base + cols * (2 * K_BLOCK + 2) + 2 * K_BLOCK, mask=b_live, other=0, cache_modifier=".cg"
            ).to(tl.float32, bitcast=True)
            b_qd = tl.load(
                b_base + cols * (2 * K_BLOCK + 2) + 2 * K_BLOCK + 1, mask=b_live, other=0, cache_modifier=".cg"
            ).to(tl.float32, bitcast=True)
            if RNG_IN:
                # prefix i's coin is the accept's coin i - 1: pool element NUM_SLOTS - 2 + i (lane 0 unused)
                b_coins = tl.sum(
                    tl.where((pj[None, :] == NUM_SLOTS - 2 + cols[:, None]) & (cols[:, None] >= 1), pool_u[None, :], 0.0),
                    axis=1,
                )
                b_final = final_rng
            else:
                b_coins = tl.load(
                    uni_ptr + pid * uni_stride + (cols - 1), mask=(cols >= 1) & (cols < NUM_SLOTS), other=1.0
                )
                if HOIST:
                    b_final = h_ufin
                else:
                    b_final = tl.load(uni_final_ptr + pid)
            num_correct, b_scale, b_norm = _block_verify_select(p2, q2, b_pd, b_qd, kept, b_coins, NUM_SLOTS, BLOCK)
            b_ids = tl.load(sup_ids_ptr + (pid * NUM_SLOTS + num_correct) * K_BLOCK + offs, cache_modifier=".cg")
            bonus_token = _block_verify_bonus(
                p2, q2, kept, num_correct, b_scale, b_norm, b_ids, b_final, NUM_SLOTS, BLOCK
            ).to(tl.int64)
        else:
            # the walk's stop: the first rejecting row among 0..NUM_SLOTS - 2, else every draft accepted
            acc_bits = tl.load(
                accept_bits_ptr + pid * NUM_SLOTS + cols,
                mask=cols < NUM_SLOTS - 1,
                other=0,
                cache_modifier=".cg",
            )
            num_correct = tl.min(tl.where((acc_bits == 0) & (cols < NUM_SLOTS - 1), cols, NUM_SLOTS - 1), axis=0)
            bonus_token = tl.load(stop_bonus_ptr + pid * NUM_SLOTS + num_correct, cache_modifier=".cg")
        tl.store(correct_len_ptr + pid, num_correct.to(tl.int32))
        tl.store(bonus_ptr + pid, bonus_token)

        # ---- torch.zeros_like(num_correct_drafts): the sparse accept trims nothing
        tl.store(cap_trim_ptr + pid, tl.full((), 0, tl.int32))

        # ---- _dflash_commit_block_kernel for request pid
        num_accept = num_correct.to(tl.int32) + 1
        if HOIST:
            prefix_len = h_prefix
        else:
            prefix_len = tl.load(prefix_lens_ptr + pid * prefix_lens_stride)
        new_seq_len = prefix_len + num_accept
        tl.store(accept_lens_ptr + pid * accept_lens_stride, num_accept)
        tl.store(new_seq_lens_ptr + pid * new_seq_lens_stride, new_seq_len)
        if HOIST:
            drafts = h_drafts.to(tl.int64)
        else:
            drafts = tl.load(
                candidates_ptr + pid * cand_stride + (cols + 1),
                mask=cols < NUM_SLOTS - 1,
                other=0,
            ).to(tl.int64)
        tl.store(
            out_tokens_ptr + pid * out_tokens_row_stride + cols,
            tl.where(cols == num_correct, bonus_token, drafts),
            mask=cols < NUM_SLOTS,
        )

        if HAS_RELAY:
            # FutureMap.publish / stash into the adopted relay buffers (dflash_verify_commit's scatters).
            if HOIST:
                req = h_req.to(tl.int64)
            else:
                req = tl.load(future_indices_ptr + pid).to(tl.int64)
            tl.store(relay_seq_lens_ptr + req, new_seq_len.to(tl.int64))
            tl.store(relay_tokens_ptr + req, bonus_token)

        # Every sibling took its ticket before this program's: the next launch starts from zero.
        tl.store(ticket_ptr + pid, 0)


class SparseCommitState:
    """Per-request tickets (int32, zero at rest), grown on demand; one per worker / stream."""

    def __init__(self, device, capacity: int = 16) -> None:
        self.device = device
        self.tickets = torch.zeros((capacity,), dtype=torch.int32, device=device)

    def tickets_for(self, bs: int) -> torch.Tensor:
        if self.tickets.numel() < bs:
            self.tickets = torch.zeros(
                (max(bs, 2 * self.tickets.numel()),), dtype=torch.int32, device=self.device
            )
        return self.tickets


def sparse_commit_applies(
    *,
    gathered: torch.Tensor,
    world: int,
    max_top_k: int,
    candidates: torch.Tensor,
    q_ids: torch.Tensor,
    q_vals: torch.Tensor,
    vocab_size: int,
) -> bool:
    """The layouts the launch takes (the commit buffers are the worker's own int64 row-major ones)."""
    if gathered.dtype != torch.int32 or not gathered.is_contiguous() or gathered.dim() != 2:
        return False
    bs, num_slots = candidates.shape
    num_rows = bs * num_slots
    if bs == 0 or gathered.shape[0] != world * num_rows or gathered.shape[1] % 2:
        return False
    w = gathered.shape[1] // 2
    k_block = max(16, triton.next_power_of_2(max_top_k))
    return (
        world * w >= k_block
        and candidates.dtype == torch.int64
        and candidates.stride(1) == 1
        and q_ids.dtype == torch.int64
        and q_vals.dtype == torch.float32
        and q_ids.stride(-1) == 1
        and q_vals.stride(-1) == 1
        and vocab_size < 2**31 - 1
    )


def sparse_commit(
    *,
    gathered: torch.Tensor,
    world: int,
    softcap: float,
    max_top_k: int,
    candidates: torch.Tensor,
    q_ids: torch.Tensor,
    q_vals: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    vocab_size: int,
    uniform_samples: torch.Tensor,
    uniform_samples_final: torch.Tensor,
    prefix_lens: torch.Tensor,
    out_tokens: torch.Tensor,
    accept_lens_out: torch.Tensor,
    new_seq_lens_out: torch.Tensor,
    state: SparseCommitState,
    future_indices: Optional[torch.Tensor] = None,
    relay_seq_lens: Optional[torch.Tensor] = None,
    relay_tokens: Optional[torch.Tensor] = None,
    rng_pool: Optional[torch.Tensor] = None,
    rng_draw: Optional[Tuple[int, int, int]] = None,
    hoist: bool = False,
    block_verification: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``merge_shard_topk`` -> ``sparse_chain_speculative_sampling`` -> ``zeros_like`` -> ``dflash_commit_block``
    (-> the relay scatters ``relay_seq_lens[future_indices] = new_seq_lens``, ``relay_tokens[future_indices] =
    bonus``) in one launch, bit for bit. ``gathered`` [world * bs * block, 2W] int32 is the pack's rank-major
    all-gather. Returns ``(sup_vals, sup_ids, correct_len int32, bonus int64, cap_trim int32)``; the commit outputs
    go to ``out_tokens`` / ``accept_lens_out`` / ``new_seq_lens_out``. With ``rng_pool`` (one request, contiguous fp32
    [2 * block - 1]) and ``rng_draw`` (``torch_uniform_draw``'s args), the launch also makes ``rng_pool.uniform_()``'s
    values at that draw, stores them there, and takes its coins from them (``uniform_samples*`` are not read).
    ``block_verification``: the accept is ``sparse_chain_speculative_sampling``'s block verification (the request's last
    program runs it on the stored support; the rows only merge), same draws, same outputs."""
    bs, num_slots = candidates.shape
    rng_in = rng_draw is not None
    if rng_in:
        assert bs == 1 and rng_pool is not None and rng_pool.dtype == torch.float32 and rng_pool.is_contiguous()
        assert rng_pool.numel() == 2 * num_slots - 1
    num_rows = bs * num_slots
    w = gathered.shape[1] // 2
    k_block = max(16, triton.next_power_of_2(max_top_k))
    ks = q_ids.shape[-1]
    device = candidates.device
    sup_vals = torch.empty((num_rows, k_block), dtype=torch.float32, device=device)
    sup_ids = torch.empty((num_rows, k_block), dtype=torch.int32, device=device)
    correct_len = torch.empty((bs,), dtype=torch.int32, device=device)
    bonus = torch.empty((bs,), dtype=torch.int64, device=device)
    cap_trim = torch.empty((bs,), dtype=torch.int32, device=device)
    temps = temperatures.reshape(bs, -1)
    has_relay = relay_seq_lens is not None
    _sparse_commit_kernel[(num_rows,)](
        gathered,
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
        cap_trim,
        prefix_lens,
        prefix_lens.stride(0),
        out_tokens,
        out_tokens.stride(0),
        accept_lens_out,
        accept_lens_out.stride(0),
        new_seq_lens_out,
        new_seq_lens_out.stride(0),
        future_indices if has_relay else prefix_lens,
        relay_seq_lens if has_relay else new_seq_lens_out,
        relay_tokens if has_relay else bonus,
        state.tickets_for(bs),
        # (block verification: each row's terms, [p | q at the support ids | p, q at the draft] as fp32 bits)
        torch.empty((num_rows * (2 * k_block + 2) if block_verification else num_rows,), dtype=torch.int32, device=device),
        torch.empty((num_rows,), dtype=torch.int64, device=device),
        num_rows,
        softcap,
        max_top_k,
        vocab_size,
        rng_pool if rng_in else uniform_samples,
        *(rng_draw if rng_in else (_RNG_BIAS, _RNG_BIAS, _RNG_BIAS)),
        W=w,
        WORLD=world,
        N_BLOCK=triton.next_power_of_2(world * w),
        K_BLOCK=k_block,
        NUM_SLOTS=num_slots,
        BLOCK=triton.next_power_of_2(num_slots),
        KS=ks,
        KS_BLOCK=triton.next_power_of_2(ks),
        HAS_RELAY=has_relay,
        RNG_IN=rng_in,
        num_warps=_NUM_WARPS,
        **({"HOIST": True} if hoist else {}),
        **({"BLOCK_VERIFICATION": True} if block_verification else {}),
    )
    return sup_vals, sup_ids, correct_len, bonus, cap_trim
