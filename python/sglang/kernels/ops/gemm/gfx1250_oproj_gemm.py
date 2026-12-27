# SPDX-License-Identifier: Apache-2.0
"""Small-M BF16 GEMM for the Muse attention output projection on gfx1250 (o_proj, TP4 shard: N 8192, K 2048).

``y[M, N] = a[M, K] @ w[N, K]^T`` with FP32 accumulation and BF16 output, for 1..64 rows. A gluon kernel streams
each CTA's weight slab with TDM into LDS (by default every K tile of the slab is in flight before the first WMMA)
and accumulates with ``wmma`` 16x16x32 in K order.

K split along heads. ``K_SLICE`` (a multiple of 256 = 4 heads of 64) gives each CTA a contiguous head range; with
``KSPLIT = K / K_SLICE > 1`` every CTA stores an FP32 partial and the last CTA of an output tile (atomic ticket)
sums the partials in slice order 0..KSPLIT-1, so the result does not depend on arrival order (run-to-run bitwise).
With ``KSPLIT == 1`` the accumulation order is the one of AITER's gluon ``bandwidth_bound`` kernel at the same
BLOCK_K (WMMA chain over K tiles).

Prologue hook. ``a_prologue`` (a ``@gluon.jit`` function) replaces the TDM load of A: it is called once per K tile
with ``(pro_args, offs_m, offs_k, M, LAYOUT)`` and returns the BF16 A tile ``[BLOCK_M, BLOCK_K]`` in ``LAYOUT``
(a blocked register layout). ``offs_k`` are global K indices, so ``offs_k // 64`` are the heads this K tile owns;
the heads of one CTA are ``[k0 // 64, (k0 + K_SLICE) // 64)``. The weight TDM loads of the whole slab are issued
before the first prologue call, so prologue global loads overlap the weight stream. ``pro_args`` is a tuple passed
through unchanged (pointers / strides of split partials, LSE, gate, norm weight). Meant for the attention merge +
per-head RMSNorm + gate fold; ``identity_prologue`` (plain load of ``a``) is the reference implementation.
"""

from __future__ import annotations

import functools
import math
import os
from typing import Optional

import torch
import triton
import triton.experimental.gluon.language as gl
from triton.experimental import gluon

N_OPROJ, K_OPROJ = 8192, 2048
HEAD_DIM = 64
LDS_BYTES = 320 * 1024 - 8 * 1024  # gfx1250 327680, minus slack for padding / reduction scratch

# Opt-in knob (default off): SGLANG_MUSE_OPROJ_SMALL_M=1 routes o_proj at 1..64 rows to this kernel.
ENABLED = os.environ.get("SGLANG_MUSE_OPROJ_SMALL_M", "0") == "1"
MAX_M = int(os.environ.get("SGLANG_MUSE_OPROJ_SMALL_M_MAX", "64"))


def _pad_interval(extent, elem_bits=16):
    return min(extent, 256 * 32 // elem_bits)


def _shared_layouts(block_m, block_n, block_k):
    sa = gl.PaddedSharedLayout.with_identity_for([[_pad_interval(block_k), 8]], [block_m, block_k], [1, 0])
    sb = gl.PaddedSharedLayout.with_identity_for([[_pad_interval(block_k), 8]], [block_n, block_k], [1, 0])
    return sa, sb


def _wmma_layouts(num_warps):
    bases = []
    for i in range(int(math.log2(num_warps))):
        bases.append((0, 1) if i == 0 else (1 << (i - 1), 0))
    wmma = gl.amd.AMDWMMALayout(version=3, transposed=True, warp_bases=tuple(bases), instr_shape=[16, 16, 32])
    return (
        wmma,
        gl.DotOperandLayout(operand_index=0, parent=wmma, k_width=8),
        gl.DotOperandLayout(operand_index=1, parent=wmma, k_width=8),
    )


def _a_reg_layout(block_m, block_k, num_warps):
    vec = 8
    tpw_k = min(32, block_k // vec)
    return gl.BlockedLayout([1, vec], [32 // tpw_k, tpw_k], [num_warps, 1], [1, 0])


@gluon.jit
def identity_prologue(pro_args, offs_m, offs_k, M, LAYOUT: gl.constexpr):
    """Reference prologue: A tile straight from a row-major [M, K] BF16 tensor. pro_args = (a_ptr, stride_am)."""
    a_ptr = pro_args[0]
    stride_am = pro_args[1]
    ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :]
    return gl.load(ptrs, mask=offs_m[:, None] < M, other=0.0)


@gluon.jit
def _fma_chain16(v):
    """[R, H, 4, 2, 2, 2, 2] (j = b0 + 2 b1 + 4 b2 + 8 b3, b0 the last dim) -> p[c] = x_0^2 then fma(x_j, x_j, p)
    for j = 1..15 in order. Layout independent: the bit splits only select elements."""
    v0, v1 = gl.split(v)
    v00, v01 = gl.split(v0)
    v10, v11 = gl.split(v1)
    v000, v001 = gl.split(v00)
    v010, v011 = gl.split(v01)
    v100, v101 = gl.split(v10)
    v110, v111 = gl.split(v11)
    # leaf names: v{b0}{b1}{b2} then split b3
    l0000, l0001 = gl.split(v000)
    l0010, l0011 = gl.split(v001)
    l0100, l0101 = gl.split(v010)
    l0110, l0111 = gl.split(v011)
    l1000, l1001 = gl.split(v100)
    l1010, l1011 = gl.split(v101)
    l1100, l1101 = gl.split(v110)
    l1110, l1111 = gl.split(v111)
    # j = b0 + 2 b1 + 4 b2 + 8 b3 with names l{b0}{b1}{b2}{b3}
    p = l0000 * l0000
    p = gl.fma(l1000, l1000, p)  # j 1
    p = gl.fma(l0100, l0100, p)  # j 2
    p = gl.fma(l1100, l1100, p)  # j 3
    p = gl.fma(l0010, l0010, p)  # j 4
    p = gl.fma(l1010, l1010, p)  # j 5
    p = gl.fma(l0110, l0110, p)  # j 6
    p = gl.fma(l1110, l1110, p)  # j 7
    p = gl.fma(l0001, l0001, p)  # j 8
    p = gl.fma(l1001, l1001, p)  # j 9
    p = gl.fma(l0101, l0101, p)  # j 10
    p = gl.fma(l1101, l1101, p)  # j 11
    p = gl.fma(l0011, l0011, p)  # j 12
    p = gl.fma(l1011, l1011, p)  # j 13
    p = gl.fma(l0111, l0111, p)  # j 14
    p = gl.fma(l1111, l1111, p)  # j 15
    return p  # [R, H, 4]


@gluon.jit
def swa_merge_prologue(pro_args, offs_m, offs_k, M, LAYOUT: gl.constexpr):
    """Sliding-layer verify merge as the o_proj A tile: the fixed reference definition
    (all FP32, per (t, h)):
      mx = max_s LSE (0 if -inf); for s = 0..S-1 in order: w = exp2(LSE[s] - mx); num = fma(w, f32(PART[s]), num);
      den = den + w. x = num / (den > 0 ? den : 1); x *= v_scale; x = f32(bf16(x)).
      p_c = x[16c]^2, p_c = fma(x[16c+j], x[16c+j], p_c) for j = 1..15; ss = (p0 + p1) + (p2 + p3).
      rstd = 1 / sqrt(fma(ss, 1/64, eps)); A = bf16((x * rstd) * sigmoid(gate)).
    pro_args = (PART fp16 [T, 32, S, 64], LSE fp32 [T, 32, S], VS fp32 [1], G bf16 grouped gate, sg0, sg1, eps,
    S, HPG, HAS_VS) with S / HPG / HAS_VS constexpr. Head h of token t's gate at t*sg0 + (h//HPG)*sg1 + (h%HPG)*64.
    Rows >= M give A = 0."""
    PART = pro_args[0]
    LSE = pro_args[1]
    VS = pro_args[2]
    G = pro_args[3]
    sg0 = pro_args[4]
    sg1 = pro_args[5]
    eps = pro_args[6]
    S: gl.constexpr = pro_args[7]
    HPG: gl.constexpr = pro_args[8]
    HAS_VS: gl.constexpr = pro_args[9]
    BM: gl.constexpr = offs_m.shape[0]
    BK: gl.constexpr = offs_k.shape[0]
    H: gl.constexpr = BK // 64
    row_ok = (offs_m < M)[:, None]
    head = offs_k // 64
    d = offs_k % 64
    th = offs_m[:, None] * 32 + head[None, :]  # [BM, BK] (t * 32 + h)
    lse_p = LSE + th * S
    part_p = PART + (th * S).to(gl.int64) * 64 + d[None, :]
    mx = gl.full([BM, BK], float("-inf"), gl.float32, LAYOUT)
    for s in range(S):
        mx = gl.maximum(mx, gl.load(lse_p + s, mask=row_ok, other=float("-inf")))
    mx = gl.where(mx > float("-inf"), mx, 0.0)
    num = gl.zeros([BM, BK], gl.float32, LAYOUT)
    den = gl.zeros([BM, BK], gl.float32, LAYOUT)
    for s in range(S):
        w = gl.exp2(gl.load(lse_p + s, mask=row_ok, other=float("-inf")) - mx)
        num = gl.fma(w, gl.load(part_p + s * 64, mask=row_ok, other=0.0).to(gl.float32), num)
        den = den + w
    x = num / gl.where(den > 0, den, 1.0)
    if HAS_VS:
        x = x * gl.load(VS)
    x = x.to(gl.bfloat16).to(gl.float32)
    # One (row, head) per thread for the ordered sum of squares.
    TPW_H: gl.constexpr = H if H < 32 else 32
    ROW3: gl.constexpr = gl.BlockedLayout([1, 1, 64], [32 // TPW_H, TPW_H, 1], [gl.num_warps(), 1, 1], [2, 1, 0])
    x3 = gl.convert_layout(gl.reshape(x, [BM, H, 64]), ROW3)
    p = _fma_chain16(gl.reshape(x3, [BM, H, 4, 2, 2, 2, 2]))  # [BM, H, 4], c = c1 * 2 + c0
    q0, q1 = gl.split(gl.reshape(p, [BM, H, 2, 2]))  # c0 = 0: c in {0, 2}; c0 = 1: c in {1, 3}
    p0, p2 = gl.split(q0)
    p1, p3 = gl.split(q1)
    ss = (p0 + p1) + (p2 + p3)
    rstd = 1.0 / gl.sqrt(gl.fma(ss, 0.015625, eps))
    y = gl.convert_layout(gl.reshape(x3 * gl.convert_layout(rstd, gl.SliceLayout(2, ROW3))[:, :, None], [BM, BK]),
                          LAYOUT)
    goff = offs_m[:, None].to(gl.int64) * sg0 + ((head // HPG) * sg1 + (head % HPG) * 64 + d)[None, :]
    g = gl.load(G + goff, mask=row_ok, other=0.0).to(gl.float32)
    y = y * (1 / (1 + gl.exp(-g)))  # tl.sigmoid (triton/language/standard.py)
    return gl.where(row_ok, y, 0.0).to(gl.bfloat16)


@gluon.jit
def _oproj_kernel(
    a_ptr, w_ptr, y_ptr, part_ptr, ticket_ptr, pro_args,
    M, N, K, stride_am, stride_wn, stride_ym,
    BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr, BLOCK_K: gl.constexpr, K_SLICE: gl.constexpr,
    KSPLIT: gl.constexpr, NUM_BUFFERS: gl.constexpr,
    SHARED_A: gl.constexpr, SHARED_B: gl.constexpr, WMMA: gl.constexpr, OP_A: gl.constexpr, OP_B: gl.constexpr,
    A_REG: gl.constexpr, a_prologue: gl.constexpr, USE_PROLOGUE: gl.constexpr,
    PART_ST: gl.constexpr = ".wt", PART_LD: gl.constexpr = ".cv", TICKET_SEM: gl.constexpr = "relaxed",
):
    NT: gl.constexpr = K_SLICE // BLOCK_K
    pid_n = gl.program_id(0)
    pid_k = gl.program_id(1)
    pid_m = gl.program_id(2)
    k0 = pid_k * K_SLICE
    m0 = pid_m * BLOCK_M

    w_base = w_ptr + (pid_n * BLOCK_N).to(gl.int64) * stride_wn + k0
    b_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=w_base, shape=(N - pid_n * BLOCK_N, K_SLICE), strides=(stride_wn, 1),
        block_shape=(BLOCK_N, BLOCK_K), layout=SHARED_B)
    b_buf = gl.allocate_shared_memory(w_ptr.type.element_ty, shape=[NUM_BUFFERS, BLOCK_N, BLOCK_K], layout=SHARED_B)
    if not USE_PROLOGUE:
        a_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=a_ptr + m0 * stride_am + k0, shape=(M - m0, K_SLICE), strides=(stride_am, 1),
            block_shape=(BLOCK_M, BLOCK_K), layout=SHARED_A)
        a_buf = gl.allocate_shared_memory(a_ptr.type.element_ty, shape=[NUM_BUFFERS, BLOCK_M, BLOCK_K],
                                          layout=SHARED_A)
    LOADS: gl.constexpr = 1 if USE_PROLOGUE else 2

    acc = gl.zeros((BLOCK_M, BLOCK_N), dtype=gl.float32, layout=WMMA)
    offs_am = m0 + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, A_REG))
    offs_ak = k0 + gl.arange(0, BLOCK_K, layout=gl.SliceLayout(0, A_REG))

    # Fill: NUM_BUFFERS K tiles in flight (all NT of them when NUM_BUFFERS == NT).
    for t in gl.static_range(NUM_BUFFERS):
        gl.amd.gfx1250.tdm.async_load(b_desc, [0, t * BLOCK_K], b_buf.index(t))
        if not USE_PROLOGUE:
            gl.amd.gfx1250.tdm.async_load(a_desc, [0, t * BLOCK_K], a_buf.index(t))

    for t in gl.static_range(NT):
        if USE_PROLOGUE:
            a_tile = a_prologue(pro_args, offs_am, offs_ak + t * BLOCK_K, M, A_REG)
            cur_a = gl.convert_layout(a_tile.to(gl.bfloat16), OP_A)
        # Tiles issued after tile t: min(NT, t + NUM_BUFFERS) - 1 - t (refills are issued after the compute).
        if t + NUM_BUFFERS >= NT:
            gl.amd.gfx1250.tdm.async_wait((NT - 1 - t) * LOADS)
        else:
            gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 1) * LOADS)
        if not USE_PROLOGUE:
            cur_a = gl.amd.cdna4.async_copy.load_shared_relaxed(a_buf.index(t % NUM_BUFFERS), OP_A)
        cur_b = gl.amd.cdna4.async_copy.load_shared_relaxed(b_buf.index(t % NUM_BUFFERS).permute([1, 0]), OP_B)
        acc = gl.amd.gfx1250.wmma(cur_a, cur_b, acc)
        if t + NUM_BUFFERS < NT:
            gl.barrier()  # every warp has read buffer t % NUM_BUFFERS before TDM refills it
            gl.amd.gfx1250.tdm.async_load(b_desc, [0, (t + NUM_BUFFERS) * BLOCK_K], b_buf.index(t % NUM_BUFFERS))
            if not USE_PROLOGUE:
                gl.amd.gfx1250.tdm.async_load(a_desc, [0, (t + NUM_BUFFERS) * BLOCK_K],
                                              a_buf.index(t % NUM_BUFFERS))

    offs_m = m0 + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, WMMA))
    offs_n = pid_n * BLOCK_N + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, WMMA))
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    if KSPLIT == 1:
        gl.store(y_ptr + offs_m[:, None].to(gl.int64) * stride_ym + offs_n[None, :], acc.to(gl.bfloat16), mask=mask)
    else:
        # FP32 partial [KSPLIT, M, N] (row stride N), then the last CTA of this (m, n) tile reduces in slice order.
        # No acq_rel ticket: on gfx1250 it compiles to a whole-L2 global_wb + global_inv at SCOPE_DEV per CTA
        # (split-K measured 4-20x slower). Partials are written through to the device-coherence point (PART_ST),
        # the barrier waits for this CTA's stores (s_wait_storecnt 0), the ticket is a relaxed device-scope atomic,
        # and the last CTA reads the partials at device scope (PART_LD).
        pofs = offs_m[:, None] * N + offs_n[None, :]
        gl.store(part_ptr + pid_k * M * N + pofs, acc, mask=mask, cache_modifier=PART_ST)
        gl.barrier()
        tile = pid_m * gl.num_programs(0) + pid_n
        ticket = gl.atomic_add(ticket_ptr + tile, 1, sem=TICKET_SEM, scope="gpu")
        if ticket == KSPLIT - 1:
            tot = gl.load(part_ptr + pofs, mask=mask, other=0.0, cache_modifier=PART_LD)
            for s in gl.static_range(1, KSPLIT):
                tot += gl.load(part_ptr + s * M * N + pofs, mask=mask, other=0.0, cache_modifier=PART_LD)
            gl.store(y_ptr + offs_m[:, None].to(gl.int64) * stride_ym + offs_n[None, :], tot.to(gl.bfloat16),
                     mask=mask)
            gl.atomic_xchg(ticket_ptr + tile, 0, sem="relaxed", scope="gpu")  # re-armed for the next launch


@functools.lru_cache(maxsize=None)
def _layouts(block_m, block_n, block_k, num_warps):
    sa, sb = _shared_layouts(block_m, block_n, block_k)
    wmma, opa, opb = _wmma_layouts(num_warps)
    return sa, sb, wmma, opa, opb, _a_reg_layout(block_m, block_k, num_warps)


def block_m_for(m: int) -> int:
    return 16 if m <= 16 else (32 if m <= 32 else 64)


def num_buffers_for(block_m, block_n, block_k, k_slice, prologue: bool) -> int:
    nt = k_slice // block_k
    per_tile = (block_n + (0 if prologue else block_m)) * (block_k + 8) * 2
    return max(1, min(nt, LDS_BYTES // per_tile))


_scratch = {}


def _scratch_for(device, ksplit, m, n, tiles):
    key = (device, ksplit)
    s = _scratch.get(key)
    need_p, need_t = ksplit * m * n, tiles
    if s is None or s[0].numel() < need_p or s[1].numel() < need_t:
        part = torch.empty(max(need_p, 64 * 8192 * ksplit), dtype=torch.float32, device=device)
        tick = torch.zeros(max(need_t, 4096), dtype=torch.int32, device=device)
        s = (part, tick)
        _scratch[key] = s
    return s


def oproj_mm(a: torch.Tensor, w: torch.Tensor, out: Optional[torch.Tensor] = None, *, block_n: int = 32,
             block_k: int = 256, ksplit: int = 1, num_warps: int = 2, num_buffers: Optional[int] = None,
             block_m: Optional[int] = None, a_prologue=None, pro_args=None) -> torch.Tensor:
    """``a @ w.T`` (BF16 in / BF16 out, FP32 accumulation). ``a_prologue`` / ``pro_args``: see the module doc
    (``a`` then only supplies M and may be any [M, K]-shaped tensor)."""
    m, k = a.shape
    n = w.shape[0]
    assert w.shape[1] == k and w.stride(1) == 1 and a.stride(1) == 1
    assert k % ksplit == 0
    k_slice = k // ksplit
    assert k_slice % block_k == 0 and k_slice % (4 * HEAD_DIM) == 0, (k_slice, block_k)
    bm = block_m or block_m_for(m)
    use_pro = a_prologue is not None
    nb = num_buffers or num_buffers_for(bm, block_n, block_k, k_slice, use_pro)
    nb = min(nb, k_slice // block_k)
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
    grid = (triton.cdiv(n, block_n), ksplit, triton.cdiv(m, bm))
    part, tick = _scratch_for(a.device, ksplit, m, n, grid[0] * grid[2]) if ksplit > 1 else (out, out)
    sa, sb, wmma, opa, opb, areg = _layouts(bm, block_n, block_k, num_warps)
    _oproj_kernel[grid](
        a, w, out, part, tick, pro_args if use_pro else (a, a.stride(0)),
        m, n, k, a.stride(0), w.stride(0), out.stride(0),
        BLOCK_M=bm, BLOCK_N=block_n, BLOCK_K=block_k, K_SLICE=k_slice, KSPLIT=ksplit, NUM_BUFFERS=nb,
        SHARED_A=sa, SHARED_B=sb, WMMA=wmma, OP_A=opa, OP_B=opb, A_REG=areg,
        a_prologue=a_prologue if use_pro else identity_prologue, USE_PROLOGUE=use_pro,
        num_warps=num_warps, waves_per_eu=0,
    )
    return out
