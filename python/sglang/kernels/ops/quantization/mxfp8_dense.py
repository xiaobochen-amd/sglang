"""MXFP8 form of BF16 dense matrices and of their input rows (OCP microscaling: FP8 E4M3 codes, blocks of 32 along the
input dimension, one shared E8M0 scale a block), in plain torch: the reference every kernel that quantizes or reads
these operands is checked against.

Definition, for one block ``b[0..31]`` (elements ``[32 i, 32 i + 32)`` of a weight row or of an input row), as aiter's
gfx1250 MXFP8 input quantization (scale mode RoundUp) computes it:

* ``a = max |b|`` in FP32, ``t = a * r`` in FP32 with ``r = 0x3B124925`` (FP32 of 1 / 448, 448 being E4M3's largest value);
* scale byte ``e = exponent(t) + (mantissa(t) != 0)``, clamped to ``[0, 254]``: the scale ``2^(e - 127)`` is the smallest
  power of two not below ``a / 448``. A block of zeros has ``e = 0`` and codes 0;
* codes ``c[i] = E4M3(b[i] * 2^(127 - e))``, round half to even. ``|b[i]| * 2^(127 - e) <= 448``, so no code saturates.

The value a kernel multiplies is ``c[i] * 2^(e - 127)`` (``dequantize_mxfp8``, exact in FP32).

``pack_mxfp8_weight`` reorders codes and scales for the WMMA (no value changes): the layout of aiter's gfx1250
``mxfp8_32`` GEMM, so one copy serves that kernel and ours.
"""

import torch

BLOCK = 32
_RECIP_448_BITS = 0x3B124925


@torch.no_grad()
def quantize_mxfp8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``[..., K]`` BF16 / FP32 -> (codes ``float8_e4m3fn [..., K]``, scale bytes ``uint8 [..., K // 32]``). The same
    rule for weights ``[N, K]`` and input rows ``[M, K]``."""
    k = w.shape[-1]
    assert k % BLOCK == 0, f"the input dimension {k} is not a multiple of {BLOCK}"
    codes = torch.empty(w.shape, dtype=torch.float8_e4m3fn, device=w.device)
    scales = torch.empty(
        (*w.shape[:-1], k // BLOCK), dtype=torch.uint8, device=w.device
    )
    rows, out, exps = w.view(-1, k), codes.view(-1, k), scales.view(-1, k // BLOCK)
    recip = torch.tensor(_RECIP_448_BITS, dtype=torch.int32, device=w.device).view(
        torch.float32
    )
    for lo in range(0, rows.shape[0], 2048):  # bounds the FP32 working memory
        b = rows[lo : lo + 2048].float().unflatten(-1, (-1, BLOCK))
        bits = (b.abs().amax(-1) * recip).view(torch.int32)
        e = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).int()
        e = e.clamp_(0, 254)
        inv = ((254 - e) << 23).view(torch.float32)  # 2^(127 - e)
        out[lo : lo + 2048] = (b * inv[..., None]).flatten(-2).to(torch.float8_e4m3fn)
        exps[lo : lo + 2048] = e.to(torch.uint8)
    return codes, scales


@torch.no_grad()
def dequantize_mxfp8(
    codes: torch.Tensor, scales: torch.Tensor, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """The values the codes stand for (exact in FP32 and BF16 while the scaled value is a normal number)."""
    scale = torch.ldexp(
        torch.ones_like(scales, dtype=torch.float64), scales.int() - 127
    )
    value = codes.float().unflatten(-1, (-1, BLOCK)).double() * scale[..., None]
    return value.flatten(-2).to(dtype)


@torch.no_grad()
def pack_mxfp8_weight(
    codes: torch.Tensor, scales: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """(codes ``[N, K]``, scales ``[N, K // 32]``) in the layout ``wmma_scale_f32_16x16x128`` reads in place:

    * code of row ``16 t + m``, element ``16 q + b``: byte ``t * 16 * K + q * 256 + m * 16 + b``;
    * scale of row ``32 s + l``, block ``4 c + j``: byte ``s * K + c * 128 + l * 4 + j``."""
    n, k = codes.shape
    assert n % 32 == 0 and k % 128 == 0 and scales.shape == (n, k // BLOCK)
    packed = (
        codes.view(torch.uint8)
        .view(n // 16, 16, k // 16, 16)
        .permute(0, 2, 1, 3)
        .reshape(n, k)
    )
    packed_scales = (
        scales.view(n // 32, 32, k // 128, 4).permute(0, 2, 1, 3).reshape(n, k // BLOCK)
    )
    return packed.view(torch.float8_e4m3fn), packed_scales
