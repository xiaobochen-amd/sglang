"""quantize_mxfp8 against its definition in exact arithmetic, the packed layout, and the gfx1250 kernels' own row
quantization."""

import unittest
from fractions import Fraction

import torch

from sglang.kernels.ops.quantization.mxfp8_dense import (
    dequantize_mxfp8,
    pack_mxfp8_weight,
    quantize_mxfp8,
)
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd")


def _e4m3_values():
    codes = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    return sorted({Fraction(v) for v in codes.tolist() if v == v})


_GRID = _e4m3_values()
_CODE_OF = {
    Fraction(v): c
    for c, v in enumerate(
        torch.arange(128, dtype=torch.uint8).view(torch.float8_e4m3fn).float().tolist()
    )
    if v == v
}


def _nearest(v: Fraction) -> Fraction:
    """The E4M3 value next to v; a tie goes to the even code."""
    best = min(abs(v - g) for g in _GRID)
    ties = [g for g in _GRID if abs(v - g) == best]
    return ties[0] if len(ties) == 1 else min(ties, key=lambda g: _CODE_OF[abs(g)] & 1)


def _blocks():
    torch.manual_seed(0)
    b = torch.randn(12, 32) * torch.logspace(-6, 4, 12)[:, None]
    b[1] *= torch.logspace(-5, 0, 32)  # wide range inside a block: subnormal codes
    b[2] = 0
    b[3, 0], b[4, 0], b[5, 0] = (
        448.0,
        1.75 * 2.0**-7,
        450.0,
    )  # at and just above a power of two times 448
    b[3, 1:] = b[4, 1:] = b[5, 1:] = 0.001
    b[6] = (torch.arange(32) * 2 + 1) * 0.5 + 16  # ties
    b[6, 0] = 256.0
    return b.to(torch.bfloat16)


class TestQuantizeMxfp8(unittest.TestCase):
    def test_definition(self):
        b = _blocks()
        codes, scales = quantize_mxfp8(b)
        for row in range(b.shape[0]):
            vals = [Fraction(v) for v in b[row].double().tolist()]
            amax = max(abs(v) for v in vals)
            e = int(scales[row, 0])
            if amax == 0:
                self.assertEqual(e, 0)
                self.assertTrue((codes[row].float() == 0).all())
                continue
            scale = Fraction(2) ** (e - 127)
            self.assertLessEqual(
                amax, 448 * scale
            )  # the smallest power of two that holds the block
            self.assertGreater(amax, 448 * scale / 2)
            want = [_nearest(v / scale) for v in vals]
            self.assertEqual([Fraction(v) for v in codes[row].float().tolist()], want)
            got = dequantize_mxfp8(codes[row], scales[row], torch.float64)
            self.assertEqual(
                [Fraction(v) for v in got.tolist()], [v * scale for v in want]
            )

    def test_layout(self):
        n, k = 64, 256
        codes = torch.randint(0, 120, (n, k), dtype=torch.uint8)
        scales = torch.randint(100, 140, (n, k // 32), dtype=torch.uint8)
        c, s = pack_mxfp8_weight(codes.view(torch.float8_e4m3fn), scales)
        c, s = c.view(torch.uint8).flatten(), s.flatten()
        for row in range(n):
            for e in range(0, k, 7):
                t, m, q, b = row // 16, row % 16, e // 16, e % 16
                self.assertEqual(c[t * 16 * k + q * 256 + m * 16 + b], codes[row, e])
            for blk in range(k // 32):
                sr, lane, kc, j = row // 32, row % 32, blk // 4, blk % 4
                self.assertEqual(s[sr * k + kc * 128 + lane * 4 + j], scales[row, blk])

    @unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
    def test_same_as_the_kernels_row_quantization(self):
        import triton
        import triton.language as tl

        from sglang.srt.rocm_muse_spark.mxfp4_moe import _mx_ru_quant

        if _mx_ru_quant is None:
            self.skipTest("no Triton row quantization")

        @triton.jit
        def quant(X, C, E, B: tl.constexpr, _mx: tl.constexpr):
            p = tl.program_id(0)
            x = tl.load(X + p * B * 32 + tl.arange(0, B * 32)).to(tl.float32)
            q, e = _mx_ru_quant(tl.reshape(x, (B, 32)))
            tl.store(C + p * B * 32 + tl.arange(0, B * 32), tl.reshape(q, (B * 32,)))
            tl.store(E + p * B + tl.arange(0, B), e.to(tl.uint8))

        torch.manual_seed(1)
        x = torch.cat(
            [
                _blocks(),
                (torch.randn(500, 32) * torch.randn(500, 1).exp()).to(torch.bfloat16),
            ]
        ).cuda()
        codes, scales = quantize_mxfp8(x)
        c = torch.empty_like(codes)
        e = torch.empty_like(scales)
        quant[(x.shape[0] // 8,)](x, c, e, 8, 0)
        self.assertTrue(torch.equal(c.view(torch.uint8), codes.view(torch.uint8)))
        self.assertTrue(torch.equal(e, scales))


if __name__ == "__main__":
    unittest.main()
