"""gfx1250 TDM split-K partial GEMM (SGLANG_ROCM_MUSE_DENSE_TDM) at 17..128 rows.

CPU: every launch covers each K tile once, stays within one workgroup per CU and the 320 KB LDS, and the default can
be disabled. gfx1250: the summed partials match the float64 product at full and ragged row counts, a launch repeats
its bits, and the joint router / pooler and the QKV epilogue return the same bits for the seven partials as for their
sum.
"""

import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.gemm import bf16_tiled_small_m_gemm
from sglang.kernels.ops.gemm.tdm_partial_gemm_gfx1250 import (
    _PAD,
    LAUNCH,
    MAX_M,
    QKV_LAUNCH,
    launch_tdm_partial,
)
from sglang.srt.environ import envs
from sglang.srt.utils.device import is_gfx1250_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd")

_CUS, _LDS_BYTES = 256, 320 << 10
_ALL = {**QKV_LAUNCH, **LAUNCH}


class TestTdmPartialLaunches(CustomTestCase):
    def test_default_and_opt_out(self):
        flag = envs.SGLANG_ROCM_MUSE_DENSE_TDM
        self.assertIs(flag.default, True)
        with flag.override(False):
            self.assertFalse(flag.get())

    def test_missing_tdm_ops(self):
        from triton.experimental.gluon.language import amd

        with patch.object(amd, "gfx1250", None, create=True):
            self.assertFalse(bf16_tiled_small_m_gemm._tdm_supported())

    def test_launch_table(self):
        for key in LAUNCH.keys() & QKV_LAUNCH.keys():
            self.assertEqual(LAUNCH[key], QKV_LAUNCH[key])
        for (n, k, bm), (bn, bk, sk, buffers) in _ALL.items():
            with self.subTest(n=n, k=k, bm=bm):
                tiles = k // bk
                edges = [s * tiles // sk for s in range(sk + 1)]
                steps = [b - a for a, b in zip(edges, edges[1:])]
                self.assertEqual((edges[0], edges[-1]), (0, tiles))
                self.assertLessEqual(max(steps) - min(steps), 1)
                self.assertGreaterEqual(min(steps), buffers)
                self.assertEqual((n % bn, k % bk), (0, 0))
                self.assertLessEqual(bm, MAX_M)
                self.assertLessEqual(n // bn * sk, _CUS)
                self.assertLessEqual(buffers * (bm + bn) * (bk + _PAD) * 2, _LDS_BYTES)


@unittest.skipUnless(is_gfx1250_supported(), "requires an AMD gfx1250 GPU")
class TestTdmPartialGemm(CustomTestCase):
    def _operands(self, m, n, k):
        torch.manual_seed(m)
        x = (torch.randn(m, k, device="cuda") * 0.5).bfloat16()
        w = (torch.randn(n, k, device="cuda") * 0.02).bfloat16()
        return x, w

    def _partials(self, x, w, bm):
        bn, bk, sk, buffers = _ALL[(*w.shape, bm)]
        shape = (sk, x.shape[0], w.shape[0])
        dtype = torch.bfloat16 if sk == 1 else torch.float32
        p = torch.full(shape[sk == 1 :], float("nan"), device="cuda", dtype=dtype)
        launch_tdm_partial(x, w, p, bm, bn, bk, sk, buffers)
        return p if sk > 1 else p[None]

    def test_matches_float64(self):
        for n, k, bm in _ALL:
            for m in (bm // 2 + 1, bm // 2 + 8, bm):
                with self.subTest(n=n, k=k, m=m):
                    x, w = self._operands(m, n, k)
                    p = self._partials(x, w, bm)
                    ref = x.double() @ w.double().T
                    err = (p.double().sum(0) - ref).abs().max() / ref.abs().max()
                    self.assertLess(
                        err.item(), 1e-6 if p.dtype == torch.float32 else 2**-7
                    )

    def test_repeats_its_bits(self):
        for n, k, bm in _ALL:
            with self.subTest(n=n, k=k, bm=bm):
                x, w = self._operands(bm, n, k)
                first = self._partials(x, w, bm)
                for _ in range(20):
                    self.assertTrue(torch.equal(first, self._partials(x, w, bm)))

    def test_joint_epilogue_sums_seven_partials(self):
        """Random partials, many rows: with the norm added in another order for 7 splits than for 1, about one row
        in 150 has a different BF16 value, so a few hundred rows can pass by luck."""
        from sglang.kernels.ops.moe.router_pooler_topk import _joint_finish

        torch.manual_seed(0)
        bias = torch.randn(256, device="cuda") * 0.01
        norm = (torch.randn(4096, device="cuda") * 0.1).bfloat16()
        for m in (24, 40, 128):
            with self.subTest(m=m):
                args = (m, bias, norm, 1.0, 1.0, 1e-6, None)
                differ = torch.zeros((), device="cuda", dtype=torch.int64)
                for _ in range(8192 // m):
                    p = torch.randn(7, m, 4608, device="cuda") * 0.34
                    total = p[0].clone()
                    for part in p[1:]:
                        total += part
                    split = _joint_finish(p, 7, *args)
                    whole = _joint_finish(total[None], 1, *args)
                    differ += sum((a != b).sum() for a, b in zip(split, whole))
                self.assertEqual(differ.item(), 0)

    def test_qkv_epilogue_sums_seven_partials(self):
        from sglang.kernels.ops.attention.qk_norm_rope_cache import _qkv_epilogue

        torch.manual_seed(0)
        m, n, hq, hk, d = 64, 4608, 32, 4, 64
        pos = torch.arange(m, device="cuda")
        cos_sin = torch.rand((m, d), device="cuda") * 2 - 1
        one = torch.ones(1, device="cuda")

        def run(p):
            q, k, v, gate = (
                torch.empty((m, heads * d), device="cuda", dtype=torch.bfloat16)
                for heads in (hq, hk, hk, hq)
            )
            caches = [
                torch.zeros((m, hk, d), device="cuda", dtype=torch.float8_e4m3fn)
                for _ in range(2)
            ]
            _qkv_epilogue[(m, hq)](
                p, pos, cos_sin, pos, None, *caches, q, k, v, gate, one, one,
                m, n, p.shape[0], hq, hk, d, 1e-5, 5.473, True, False, d, num_warps=1,
            )  # fmt: skip
            return q, k, v, gate, *(c.view(torch.uint8) for c in caches)

        differ = torch.zeros((), device="cuda", dtype=torch.int64)
        for _ in range(8192 // m):
            p = torch.randn(7, m, n, device="cuda") * 0.34
            total = p[0].clone()
            for part in p[1:]:
                total += part
            differ += sum((a != b).sum() for a, b in zip(run(p), run(total[None])))
        self.assertEqual(differ.item(), 0)


if __name__ == "__main__":
    unittest.main()
