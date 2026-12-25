"""gfx1250 FlyDSL launches of the TP4 LM heads and DFlash draft GEMMs (SGLANG_ROCM_MUSE_GFX1250_TP4_HEAD_MLP_GEMM).

CPU: every launch covers N and K with whole tiles and warps and fits the 320 KB LDS, the launches that do not split K
stay within one workgroup per CU; the
switch is off by default, and turning it on changes only the listed shapes and row counts. gfx1250: the products match
float64 at full and ragged row counts, the split-K ones repeat bit for bit, the FP32 head returns the bits of the
launches it replaces, and the draft's fc projection runs its launch.
"""

import importlib.util
import sys
import types
import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.gemm import bf16_tiled_small_m_gemm as rowmajor
from sglang.kernels.ops.gemm import lmhead_splitk_fp32 as head
from sglang.kernels.ops.gemm import tp4_flydsl_launches_gfx1250 as launches
from sglang.srt.environ import envs
from sglang.srt.utils.device import is_gfx1250_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd")

_CUS, _LDS_BYTES, _INSTR = 256, 320 << 10, 16
_HEAD, _FC = (50512, 8192), (2048, 40960)
_SWITCH = envs.SGLANG_ROCM_MUSE_GFX1250_TP4_HEAD_MLP_GEMM


def _bucket(m):
    return max(16, 1 << (m - 1).bit_length())


class TestTp4FlydslLaunches(CustomTestCase):
    def _check(self, n, k, rows, launch, ragged_n=False):
        tm, tn, tk = launch["tile_m"], launch["tile_n"], launch["tile_k"]
        split_k = launch["split_k"]
        self.assertEqual((tm % (launch["m_warp"] * _INSTR), k % (split_k * tk)), (0, 0))
        self.assertEqual(tn % (launch["n_warp"] * _INSTR), 0)
        if not ragged_n:
            self.assertEqual(n % tn, 0)
        # A second wave of workgroups is measured to pay for the split-K launches only.
        waves = 1 if split_k == 1 else 2
        self.assertLessEqual(-(-n // tn) * -(-rows // tm) * split_k, waves * _CUS)
        self.assertGreaterEqual(k // split_k // tk, launch["num_buffers"])
        self.assertLessEqual(
            launch["num_buffers"] * (tm + tn) * tk * 2,
            _LDS_BYTES,
        )

    def test_tables(self):
        rows_before = launches.HEAD_MIN_ROWS - 1
        for rows, launch in launches.HEAD_LAUNCHES:
            for n in (launches.HEAD_COLS[0], _HEAD[0], launches.HEAD_COLS[-1]):
                with self.subTest(head=n, rows=rows):
                    self._check(n, launches.HEAD_K, rows, launch, ragged_n=True)
            self.assertGreater(rows, rows_before)
            rows_before = rows
        for (n, k, rows), launch in launches.DRAFT_LAUNCHES.items():
            with self.subTest(n=n, k=k, rows=rows):
                self._check(n, k, rows, launch)
                # UnquantizedLinearMethod and the KV append ask the row-major table first; the fc projection does not.
                table = rowmajor.ROW_MAJOR | rowmajor._GFX1250_ROW_MAJOR
                self.assertEqual((n, k, rows) in table, (n, k) != _FC)
        self.assertFalse(
            launches.DRAFT_LAUNCHES.keys() & rowmajor._GFX1250_FLYDSL.keys()
        )

    def test_switch(self):
        self.assertFalse(_SWITCH.get())
        for m in (17, 64, 128, 256):
            self.assertIsNone(launches.head_launch(m, *_HEAD))
        with _SWITCH.override(True):
            for m in (1, 8, 16, 257, 512):
                self.assertIsNone(launches.head_launch(m, *_HEAD))
            for n, k in ((25256, 8192), (50512, 4096), (101024, 8192), (202048, 8192)):
                self.assertIsNone(launches.head_launch(64, n, k))
            for m in range(17, 257):
                launch = launches.head_launch(m, *_HEAD)
                self.assertGreaterEqual(launch["tile_m"], m)

    def test_head_dispatch(self):
        calls = []
        module = types.ModuleType("aiter.ops.flydsl.gemm_a16w16_gfx1250")
        module.gemm_a16w16 = lambda x, w, dtype, **launch: calls.append((dtype, launch))
        names = ("aiter", "aiter.ops", "aiter.ops.flydsl")
        stand_ins = {name: types.ModuleType(name) for name in names}
        stand_ins[module.__name__] = module
        w = torch.empty(_HEAD, dtype=torch.bfloat16, device="meta")
        with patch.dict(sys.modules, stand_ins):
            for on in (False, True):
                for m in (72, 128, 129, 192, 256, 257, 400) + (
                    (17, 24, 64) if on else ()
                ):
                    x = torch.empty((m, _HEAD[1]), dtype=torch.bfloat16, device="meta")
                    for dtype in (torch.float32, torch.bfloat16):
                        rows = head._row_launch(m, *_HEAD, dtype)
                        if m > 320 and dtype != torch.float32:
                            self.assertIsNone(rows)  # the caller keeps hipBLASLt
                            continue
                        calls.clear()
                        with _SWITCH.override(on):
                            want = launches.head_launch(m, *_HEAD)
                            if m > head.MAX_M and dtype != torch.float32:
                                want = None  # the switch leaves wide candidates alone
                                self.assertIsNotNone(rows)
                            want = (
                                want
                                or rows
                                or (
                                    head._MID_CONFIG
                                    if m <= head.MAX_M
                                    else head._WIDE_CONFIG
                                )
                            )
                            head.lmhead_fp32(x, w, out_dtype=dtype)
                        self.assertEqual(calls, [(dtype, want)])

    def _load_table(self, on):
        """``FLYDSL`` of a fresh copy of the module imported as on a gfx1250 host."""
        spec = importlib.util.spec_from_file_location(
            "_rowmajor_gfx1250_copy", rowmajor.__file__
        )
        module = importlib.util.module_from_spec(spec)
        props = types.SimpleNamespace(gcnArchName="gfx1250")
        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "get_device_properties", return_value=props),
            _SWITCH.override(on),
        ):
            spec.loader.exec_module(module)
        return module

    def test_draft_dispatch(self):
        off, on = self._load_table(False), self._load_table(True)
        self.assertEqual(off.FLYDSL, off._GFX1250_FLYDSL)
        added = {
            key: (torch.bfloat16, launch)
            for key, launch in launches.DRAFT_LAUNCHES.items()
        }
        self.assertEqual(on.FLYDSL, on._GFX1250_FLYDSL | added)
        self.assertEqual(on.ROW_MAJOR, off.ROW_MAJOR)
        for n, k in ((14336, 8192), (8192, 7168), (2560, 8192)):
            w = torch.empty((n, k), dtype=torch.bfloat16, device="meta")
            for m in range(1, 129):
                x = torch.empty((m, k), dtype=torch.bfloat16, device="meta")
                self.assertTrue(on.rowmajor_gemm_applies(x, w))
                self.assertGreater(off.rowmajor_gemm_split_k(x, w), 0)
                flydsl = on.rowmajor_gemm_split_k(x, w) == 0
                self.assertEqual(flydsl, m > 16)
                if flydsl:
                    _, launch = on.FLYDSL[(n, k, _bucket(m))]
                    self._check(n, k, m, launch)
        w = torch.empty(_FC, dtype=torch.bfloat16, device="meta")
        for m in (8, 16, 17, 64, 128, 129, 512):
            x = torch.empty((m, _FC[1]), dtype=torch.bfloat16, device="meta")
            self.assertFalse(off.flydsl_gemm_applies(x, w, x.dtype))
            self.assertEqual(on.flydsl_gemm_applies(x, w, x.dtype), 16 < m <= 128)
            self.assertFalse(on.rowmajor_gemm_applies(x, w))


@unittest.skipUnless(is_gfx1250_supported(), "requires an AMD gfx1250 GPU")
class TestTp4FlydslGemm(CustomTestCase):
    def _operands(self, m, n, k):
        torch.manual_seed(m)
        x = (torch.randn(m, k, device="cuda") * 0.5).bfloat16()
        w = (torch.randn(n, k, device="cuda") * 0.02).bfloat16()
        return x, w

    def _assert_close(self, y, x, w):
        ref = x.double() @ w.double().T
        err = (y.double() - ref).abs().max() / ref.abs().max()
        # 8192 products summed in FP32 without a K split round to about 1e-6 of the largest logit.
        self.assertLess(err.item(), 3e-6 if y.dtype == torch.float32 else 2**-7)

    def test_draft_matches_float64_and_repeats(self):
        from aiter.ops.flydsl.gemm_a16w16_gfx1250 import gemm_a16w16

        for (n, k, rows), launch in launches.DRAFT_LAUNCHES.items():
            for m in (rows // 2 + 1, rows // 2 + 8, rows):
                with self.subTest(n=n, k=k, m=m):
                    x, w = self._operands(m, n, k)
                    y = gemm_a16w16(x, w, dtype=torch.bfloat16, **launch)
                    self._assert_close(y, x, w)
                    if launch["split_k"] > 1:
                        for _ in range(16):
                            again = gemm_a16w16(x, w, dtype=torch.bfloat16, **launch)
                            self.assertTrue(torch.equal(again, y))

    def test_fc_projection_runs_its_launch(self):
        from sglang.srt.models import dflash

        x, w = self._operands(40, 4 * _FC[0], _FC[1])
        table = {
            key: (torch.bfloat16, launch)
            for key, launch in launches.DRAFT_LAUNCHES.items()
        }
        group = types.SimpleNamespace(all_gather=lambda y, dim: y)
        parallel = types.SimpleNamespace(tp_size=4, tp_rank=1, tp_group=group)
        model = types.SimpleNamespace(fc=types.SimpleNamespace(weight=w))
        with (
            patch.object(dflash, "get_parallel", return_value=parallel),
            patch.object(dflash, "flydsl_gemm", wraps=dflash.flydsl_gemm) as gemm,
        ):
            for on in (False, True):
                gemm.reset_mock()
                with patch.dict(rowmajor.FLYDSL, table if on else {}):
                    y = dflash.DFlashDraftModel._project_target_hidden_tp(model, x)
                self.assertEqual(gemm.call_count, int(on))
                self._assert_close(y, x, w[_FC[0] : 2 * _FC[0]])

    def test_head_matches_float64_and_incumbent_bits(self):
        for m in (17, 24, 40, 64, 72, 96, 112, 128, 192, 256):
            x, w = self._operands(m, *_HEAD)
            for dtype in (torch.float32, torch.bfloat16)[: 1 if m > 128 else 2]:
                with self.subTest(m=m, dtype=dtype):
                    with _SWITCH.override(False):
                        old = head.lmhead_fp32(x, w, out_dtype=dtype)
                    with _SWITCH.override(True):
                        new = head.lmhead_fp32(x, w, out_dtype=dtype)
                    self._assert_close(new, x, w)
                    if dtype == torch.float32:
                        self.assertTrue(torch.equal(new, old))


if __name__ == "__main__":
    unittest.main()
