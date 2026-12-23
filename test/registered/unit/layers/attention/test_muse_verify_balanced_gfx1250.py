"""gfx1250 TP4 full-layer verify on CPU: which batch sizes the length-balanced kernel takes, what it leaves to the
KV-head-pair kernel's launches, and which merge reads its deferred state."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.kernels.ops.attention import gqa_verify_balanced_2kv as balanced
from sglang.kernels.ops.attention import verify_reduce_norm_gate as reduce_norm_gate
from sglang.srt.layers.attention import aiter_backend
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_LAUNCH = (256, 128, 4, 4, 3)
_SWITCH_ON = frozenset(("full_v2", "full_v2_fp8", "full_v2_bal"))
_SWITCH_OFF = frozenset(("full_v2", "full_v2_fp8"))


def _full_layer_verify(num_seqs, kernels, gfx1250=True):
    """(kernel a full-layer verify of ``num_seqs`` requests at 4 KV heads per rank went to, its keyword arguments)."""
    q = torch.empty((num_seqs * 8, 32, 64), dtype=torch.bfloat16)
    kv = torch.empty((4, 16, 4, 64), dtype=aiter_backend.fp8_dtype)
    seqused_k = torch.full((num_seqs,), 16, dtype=torch.int32)
    block_table = torch.zeros((num_seqs, 1), dtype=torch.int32)
    with (
        patch.object(aiter_backend, "_is_gfx1250_device", return_value=gfx1250),
        patch.object(balanced, "_LAUNCH_TABLE", balanced.GFX1250_BAL_TP4),
        patch.object(balanced, "gqa_verify_balanced_2kv") as balanced_kernel,
        patch.object(aiter_backend, "gqa_verify_splitkv_2kv") as pair_kernel,
    ):
        handled = aiter_backend._muse_verify_attention(
            q, kv, kv, None, None, 8, seqused_k, None, block_table, 0.125, (-1, -1), 0, None, None, None, kernels,
        )  # fmt: skip
    assert handled
    called = [
        (name, kernel.call_args.kwargs)
        for name, kernel in (("balanced", balanced_kernel), ("pair", pair_kernel))
        if kernel.called
    ]
    (only,) = called
    return only


class TestBalancedLaunchTable(CustomTestCase):
    def test_default_table_takes_8_to_16_requests(self):
        with patch.object(balanced, "_LAUNCH_TABLE", balanced.GFX1250_BAL_TP4):
            taken = [n for n in range(1, 65) if balanced.use_balanced_2kv(n, 4)]
            self.assertEqual(taken, list(range(8, 17)))
            self.assertEqual({balanced.launch_for(n) for n in taken}, {_LAUNCH})
            self.assertFalse(balanced.use_balanced_2kv(8, 2))

    def test_default_launches_fit_their_batch_sizes(self):
        for (lo, hi), (segments, bn, min_tiles, _, _) in balanced.GFX1250_BAL_TP4:
            with self.subTest(requests=(lo, hi)):
                self.assertLessEqual(2, lo)
                self.assertLessEqual(lo, hi)
                balanced._check_launch(hi, segments, bn, min_tiles)
                # the pair kernel's launches from this batch size on were tuned after this table
                self.assertLess(hi, aiter_backend._GFX1250_VV2_TP4_PAIR_FAST_MIN_SEQS)

    def test_table_from_the_environment_text(self):
        default = balanced.GFX1250_BAL_TP4
        self.assertIs(balanced._parse_launch_table("  ", default), default)
        self.assertEqual(
            balanced._parse_launch_table(
                "5-7:256,128,4,4,3;8-24:512,64,2,4,2", default
            ),
            (((5, 7), (256, 128, 4, 4, 3)), ((8, 24), (512, 64, 2, 4, 2))),
        )

    def test_environment_text_that_cannot_launch_is_rejected(self):
        for text in (
            "8-16:250,128,4,4,3",  # segments not a multiple of the plan block
            "8-40:256,128,4,4,3",  # more requests than the plan holds
            "8-16:0,128,4,4,3",  # no segments
            "8-16:256,48,4,4,3",  # tile size
            "8-16:256,128,0,4,3",  # empty segment floor
            "8-16:256,128,4,0,3",  # no warps
            "8-16:256,128,4,3,3",  # warps not a power of two
            "8-16:256,128,4,4,0",  # no stages
            "8-16:256,128,4,4,-1",
            "16-8:256,128,4,4,3",  # empty range
            "1-8:256,128,4,4,3",  # 1 request has nothing to balance
            "8-16",
            "8-16:256,128,4,4",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                balanced._parse_launch_table(text, balanced.GFX1250_BAL_TP4)


class TestBalancedDispatch(CustomTestCase):
    def test_switch_sends_8_to_16_requests_to_the_balanced_kernel(self):
        for num_seqs in (8, 9, 12, 16):
            with self.subTest(num_seqs=num_seqs):
                kernel, kwargs = _full_layer_verify(num_seqs, _SWITCH_ON)
                self.assertEqual(kernel, "balanced")
                self.assertTrue(kwargs["fp8"])

    def test_other_batch_sizes_keep_the_pair_kernel_launches(self):
        for num_seqs in (1, 4, 7, 17, 24, 25, 32, 64):
            with self.subTest(num_seqs=num_seqs):
                switch_off = _full_layer_verify(num_seqs, _SWITCH_OFF)
                self.assertEqual(switch_off[0], "pair")
                self.assertEqual(_full_layer_verify(num_seqs, _SWITCH_ON), switch_off)
        # from 25 requests the pairs of a (request, split) launch next to each other
        self.assertFalse(_full_layer_verify(24, _SWITCH_ON)[1]["pair_fast"])
        self.assertTrue(_full_layer_verify(25, _SWITCH_ON)[1]["pair_fast"])

    def test_switch_off_keeps_8_to_16_requests_on_the_pair_kernel(self):
        for num_seqs in (8, 16):
            with self.subTest(num_seqs=num_seqs):
                kernel, _ = _full_layer_verify(num_seqs, _SWITCH_OFF)
                self.assertEqual(kernel, "pair")

    def test_switch_does_nothing_on_another_device(self):
        kernel, kwargs = _full_layer_verify(8, _SWITCH_ON, gfx1250=False)
        self.assertEqual(kernel, "pair")
        self.assertNotIn("bn", kwargs)


class TestDeferredStateMerge(CustomTestCase):
    """Both balanced kernels defer a 5-part state; its fourth part tells which merge reads it."""

    def _merged_by(self, segments):
        state = (None, None, None, segments, None)
        flydsl_merge = MagicMock()
        # the FlyDSL module needs flydsl and aiter to import
        flydsl_module = SimpleNamespace(segmented_reduce_norm_gate=flydsl_merge)
        with (
            patch.object(balanced, "segmented_reduce_norm_gate") as triton_merge,
            patch.dict(
                "sys.modules",
                {"sglang.kernels.ops.attention.muse_verify_balanced": flydsl_module},
            ),
        ):
            reduce_norm_gate.verify_reduce_norm_gate(
                state, (8, 64), torch.bfloat16, None, 1e-6
            )
        return triton_merge.called, flydsl_merge.called

    def test_triton_state_goes_to_the_triton_merge(self):
        self.assertEqual(
            self._merged_by((None, None, balanced.REDUCE_LAUNCH)), (True, False)
        )

    def test_flydsl_state_goes_to_the_flydsl_merge(self):
        self.assertEqual(self._merged_by((None, None)), (False, True))


if __name__ == "__main__":
    unittest.main()
