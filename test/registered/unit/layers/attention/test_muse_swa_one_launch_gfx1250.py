"""Sliding-layer verify on CPU: which calls the one-launch gfx1250 kernel takes, and that everything else stays on the
split-KV launches; the merge of the model runs the deferred call."""

import contextlib
import unittest
from unittest.mock import MagicMock, patch

import torch

from sglang.kernels.ops.attention import muse_swa_one_launch_gfx1250 as one_launch
from sglang.kernels.ops.attention import verify_reduce_norm_gate as merge
from sglang.srt.layers.attention import aiter_backend
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_KERNELS = frozenset(("swa_splitkv", "swa_gqa", "full_v2"))


def _sliding_verify(
    requests, limit, *, requested=True, gfx1250=True, gluon=True, pages=4, **kv
):
    """State a sliding-layer verify leaves for the model's merge at ``SGLANG_MUSE_SWA_ONE_LAUNCH=limit``: a
    ``SwaOneLaunch``, or the partials of a split-KV kernel (None once merged). ``kv``: heads or page size of the cache."""
    heads, page = kv.get("heads", 4), kv.get("page", 16)
    q = torch.empty((requests * 8, 8 * heads, 64), dtype=torch.bfloat16, device="meta")
    cache = torch.empty(
        (pages, page, heads, 64), dtype=aiter_backend.fp8_dtype, device="meta"
    )
    scale = torch.empty(1, device="meta")

    def split_kernel(*args, defer_reduce=False, **kwargs):
        return ("partial", "maximum", "denom") if defer_reduce else None

    stack = contextlib.ExitStack()
    with stack:
        for name in ("swa_verify_splitkv", "gqa_verify_splitkv", "gqa_verify_splitkv_2kv"):  # fmt: skip
            stack.enter_context(patch.object(aiter_backend, name, side_effect=split_kernel))  # fmt: skip
        stack.enter_context(patch.object(aiter_backend, "_MUSE_SWA_ONE_LAUNCH", limit))
        stack.enter_context(
            patch.object(aiter_backend, "_is_gfx1250_device", return_value=gfx1250)
        )
        stack.enter_context(
            patch.object(aiter_backend, "_muse_swa_one_launch_supported", return_value=gluon)
        )
        stack.enter_context(patch.object(merge.DEFERRAL, "requested", requested))
        handled = aiter_backend._muse_verify_attention(
            q, cache, cache, None, None, 8, torch.empty(requests, dtype=torch.int64, device="meta"), None,
            torch.empty((requests, 4), dtype=torch.int32, device="meta"), 0.125, (2046, 0), 0, scale, scale, None,
            _KERNELS,
        )  # fmt: skip
    assert handled
    return merge.DEFERRAL.take()


class TestSwaOneLaunchDispatch(CustomTestCase):
    def _one_launch(self, *args, **kwargs):
        return isinstance(_sliding_verify(*args, **kwargs), merge.SwaOneLaunch)

    def test_default_and_opt_out(self):
        limit = aiter_backend._MUSE_SWA_ONE_LAUNCH
        self.assertEqual(limit, 16)
        self.assertTrue(self._one_launch(16, limit))
        self.assertFalse(self._one_launch(17, limit))
        self.assertFalse(any(self._one_launch(n, 0) for n in range(1, 25)))

    def test_missing_async_copy_ops(self):
        from triton.experimental.gluon.language import amd

        with patch.object(amd, "gfx1250", None, create=True):
            self.assertFalse(aiter_backend._muse_swa_one_launch_supported.__wrapped__())

    def test_takes_up_to_the_limit_and_at_most_16_requests(self):
        for limit, largest in ((1, 1), (8, 8), (16, 16), (64, 16)):
            with self.subTest(limit=limit):
                taken = [n for n in range(1, 25) if self._one_launch(n, limit)]
                self.assertEqual(taken, list(range(1, largest + 1)))

    def test_leaves_other_calls_to_the_split_kernels(self):
        self.assertTrue(self._one_launch(4, 16))
        for name, other in (
            ("merged in the kernel", dict(requested=False)),
            ("another device", dict(gfx1250=False)),
            ("missing Gluon support", dict(gluon=False)),
            ("2 KV heads per rank", dict(heads=2)),
            ("32-token pages", dict(page=32)),
            ("cache of 2 GB", dict(pages=2**31 // (16 * 4 * 64))),
        ):
            with self.subTest(name):
                self.assertFalse(self._one_launch(4, 16, **other))

    def test_says_once_which_batches_run_in_one_launch(self):
        with (
            patch.object(aiter_backend, "_muse_verify_v2_logged", set()),
            self.assertLogs(aiter_backend.logger, "INFO") as logs,
        ):
            for requests in (5, 5, 16, 17):
                _sliding_verify(requests, 16)
        said = [
            r.getMessage() for r in logs.records if "in one launch" in r.getMessage()
        ]
        self.assertEqual(
            said,
            [
                f"Muse verify sliding layers in one launch: num_seqs={n}"
                for n in (5, 16)
            ],
        )

    def test_merge_runs_the_deferred_call(self):
        state = _sliding_verify(4, 16)
        gate, result = object(), torch.zeros(32, 2048)
        with patch.object(
            one_launch, "muse_swa_one_launch", MagicMock(return_value=result)
        ) as launch:
            out = merge.verify_reduce_norm_gate(
                state, (4, 8, 2048), torch.bfloat16, gate, 1e-5
            )
        launch.assert_called_once_with(state, gate, 1e-5)
        self.assertEqual(out.shape, (4, 8, 2048))
        self.assertIsNone(merge.DEFERRAL.state)


if __name__ == "__main__":
    unittest.main()
