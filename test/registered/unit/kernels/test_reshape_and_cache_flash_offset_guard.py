"""reshape_and_cache_flash computes its source element offset (token * stride +
head * D + d) in int32: a call whose last element passes 2^31 would read below
the source tensor instead of failing, so the launcher refuses it up front."""

import unittest

import torch

from sglang.kernels.ops.kvcache import cache_ops
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

HEADS, HEAD_DIM = 4, 64
# Largest call that fits: (n - 1) * 256 + 255 == 2^31 - 1.
MAX_TOKENS = 2**31 // (HEADS * HEAD_DIM)


def _src(num_tokens, token_stride=HEADS * HEAD_DIM):
    t = torch.empty((num_tokens, token_stride), dtype=torch.bfloat16, device="meta")
    return t[:, : HEADS * HEAD_DIM].view(num_tokens, HEADS, HEAD_DIM)


class TestReshapeAndCacheFlashOffsetGuard(CustomTestCase):
    def test_boundary(self):
        cache_ops._check_int32_source_offsets(_src(MAX_TOKENS), _src(MAX_TOKENS))
        with self.assertRaisesRegex(ValueError, "int32 source offset"):
            cache_ops._check_int32_source_offsets(
                _src(MAX_TOKENS + 1), _src(MAX_TOKENS + 1)
            )

    def test_value_stride_checked(self):
        # A value view with a wider row (e.g. a fused KV buffer) wraps first.
        n = MAX_TOKENS // 2 + 1
        with self.assertRaisesRegex(ValueError, "of value stride 512"):
            cache_ops._check_int32_source_offsets(_src(n), _src(n, token_stride=512))

    def test_launcher_refuses_before_launch(self):
        cache = torch.empty((1, 16, HEADS, HEAD_DIM), device="meta")
        slots = torch.empty(MAX_TOKENS + 1, dtype=torch.int64, device="meta")
        with self.assertRaisesRegex(ValueError, "int32 source offset"):
            cache_ops.launch_reshape_and_cache_flash(
                _src(MAX_TOKENS + 1), _src(MAX_TOKENS + 1), cache, cache, slots
            )


if __name__ == "__main__":
    unittest.main()
