"""``HostWordRing``: a step's tokens and accept lengths in host memory as tagged words, for one request and several."""

import unittest

import torch

from sglang.kernels.ops.memory.host_words import HostWordRing
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=20, suite="base-b-test-1-gpu-small-amd-mi35x")

BLOCK = 8


class TestHostWords(CustomTestCase):
    def test_tokens_and_lengths(self):
        torch.manual_seed(0)
        ring = HostWordRing()
        for bs in (1, 2, 3, 9, 16, 33, 64, 1, 9):
            n = bs * BLOCK
            region = torch.full((n + (bs + 1) // 2,), -7, device="cuda")
            tokens = torch.randint(0, 2**31 - 1, (n,), device="cuda")
            lens = torch.randint(1, BLOCK + 1, (bs,), device="cuda", dtype=torch.int32)
            region[:n] = tokens
            region[n:].view(torch.int32)[:bs] = lens
            got, got_lens, done = ring.put(region, torch.Size((n,)), lens.shape)
            done.synchronize()
            self.assertTrue(torch.equal(got, tokens.cpu()), bs)
            self.assertTrue(torch.equal(got_lens, lens.cpu()), bs)


if __name__ == "__main__":
    unittest.main()
