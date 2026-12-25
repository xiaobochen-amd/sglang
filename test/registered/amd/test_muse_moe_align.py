"""Prefill-width MoE slot alignment of the Triton Muse MoE (``moe_align_block_size_triton``) against the torch one:
the same blocks per expert in the same order, and the same slots in each expert's segment. The block labels are split
over the kernel's programs, so the cases cover chunks up to 32K tokens and experts that get no or few slots."""

import unittest

import torch

from sglang.srt.rocm_muse_spark import muse_moe_triton as moe
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd")


@unittest.skipUnless(
    torch.cuda.is_available() and torch.version.hip, "requires an AMD GPU"
)
class TestMuseMoeAlign(unittest.TestCase):
    def test_matches_torch(self):
        gen = torch.Generator().manual_seed(0)
        for tokens, experts, block_m in (
            (2048, 64, 64),
            (2049, 32, 128),
            (16384, 64, 128),
            (16001, 64, 64),
            (32768, 64, 128),
        ):
            for skew in (0.0, 6.0):
                with self.subTest(
                    tokens=tokens, experts=experts, block_m=block_m, skew=skew
                ):
                    # skew leaves some experts without a slot and gives a few of them most
                    weight = torch.rand(256, generator=gen).pow(skew) + 1e-9
                    ids = torch.multinomial(
                        weight.expand(tokens, 256), 8, generator=gen
                    ).to("cuda", torch.int32)
                    slots, owner, total = moe.moe_align_block_size_triton(
                        ids, experts, 64, block_m
                    )
                    ref_slots, ref_owner, ref_total = moe.moe_align_block_size_torch(
                        ids, experts, 64, block_m
                    )
                    rows = int(ref_total)
                    self.assertEqual(int(total), rows)
                    blocks = rows // block_m
                    self.assertTrue(torch.equal(owner[:blocks], ref_owner[:blocks]))
                    # any order within an expert's segment
                    label = owner[:blocks].long().repeat_interleave(block_m)
                    key = label * (ids.numel() + 1)
                    self.assertTrue(
                        torch.equal(
                            (key + slots[:rows]).sort().values,
                            (key + ref_slots[:rows]).sort().values,
                        )
                    )


if __name__ == "__main__":
    unittest.main()