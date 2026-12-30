"""``verify_meta_fill_fused``: the verify graph's metadata and input copies in one launch, against the separate copies and
``verify_meta_fused``."""

import unittest

import torch

from sglang.kernels.ops.attention.verify_meta_fused import (
    fill_folds,
    verify_meta_fill_fused,
    verify_meta_fused,
)
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd-mi35x")

DEV, BLOCK, PAGE, PAGES = "cuda", 8, 64, 2100


class TestVerifyMetaFillFused(CustomTestCase):
    def check(self, bs):
        n = bs * BLOCK
        slots_total = 50000
        full = torch.randint(
            0, slots_total, (70, PAGE * PAGES), device=DEV, dtype=torch.int32
        )
        to_swa = torch.randperm(slots_total, device=DEV)
        sources = {
            "input_ids": torch.randint(0, 9999, (n,), device=DEV),
            "positions": torch.randint(0, 9999, (n,), device=DEV),
            "out_cache_loc": torch.randint(0, slots_total, (n,), device=DEV),
            "req_pool_indices": torch.randperm(70, device=DEV)[:bs],
            "seq_lens": torch.randint(1, PAGE * PAGES - BLOCK, (bs,), device=DEV),
        }
        sources["seq_lens"][0] = 1024 * PAGE - BLOCK  # (ends with the first block)

        def buffers():
            return {
                "page_table": torch.full(
                    (bs, PAGES), -7, device=DEV, dtype=torch.int32
                ),
                "swa_page_table": torch.full(
                    (bs, PAGES), -7, device=DEV, dtype=torch.int32
                ),
                "qo_indptr": torch.full((bs + 2,), -7, device=DEV, dtype=torch.int32),
                "seqlen_k": torch.full((bs,), -7, device=DEV),
                "seqlen_k_i32": torch.full((bs,), -7, device=DEV, dtype=torch.int32),
            }

        common = dict(
            req_to_token=full,
            draft_num=BLOCK,
            page_size=PAGE,
            max_blocks=PAGES,
            swa_slot_mapping=to_swa,
        )
        want, got = buffers(), buffers()
        verify_meta_fused(
            bs=bs,
            req_pool_indices=sources["req_pool_indices"],
            seq_lens=sources["seq_lens"],
            **common,
            **want,
        )
        slots = {k: torch.full_like(v, -7) for k, v in sources.items()}
        fill = [(slots[k], sources[k]) for k in sources]
        self.assertTrue(fill_folds(fill))
        swa_loc = torch.full((n,), -7, device=DEV)
        verify_meta_fill_fused(
            fill=fill,
            out_cache_loc=slots["out_cache_loc"],
            swa_out_cache_loc=swa_loc,
            req_pool_indices=slots["req_pool_indices"],
            seq_lens=slots["seq_lens"],
            **common,
            **got,
        )
        for name in want:
            self.assertTrue(torch.equal(got[name], want[name]), name)
        for name in sources:
            self.assertTrue(torch.equal(slots[name], sources[name]), name)
        self.assertTrue(torch.equal(swa_loc, to_swa[sources["out_cache_loc"]]))

    def test_matches_the_separate_launches(self):
        torch.manual_seed(0)
        for bs in (1, 2, 3, 9, 16, 64):
            self.check(bs)


if __name__ == "__main__":
    unittest.main()
