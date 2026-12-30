"""``dflash_draft_prep_full``: the draft prep that also fills the draft graph's inputs, against ``dflash_draft_prep`` and
the copies it replaces."""

import unittest

import torch

from sglang.kernels.ops.attention.dflash_draft_verify_metadata import (
    fill_draft_verify_metadata,
)
from sglang.kernels.ops.speculative.dflash_draft_prep import dflash_draft_prep
from sglang.kernels.ops.speculative.dflash_draft_prep_full import dflash_draft_prep_full
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd-mi35x")

DEV, BLOCK, HIDDEN, WIDTH, WINDOW = "cuda", 8, 3072, 9000, 1024


class TestDFlashDraftPrepFull(CustomTestCase):
    def check(self, bs, page, with_meta):
        full = torch.randint(1, 5000, (70, WIDTH), device=DEV, dtype=torch.int32)
        to_swa = torch.randperm(5000, device=DEV)
        table = torch.randn(300, HIDDEN, device=DEV, dtype=torch.bfloat16)
        rows = torch.randperm(70, device=DEV)[:bs]
        seq = torch.randint(1, WIDTH - 2 * BLOCK, (bs,), device=DEV, dtype=torch.int64)
        seq[0] = WINDOW + 5  # (a window that starts inside a page)

        def outputs():
            return {
                "block_ids_out": torch.full((bs, BLOCK), -7, device=DEV),
                "positions_out": torch.full((bs, BLOCK), -7, device=DEV),
                "cache_loc_out": torch.full((bs, BLOCK), -7, device=DEV),
                "embeds_out": torch.zeros(
                    bs * BLOCK, HIDDEN, device=DEV, dtype=torch.bfloat16
                ),
                "draft_req_to_token": torch.full(
                    (70, WINDOW + 128), -7, device=DEV, dtype=torch.int32
                ),
                "draft_lens_out": torch.full((bs,), -7, device=DEV, dtype=torch.int32),
            }

        common = dict(
            bonus_tokens=torch.randint(0, 300, (bs,), device=DEV),
            prefix_lens=seq,
            req_pool_indices=rows,
            req_to_token=full,
            mask_token_id=299,
            table=table,
            window=WINDOW,
            page_size=page,
            full_to_swa=to_swa,
        )
        want, got = outputs(), outputs()
        lens = dflash_draft_prep(**common, **want)
        loc = to_swa[want["cache_loc_out"].view(-1)]
        want_slots = {
            "input_ids": want["block_ids_out"].view(-1),
            "positions": want["positions_out"].view(-1),
            "out_cache_loc": loc,
            "req_pool_indices": rows,
            "seq_lens": lens.long(),
        }
        slots = {k: torch.full_like(v, -7) for k, v in want_slots.items()}
        swa_loc = torch.full_like(loc, -7)

        def buffers():
            names = ("kv_indptr", "kv_indices", "qo_indptr", "mask_indptr")
            types = (torch.int32, torch.int64, torch.int64, torch.int64)
            sizes = (4, 4096, 4, 4)
            return {
                k: torch.full((n,), -7, device=DEV, dtype=t)
                for k, t, n in zip(names, types, sizes)
            }

        meta, want_meta = buffers(), buffers()
        out = dflash_draft_prep_full(
            **common,
            **got,
            swa_loc_out=swa_loc,
            slots=slots,
            meta={**meta, "window": 0} if with_meta else None,
        )
        torch.testing.assert_close(out, lens, rtol=0, atol=0)
        for name in want:
            self.assertTrue(torch.equal(got[name], want[name]), name)
        for name in want_slots:
            self.assertTrue(torch.equal(slots[name], want_slots[name]), name)
        self.assertTrue(torch.equal(swa_loc, loc))
        if with_meta:
            fill_draft_verify_metadata(
                bs=bs,
                seq_lens=lens,
                req_pool_indices=rows,
                req_to_token=want["draft_req_to_token"],
                num_tokens_per_req=BLOCK,
                window_size=None,
                window_kv_indptr=None,
                window_kv_indices=None,
                window_kv_offsets=None,
                **want_meta,
            )
        for name in meta:
            self.assertTrue(torch.equal(meta[name], want_meta[name]), name)

    def test_one_request_with_metadata(self):
        torch.manual_seed(0)
        for page in (1, 64):
            self.check(1, page, True)

    def test_several_requests(self):
        torch.manual_seed(1)
        for bs in (1, 2, 3, 9, 16, 64):
            for page in (1, 64):
                self.check(bs, page, False)


if __name__ == "__main__":
    unittest.main()
