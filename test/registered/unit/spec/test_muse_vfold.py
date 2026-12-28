"""SGLANG_MUSE_VFOLD: each fold writes the same bits as the unfolded launch; the bit order is shared with sgl-amd-mono."""

import importlib
import os
import unittest
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_amd_ci, register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")
register_amd_ci(est_time=10, stage="base-b", runner_config="1-gpu-small-amd")

_TRITON_OK = torch.cuda.is_available() or os.environ.get("TRITON_INTERPRET") == "1"


class TestVfoldSwitch(unittest.TestCase):
    def _glue(self, value):
        from sglang.srt.utils import muse_glue

        env = {} if value is None else {"SGLANG_MUSE_VFOLD": value}
        with patch.dict(os.environ, env, clear=False):
            if value is None:
                os.environ.pop("SGLANG_MUSE_VFOLD", None)
            return importlib.reload(muse_glue)

    def tearDown(self):
        self._glue(None)

    def test_bits(self):
        # the monokernel side reads bit 4 on its own, so the bit order is a cross-repo contract
        for value, want in ((None, (0, 0, 0, 0)), ("5", (1, 0, 1, 0)), ("10", (0, 1, 0, 1))):
            g = self._glue(value)
            got = (g.VFOLD_META_HOIST, g.VFOLD_DRAFT_IN_PLACE, g.VFOLD_EPOCH_IN_LMHEAD, g.VFOLD_COMMIT_HOIST)
            self.assertEqual(got, tuple(map(bool, want)), value)

    def test_epoch_handoff_is_taken_once(self):
        # a second take must see None, or the runner would skip its own add and the launch would add twice
        g = self._glue("4")
        ep = torch.zeros(1, dtype=torch.int32)
        g.EPOCH_HANDOFF[0] = ep
        self.assertIs(g.take_epoch(), ep)
        self.assertIsNone(g.take_epoch())
        self.assertIsNone(g.EPOCH_HANDOFF[0])


@unittest.skipUnless(_TRITON_OK, "needs a GPU or TRITON_INTERPRET=1")
class TestVerifyMetaFillHoist(unittest.TestCase):
    """VFOLD & 1: the verify metadata launch with its slot copies' loads hoisted writes the same bits."""

    def _run(self, hoist, seed):
        from sglang.kernels.ops.attention.verify_meta_fused import (
            verify_meta_fill_fused,
        )

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        g = torch.Generator().manual_seed(seed)
        page, draft, pool_len, max_blocks = 16, 8, 512, 40
        req_to_token = torch.randint(0, 4096, (3, pool_len), generator=g).to(dev)
        swa_slot_mapping = torch.randint(0, 2048, (4096,), generator=g).to(dev)
        req_pool_indices = torch.tensor([1], dtype=torch.int64, device=dev)
        seq_lens = torch.tensor(
            [int(torch.randint(0, pool_len - draft, (1,), generator=g))], device=dev
        )
        out_cache_loc = torch.full((draft,), -5, dtype=torch.int64, device=dev)
        fill = [
            (torch.full((draft,), -1, dtype=torch.int64, device=dev),
             torch.randint(0, 1000, (draft,), generator=g).to(dev)),
            (out_cache_loc, torch.randint(-4096, 4096, (draft,), generator=g).to(dev)),
            (torch.full((3,), -1, dtype=torch.int64, device=dev),
             torch.randint(0, 1000, (3,), generator=g).to(dev)),
        ]  # fmt: skip
        outs = dict(
            swa_out_cache_loc=torch.full((draft,), -7, dtype=torch.int64, device=dev),
            page_table=torch.full((1, max_blocks), -7, dtype=torch.int32, device=dev),
            qo_indptr=torch.full((2,), -7, dtype=torch.int32, device=dev),
            swa_page_table=torch.full(
                (1, max_blocks), -7, dtype=torch.int32, device=dev
            ),
            seqlen_k=torch.full((1,), -7, dtype=torch.int64, device=dev),
            seqlen_k_i32=torch.full((1,), -7, dtype=torch.int32, device=dev),
        )
        verify_meta_fill_fused(
            fill=fill, out_cache_loc=out_cache_loc, req_to_token=req_to_token, req_pool_indices=req_pool_indices,
            seq_lens=seq_lens, draft_num=draft, page_size=page, max_blocks=max_blocks,
            swa_slot_mapping=swa_slot_mapping, hoist=hoist, **outs,
        )  # fmt: skip
        return [d.cpu() for d, _ in fill] + [v.cpu() for v in outs.values()]

    def test_hoist_is_bitwise(self):
        for seed in range(4):
            with self.subTest(seed=seed):
                for a, b in zip(self._run(False, seed), self._run(True, seed)):
                    self.assertTrue(torch.equal(a, b))


if __name__ == "__main__":
    unittest.main()
