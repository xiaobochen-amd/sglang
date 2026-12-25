"""Length-balanced full-layer Muse Spark verify on gfx1250 against float64 attention, as a decode step runs it: through
the attention backend's dispatch, merged together with the output norm and gate.

Guards, at the batch sizes the balanced launch takes (5 to 64 requests, uneven contexts, with and without the padding
slot of a graph captured for a larger batch):

- without FP8 P (``SGLANG_ROCM_MUSE_VERIFY_FP8=0``) every request is within BF16 rounding of float64 attention, so no
  key tile is skipped, read twice or read for another request;
- with FP8 P no request is further from float64 than on the kernel that splits every request equally;
- a request without keys gives zeros and leaves the others alone;
- a graph captured on one batch and replayed on other lengths and pages equals the eager call.

Block-table entries no kernel may read point at a page of NaN.
"""

import itertools
import unittest

import torch

from sglang.srt.utils.device import is_gfx1250_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=90, suite="base-b-test-1-gpu-small-amd")

DEVICE = "cuda"
BF16, FP8 = torch.bfloat16, torch.float8_e4m3fn
HQ, HK, D, QL, PAGE = (
    32,
    4,
    64,
    8,
    16,
)  # one TP4 rank; 8 tokens per request; 16-key pages
SCALE, EPS = 0.125, 1e-5
BALANCED = frozenset(("full_v2", "full_v2_bal"))
EQUAL_SPLITS = frozenset(("full_v2",))
# relative L2 error of one request after the norm and gate: BF16 P and a BF16 output / FP8 P
EXACT_TOL, FP8_TOL = 1e-2, 0.15

# (cached contexts, padding slots)
BATCHES = [
    ([600000, 130000, 57, 9000, 64], 0),
    ([7, 100000, 8184, 500, 20000, 56], 0),
    ([40000] * 3 + [300000] + [40000] * 3, 0),
    ([400000, 150000, 3000, 120, 100, 20000, 8, 64000], 0),
    ([56, 57, 119, 120, 121, 8184, 8185, 250000, 300000], 1),
    ([1, 5000, 5000, 600000, 5000, 5000, 5000, 5000, 5000, 5000, 7], 1),
    ([1, 7, 8, 9, 55, 127, 128, 248, 500, 1024, 100000, 30000, 200000], 1),
    ([1000 * 2**i for i in range(9)] + [16, 40, 90, 500, 2040], 0),
    ([60000] * 7 + [300000] + [60000] * 7, 1),
    ([300000, 9000, 6000, 3000, 2500, 2000, 1800, 1500] * 2, 0),
    (
        [
            250000,
            1,
            7,
            8,
            9,
            55,
            56,
            57,
            119,
            120,
            121,
            127,
            128,
            248,
            500,
            8184,
            64000,
        ],
        1,
    ),
    ([3000] * 11 + [200000] + [3000] * 7, 1),
    ([150000, 90000, 40000, 20000, 9000, 4000, 2000, 1000, 600, 300, 100] * 2, 0),
    ([30000] * 22 + [400000], 1),
    ([8185, 127, 1024, 9, 1, 8184, 120, 16, 15, 121, 250000, 32] * 2, 0),
    ([20000] * 13 + [350000] + [9000, 1, 128] * 4, 2),
    ([12000, 60000, 7, 2040, 150000] * 7 + [300, 90000], 3),
    ([6000] * 30 + [200000, 8, 100000] + [15000] * 28, 3),
]


class Batch:
    """FP8 K / V pool with random page placement and one verify batch on it. ``contexts``: cached keys per request
    (the 8 new ones come on top), None for a request without keys. Pool page 0 is the page of the padding slots."""

    def __init__(self, contexts, padding=0, width=None, seed=0):
        gen = torch.Generator().manual_seed(seed)
        lengths = [0 if c is None else c + QL for c in contexts]
        pages = [-(-n // PAGE) for n in lengths]
        total = sum(pages) + 2
        kv = [
            (torch.randn(total, PAGE, HK, D, generator=gen) * 60).clamp(-448, 448)
            for _ in range(2)
        ]
        self.k, self.v = (x.to(FP8).to(DEVICE) for x in kv)
        for x in (self.k, self.v):
            x.view(torch.uint8)[-1] = 0x7F  # NaN
        self.k_scale = torch.tensor([0.011], device=DEVICE)
        self.v_scale = torch.tensor([0.013], device=DEVICE)
        slots = len(contexts) + padding
        table = torch.full((slots, width or max(pages)), total - 1, dtype=torch.int32)
        order = torch.randperm(total - 2, generator=gen).to(torch.int32) + 1
        for i, (n, taken) in enumerate(zip(pages, order.split(pages))):
            table[i, :n] = taken
        table[len(contexts) :, 0] = 0
        self.lengths = lengths + [2 * QL] * padding
        self.table = table.to(DEVICE)
        self.seq_lens = torch.tensor(self.lengths, device=DEVICE)
        rows = slots * QL
        self.q = (torch.randn(rows, HQ, D, generator=gen) * 3).to(DEVICE, BF16)
        # a view into a wider tensor, as the gate slice of the fused QKV projection
        gate = torch.randn(rows, HQ // 8, 8 * D + 32, generator=gen) * 2
        self.gate = gate.to(DEVICE, BF16)[:, :, : 8 * D]

    def copy_(self, other):
        for name in ("k", "v", "table", "seq_lens", "q", "gate"):
            getattr(self, name).copy_(getattr(other, name))

    def expected(self):
        """float64: causal attention over each request's keys, rounded to BF16 as the merge does, RMS-normalized per
        head and gated."""
        out = torch.zeros(len(self.lengths), QL, HQ, D, dtype=torch.float64)
        for i, n in enumerate(self.lengths):
            if n == 0:
                continue
            at = torch.arange(n, device=DEVICE)
            page = self.table[i, at // PAGE].long()
            k, v = (
                x[page, at % PAGE].to(torch.float32).double() * scale.double()
                for x, scale in ((self.k, self.k_scale), (self.v, self.v_scale))
            )
            q = self.q[i * QL : (i + 1) * QL].double().view(QL, HK, HQ // HK, D)
            hidden = at[None, :] > (n - QL + torch.arange(QL, device=DEVICE))[:, None]
            for h in range(HK):
                score = torch.einsum("tgd,kd->tgk", q[:, h], k[:, h]) * SCALE
                score = score.masked_fill(hidden[:, None], float("-inf"))
                y = torch.einsum("tgk,kd->tgd", score.softmax(-1), v[:, h])
                out[i, :, h * (HQ // HK) : (h + 1) * (HQ // HK)] = y.cpu()
        x = out.to(BF16).double()
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS)
        return x * self.gate.double().cpu().reshape(x.shape).sigmoid()

    def verify(self, kernels):
        """[requests, 8, heads, 64] after the norm and gate, on the kernel the backend picks from ``kernels``."""
        from sglang.kernels.ops.attention import verify_reduce_norm_gate as merge
        from sglang.srt.layers.attention import aiter_backend

        merge.DEFERRAL.requested = True
        try:
            handled = aiter_backend._muse_verify_attention(
                self.q, self.k, self.v, None, None, QL, self.seq_lens, None, self.table, SCALE, (-1, -1), 0,
                self.k_scale, self.v_scale, None, kernels,
            )  # fmt: skip
        finally:
            merge.DEFERRAL.requested = False
        assert handled
        state = merge.DEFERRAL.take()
        # only the balanced kernel hands over its segment table
        assert (len(state) == 5) == ("full_v2_bal" in kernels)
        y = merge.verify_reduce_norm_gate(
            state, (self.q.shape[0], HQ * D), BF16, self.gate, EPS
        )
        return y.view(len(self.lengths), QL, HQ, D)


def _errors(out, expected):
    """Relative L2 error per request."""
    out = out.double().cpu()
    norm = expected.flatten(1).norm(dim=1).clamp_min(1e-30)
    return (out - expected).flatten(1).norm(dim=1) / norm


@unittest.skipUnless(is_gfx1250_supported(), "requires an AMD gfx1250 GPU")
class TestMuseVerifyBalancedGfx1250(CustomTestCase):
    def test_exact_mode_matches_float64(self):
        for seed, (contexts, padding) in enumerate(BATCHES):
            with self.subTest(requests=len(contexts), padding=padding):
                batch = Batch(contexts, padding, seed=seed)
                error = _errors(batch.verify(BALANCED), batch.expected())
                self.assertTrue(bool((error < EXACT_TOL).all()), error.tolist())

    def test_fp8_mode_is_as_close_as_equal_splits(self):
        fp8 = {"full_v2_fp8"}
        for seed, (contexts, padding) in enumerate(BATCHES):
            with self.subTest(requests=len(contexts), padding=padding):
                batch = Batch(contexts, padding, seed=seed)
                expected = batch.expected()
                error = _errors(batch.verify(BALANCED | fp8), expected)
                equal = _errors(batch.verify(EQUAL_SPLITS | fp8), expected)
                close = (error < FP8_TOL) & (error < 1.25 * equal + 5e-3)
                self.assertTrue(
                    bool(close.all()), list(zip(error.tolist(), equal.tolist()))
                )

    def test_request_without_keys_is_zero(self):
        batch = Batch([3000, None, 100, 20000, None, 8, 500, 1500, 40], 1, seed=11)
        for kernels in (BALANCED, BALANCED | {"full_v2_fp8"}):
            with self.subTest(kernels=sorted(kernels)):
                out = batch.verify(kernels)
                self.assertEqual(int(out[[1, 4]].count_nonzero()), 0)
                error = _errors(out, batch.expected())
                tol = FP8_TOL if "full_v2_fp8" in kernels else EXACT_TOL
                self.assertTrue(bool((error < tol).all()), error.tolist())

    def test_graph_replay_follows_the_lengths(self):
        lengths = [100000, 8, 5000, 2047, 64, 12000, 120, 3000, 500, 40]
        kernel_sets = (BALANCED, BALANCED | {"full_v2_fp8"})
        for requests, kernels in itertools.product((5, 10, 20, 40), kernel_sets):
            captured = (lengths * 4)[:requests]
            # the long request moves to another slot; same total, so both batches fit the captured pool
            replayed = captured[3:] + captured[:3]
            with self.subTest(requests=requests, kernels=sorted(kernels)):
                batch = Batch(captured, width=8192, seed=21)
                other = Batch(replayed, width=8192, seed=22)
                expected = other.verify(kernels).clone()
                self.assertFalse(torch.equal(batch.verify(kernels), expected))
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out = batch.verify(kernels)
                batch.copy_(other)
                graph.replay()
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(out, expected))


if __name__ == "__main__":
    unittest.main()
