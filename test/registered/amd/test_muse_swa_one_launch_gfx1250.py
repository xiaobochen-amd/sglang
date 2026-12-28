"""One-launch sliding-layer verify of Muse Spark on gfx1250 against float64 attention, as a decode step runs it: through
the attention backend's dispatch, finished together with the output norm and gate.

Guards, at 1 to 16 requests with contexts shorter than, around and far beyond the 2047-key window:

- every head of every token is within BF16 rounding of float64 attention over exactly the keys it sees. The first and the
  last of them and their neighbours outside the window carry weight, so a window that is off by one key fails;
- pages in front of the window (freed by then) and behind the context are never read: they are NaN;
- V arrives by asynchronous loads while the scores are computed, and the output has the same bits every time;
- a graph captured on one batch and replayed on other lengths and pages equals the eager call.
"""

import unittest
from unittest.mock import patch

import torch

from sglang.srt.utils.device import is_gfx1250_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd")

DEVICE = "cuda"
BF16, FP8 = torch.bfloat16, torch.float8_e4m3fn
# one TP4 rank; 8 tokens per request; 16-key pages
HQ, HK, D, QL, PAGE, WINDOW = 32, 4, 64, 8, 16, 2047
SCALE, EPS = 0.125, 1e-5  # as served: SCALE is compiled into the kernel
KERNELS = frozenset(("swa_splitkv", "swa_gqa", "full_v2"))
TOL = 7e-3  # relative error of one head of one token (root mean square over its 64 values)

# keys per request, the 8 tokens under verification included
LENGTHS = [
    [8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 33, 40, 47, 48, 49, 64],
    [2039, 2045, 2046, 2047, 2048, 2053, 2054, 2055, 2056, 2061, 2062, 2063, 2064],
    [4096 + i for i in range(16)],  # every start of the window within a page
    [100003, 64, 2300, 700, 20000],
    *(
        [8 + (977 * n * n + 1553 * i * i + 311 * i * n) % 7000 for i in range(n)]
        for n in range(1, 17)
    ),
]


def _seen(length, token):
    """(first, last) key that verify token ``token`` of a request attends to."""
    last = length - QL + token
    return max(last - WINDOW + 1, 0), last


class Batch:
    """FP8 K / V pool with random page placement and one verify batch on it."""

    def __init__(self, lengths, seed=0):
        gen = torch.Generator().manual_seed(seed)
        pages = [-(-n // PAGE) for n in lengths]
        unreadable = sum(pages)
        self.lengths = lengths
        q = torch.randn(len(lengths) * QL, HQ, D, generator=gen)
        q = (q / q.square().mean(-1, keepdim=True).sqrt()).to(BF16)
        k, v = (
            torch.full((unreadable + 1, PAGE, HK, D), 0x7F, dtype=torch.uint8).view(FP8)
            for _ in range(2)
        )
        # as wide as the table of a server with 1M tokens of context
        table = torch.full((len(lengths), 65538), unreadable, dtype=torch.int32)
        placed = torch.randperm(unreadable, generator=gen).split(pages)
        for i, (n, page) in enumerate(zip(lengths, placed)):
            keys = torch.randn(n, HK, D, generator=gen)
            keys = keys / keys.square().mean(-1, keepdim=True).sqrt()
            for t in range(QL):
                first, last = _seen(n, t)
                query = q[i * QL + t].float().view(HK, HQ // HK, D)[:, seed % 8]
                for at in {first - 1, first, last, last + 1}:
                    if 0 <= at < n:
                        keys[at] += 0.6 * query
            at = torch.arange(n)
            k[page[at // PAGE], at % PAGE] = (keys * 8).to(FP8)
            v[page[at // PAGE], at % PAGE] = (
                torch.randn(n, HK, D, generator=gen) * 6
            ).to(FP8)
            table[i, : len(page)] = page.to(torch.int32)
            table[i, : _seen(n, 0)[0] // PAGE] = unreadable
        self.q, self.k, self.v = q.to(DEVICE), k.to(DEVICE), v.to(DEVICE)
        self.table = table.to(DEVICE)
        self.seq_lens = torch.tensor(lengths, device=DEVICE)
        self.k_scale = torch.tensor([0.1875], device=DEVICE)
        # every fourth batch has values so small that the epsilon of the norm counts
        self.v_scale = torch.tensor([0.3 if seed % 4 else 0.0006], device=DEVICE)
        # the last of the four parts of a QKV + gate row, as the fused projection returns it
        gate = torch.randn(len(q), 1, 4608, generator=gen)
        self.gate = gate.to(DEVICE, BF16)[:, :, -HQ * D :]

    def copy_(self, other):
        for name in ("q", "k", "v", "table", "seq_lens", "gate"):
            getattr(self, name).copy_(getattr(other, name))

    def expected(self):
        """float64 attention of each token over the keys it sees, RMS-normalized per head and gated."""
        out = torch.zeros(len(self.q), HQ, D, dtype=torch.float64, device=DEVICE)
        for row in range(len(self.q)):
            i, t = divmod(row, QL)
            first, last = _seen(self.lengths[i], t)
            at = torch.arange(first, last + 1, device=DEVICE)
            page = self.table[i, at // PAGE].long()
            k = self.k[page, at % PAGE].to(torch.float32).double() * self.k_scale
            v = self.v[page, at % PAGE].to(torch.float32).double() * self.v_scale
            q = self.q[row].double().view(HK, HQ // HK, D)
            weights = (torch.einsum("hgd,khd->hgk", q, k) * SCALE).softmax(-1)
            out[row] = torch.einsum("hgk,khd->hgd", weights, v).reshape(HQ, D)
        out = out * torch.rsqrt(out.square().mean(-1, keepdim=True) + EPS)
        return out * self.gate.double().reshape(out.shape).sigmoid()

    def verify(self):
        """[tokens, heads, 64] after the norm and gate, on the kernel the backend picks."""
        from sglang.kernels.ops.attention import verify_reduce_norm_gate as merge
        from sglang.srt.layers.attention import aiter_backend

        merge.DEFERRAL.requested = True
        try:
            with patch.object(aiter_backend, "_MUSE_SWA_ONE_LAUNCH", 16):
                handled = aiter_backend._muse_verify_attention(
                    self.q, self.k, self.v, None, None, QL, self.seq_lens, None, self.table, SCALE, (WINDOW - 1, 0),
                    0, self.k_scale, self.v_scale, None, KERNELS,
                )  # fmt: skip
        finally:
            merge.DEFERRAL.requested = False
        assert handled
        state = merge.DEFERRAL.take()
        assert isinstance(state, merge.SwaOneLaunch)
        y = merge.verify_reduce_norm_gate(
            state, (len(self.q), HQ * D), BF16, self.gate, EPS
        )
        return y.view(-1, HQ, D)


def _worst_error(out, expected):
    """Largest relative error of a head of a token."""
    difference = (out.double() - expected).square().mean(-1).sqrt()
    return float((difference / expected.square().mean(-1).sqrt()).nan_to_num(9).max())


@unittest.skipUnless(is_gfx1250_supported(), "requires an AMD gfx1250 GPU")
class TestMuseSwaOneLaunchGfx1250(CustomTestCase):
    def test_matches_float64(self):
        for seed, lengths in enumerate(LENGTHS):
            with self.subTest(lengths=lengths):
                batch = Batch(lengths, seed)
                self.assertLess(_worst_error(batch.verify(), batch.expected()), TOL)

    def test_repeats_have_the_same_bits(self):
        for requests in (1, 5, 16):
            # two batches in turn: the output buffer still holds the other one's rows
            batches = [
                Batch([3000 - 170 * i for i in range(requests)], seed)
                for seed in (31, 32)
            ]
            first = [batch.verify().clone() for batch in batches]
            self.assertFalse(torch.equal(*first))
            different = sum(
                not torch.equal(batches[i % 2].verify(), first[i % 2])
                for i in range(4000)
            )
            with self.subTest(requests=requests):
                self.assertEqual(different, 0)

    def test_graph_replay_follows_the_lengths(self):
        lengths = [9000, 8, 2047, 2054, 64, 5000, 120, 3000, 500, 40, 2050, 2300]
        for requests in (3, 5, 12):
            captured = lengths[:requests]
            # the same total, so both batches fit the captured pool
            batch, other = Batch(captured, 21), Batch(captured[2:] + captured[:2], 22)
            expected = other.verify().clone()
            with self.subTest(requests=requests):
                self.assertFalse(torch.equal(batch.verify(), expected))
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out = batch.verify()
                batch.copy_(other)
                graph.replay()
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(out, expected))


if __name__ == "__main__":
    unittest.main()
