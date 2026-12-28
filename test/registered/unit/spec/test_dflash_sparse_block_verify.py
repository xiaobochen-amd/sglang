"""Block verification on the DFlash sparse verify's top-k support (``--speculative-use-block-verification``).

On the same coins, the sparse chain accept (``sparse_chain_speculative_sampling(block_verification=True)``) must give
the dense Triton block kernel's (accepted drafts, bonus) and agree with a float64 numpy Algorithm 2; the one-launch
commit (``dflash_sparse_commit_gfx1250.sparse_commit``) must give the chain's outputs bit for bit, flag on and off.
"""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import triton
import triton.language as tl

from sglang.test.ci.ci_register import register_amd_ci, register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")
register_amd_ci(est_time=30, stage="base-b", runner_config="1-gpu-small-amd")

_INTERP = os.environ.get("TRITON_INTERPRET") == "1"
_TRITON_OK = torch.cuda.is_available() or _INTERP

V, TP, NS, KS, TOPK, SOFTCAP = 4096, 8, 8, 16, 64, 20.0
G = NS - 1
SHARD = V // TP
CASES = int(os.environ.get("BLK_TEST_CASES", "16"))


def _block_verify_ref(x, P, Q, u, u_final):
    """Algorithm 2 (Sun et al. 2024, arXiv:2403.10444) as the dense Triton kernel runs it, in float64: prefix weights
    r_i, a backward scan with coin u[i - 1] for prefix i, the residual of the longest accepted prefix for the bonus."""
    g = len(x) - 1
    r = [1.0]
    for i in range(1, g + 1):
        p, q = P[i - 1][x[i]], Q[i - 1][x[i]]
        r.append(min(r[-1] * p / q, 1.0) if q > 0 else 0.0)
    tau, scale = 0, 1.0
    for i in range(g, 0, -1):
        if u[i - 1] < r[i]:
            if i < g and 0.0 < r[i] < 1.0:
                res = np.maximum(r[i] * P[i] - Q[i], 0.0).sum()
                h = res / (res + 1.0 - r[i])
            else:
                h = r[i]
            if u[i - 1] < h:
                tau, scale = i, r[i]
                break
    if tau == g:
        dist = P[g]
    else:
        dist = np.maximum(scale * P[tau] - Q[tau], 0.0)
        if dist.sum() <= 0:
            dist = P[tau]
    return tau, int(
        np.searchsorted(np.cumsum(dist), u_final * dist.sum(), side="right")
    )


@triton.jit
def _tanh_interp(x):
    # the interpreter has no libdevice; every path compared here goes through this same tanh
    return 2.0 / (1.0 + tl.exp(-2.0 * x)) - 1.0


@unittest.skipUnless(_TRITON_OK, "needs a GPU or TRITON_INTERPRET=1")
class TestDFlashSparseBlockVerify(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from sglang.kernels.ops.speculative import dflash_sparse_commit_gfx1250 as pc
        from sglang.kernels.ops.speculative import dflash_sparse_verify as sv
        from sglang.kernels.ops.speculative import reject_sampling as rej

        cls.sv, cls.pc, cls.rej = sv, pc, rej
        cls.dev = "cuda" if torch.cuda.is_available() else "cpu"
        cls._patches = []
        if _INTERP:
            tanh = SimpleNamespace(tanh=_tanh_interp)
            for m in (sv, pc):
                cls._patches.append(patch.object(m, "libdevice", tanh))
            cls._patches.append(
                patch.object(
                    sv,
                    "radix_topk",
                    lambda s, k, sorted=True: torch.topk(s, k, dim=-1, sorted=sorted),
                )
            )
        for p in cls._patches:
            p.start()

    @classmethod
    def tearDownClass(cls):
        for p in cls._patches:
            p.stop()

    def _case(self, rng, top_k, temp):
        """Target rows from random logits; per row KS draft candidates mostly from the target's top tokens with q
        roughly aligned to p, sometimes an id off the support; the draft token sampled from q."""
        scale = float(rng.choice([2.0, 4.0, 8.0]))
        raw = torch.from_numpy(rng.normal(size=(NS, V)).astype(np.float32) * scale)
        capped = SOFTCAP * torch.tanh(raw / SOFTCAP)
        z = capped / temp
        kth = torch.topk(z, top_k, dim=-1).values[:, -1:]
        p = torch.softmax(
            torch.where(z >= kth, z, torch.full_like(z, float("-inf"))), dim=-1
        )
        top = torch.topk(capped, TOPK, dim=-1).indices
        cand = torch.zeros((1, NS), dtype=torch.int64)
        qids = torch.zeros((1, G, KS), dtype=torch.int64)
        qv = torch.zeros((1, G, KS), dtype=torch.float32)
        beta, sigma = (
            float(rng.choice([0.7, 1.0, 1.3])),
            float(rng.choice([0.2, 0.6, 1.2])),
        )
        for i in range(G):
            ids = top[i, : int(rng.integers(KS // 2, KS + 1))].tolist()
            while len(ids) < KS:
                c = int(rng.integers(0, V))
                if c not in ids:
                    ids.append(c)
            ids = torch.tensor(ids)[torch.from_numpy(rng.permutation(KS))]
            w = (p[i, ids].double() + 1e-4) ** beta * torch.from_numpy(
                np.exp(rng.normal(size=KS) * sigma)
            )
            q = (w / w.sum()).float()
            qids[0, i], qv[0, i] = ids, q
            cand[0, i + 1] = int(
                ids[int(rng.choice(KS, p=(q.double() / q.double().sum()).numpy()))]
            )
        u = torch.from_numpy(rng.random((1, G)).astype(np.float32))
        uf = torch.from_numpy(rng.random((1,)).astype(np.float32))
        temps = torch.full((1, 1), temp, dtype=torch.float32)
        topks = torch.full((1,), top_k, dtype=torch.int32)
        d = self.dev
        return (
            raw.to(d),
            capped,
            cand.to(d),
            qids.to(d),
            qv.to(d),
            u.to(d),
            uf.to(d),
            temps.to(d),
            topks.to(d),
        )

    def _chain(self, raw, cand, qids, qv, u, uf, temps, topks, block):
        sv = self.sv
        g = torch.cat(
            [
                sv.pack_shard_topk(
                    raw[:, s * SHARD : (s + 1) * SHARD].contiguous(),
                    max_top_k=TOPK,
                    col_offset=s * SHARD,
                )
                for s in range(TP)
            ],
            0,
        )
        sup_vals, sup_ids = sv.merge_shard_topk(
            g, world=TP, softcap=SOFTCAP, max_top_k=TOPK
        )
        kw = dict(block_verification=True) if block else {}
        cl, b = sv.sparse_chain_speculative_sampling(
            sup_vals=sup_vals, sup_ids=sup_ids, candidates=cand, q_ids=qids, q_vals=qv, temperatures=temps,
            top_ks=topks, max_top_k=TOPK, vocab_size=V, uniform_samples=u, uniform_samples_final=uf, **kw,
        )  # fmt: skip
        return int(cl[0]), int(b[0]), g, sup_vals, sup_ids

    def _commit(self, g, cand, qids, qv, u, uf, temps, topks, block):
        pc, d = self.pc, self.dev
        st = pc.SparseCommitState(torch.device(d))
        out_tokens = torch.full((1, NS), -7, dtype=torch.int64, device=d)
        acc = torch.full((1,), -7, dtype=torch.int32, device=d)
        nsl = torch.full((1,), -7, dtype=torch.int64, device=d)
        relay_seq = torch.full((4,), -7, dtype=torch.int64, device=d)
        relay_tok = torch.full((4,), -7, dtype=torch.int64, device=d)
        kw = dict(block_verification=True) if block else {}
        sup_v, sup_i, cl, b, ct = pc.sparse_commit(
            gathered=g, world=TP, softcap=SOFTCAP, max_top_k=TOPK, candidates=cand, q_ids=qids, q_vals=qv,
            temperatures=temps, top_ks=topks, vocab_size=V, uniform_samples=u, uniform_samples_final=uf,
            prefix_lens=torch.tensor([1000], dtype=torch.int64, device=d), out_tokens=out_tokens,
            accept_lens_out=acc, new_seq_lens_out=nsl, state=st,
            future_indices=torch.tensor([2], dtype=torch.int64, device=d), relay_seq_lens=relay_seq,
            relay_tokens=relay_tok, hoist=False, **kw,
        )  # fmt: skip
        return dict(
            tau=int(cl[0]), bonus=int(b[0]), commit=int(ct[0]), out=out_tokens.cpu(), acc=int(acc[0]),
            nsl=int(nsl[0]), relay_seq=int(relay_seq[2]), relay_tok=int(relay_tok[2]), sup_v=sup_v, sup_i=sup_i,
            ticket=int(st.tickets[0]),
        )  # fmt: skip

    def _dense(self, capped, cand, qids, qv, u, uf, temps, topks):
        k = int(topks[0])
        z = capped / float(temps[0, 0])
        kth = torch.topk(z, k, dim=-1).values[:, -1:]
        p = torch.softmax(
            torch.where(z >= kth, z, torch.full_like(z, float("-inf"))), dim=-1
        )
        q = torch.zeros((1, G, V), dtype=torch.float32)
        q.scatter_(-1, qids.cpu(), qv.cpu())
        d = self.dev
        predicts = torch.full((NS,), -1, dtype=torch.int32, device=d)
        accept_index = torch.full((1, NS), -1, dtype=torch.int32, device=d)
        accept_num = torch.zeros((1,), dtype=torch.int32, device=d)
        retrive_index = torch.arange(NS, dtype=torch.int64, device=d).view(1, NS)
        nxt = torch.full((1, NS), -1, dtype=torch.int64, device=d)
        self.rej.chain_speculative_sampling_triton(
            predicts=predicts, accept_index=accept_index, accept_token_num=accept_num, candidates=cand,
            retrive_index=retrive_index, retrive_next_token=nxt, retrive_next_sibling=nxt, uniform_samples=u,
            uniform_samples_for_final_sampling=uf, target_probs=p.unsqueeze(0).contiguous().to(d),
            draft_probs=q.contiguous().to(d), threshold_single=1.0, threshold_acc=1.0, deterministic=True,
            block_verification=True,
        )  # fmt: skip
        n = int(accept_num[0])
        dense = (n, int(predicts[int(accept_index[0, n])]))
        x = [None] + [int(t) for t in cand[0, 1:].cpu()]
        P = [p[j].double().numpy() for j in range(NS)]
        Q = [q[0, j].double().numpy() for j in range(G)]
        ref = _block_verify_ref(x, P, Q, u[0].cpu().double().numpy(), float(uf[0]))
        return dense, ref

    def test_block_matches_dense_and_reference(self):
        rng = np.random.default_rng(1227)
        eq_dense = eq_ref = 0
        for t in range(CASES):
            top_k = TOPK if t % 4 else int(rng.integers(8, TOPK))
            temp = 1.0 if t % 3 else float(rng.choice([0.6, 1.3]))
            raw, capped, cand, qids, qv, u, uf, temps, topks = self._case(
                rng, top_k, temp
            )
            tau, bonus, g, sup_vals, sup_ids = self._chain(
                raw, cand, qids, qv, u, uf, temps, topks, True
            )
            dense, ref = self._dense(capped, cand, qids, qv, u, uf, temps, topks)
            eq_dense += (tau, bonus) == dense
            eq_ref += (tau, bonus) == ref
            for block in (True, False):
                if block:
                    want = (tau, bonus, sup_vals, sup_ids)
                else:
                    off = self._chain(raw, cand, qids, qv, u, uf, temps, topks, False)
                    want = (off[0], off[1], off[3], off[4])
                c = self._commit(g, cand, qids, qv, u, uf, temps, topks, block)
                with self.subTest(case=t, block=block):
                    self.assertEqual((c["tau"], c["bonus"]), want[:2])
                    self.assertEqual(c["commit"], 0)
                    self.assertEqual(c["acc"], c["tau"] + 1)
                    self.assertEqual(c["nsl"], 1000 + c["tau"] + 1)
                    self.assertEqual(
                        (c["relay_seq"], c["relay_tok"]), (c["nsl"], c["bonus"])
                    )
                    self.assertEqual(c["ticket"], 0)
                    exp = torch.cat(
                        [cand[0, 1 : 1 + c["tau"]].cpu(), torch.tensor([c["bonus"]])]
                    )
                    self.assertTrue(torch.equal(c["out"][0, : c["tau"] + 1], exp))
                    self.assertTrue(
                        torch.equal(c["sup_v"], want[2])
                        and torch.equal(c["sup_i"], want[3])
                    )
        self.assertEqual(
            eq_dense, CASES, "sparse block accept != the dense Triton block kernel"
        )
        # fp32 kernels vs the float64 reference: a coin within an ulp of a threshold may round the other way
        self.assertGreaterEqual(eq_ref, CASES - 1)


if __name__ == "__main__":
    unittest.main()
