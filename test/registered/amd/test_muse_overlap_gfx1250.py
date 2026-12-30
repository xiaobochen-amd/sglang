"""Muse Spark on the overlapping gfx1250 kernels (SGLANG_ROCM_MUSE_OVERLAP).

CPU: a server configuration that the kernels cannot serve is refused at startup, with what it needs. gfx1250, one GPU:
the prefill's dense products and router scores match the BF16 / FP32 products at full and ragged row counts, and experts
laid out by memory die return the same bits as in aiter's order, also after a move between places. The kernels are built by
the hipcc in PATH, that of ROCm 10.1 or later, unless SGLANG_ROCM_MUSE_OVERLAP_HIPCC or _CODE_DIR names another.
"""

import functools
import math
import types
import unittest
from unittest.mock import patch

import torch

from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.rocm_muse_spark import overlap_gfx1250
from sglang.srt.utils.device import is_gfx1250_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=120, suite="base-b-test-1-gpu-small-amd")

_EXPERTS, _SIZE = 64, 4096


class TestMuseOverlapStartup(CustomTestCase):
    def _needs(self, **changes):
        ns = types.SimpleNamespace
        values = dict(
            tp_size=4,
            kv_cache_dtype="fp8_e4m3",
            speculative_algorithm="DFLASH",
            chunked_prefill_size=8192,
            max_prefill_tokens=8192,
            max_running_requests=64,
            decode_bs=[1, 64],
            prefill=Backend.DISABLED,
            enable_mixed_chunk=False,
            enable_lora=False,
            page_size=128,
            units=256,
            window=2048,
            k_scale=None,
            whole=(1, 5),
        )
        self.assertLessEqual(changes.keys(), values.keys())
        v = ns(**{**values, **changes})
        graph = ns(decode=ns(bs=v.decode_bs), prefill=ns(backend=v.prefill))
        contexts = dict(
            get_parallel=ns(
                tp_size=v.tp_size, moe_ep_size=4, pp_size=1, attn_dp_size=1
            ),
            get_schedule=v,
            get_spec=ns(
                speculative_algorithm=v.speculative_algorithm,
                speculative_num_draft_tokens=8,
            ),
            get_exec=ns(graph=ns(cuda_graph_config=graph)),
            get_model=v,
            get_lora=ns(enable_lora=v.enable_lora, lora_paths=None),
        )
        k_scale = None if v.k_scale is None else torch.tensor([v.k_scale])
        layers = [
            ns(
                mlp=ns(experts=ns(gfx1250_a8w4=())),
                self_attn=ns(
                    rotary_emb=None if i in v.whole else object(),
                    scaling=0.125,
                    scale_query_by=5.4730064863875,
                    attn=ns(
                        sliding_window_size=-1 if i in v.whole else v.window - 1,
                        k_scale=k_scale,
                    ),
                ),
            )
            for i in range(10)
        ]
        patches = [
            patch(f"sglang.srt.runtime_context.{name}", return_value=value)
            for name, value in contexts.items()
        ]
        patches.append(
            patch(
                "torch.cuda.get_device_properties",
                return_value=ns(gcnArchName="gfx1250", multi_processor_count=v.units),
            )
        )
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        return overlap_gfx1250._unsupported(ns(layers=layers, _ffn_boundaries=[None]))

    def test_supported(self):
        self.assertEqual(self._needs(), [])

    def test_refused(self):
        for name, value, said in (
            ("tp_size", 8, "--tp-size 4"),
            ("kv_cache_dtype", "auto", "--kv-cache-dtype fp8_e4m3"),
            ("speculative_algorithm", None, "--speculative-algorithm DFLASH"),
            ("chunked_prefill_size", 16384, "--chunked-prefill-size 8192"),
            ("max_prefill_tokens", 16384, "--max-prefill-tokens 8192"),
            ("max_running_requests", 128, "--max-running-requests 64"),
            ("decode_bs", [1, 128], "--cuda-graph-max-bs-decode 64"),
            ("prefill", Backend.FULL, "--cuda-graph-backend-prefill disabled"),
            ("enable_mixed_chunk", True, "no --enable-mixed-chunk"),
            ("enable_lora", True, "no LoRA"),
            ("page_size", 16, "--page-size 64"),
            ("page_size", 96, "--page-size 64"),
            ("units", 128, "256 compute units, not 128"),
            ("window", 4096, "a sliding window of 2048"),
            ("k_scale", 0.25, "K scales"),
            ("whole", (5, 6), "whole-context layers"),
        ):
            with self.subTest(name=name, value=value):
                needs = self._needs(**{name: value})
                self.assertEqual(len(needs), 1)
                self.assertIn(said, needs[0])


def _rounded(x: torch.Tensor) -> torch.Tensor:
    """What a matrix is worth in FP64 once it is MXFP8 (one exponent for 32 values)."""
    blocks = x.double().view(x.shape[0], -1, 32)
    most = blocks.abs().amax(-1, keepdim=True).clamp(min=1e-37)
    power = torch.ceil(torch.log2(most / torch.finfo(torch.float8_e4m3fn).max))
    codes = (blocks * torch.exp2(-power)).float().to(torch.float8_e4m3fn)
    return (codes.double() * torch.exp2(power)).view_as(x)


def _shares(score: torch.Tensor, place: torch.Tensor) -> torch.Tensor:
    """exp(score) [.., keys] in FP8 with one exponent for the 64 keys of a block of positions, over their sum."""
    score, out = score / math.log(2), torch.zeros_like(score)
    for block in (place // 64).unique().tolist():
        at = (place // 64 == block).nonzero().flatten()
        power = score[..., at].amax(-1, keepdim=True).clamp(min=-100).ceil() - 7
        codes = torch.exp2(score[..., at] - power).float().to(torch.float8_e4m3fn)
        out[..., at] = codes.double() * torch.exp2(power)
    return out / out.sum(-1, keepdim=True)


@unittest.skipUnless(is_gfx1250_supported(), "requires a gfx1250 GPU")
class TestMuseOverlapKernels(CustomTestCase):
    def setUp(self):
        self.device = torch.device("cuda", 0)
        self.random = torch.Generator(self.device).manual_seed(1)

    def _normal(self, *shape):
        return torch.randn(*shape, device=self.device, generator=self.random)

    def test_prefill_dense_products(self):
        from sglang.srt.rocm_muse_spark.overlap_gfx1250.decode import _quantized
        from sglang.srt.rocm_muse_spark.overlap_gfx1250.kernels import (
            dense_prompt_gfx1250 as dense,
        )
        from sglang.srt.rocm_muse_spark.overlap_gfx1250.kernels.runtime import (
            mxfp8_rows,
        )

        for columns, inputs in ((18432, 8192), (4096, 8192), (8192, 4096)):
            weight = (self._normal(columns, inputs) * 0.02).bfloat16()
            codes, scales = _quantized(weight)
            for rows in (20, 33, 129, 700, 2047, 2048, 3001, 4096):
                with self.subTest(columns=columns, rows=rows):
                    x = self._normal(rows, inputs).bfloat16()
                    xc, xs = mxfp8_rows(x).split([rows * inputs, rows * inputs // 32])
                    paired = torch.zeros(
                        rows + rows % 2, inputs, dtype=torch.uint8, device=self.device
                    )
                    paired[:rows] = xc.view(rows, inputs)
                    paired = (
                        paired.view(-1, 2, inputs // 128, 128)
                        .transpose(1, 2)
                        .reshape(-1, inputs)
                        .contiguous()
                    )
                    y = torch.full(
                        (rows, columns),
                        float("nan"),
                        dtype=torch.bfloat16,
                        device=self.device,
                    )
                    dense.product(paired, xs.view(rows, -1), codes, scales, y)
                    want = x.float() @ weight.float().T
                    self.assertLess((y.float() - want).norm() / want.norm(), 0.06)

    def test_prefill_router_scores(self):
        from sglang.srt.rocm_muse_spark.overlap_gfx1250.decode import _planes
        from sglang.srt.rocm_muse_spark.overlap_gfx1250.prefill import router, scores

        weight = self._normal(256, 8192) * 0.02
        planes = _planes(weight)
        for rows in (20, 161, 256, 257, 900, 2048, 3001, 4096):
            with self.subTest(rows=rows):
                x = self._normal(max(rows, router.FIRST_ROWS), 8192).bfloat16()
                got = scores(x, rows, planes).double().sum(0)
                want = x[:rows].double() @ weight.double().T
                self.assertLess((got - want).norm() / want.norm(), 1e-5)

    def _attention_chain(
        self, requests: int, early: bool, contexts: list[int], paired: bool = False
    ):
        """The heads of 12 layers, window and whole context in turn, each from the QKV product of its own rows: as MXFP8
        bytes [layer], and what goes into them. ``early``: a barrier behind every fourth layer only.
        ``paired``: every other pair of layers finds K and V side by side in the pools."""
        from sglang.srt.rocm_muse_spark.overlap_gfx1250.decode import _quantized
        from sglang.srt.rocm_muse_spark.overlap_gfx1250.kernels import (
            dense_fp8_gfx1250 as dense,
        )
        from sglang.srt.rocm_muse_spark.overlap_gfx1250.kernels import (
            runtime,
        )
        from sglang.srt.rocm_muse_spark.overlap_gfx1250.kernels.attention_gfx1250 import (
            DecodeAttention,
        )

        ns, device, page = types.SimpleNamespace, self.device, 128
        self.random.manual_seed(3)
        rows, pages = 8 * requests, max(contexts) // page + 2
        weight = (self._normal(4608, 8192) * 0.02).bfloat16()
        codes, scales = _quantized(weight)
        qkvg = ns(weight=codes, packed_weight_scale=scales)
        used = requests * pages
        fp8 = torch.float8_e4m3fn
        pools = [self._normal(used * page, 4, 64).to(fp8) for _ in range(2)]
        caches = [runtime.KVPools(*pools, page, runtime.SPLIT)] * 2
        if paired:
            both = torch.stack([p.view(torch.uint8) for p in pools], 2)
            halves = both.view(used, 2, page // 2, 512).unbind(1)
            halves = [h.reshape(-1, 4, 64).clone() for h in halves]
            caches[1] = runtime.KVPools(*halves, page, runtime.PAIRED)
        table = torch.randperm(used, device=device, generator=self.random)
        table = table.view(requests, pages).int()
        old = torch.tensor(contexts, device=device)
        positions = (old[:, None] + torch.arange(8, device=device)).view(-1)
        request = torch.arange(requests, device=device).repeat_interleave(8)
        slots = table[request, positions // page].long() * page + positions % page
        angle = torch.outer(
            torch.arange(pages * page, device=device).double(),
            1e4 ** (-torch.arange(0, 64, 2, device=device).double() / 64),
        )
        rope = ns(cos_sin_cache=torch.cat([angle.cos(), angle.sin()], -1).float())
        batch = runtime.DecodeBatch(
            caches[0],
            table,
            (old + 8).int(),
            torch.arange(0, rows + 1, 8, device=device).int(),
            8,
            slots,
        )
        one = torch.ones(1, device=device)
        kinds = [
            ns(
                rotary_emb=rope if window else None,
                rms_norm_eps=1e-5,
                scaling=5.4730064863875 / 8,
                attn=ns(sliding_window=window, _k_scale=one, _v_scale=one),
            )
            for window in (2048, 0)
        ]
        xs = [self._normal(rows, 8192).bfloat16() for _ in range(12)]
        words = [runtime.mxfp8_rows(x) for x in xs]
        product = dense.Dense(ns(real=None, keep=lambda *_: None), device)
        attention = DecodeAttention(device)
        reader, got, held = ns(takes_codes=True, waits=True), [], []
        runtime.set_early_rows(rows if early else 0)
        self.addCleanup(runtime.set_early_rows, 0)
        runtime.clear_tags()
        product.new_step(), attention.new_step()
        if early:
            for cache in caches:
                here = batch._replace(kv_cache=cache)
                attention.plan_ahead(kinds, positions, [here] * 2)
        for i, (x, own) in enumerate(zip(xs, words)):
            there = runtime.Rows(x, codes=own, own_words=True)
            q = product(qkvg, there, attention)
            here = batch._replace(kv_cache=caches[i // 2 % 2])
            heads = attention(kinds[i % 2], q, positions, here, reader)
            held.append(heads.codes)
            if not early or i % 4 == 3:
                got += [h.clone() for h in held]
                held.clear()
        torch.cuda.synchronize()
        return got, (xs, weight, pools, table, old, slots, rope)

    def test_attention_reads_ahead(self):
        """Steps that keep a barrier in every fourth layer: the same bits, and close to the attention in FP64."""
        for contexts in (
            [60],
            [3000],
            [133000],
            [70, 40000],
            [3000, 2047, 9000, 20000],
        ):
            with self.subTest(contexts=contexts):
                want, given = self._attention_chain(len(contexts), False, contexts)
                for paired in (False, True):
                    got, _ = self._attention_chain(
                        len(contexts), True, contexts, paired
                    )
                    for i, (a, b) in enumerate(zip(got, want)):
                        self.assertTrue(torch.equal(a, b), f"layer {i}, {paired=}")
                xs, weight, *others = given
                same = ([_rounded(x) for x in xs[:2]], _rounded(weight), *others)
                for i, window in enumerate((2048, 0)):
                    exact = self._heads(given, i, window)
                    rounding = _rounded(self._heads(same, i, window, True).float())
                    least = ((rounding - exact).norm() / exact.norm()).item()
                    off = ((self._value(want[i]) - exact).norm() / exact.norm()).item()
                    self.assertLess(off, 1.1 * least, f"layer {i}")

    @staticmethod
    def _value(codes) -> torch.Tensor:
        """[rows, 2048] FP64 of heads in MXFP8 bytes: all codes, then one exponent for 32 values."""
        rows = codes.numel() // (2048 + 64)
        codes, scales = codes.view(torch.uint8).split([rows * 2048, rows * 64])
        codes = codes.view(rows, 64, 32).view(torch.float8_e4m3fn).double()
        return (codes * torch.exp2(scales.view(rows, 64, 1).double() - 127)).flatten(1)

    def _heads(self, given, i: int, window: int, fp8: bool = False) -> torch.Tensor:
        """The heads of layer ``i`` in FP64 [rows, 2048]; ``fp8``: Q, the rows' own K and V and the shares of the
        keys rounded as the kernels do."""
        xs, weight, (keys, values), table, old, slots, rope = given
        rows, eps = xs[i].shape[0], 1e-5
        q, k, v, gate = (xs[i].double() @ weight.double().T).split(
            [2048, 256, 256, 2048], 1
        )
        q, k, v, gate = (t.view(rows, -1, 64) for t in (q, k, v, gate))

        def normed(t):
            return t / (t.square().mean(-1, keepdim=True) + eps).sqrt()

        q, k = normed(q), normed(k)
        out = torch.empty(rows, 32, 64, dtype=torch.float64, device=self.device)
        for r, n in enumerate(old.tolist()):
            at = slice(8 * r, 8 * r + 8)
            place = torch.arange(n + 8, device=self.device)
            seen = table[r, place // 128].long() * 128 + place % 128
            ks, vs = keys[seen].double(), values[seen].double()
            mine, new = q[at], k[at]
            if window:
                cs, sn = rope.cos_sin_cache[place[n:]].double().chunk(2, -1)

                def turned(t):
                    a, b = t[..., 0::2], t[..., 1::2]
                    c, s = cs[:, None], sn[:, None]
                    return torch.stack([a * c - b * s, a * s + b * c], -1).flatten(-2)

                mine, new = turned(mine), turned(new)
            own = (mine, new, v[at])
            if fp8:
                own = (t.float().to(torch.float8_e4m3fn).double() for t in own)
            mine, ks[n:], vs[n:] = own
            score = (
                torch.einsum("thgd,khd->thgk", mine.view(8, 4, 8, 64), ks)
                * 5.4730064863875
                / 8
            )
            back = place[n:, None] - place[None]
            hidden = (back < 0) | ((back >= window) if window else (back < 0))
            score.masked_fill_(hidden[:, None, None], -torch.inf)
            share = _shares(score, place) if fp8 else score.softmax(-1)
            out[at] = torch.einsum("thgk,khd->thgd", share, vs).reshape(8, 32, 64)
        return (normed(out) * gate.sigmoid()).flatten(1)

    def test_products_of_sets(self):
        """Matrices whose inputs are cut over a set of workgroups; a second launch adds up their parts."""
        from sglang.srt.rocm_muse_spark.overlap_gfx1250.decode import _quantized
        from sglang.srt.rocm_muse_spark.overlap_gfx1250.kernels import runtime
        from sglang.srt.rocm_muse_spark.overlap_gfx1250.kernels.dense_wide_gfx1250 import (
            Wide,
        )
        from sglang.srt.rocm_muse_spark.overlap_gfx1250.kernels.draft_tile_gfx1250 import (
            TileProducts,
        )
        from sglang.srt.rocm_muse_spark.overlap_gfx1250.kernels.draft_wide_gfx1250 import (
            WideProducts,
        )

        wide, tiles, qkv = (
            make(self.device) for make in (WideProducts, TileProducts, Wide)
        )
        runtime.clear_tags()

        def eight_bit(x, w):
            rows = runtime.Rows(x, codes=runtime.mxfp8_rows(x))
            return qkv(*_quantized(w), rows).x

        cases = [
            (functools.partial(wide, form), columns, inputs, rows, 0.004)
            for form, columns, inputs in (
                ("down", 8192, 7168),
                ("coefs", 2048, 8192),
                ("qkv", 2560, 8192),
            )
            for rows in (72, 128)
        ]
        cases += [
            (functools.partial(tiles, "down"), 8192, 7168, n, 0.004) for n in (136, 256)
        ]
        cases += [(eight_bit, 4608, 8192, rows, 0.06) for rows in (136, 512)]
        for product, columns, inputs, rows, limit in cases:
            with self.subTest(columns=columns, rows=rows):
                x = self._normal(rows, inputs).bfloat16()
                w = (self._normal(columns, inputs) * 0.02).bfloat16()
                want = x.double() @ w.double().T
                for _ in range(2):  # the marks of the call before are still there
                    off = (product(x, w).double() - want).norm() / want.norm()
                    self.assertLess(off.item(), limit)

    def _draft_half(self, rows: int):
        """The draft's feed-forward half: (what the kernels send, FP64 on the same matrices) [rows, 8192]."""
        from sglang.srt.rocm_muse_spark.overlap_gfx1250.kernels import runtime
        from sglang.srt.rocm_muse_spark.overlap_gfx1250.kernels.draft_half_gfx1250 import (
            FeedForwardHalf,
        )

        self.random.manual_seed(5)
        x = self._normal(rows, 8192).bfloat16()
        project = (self._normal(2048, 8192) * 0.002).bfloat16()
        gate_up = (self._normal(2 * 7168, 8192) * 0.02).bfloat16()
        down = (self._normal(8192, 7168) * 0.02).bfloat16()
        before, behind = (self._normal(2, 8192) * 0.3 for _ in range(2))
        box = torch.full((4, 64, 4, 2, 8192), -1, dtype=torch.int16, device=self.device)
        addresses = torch.tensor([b.data_ptr() for b in box], device=self.device)
        comm = types.SimpleNamespace(
            rank=2,
            gate=lambda _: (0, 0),
            keep=lambda *_: None,
            outbox=lambda _: addresses.data_ptr(),
        )
        half = FeedForwardHalf(comm, self.device)
        runtime.clear_tags()
        half(x, project, before, behind, gate_up, down)
        torch.cuda.synchronize()
        sent = box[:, :rows, 2, 0].view(torch.bfloat16)
        self.assertTrue(all(torch.equal(sent[0], other) for other in sent[1:]))

        first = torch.arange(rows, device=self.device) % 8 == 0
        coefs = (x.double() @ project.double().T).bfloat16().double()
        coefs = coefs.view(rows, 4, 512).repeat_interleave(16, -1).unbind(1)

        def convolved(v, table, c0, c1):
            last = torch.where(first[:, None], 0.0, v.roll(1, 0))
            return (table[0].double() + c0) * v + (table[1].double() + c1) * last

        inner = convolved(x.double(), before, *coefs[:2]).bfloat16().double()
        gate, up = (inner @ gate_up.double().T).bfloat16().double().chunk(2, 1)
        inner = (torch.nn.functional.silu(gate).bfloat16().double() * up).bfloat16()
        out = convolved(inner.double() @ down.double().T, behind, *coefs[2:])
        return sent[0].double(), out

    def test_draft_half(self):
        for rows in (8, 16, 24, 40, 64):
            with self.subTest(rows=rows):
                got, want = self._draft_half(rows)
                self.assertLess(((got - want).norm() / want.norm()).item(), 0.004)

    def _experts(self, raw):
        from sglang.srt.rocm_muse_spark.overlap_gfx1250.decode import _Experts

        def view(t, stride):
            per = t.numel() // _EXPERTS
            shape = _EXPERTS, stride, per // stride
            return torch.empty(0, dtype=torch.uint8, device=t.device).set_(
                t.untyped_storage(), 0, shape, (per, 1, stride)
            )

        strides = _SIZE * 8, _SIZE * 8, _SIZE, _SIZE
        return _Experts(*(view(t, s) for t, s in zip(raw, strides)))

    def _run(self, experts, rows=2048):
        from sglang.srt.rocm_muse_spark.overlap_gfx1250.kernels import (
            experts_prompt_gfx1250 as kernels,
        )

        random = torch.Generator(self.device).manual_seed(5)

        def ints(low, high, *shape, dtype=torch.uint8):
            return torch.randint(
                low, high, shape, dtype=dtype, device=self.device, generator=random
            )

        expert = ints(0, _EXPERTS, rows * 8, dtype=torch.int64)
        order = torch.sort(expert, stable=True)[1].int()
        count = torch.bincount(expert, minlength=_EXPERTS).int()
        first = torch.nn.functional.pad(count.cumsum(0), (1, 0)).int()
        x, scales = ints(0, 256, rows, _SIZE // 2), ints(120, 126, rows, _SIZE // 32)
        mid = kernels.up(
            x, scales, experts.w13, experts.scale13, count, first, order, experts.near
        )
        return kernels.down(
            *mid, experts.w2, experts.scale2, count, first, experts.near
        ).clone()

    def test_experts_by_die(self):
        from sglang.srt.rocm_muse_spark.overlap_gfx1250.decode import OverlapLayers
        from sglang.srt.rocm_muse_spark.overlap_gfx1250.kernels.near_weights_gfx1250 import (
            place_,
        )

        n = _EXPERTS * _SIZE * _SIZE
        raw = [
            torch.randint(
                low,
                high,
                (size,),
                dtype=torch.uint8,
                device=self.device,
                generator=self.random,
            )
            for low, high, size in (
                (0, 256, n),
                (0, 256, n // 2),
                (118, 124, n // 16),
                (118, 124, n // 32),
            )
        ]
        laid = [t.clone() for t in raw]
        plain, near = self._experts(raw), self._experts(laid)
        if not place_(near.w13, near.w2):
            self.skipTest("this memory does not follow the rule of the dies")
        near = near._replace(near=True)
        want = self._run(plain)
        self.assertTrue(want.isfinite().all())
        self.assertTrue(torch.equal(self._run(near), want))

        source = list(range(256))
        source[3], source[9], source[20], source[63] = 9, 3, 63, 20
        source[5] = 70  # from another rank, whose place 6 looks like this rank's
        for t in (*raw, *laid):
            places = t.view(_EXPERTS, -1)
            before = places.clone()
            for p in (3, 5, 9, 20, 63):
                places[p] = before[source[p] % _EXPERTS]
        OverlapLayers._reordered(near, 0, source)
        self.assertTrue(torch.equal(self._run(near), self._run(plain)))

    def test_experts_of_long_steps(self):
        """More rows than one launch takes, all of whose routes meet on this rank: every route's bits are those of a step of a
        part of the rows."""
        from sglang.srt.rocm_muse_spark.overlap_gfx1250.kernels import (
            experts_prompt_gfx1250 as kernels,
        )

        n = _EXPERTS * _SIZE * _SIZE
        raw = [
            torch.randint(
                *(low, high, (size,)),
                dtype=torch.uint8,
                device=self.device,
                generator=self.random,
            )
            for low, high, size in (
                (0, 256, n),
                (0, 256, n // 2),
                (118, 124, n // 16),
                (118, 124, n // 32),
            )
        ]
        experts = self._experts(raw)
        part = kernels.MAX_ROWS
        for rows in (part + 1, kernels.MOST_ROWS):
            shares = torch.rand(
                rows, _EXPERTS, device=self.device, generator=self.random
            )
            shares[:, :4] *= 1.5  # some experts have more routes than others
            picks = shares.topk(8, dim=1).indices
            codes = torch.randint(
                0,
                256,
                (rows, _SIZE // 2),
                dtype=torch.uint8,
                device=self.device,
                generator=self.random,
            )
            scales = torch.randint(
                118,
                124,
                (rows, _SIZE // 32),
                dtype=torch.uint8,
                device=self.device,
                generator=self.random,
            )

            def run(rows_of: slice) -> torch.Tensor:
                """[rows, 8, _SIZE]: the result of every route."""
                mine = picks[rows_of].reshape(-1)
                order = mine.argsort(stable=True)
                count = torch.bincount(mine, minlength=_EXPERTS).int()
                first = torch.zeros(_EXPERTS + 1, dtype=torch.int32, device=self.device)
                first[1:] = count.cumsum(0)
                mid = kernels.up(
                    *(codes[rows_of].contiguous(), scales[rows_of].contiguous()),
                    *(experts.w13, experts.scale13, count, first, order.int()),
                )
                out = kernels.down(*mid, experts.w2, experts.scale2, count, first)
                back = torch.empty_like(out)
                back[order] = out
                return back.view(-1, 8, _SIZE)

            with self.subTest(rows=rows):
                got = run(slice(None))
                self.assertTrue(got.isfinite().all())
                for at in range(0, rows, part // 2):
                    piece = slice(at, min(at + part // 2, rows))
                    self.assertTrue(
                        torch.equal(got[piece], run(piece)), f"rows {piece}"
                    )

    def _picks(self, rows, few):
        """Eight experts of 256 for every row, from a pool of eight (``few``) or from all."""
        random = torch.Generator().manual_seed(rows)
        pool = torch.randperm(256, generator=random)
        if few:
            pool = torch.tensor([67, 73, 84, 5, 200, 201, 202, 203])
        picks = [torch.randperm(len(pool), generator=random)[:8] for _ in range(rows)]
        return pool[torch.stack(picks)].to(self.device)

    @staticmethod
    def _away(kernels, groups, ticks):
        """The text of an experts' launch in which the workgroups ``groups`` begin only after ``ticks`` of 10 ns, and that counts
        the shares which others take over."""
        begin = "  lbar();\n"
        take = "        if (!claims.take(share)) continue;\n"
        source = kernels._SOURCE
        at = source.index(begin, source.index("void expert_layer"))
        stay = (
            f"  if (w == 0 && ({groups})) for (const long long since = wall_clock64(); "
            f"wall_clock64() - since < {ticks};) __builtin_amdgcn_s_sleep(64);\n"
        )
        source = source[:at] + stay + source[at:]
        count = "        if (!l) __hip_atomic_fetch_add(claims.counters + 48, 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);\n"
        assert source.count(take) == 1
        return source.replace(take, take + count)

    def _launches(self, kernels, chain, case):
        """``chain(defines)``: (the results of its launches, the shares taken over). The same with groups that come late or last."""
        want, taken = chain(())
        self.assertEqual(taken, 0)
        self.assertTrue(want[0].any())
        self.assertTrue(all(torch.equal(w, want[0]) for w in want))
        late, last = "((number * 37 + ib * 13) % 200) * 100", 2_000_000
        for i, (groups, after) in enumerate(
            (
                ("ib >= 248", last),  # one on every chiplet, behind all others
                ("ib % 5 == 2", late),
                ("ib < 40", late),  # these sum the rows
                ("(ib & 7) == 5", last),  # a whole chiplet
                ("ib != 100", last),
            )
        ):
            with (
                self.subTest(case=case, groups=groups, after=after),
                patch.object(kernels, "_SOURCE", self._away(kernels, groups, after)),
            ):
                got, taken = chain((f"-DAWAY_{i}=1",))
                self.assertTrue(all(torch.equal(g, want[0]) for g in got))
                if after == last:  # (a late group may still be in time)
                    self.assertGreater(taken, 0)
                if i == 0:
                    self.assertEqual(taken, 8 * len(got))

    def test_experts_without_all_groups(self):
        """HIP does not promise that all workgroups of a launch run at once: whichever of the experts' groups stay away, for however
        long, the others finish without them, and the result has the same bits."""
        from sglang.srt.rocm_muse_spark.overlap_gfx1250.kernels import (
            expert_layer_bf16_gfx1250 as plain,
        )
        from sglang.srt.rocm_muse_spark.overlap_gfx1250.kernels import (
            expert_layer_gfx1250 as coded,
        )
        from sglang.srt.rocm_muse_spark.overlap_gfx1250.kernels import (
            runtime,
        )
        from sglang.srt.rocm_muse_spark.overlap_gfx1250.kernels.front_gfx1250 import (
            Front,
            route_table,
        )

        copies, rank, places = 32, 1, _EXPERTS + 32
        area = _SIZE * _SIZE
        parts = (
            (0, 256, area),
            (118, 124, area // 16),
            (0, 256, area // 2),
            (118, 124, area // 32),
        )
        strides = _SIZE * 8, _SIZE, _SIZE * 8, _SIZE
        weights = []
        for (low, high, per), stride in zip(parts, strides):
            all_ = torch.randint(
                low,
                high,
                (places * per,),
                dtype=torch.uint8,
                device=self.device,
                generator=self.random,
            )
            weights.append(
                all_.view(places, -1)[:_EXPERTS]
                .view(_EXPERTS, per // stride, stride)
                .mT
            )
        packed_weights = []
        for outputs in (2 * _SIZE, _SIZE):
            w = (self._normal(_EXPERTS, outputs, _SIZE) * 0.02).bfloat16()
            w = plain.pack_experts(w)
            packed_weights.append(torch.cat([w, w[: w.numel() // 2]]))
        front, layer = Front(self.device), coded.ExpertLayer(self.device)
        packed = plain.PackedExpertLayer(self.device)
        front.numbers(), layer.ring(copies, rank), packed.ring(copies, rank)
        tally = torch.zeros(64, dtype=torch.int32, device=self.device)
        experts = torch.arange(256)
        slots = torch.where(experts // _EXPERTS == rank, experts % _EXPERTS, -1)
        table = route_table(torch.zeros(256, device=self.device), slots.to(self.device))
        norm, factor = self._normal(2, _SIZE).abs().add(0.5)
        self.addCleanup(runtime.set_early_rows, 0)

        def inputs(rows, few):
            logits = torch.full((rows, 256), -6.0, device=self.device)
            logits.scatter_(1, self._picks(rows, few), self._normal(rows, 8))
            return logits, self._normal(rows, _SIZE).bfloat16()

        def begin(rows):
            runtime.set_early_rows(rows)
            runtime.clear_tags()
            front.new_step(), layer.new_step(), packed.new_step()

        for held in (copies, 0):
            for rows, few in ((16, True), (39, False)) if held else ((16, True),):
                logits, pooled = inputs(rows, few)

                def chain(defines, launches=8):
                    begin(rows)
                    out = []
                    for k in range(launches):
                        routed = front.rows(
                            *(logits, pooled, table, norm, 1e-5),
                            factor=1.0,
                            division_eps=1e-15,
                            copies=held,
                        )
                        x, _ = layer(
                            *(routed, *weights, factor, 1e-8),
                            codes=True,
                            near=True,
                            marks=True,
                            barrier=k % 4 == 3,
                            tally=tally if held else None,
                            defines=defines,
                        )
                        out.append(x.codes)
                        if k % 4 == 3:  # the next four launches reset these places
                            out[-4:] = [o.clone() for o in out[-4:]]
                    torch.cuda.synchronize()
                    size = layer.few._size(rows) // 4
                    words = layer.few.memory.view(torch.int32)[48::size][:8]
                    return out, int(words.sum()) + 8

                self._launches(coded, chain, (held, rows))
            for rows, few in ((72, False),) if held else ():
                logits, pooled = inputs(rows, few)
                summed = (logits.double() * 2**36).round().long() + (16 << 58)

                def chain(defines):
                    begin(0)
                    front.parts[:rows].copy_(summed)
                    routed = front.rows(
                        *(None, pooled, table, norm, 1e-5),
                        factor=1.0,
                        division_eps=1e-15,
                        plain=True,
                        copies=held,
                    )
                    x, _ = packed(
                        *(routed, *packed_weights, factor, 1e-8),
                        codes=True,
                        tally=tally if held else None,
                        defines=defines,
                    )
                    torch.cuda.synchronize()
                    return [x.x.clone()], int(packed.counts[0].view(-1)[48])

                self._launches(plain, chain, ("BF16", held, rows))


class TestMuseOverlapDraftRefusals(CustomTestCase):
    """Which drafts and steps the draft's kernels leave to SGLang's; needs no GPU."""

    def test_whole_context_layer(self):
        from sglang.srt.rocm_muse_spark.overlap_gfx1250.draft import DraftBlock

        weight = torch.zeros(2, 2, dtype=torch.bfloat16)
        for window, refused in ((2047, False), (-1, True), (None, True)):
            attn = types.SimpleNamespace(
                qkv_proj=types.SimpleNamespace(bias=None),
                v_scale=None,
                attention_sink_bias=None,
                sliding_window_size=window,
            )
            block = types.SimpleNamespace(
                wqkv=weight,
                wo=weight,
                gate_up=weight,
                down=weight,
                convs=[(weight,)],
                attn=attn,
                score_bound=0.0,
            )
            why = DraftBlock.refusal(block)
            self.assertEqual(why is not None, refused, (window, why))

    def test_context_beside_the_last_two_layers(self):
        from sglang.srt.rocm_muse_spark.overlap_gfx1250.decode import OverlapLayers

        layers = types.SimpleNamespace(
            context=types.SimpleNamespace(chain=types.SimpleNamespace(max_rows=39)),
            context_from=8,
            model=types.SimpleNamespace(layers=range(62)),
        )
        with patch("torch.cuda.is_current_stream_capturing", return_value=True):
            for captured, beside in (
                ([1, 16, 30, 45, 59], True),
                ([1, 16, 30, 45, 60], False),
                ([1, 16, 30, 59], False),
                ([], False),
            ):
                found = OverlapLayers.has_context(layers, 8, captured)
                self.assertEqual(found, beside, captured)


if __name__ == "__main__":
    unittest.main()
