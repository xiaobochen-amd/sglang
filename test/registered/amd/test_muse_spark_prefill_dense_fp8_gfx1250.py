"""Muse Spark's opt-in FP8 dense GEMMs for the sequence-parallel prefill on gfx1250.

The real model code runs on CPU tensors. aiter's WMMA kernel and the Triton row quantization are stand-ins; the
kernel's one enforces the operand rules of ``run_preshuffle_gemm_a8_gfx1250`` and reads the weight in aiter's
preshuffle layout, so a wrong layout, scale, tile or output buffer shows. The AMD suite is needed because the module
under test imports aiter."""

import os
import sys
import threading
import types
import unittest
from unittest import mock

import torch

from sglang.kernels.ops.gemm import fp8_prefill_gemm as fg
from sglang.srt.environ import envs
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.rocm_muse_spark import model as muse_model
from sglang.srt.rocm_muse_spark import sequence_parallel
from sglang.srt.rocm_muse_spark.sequence_parallel import SPShape
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd")

_CUS = 256
_WORLD = 4
_HIDDEN = 128
_Q = 32
_KV = 16
_ROWS = 48
_QKV_SHAPE = (_WORLD * (2 * _Q + 2 * _KV), _HIDDEN)
_O_SHAPE = (_HIDDEN, _WORLD * _Q)


def _rows_fp8(x):
    """``quantize_rows_fp8`` (activations) and ``quantize_weight`` (weights) without Triton."""
    assert x.dim() == 2 and x.dtype == torch.bfloat16
    amax = x.float().abs().amax(1).clamp_min(1e-20)
    return (x.float() * (448.0 / amax)[:, None]).to(fg.F8), amax / 448.0


class _Kernel:
    """aiter's ``run_preshuffle_gemm_a8_gfx1250`` on the CPU; keeps the tiles and output buffers it was given."""

    def __init__(self):
        self.calls = []
        self.lock = threading.Lock()

    def __call__(
        self,
        xq,
        wq,
        x_scale,
        w_scale,
        out,
        tile_m,
        tile_n,
        tile_k,
        *,
        num_buffers,
        m_warp,
        n_warp,
    ):
        (m, k), n = xq.shape, wq.shape[0]
        assert xq.dtype == wq.dtype == fg.F8 and out.dtype == torch.bfloat16
        assert wq.shape[1] == k and tuple(out.shape) == (m, n)
        assert xq.is_contiguous() and wq.is_contiguous() and out.stride(1) == 1
        assert x_scale.dtype == w_scale.dtype == torch.float32
        assert tuple(x_scale.shape) == (m,) and tuple(w_scale.shape) == (n,)
        if n >= 4096:  # the small Ulysses weights below are no real shapes
            assert n % tile_n == 0 and k % tile_k == 0 and k // tile_k >= num_buffers
        with self.lock:
            self.calls.append(
                (m, n, k, (tile_m, tile_n, tile_k, num_buffers, m_warp, n_warp), out)
            )
        # [N / 16, K / 16, 16, 16] blocks back to [N, K].
        rows = wq.view(torch.uint8).view(n // 16, k // 16, 16, 16)
        rows = rows.permute(0, 2, 1, 3).reshape(n, k).view(fg.F8)
        x = xq.float() * x_scale[:, None]
        w = rows.float() * w_scale[:, None]
        out.copy_(x @ w.T)


def _rounded_linear(x, w):
    """The BF16 projection with its operands rounded as the FP8 path rounds them, in one FP32 product."""
    (xq, xs), (wq, ws) = _rows_fp8(x), _rows_fp8(w)
    product = (xq.float() * xs[:, None]) @ (wq.float() * ws[:, None]).T
    return product.to(torch.bfloat16)


def _rel_l2(got, want):
    return float((got.float() - want.float()).norm() / want.float().norm())


def _randn(shape, seed):
    gen = torch.Generator().manual_seed(seed)
    # Per-row magnitudes differ by up to 8x: a lost or misplaced scale changes the product.
    size = 2.0 ** torch.randint(-1, 3, (shape[0], 1), generator=gen)
    return (torch.randn(shape, generator=gen) * size).to(torch.bfloat16)


class _Base(unittest.TestCase):
    def setUp(self):
        self.kernel = _Kernel()
        for target, name, value in (
            (fg, "wmma_gemm", lambda: self.kernel),
            (fg, "_num_cus", lambda: _CUS),
            (muse_model, "quantize_rows_fp8", _rows_fp8),
            (muse_model, "quantize_fp8w_weight", _rows_fp8),
            (sequence_parallel, "quantize_rows_fp8", _rows_fp8),
            (sequence_parallel, "quantize_weight", _rows_fp8),
        ):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def on_gfx1250(self):
        """The model module's switches as a gfx1250 server with the opt-in on has them."""
        for name, value in (
            ("_DENSE_FP8", False),
            ("_GFX1250_PREFILL_FP8", True),
            ("_PREFILL_DENSE_FP8", True),
            ("_PREFILL_FP8_PRESHUFFLE", False),
        ):
            patch = mock.patch.object(muse_model, name, value)
            patch.start()
            self.addCleanup(patch.stop)


class TestSwitchAndKernelLookup(unittest.TestCase):
    def test_off_by_default(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("SGLANG_ROCM_MUSE_GFX1250_PREFILL_DENSE_FP8", None)
            self.assertIs(envs.SGLANG_ROCM_MUSE_GFX1250_PREFILL_DENSE_FP8.get(), False)

    def _lookup(self, runtime, with_kernel=True):
        kernel = object()
        modules = {
            name: types.ModuleType(name)
            for name in ("aiter", "aiter.jit", "aiter.jit.utils", "aiter.ops")
        }
        modules["aiter.jit.utils.chip_info"] = types.SimpleNamespace(
            get_gfx_runtime=lambda: runtime
        )
        modules["aiter.ops.flydsl"] = types.ModuleType("aiter.ops.flydsl")
        gemm = types.ModuleType("aiter.ops.flydsl.bpreshuffle_gemm_gfx1250")
        if with_kernel:
            gemm.run_preshuffle_gemm_a8_gfx1250 = kernel
        modules["aiter.ops.flydsl.bpreshuffle_gemm_gfx1250"] = gemm
        with mock.patch.dict(sys.modules, modules):
            return fg.wmma_gemm.__wrapped__(), kernel

    def test_kernel_only_on_gfx1250_and_only_if_aiter_has_it(self):
        found, kernel = self._lookup("gfx1250")
        self.assertIs(found, kernel)
        self.assertIsNone(self._lookup("gfx950")[0])
        self.assertIsNone(self._lookup("gfx1250", with_kernel=False)[0])


class TestKernelCall(_Base):
    def test_tiles_at_the_shard_widths(self):
        wide, half = fg.WMMA_TILES[0], fg.WMMA_TILES[1]
        quarter, narrow = fg.WMMA_TILES[2], fg.WMMA_TILES[3]
        for m, qkv, o_or_unpooler, pooler in (
            (4096, wide, wide, wide),
            (2048, wide, wide, half),
            (1024, wide, half, quarter),
            (512, half, quarter, narrow),
        ):
            with self.subTest(m=m):
                self.assertEqual(fg.wmma_tile(m, 18432, _CUS), qkv)
                self.assertEqual(fg.wmma_tile(m, 8192, _CUS), o_or_unpooler)
                self.assertEqual(fg.wmma_tile(m, 4096, _CUS), pooler)

    def test_every_tile_is_valid_and_ragged_rows_keep_the_cus_busy(self):
        for n, k in fg._WMMA_SHAPES:
            for tile_m, tile_n, tile_k, buffers, _, _ in fg.WMMA_TILES:
                self.assertEqual((n % tile_n, k % tile_k, k % 128), (0, 0, 0))
                self.assertGreaterEqual(k // tile_k, buffers)
            for m in range(fg.WMMA_MIN_ROWS, 4097):
                tile_m, tile_n = fg.wmma_tile(m, n, _CUS)[:2]
                self.assertGreaterEqual(-(-m // tile_m) * (n // tile_n), _CUS)
        # The gathered Ulysses projections have no BF16 copy next to them, so a TP8 shard of a 2048-token prefill
        # (256 rows) runs them here too, below the width from which the pooler / unpooler do.
        for n in (18432, 8192):
            for m in range(256, fg.WMMA_MIN_ROWS):
                tile_m, tile_n = fg.wmma_tile(m, n, _CUS)[:2]
                self.assertGreaterEqual(-(-m // tile_m) * (n // tile_n), _CUS)

    def test_product_and_output_buffer(self):
        for n, k in ((4096, 8192), (8192, 4096)):
            with self.subTest(n=n, k=k):
                x, w = _randn((515, k), 1), _randn((n, k), 2)
                want = x.float() @ w.float().T
                weight = fg.wmma_weight(_rows_fp8(w))
                self.assertTrue(fg.is_wmma_weight(weight))
                self.assertEqual(tuple(weight[0].shape), (n, k))
                got = fg.fp8_prefill_gemm(*_rows_fp8(x), weight)
                self.assertEqual(got.dtype, torch.bfloat16)
                self.assertLess(_rel_l2(got, want), 5e-2)
                rows = torch.full((523, n), 3.0, dtype=torch.bfloat16)
                fg.fp8_prefill_gemm_into(rows[4:519], *_rows_fp8(x), weight)
                self.assertTrue(torch.equal(rows[4:519], got))
                self.assertTrue(bool((rows[:4] == 3).all() and (rows[519:] == 3).all()))
        self.assertEqual(
            [call[3] for call in self.kernel.calls],
            [fg.wmma_tile(515, 4096, _CUS)] * 2 + [fg.wmma_tile(515, 8192, _CUS)] * 2,
        )

    def test_other_weight_shapes_are_refused(self):
        w = torch.zeros((4608, 8192), dtype=torch.bfloat16)
        with self.assertRaises(ValueError):
            fg.wmma_weight(_rows_fp8(w))

    def test_width_gate(self):
        w = torch.zeros((4096, 8192), dtype=fg.F8)
        scales = torch.ones(4096)
        wmma, ck = (w, scales, fg.WMMA), (w, scales)
        x = torch.zeros((2048, 8192), dtype=torch.bfloat16)
        self.assertFalse(fg.fp8_prefill_gemm_applies(x[:511], wmma))
        self.assertTrue(fg.fp8_prefill_gemm_applies(x[:512], wmma))
        self.assertFalse(fg.fp8_prefill_gemm_applies(x[:2047], ck))
        self.assertTrue(fg.fp8_prefill_gemm_applies(x, ck))
        self.assertFalse(fg.is_wmma_weight(ck))
        self.assertFalse(fg.is_wmma_weight(None))
        self.assertFalse(
            fg.is_wmma_weight((w, scales, fg.PRESHUFFLE_CONFIGS[(4096, 8192)]))
        )

    def test_warm_runs_every_tile_once(self):
        weight = (
            torch.zeros((4096, 8192), dtype=fg.F8),
            torch.ones(4096),
            fg.WMMA,
        )
        fg.warm_wmma_launches(weight)
        self.assertEqual([call[3] for call in self.kernel.calls], list(fg.WMMA_TILES))
        fg.warm_hipblaslt_widths([weight])  # skipped, not launched
        self.assertEqual(len(self.kernel.calls), len(fg.WMMA_TILES))


def _batch(mode):
    return types.SimpleNamespace(forward_mode=mode)


_SP = SPShape(num_tokens=4096, padded=4096)


class TestModelGates(_Base):
    def test_the_switch_names_what_blocks_it(self):
        blocker = muse_model._gfx1250_prefill_fp8_blocker
        upper = envs.SGLANG_ROCM_MUSE_PREFILL_DENSE_FP8
        for want, on, gfx1250, kernel in (
            (None, True, True, object()),
            ("SGLANG_ROCM_MUSE_PREFILL_DENSE_FP8 is off", False, True, object()),
            ("not a gfx1250", True, False, object()),
            ("run_preshuffle_gemm_a8_gfx1250", True, True, None),
        ):
            with (
                self.subTest(want=want),
                upper.override(on),
                mock.patch.object(
                    muse_model.mxfp4_moe, "_is_gfx1250", return_value=gfx1250
                ),
                mock.patch.object(muse_model, "wmma_gemm", return_value=kernel),
            ):
                self.assertIs(blocker(), None) if want is None else self.assertIn(
                    want, blocker()
                )

    def test_the_load_message_names_what_runs(self):
        name = "SGLANG_ROCM_MUSE_GFX1250_PREFILL_DENSE_FP8 is set but has no effect"
        blocked = "SGLANG_ROCM_MUSE_PREFILL_DENSE_FP8 is off"
        for level, want, blocker, sp, ulysses, ranks in (
            ("INFO", ("WMMA kernel, Ulysses QKV / O, pooler",), None, True, True, 4),
            # The pooler / unpooler of a shard run on their FP8 copies without Ulysses too.
            ("INFO", ("WMMA kernel, QKV / O on BF16", "pooler"), None, True, False, 4),
            ("WARNING", (name, "PREFILL_SP"), None, False, True, 4),
            ("WARNING", (name, "one TP rank"), None, True, True, 1),
            ("WARNING", (name, blocked), blocked, True, True, 4),
        ):
            group = types.SimpleNamespace(world_size=ranks)
            with (
                self.subTest(want=want),
                envs.SGLANG_ROCM_MUSE_GFX1250_PREFILL_DENSE_FP8.override(True),
                mock.patch.object(
                    muse_model, "_gfx1250_prefill_fp8_blocker", return_value=blocker
                ),
                mock.patch.object(sequence_parallel, "_PREFILL_SP", sp),
                mock.patch.object(sequence_parallel, "_PREFILL_ULYSSES", ulysses),
                mock.patch.object(
                    sequence_parallel,
                    "get_parallel",
                    return_value=types.SimpleNamespace(tp_group=group),
                ),
                self.assertLogs(muse_model.logger, "INFO") as logs,
            ):
                muse_model._log_gfx1250_prefill_fp8()
            self.assertEqual([record.levelname for record in logs.records], [level])
            for text in want:
                self.assertIn(text, logs.output[0])

    def test_no_load_message_without_the_switch(self):
        with (
            envs.SGLANG_ROCM_MUSE_GFX1250_PREFILL_DENSE_FP8.override(False),
            self.assertNoLogs(muse_model.logger, "INFO"),
        ):
            muse_model._log_gfx1250_prefill_fp8()

    def test_a_shard_without_ulysses_runs_the_pooler_on_fp8(self):
        """2048 tokens at TP4: 512 rows per rank, the narrowest shard the pooler / unpooler copies serve."""
        self.on_gfx1250()
        sp = SPShape(num_tokens=2048, padded=2048)
        fp8 = muse_model._prefill_fp8_rows(_batch(ForwardMode.EXTEND), 512, sp)
        self.assertTrue(fp8)
        moe = self._moe()
        muse_model._prepare_prefill_fp8_projections(moe)
        for proj in (moe.pre_expert_proj, moe.post_expert_proj):
            before = len(self.kernel.calls)
            x = _randn((512, proj.weight.shape[1]), 6)
            muse_model._dense_linear(x, proj, max_m=64, prefill_fp8=fp8)
            self.assertEqual(len(self.kernel.calls), before + 1)

    def test_only_the_shards_of_a_plain_prefill(self):
        self.on_gfx1250()
        applies = muse_model._prefill_fp8_rows
        self.assertTrue(applies(_batch(ForwardMode.EXTEND), 1024, _SP))
        self.assertFalse(applies(_batch(ForwardMode.EXTEND), 1024))
        self.assertFalse(applies(_batch(ForwardMode.DECODE), 1024, _SP))
        self.assertFalse(applies(_batch(ForwardMode.TARGET_VERIFY), 1024, _SP))
        # gfx950 keeps its unsharded prefills on FP8.
        with (
            mock.patch.object(muse_model, "_DENSE_FP8", True),
            mock.patch.object(muse_model, "_GFX1250_PREFILL_FP8", False),
        ):
            self.assertTrue(applies(_batch(ForwardMode.EXTEND), 1024))

    def _moe(self):
        def proj(n, k, seed):
            return types.SimpleNamespace(
                weight=torch.nn.Parameter(_randn((n, k), seed), requires_grad=False),
                bias=None,
                small_m_fp8_weight=None,
            )

        return types.SimpleNamespace(
            pre_expert_proj=proj(4096, 8192, 3),
            post_expert_proj=proj(8192, 4096, 4),
            router_pooler_fp8_weight=None,
            router_pooler_fp8_scale=None,
        )

    def test_projections_run_on_their_copies(self):
        self.on_gfx1250()
        moe = self._moe()
        muse_model._prepare_prefill_fp8_projections(moe)
        for proj in (moe.pre_expert_proj, moe.post_expert_proj):
            self.assertTrue(fg.is_wmma_weight(proj.small_m_fp8_weight))
            x = _randn((512, proj.weight.shape[1]), 5)
            want = x.float() @ proj.weight.float().T
            before = len(self.kernel.calls)
            got = muse_model._dense_linear(x, proj, max_m=64, prefill_fp8=True)
            self.assertLess(_rel_l2(got, want), 5e-2)
            self.assertEqual(len(self.kernel.calls), before + 1)

    def test_other_chips_keep_their_copies(self):
        moe = self._moe()
        with (
            mock.patch.object(muse_model, "_GFX1250_PREFILL_FP8", False),
            mock.patch.object(muse_model.router_pooler, "JOINT_POOLER_FP8", False),
        ):
            muse_model._prepare_prefill_fp8_projections(moe)
        self.assertEqual(len(moe.pre_expert_proj.small_m_fp8_weight), 2)
        self.assertEqual(len(moe.post_expert_proj.small_m_fp8_weight), 2)

    def _layer(self, mode, sp, rows=1024):
        """One MoE decoder layer with stand-in parts: what it asked of its two boundaries, its MoE and Ulysses."""
        seen = types.SimpleNamespace(boundaries=[], mlp=None, ulysses=None)
        x = torch.zeros((rows, 8192), dtype=torch.bfloat16)
        copy = object(), object()

        class Boundary:
            def __init__(self, name):
                self.name = name

            def forward(self, stream, branch, **kwargs):
                seen.boundaries.append((self.name, "bf16"))
                return branch, stream, None

            def forward_fp8(self, stream, branch, **kwargs):
                seen.boundaries.append((self.name, "fp8"))
                return branch, stream, None, *copy

        def mlp(hidden, **kwargs):
            seen.mlp = kwargs
            return hidden

        mlp.pre_expert_proj = types.SimpleNamespace(
            small_m_fp8_weight=(
                torch.empty((4096, 8192), dtype=fg.F8),
                torch.empty(4096),
                fg.WMMA,
            )
        )
        mlp.unpool_partials = lambda output: output
        attention = types.SimpleNamespace(
            ulysses_qkv_fp8=(
                torch.empty((18432, 8192), dtype=fg.F8),
                torch.empty(18432),
                fg.WMMA,
            ),
            ulysses_qkv_weight=None,
            qkv_proj=types.SimpleNamespace(small_m_fp8_weight=None),
        )

        class Attention(types.SimpleNamespace):
            def __call__(self, positions, hidden, forward_batch, **kwargs):
                return hidden

        layer = types.SimpleNamespace(
            is_moe_layer=True,
            self_attn=Attention(**vars(attention)),
            mlp=mlp,
            _fused_attn_boundary=Boundary("attention"),
        )
        cls = muse_model.MuseSpark1xDecoderLayer
        for name in (
            "_pooler_fp8_weight",
            "_prefill_qkv_fp8_weight",
            "behind_attention",
        ):
            setattr(layer, name, types.MethodType(getattr(cls, name), layer))
        layer._can_fuse_unpool_boundary = lambda *args: False

        def ulysses(attention, hidden, positions, forward_batch, sp, x_fp8=None):
            seen.ulysses = x_fp8
            return hidden

        with (
            mock.patch.object(muse_model, "ulysses_attention", ulysses),
            mock.patch.object(muse_model, "sp_gather", lambda x, *args, **kwargs: x),
            mock.patch.object(
                muse_model, "sp_reduce_scatter", lambda x, *args, **kwargs: x
            ),
        ):
            _, _, next_fp8 = cls.forward(
                layer,
                None,
                x,
                _batch(mode),
                attn_input=x,
                ffn_boundary=Boundary("ffn"),
                sp=sp,
                attn_input_fp8=copy if sp is not None else None,
            )
        return seen, next_fp8, copy

    def test_shard_layer_hands_the_fp8_copies_on(self):
        self.on_gfx1250()
        seen, next_fp8, copy = self._layer(ForwardMode.EXTEND, _SP)
        self.assertEqual(seen.boundaries, [("attention", "fp8"), ("ffn", "fp8")])
        self.assertTrue(seen.mlp["prefill_fp8"])
        self.assertEqual(seen.mlp["x_fp8"], copy)
        self.assertEqual(seen.ulysses, copy)
        self.assertEqual(next_fp8, copy)

    def test_every_other_forward_stays_on_bf16(self):
        self.on_gfx1250()
        verify = SPShape(num_tokens=128, padded=128, verify=True)
        for mode, sp, rows in (
            (ForwardMode.EXTEND, None, 1024),
            (ForwardMode.DECODE, None, 32),
            (ForwardMode.TARGET_VERIFY, None, 128),
            (ForwardMode.TARGET_VERIFY, verify, 32),
        ):
            with self.subTest(mode=mode, sp=sp):
                seen, next_fp8, _ = self._layer(mode, sp, rows)
                self.assertEqual(
                    seen.boundaries, [("attention", "bf16"), ("ffn", "bf16")]
                )
                self.assertFalse(seen.mlp["prefill_fp8"])
                self.assertIsNone(seen.mlp["x_fp8"])
                self.assertIsNone(next_fp8)


class _Exchange:
    """``torch.distributed`` for ranks that are threads: rank d's output s is rank s's input d."""

    def __init__(self):
        self._local = threading.local()
        self.barrier = threading.Barrier(_WORLD, timeout=60)
        self._inputs = [None] * _WORLD

    def set_rank(self, rank):
        self._local.rank = rank

    def all_to_all_single(self, output, input, group=None):
        rank = self._local.rank
        self._inputs[rank] = [t.clone() for t in input.chunk(_WORLD, dim=0)]
        self.barrier.wait()
        received = [self._inputs[sender][rank] for sender in range(_WORLD)]
        self.barrier.wait()
        for out, src in zip(output.chunk(_WORLD, dim=0), received):
            out.copy_(src)


class _NormGate:
    """``FusedNormGate`` with values from each (token, source rank) pair only; the FP8 head kernel is gfx950's."""

    def forward_token_major(self, heads, gate):
        rows = heads.shape[1]
        return (heads.transpose(0, 1) * torch.sigmoid(gate)).reshape(rows, -1)

    def forward(self, heads, gate):
        raise AssertionError("head-major norm-gate")

    def quant_fp8_heads_applies(self, heads, gate):
        raise AssertionError("fused FP8 head kernel")


class _Attention:
    q_size, kv_size = _Q, _KV

    def __init__(self):
        self.qkv = _randn(_QKV_SHAPE, 7)
        self.o = _randn(_O_SHAPE, 8)
        self.qkv_proj = types.SimpleNamespace(weight=torch.nn.Parameter(self.qkv))
        self.o_proj = types.SimpleNamespace(weight=torch.nn.Parameter(self.o))
        self._fused_o_norm_gate = _NormGate()

    def qk_norm_rope(self, positions, q, k):
        return q + positions[:, None].to(q.dtype), k

    def attn(self, q, k, v, forward_batch):
        return q * 0.5 + k.repeat(1, 2) + v.mean(0, keepdim=True).repeat(1, 2)


class TestUlysses(_Base):
    def setUp(self):
        super().setUp()
        patch = mock.patch.object(fg, "_WMMA_SHAPES", {_QKV_SHAPE, _O_SHAPE})
        patch.start()
        self.addCleanup(patch.stop)

    def _run(self, fp8, x_fp8=False, linear=_rounded_linear):
        """The block's output rows of all ranks; without ``fp8`` its BF16 path, projecting with ``linear``."""
        exchange, attention = _Exchange(), _Attention()
        full = {0: attention.qkv, 1: attention.o}
        group = types.SimpleNamespace(
            world_size=_WORLD,
            device_group=None,
            all_gather=lambda shard, dim: full[dim].clone(),
        )
        num_tokens = _WORLD * _ROWS - 3
        x = _randn((_WORLD * _ROWS, _HIDDEN), 9)
        x[num_tokens:] = 0
        positions = torch.arange(num_tokens) / num_tokens
        outputs, errors = [None] * _WORLD, []

        def rank_main(rank):
            try:
                exchange.set_rank(rank)
                shard = x[rank * _ROWS : (rank + 1) * _ROWS].clone()
                outputs[rank] = sequence_parallel.ulysses_attention(
                    attention,
                    shard,
                    positions,
                    None,
                    SPShape(num_tokens=num_tokens, padded=_WORLD * _ROWS),
                    x_fp8=_rows_fp8(shard) if x_fp8 else None,
                )
            except BaseException as e:  # the other ranks wait at the barrier
                errors.append(e)
                exchange.barrier.abort()

        with (
            mock.patch.object(sequence_parallel, "dist", exchange),
            mock.patch.object(
                sequence_parallel,
                "F",
                types.SimpleNamespace(linear=linear, pad=torch.nn.functional.pad),
            ),
            mock.patch.object(
                sequence_parallel,
                "get_parallel",
                lambda: types.SimpleNamespace(tp_group=group),
            ),
            mock.patch.object(
                sequence_parallel, "_copy_rows", lambda dst, src: dst.copy_(src)
            ),
            mock.patch.object(sequence_parallel, "_ULYSSES_LOCAL_GATE", True),
            mock.patch.object(sequence_parallel, "_ULYSSES_PIPELINE", True),
            mock.patch.object(sequence_parallel, "ULYSSES_PIPELINE_MIN_ROWS", 32),
        ):
            sequence_parallel.prepare_ulysses(attention, fp8=fp8, wmma=fp8)
            threads = [
                threading.Thread(target=rank_main, args=(r,)) for r in range(_WORLD)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=60)
        if errors:
            raise errors[0]
        return attention, torch.cat(outputs)[:num_tokens]

    def test_block_is_the_bf16_block_on_rounded_operands(self):
        # Bit for bit: the head order, the gate, the padding and the scales are those of the BF16 block.
        attention, want = self._run(fp8=False)
        self.assertEqual(len(self.kernel.calls), 0)
        self.assertIsNone(attention.ulysses_qkv_fp8)
        for x_fp8 in (False, True):
            with self.subTest(x_fp8=x_fp8):
                self.kernel.calls.clear()
                attention, fp8 = self._run(fp8=True, x_fp8=x_fp8)
                # The BF16 gathers are gone, and each rank ran its QKV and its O projection on the kernel.
                self.assertIsNone(attention.ulysses_qkv_weight)
                self.assertIsNone(attention.ulysses_o_weight)
                self.assertTrue(sequence_parallel.ulysses_prepared(attention))
                self.assertEqual(
                    sorted(call[:3] for call in self.kernel.calls),
                    sorted(
                        [(_ROWS, *_QKV_SHAPE)] * _WORLD + [(_ROWS, *_O_SHAPE)] * _WORLD
                    ),
                )
                self.assertTrue(torch.equal(fp8, want))
        self.assertGreater(float(want.float().abs().amax(1).min()), 0)

    def test_no_pipeline_for_these_copies(self):
        w = torch.empty((16, 128), dtype=fg.F8), torch.empty(16)
        plan = sequence_parallel._ulysses_chunk_plan
        with (
            mock.patch.object(sequence_parallel, "_ULYSSES_PIPELINE", True),
            mock.patch.object(sequence_parallel, "_ULYSSES_LOCAL_GATE", True),
        ):
            for weight, chunked in ((w, True), ((*w, fg.WMMA), False)):
                attention = types.SimpleNamespace(
                    ulysses_qkv_fp8=weight, ulysses_o_fp8=weight
                )
                self.assertEqual(plan(attention, 4096) is not None, chunked)


if __name__ == "__main__":
    unittest.main()
