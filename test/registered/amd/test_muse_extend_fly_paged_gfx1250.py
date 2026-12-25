"""Muse Spark full-layer extend with a cached prefix on the FlyDSL kernel's paged layout (gfx1250).

``SGLANG_ROCM_MUSE_GFX1250_EXTEND_FLY_PAGED`` moves the full layers of ``_forward_extend_unified`` from the Triton
kernel to ``muse_extend_attention_fly_paged_gfx1250``. The routing cases run the real backend method with stand-ins for
the kernels, the entry cases check the operands of the launch without a launch (both on CPU), and the last class compares
the real kernel with exact attention and the Triton kernel on a gfx1250."""

import inspect
import math
import types
import unittest
from itertools import accumulate
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention import aiter_backend
from sglang.srt.layers.attention.aiter_backend import AiterAttnBackend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_amd_ci

try:
    from sglang.kernels.ops.attention import muse_extend_fly_gfx1250 as fly
except (
    ImportError
):  # no FlyDSL with the gfx1250 ops, or an aiter without the paged FMHA managers
    fly = None

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd")

_HQ, _HK, _D, _PAGE = 32, 4, 64, 16  # one TP4 rank
_SCALE = _D**-0.5
_FP8 = torch.float8_e4m3fn


def _gfx1250():
    return (
        torch.cuda.is_available()
        and "gfx1250" in torch.cuda.get_device_properties(0).gcnArchName
    )


def _quantize(x):
    descale = (x.abs().amax().float() / 448).clamp_min(1e-12).view(1)
    return (x.float() / descale).to(_FP8), descale


class _Batch:
    """Requests of ``new`` tokens over ``ctx`` cached ones, in a random page order. Page 0, which pads the table, and
    every slot past a request's end hold NaN."""

    def __init__(self, new, ctx, device="cpu", seed=0):
        gen = torch.Generator().manual_seed(seed)
        self.new, self.seq = new, [n + c for n, c in zip(new, ctx)]
        pages = [-(-s // _PAGE) for s in self.seq]
        order = 1 + torch.randperm(sum(pages), generator=gen)
        self.table = torch.zeros(len(new), max(pages), dtype=torch.int32)
        self.k, self.v = (
            torch.full((sum(pages) + 1, _PAGE, _HK, _D), math.nan) for _ in "kv"
        )
        for r, (seq, taken) in enumerate(zip(self.seq, order.split(pages))):
            self.table[r, : len(taken)] = taken
            slots = (taken[:, None] * _PAGE + torch.arange(_PAGE)).flatten()[:seq]
            for cache in (self.k, self.v):
                rows = torch.randn(seq, _HK, _D, generator=gen)
                cache.view(-1, _HK, _D)[slots] = rows
        (self.k, self.kd), (self.v, self.vd) = (
            self._store(cache) for cache in (self.k, self.v)
        )
        self.q = 3 * torch.randn(sum(new), _HQ, _D, generator=gen)
        self.q, self.qd = _quantize(self.q)
        self.cu = torch.tensor([0, *accumulate(new)], dtype=torch.int32)
        self.lens = torch.tensor(self.seq)
        for name in ("table", "k", "v", "kd", "vd", "q", "qd", "cu", "lens"):
            setattr(self, name, getattr(self, name).to(device))

    @staticmethod
    def _store(cache):
        descale = (cache.nan_to_num(0).abs().amax() / 448).view(1)
        return (cache / descale).to(_FP8), descale

    def exact(self, window=0):
        """float64 attention over the dequantized operands; ``window`` > 0: the last ``window`` keys of each query."""
        k, v = (
            c.float().double() * s.double()
            for c, s in ((self.k, self.kd), (self.v, self.vd))
        )
        q = self.q.float().double() * self.qd.double()
        out = torch.empty(q.shape, dtype=torch.float64, device=q.device)
        for r, (new, seq) in enumerate(zip(self.new, self.seq)):
            key = torch.arange(seq, device=q.device)
            page, slot = self.table[r, key // _PAGE].long(), key % _PAGE
            first = int(self.cu[r])
            keys, values = (
                c[page, slot].repeat_interleave(_HQ // _HK, 1) for c in (k, v)
            )
            for start in range(0, new, 256):
                rows = torch.arange(start, min(new, start + 256), device=q.device)
                s = torch.einsum("qhd,khd->hqk", q[first + rows], keys) * _SCALE
                pos = (seq - new + rows)[:, None]
                s.masked_fill_(key > pos, -math.inf)
                if window:
                    s.masked_fill_(key <= pos - window, -math.inf)
                out[first + rows] = torch.einsum("hqk,khd->qhd", s.softmax(-1), values)
        return out  # fmt: skip


class _Kernels:
    """Records which kernel each layer took and with what; writes a constant per kernel."""

    def __init__(self):
        self.calls = []

    def stand_in(self, name, value):
        def kernel(q, k, v, out, *args, **kwargs):
            self.calls.append((name, (q, k, v, out, *args), kwargs))
            out.fill_(value)

        return kernel


class TestRouting(unittest.TestCase):
    def _extend(
        self,
        on,
        sliding=False,
        new=(300, 40),
        reuse_metadata=True,
        bf8_p=False,
        swa=False,
        host_lens=False,
    ):
        batch = _Batch(list(new), [70, 500])
        kernels = _Kernels()
        window_table = batch.table.clone()
        backend = object.__new__(AiterAttnBackend)
        backend.__dict__.update(
            kv_cache_dtype=_FP8,
            input_dtype=torch.bfloat16,
            page_size=_PAGE,
            k_scale=batch.kd,
            v_scale=batch.vd,
            muse_reuse_extend_metadata=reuse_metadata,
            muse_extend_fp8_q=True,
            muse_extend_gfx1250=True,
            muse_extend_gluon=False,
            muse_extend_fly_paged_gfx1250=on,
            muse_extend_fly_bf8_p=bf8_p,
            muse_extend_fly_swa_gfx1250=swa,
            _muse_extend_order_cache=None,
            _muse_extend_fp8_logged=True,
            _build_extend_unified_page_table=lambda *a: (batch.table, window_table),
            token_to_kv_pool=types.SimpleNamespace(
                layer_router=types.SimpleNamespace(
                    read=lambda i: types.SimpleNamespace(kv=lambda: (batch.k, batch.v))
                )
            ),
            forward_metadata=types.SimpleNamespace(
                kv_indices=batch.table,
                swa_page_table=window_table,
                qo_indptr=batch.cu,
                max_q_len=max(new),
            ),
        )
        layer = types.SimpleNamespace(
            layer_id=3, tp_q_head_num=_HQ, tp_k_head_num=_HK, tp_v_head_num=_HK, qk_head_dim=_D, v_head_dim=_D,
            sliding_window_size=2047 if sliding else None, is_cross_attention=False, logit_cap=0.0,
            k_scale=None, v_scale=None, scaling=_SCALE,
        )  # fmt: skip
        forward_batch = types.SimpleNamespace(
            batch_size=len(new), seq_lens=batch.lens, seq_lens_cpu=batch.lens, req_pool_indices=None,
            extend_seq_lens=torch.tensor(new), extend_prefix_lens_cpu=[70, 500] if host_lens else None, extend_seq_lens_cpu=list(new) if host_lens else None, _attn_output=None, forward_mode=ForwardMode.EXTEND, spec_info=None,
        )  # fmt: skip
        q = torch.randn(sum(new), _HQ * _D).to(torch.bfloat16)
        with mock.patch.multiple(
            aiter_backend,
            create=True,  # without a GPU aiter does not import and the backend lacks its kernels' names
            fp8_dtype=_FP8,
            _unified_extend_q=lambda q, h, d: q.view(-1, h, d),
            quantize_q_fp8=lambda q, h: (
                (out := _quantize(q))[0].view(-1, h, _D),
                out[1],
            ),
            muse_extend_gfx1250_applies=lambda q, k: True,
            muse_extend_attention_gfx1250=kernels.stand_in("triton", 1),
            muse_extend_attention_fly_paged_gfx1250=kernels.stand_in("fly", 2),
            unified_attention=lambda **kw: kernels.calls.append(("aiter", (), kw)),
        ):
            out = backend._forward_extend_unified(
                q, layer, forward_batch, len(new), None, None, batch.kd, batch.vd
            )
        self.assertEqual(out.shape, (sum(new), _HQ * _D))
        return batch, window_table, kernels.calls, out

    def test_switches_are_off_by_default(self):
        self.assertFalse(envs.SGLANG_ROCM_MUSE_GFX1250_EXTEND_FLY_PAGED.default)
        self.assertFalse(envs.SGLANG_ROCM_MUSE_GFX1250_EXTEND_FLY.default)
        self.assertFalse(envs.SGLANG_ROCM_MUSE_GFX1250_EXTEND_FLY_BF8_P.default)
        self.assertFalse(AiterAttnBackend.muse_extend_fly_paged_gfx1250)
        self.assertFalse(AiterAttnBackend.muse_extend_fly_bf8_p)
        self.assertFalse(envs.SGLANG_ROCM_MUSE_GFX1250_EXTEND_FLY_SWA.default)
        self.assertFalse(AiterAttnBackend.muse_extend_fly_swa_gfx1250)

    def test_a_switch_the_server_cannot_use_is_off_and_says_why(self):
        """Else the backend would build and warm a kernel for a cache that never reaches it, or stop the server on one
        the kernel refuses."""
        for switch in (
            envs.SGLANG_ROCM_MUSE_GFX1250_EXTEND_FLY,
            envs.SGLANG_ROCM_MUSE_GFX1250_EXTEND_FLY_PAGED,
        ):
            for want, changed, kernel in (
                (None, {}, object()),
                ("page size 1 ", dict(page_size=1), object()),
                ("page size 256 ", dict(page_size=256), object()),
                ("torch.bfloat16", dict(kv_cache_dtype=torch.bfloat16), object()),
                ("extend for gfx1250", dict(muse_extend_gfx1250=False), object()),
                ("cannot be imported", {}, None),
            ):
                backend = object.__new__(AiterAttnBackend)
                backend.__dict__.update(
                    use_muse_attention_paths=True,
                    muse_extend_gfx1250=True,
                    kv_cache_dtype=_FP8,
                    page_size=_PAGE,
                )
                backend.__dict__.update(changed)
                with (
                    self.subTest(switch=switch.name, want=want),
                    mock.patch.object(
                        aiter_backend, "muse_extend_attention_fly_paged_gfx1250", kernel
                    ),
                    mock.patch.object(aiter_backend.logger, "warning") as warning,
                ):
                    with switch.override(False):
                        self.assertFalse(backend._muse_fly_extend_on(switch))
                    warning.assert_not_called()
                    with switch.override(True):
                        self.assertEqual(
                            backend._muse_fly_extend_on(switch), want is None
                        )
                        if want is None:
                            warning.assert_not_called()
                        else:
                            message = warning.call_args.args
                            self.assertIn(want, message[0] % message[1:])
                            self.assertIn(switch.name, message)
                        # other models share the backend and never take these kernels
                        backend.use_muse_attention_paths = False
                        warning.reset_mock()
                        self.assertFalse(backend._muse_fly_extend_on(switch))
                        warning.assert_not_called()

    def test_full_layer_moves_to_the_paged_kernel(self):
        for reuse in (True, False):
            for on, name in ((False, "triton"), (True, "fly")):
                with self.subTest(on=on, reuse_metadata=reuse):
                    batch, _, calls, out = self._extend(on, reuse_metadata=reuse)
                    self.assertEqual([c[0] for c in calls], [name])
                    self.assertTrue((out == (2 if on else 1)).all())
                    _, args, kwargs = calls[0]
                    q, k, v, o, cu, lens, table, qd, kd, vd, scale, *rest = args
                    self.assertEqual((q.dtype, q.shape), (_FP8, (340, _HQ, _D)))
                    self.assertEqual(k.shape, batch.k.shape)
                    self.assertEqual(k.data_ptr(), batch.k.data_ptr())
                    self.assertEqual(v.data_ptr(), batch.v.data_ptr())
                    self.assertEqual(cu.tolist(), [0, 300, 340])
                    self.assertIs(lens, batch.lens)
                    self.assertIs(table, batch.table)
                    self.assertEqual(qd.numel(), 1)
                    self.assertIs(kd, batch.kd)
                    self.assertIs(vd, batch.vd)
                    self.assertEqual(scale, _SCALE)
                    # the grid of the FlyDSL kernel comes from the longest query, the Triton one needs none
                    self.assertEqual(rest, [300] if on else [])
                    self.assertEqual(
                        kwargs,
                        {"p_codes": False, "window": 0, "order": None}
                        if on
                        else {"window": 0, "blocks": None},
                    )

    def test_bf8_p_reaches_the_paged_kernel_only(self):
        _, _, calls, _ = self._extend(True, bf8_p=True)
        self.assertEqual(
            [(c[0], c[2]) for c in calls],
            [("fly", {"p_codes": True, "window": 0, "order": None})],
        )
        _, _, calls, _ = self._extend(True, sliding=True, bf8_p=True)
        self.assertEqual(
            [(c[0], c[2]) for c in calls],
            [("triton", {"window": 2047, "blocks": None})],
        )

    def test_sliding_layer_moves_with_its_own_switch(self):
        _, window_table, calls, _ = self._extend(True, sliding=True, swa=True)
        self.assertEqual([c[0] for c in calls], ["fly"])
        self.assertEqual(
            calls[0][2], {"p_codes": False, "window": 2047, "order": None}
        )
        self.assertIs(calls[0][1][6], window_table)

    @unittest.skipIf(fly is None, "needs FlyDSL")
    def test_full_layer_gets_the_dispatch_list(self):
        """The list comes from the host lengths; a sliding layer, whose tiles all weigh the same, keeps the grid."""
        with (
            mock.patch.object(fly, "_pick_num_q_tiles", return_value=1),
            mock.patch.object(fly, "get_cu_num", return_value=8),
            mock.patch.object(torch.Tensor, "pin_memory", lambda x: x),
        ):
            _, _, calls, _ = self._extend(True, host_lens=True)
            _, _, sliding, _ = self._extend(
                True, sliding=True, swa=True, host_lens=True
            )
            want = fly.extend_fly_order([70, 500], [300, 40], 300, _HK, _HQ // _HK, _D)
        self.assertTrue(torch.equal(calls[0][2]["order"], torch.from_numpy(want)))
        self.assertIsNone(sliding[0][2]["order"])

    def test_other_extends_keep_their_kernel(self):
        _, window_table, calls, _ = self._extend(True, sliding=True)
        self.assertEqual([c[0] for c in calls], ["triton"])
        self.assertEqual(calls[0][2], {"window": 2047, "blocks": None})
        self.assertIs(calls[0][1][6], window_table)
        # below the FP8 threshold Q stays BF16, which neither kernel takes
        self.assertLess(80, aiter_backend._MUSE_EXTEND_FP8_MIN_Q)
        _, _, calls, _ = self._extend(True, new=(60, 20))
        self.assertEqual([c[0] for c in calls], ["aiter"])


@unittest.skipIf(fly is None, "needs FlyDSL and an aiter with the paged FMHA managers")
class TestEntry(unittest.TestCase):
    def _launch(self, batch, table=None, lens=None, tiles=2, max_q=None, p_codes=False):
        """The launch's operands by the parameter names of the function it calls."""
        launches = []
        out = torch.empty(batch.q.shape, dtype=torch.bfloat16)
        with (
            mock.patch.object(fly, "_run_compiled", lambda *a: launches.append(a)),
            mock.patch.object(fly, "_pick_num_q_tiles", return_value=tiles) as pick,
            mock.patch.object(torch.cuda, "current_stream", return_value="stream"),
        ):
            fly.muse_extend_attention_fly_paged_gfx1250(
                batch.q, batch.k, batch.v, out, batch.cu, batch.lens if lens is None else lens,
                batch.table if table is None else table, batch.qd, batch.kd, batch.vd, _SCALE, max_q or max(batch.new),
                p_codes=p_codes,
            )  # fmt: skip
        ((launcher, *operands),) = launches
        names = list(inspect.signature(launcher.func).parameters)
        self.assertEqual(len(names), len(operands))
        bound = dict(zip(names, operands))
        self.assertIs(bound["ptr_O"], out)
        return bound, pick.call_args.args

    def test_operands(self):
        batch = _Batch([300, 40, 7], [70, 500, 0])
        bound, picked = self._launch(batch)
        self.assertEqual(picked, (_HK, 3, 300, _HQ // _HK, _D))
        for name, tensor in (
            ("ptr_Q", batch.q), ("ptr_K", batch.k), ("ptr_V", batch.v), ("ptr_q_descale", batch.qd),
            ("ptr_k_descale", batch.kd), ("ptr_v_descale", batch.vd), ("ptr_cu_seqlens_q", batch.cu),
            ("ptr_seq_lens", batch.lens), ("ptr_block_table", batch.table),
        ):  # fmt: skip
            self.assertEqual(bound[name].data_ptr(), tensor.data_ptr(), name)
        rows = batch.k.shape[0] * _PAGE
        scalars = {k: v for k, v in bound.items() if not k.startswith("ptr_")}
        self.assertEqual(
            scalars,
            dict(
                softmax_scale=_SCALE, stride_q_seq=_HQ * _D, stride_k_seq=_HK * _D, stride_v_seq=_HK * _D,
                stride_o_seq=_HQ * _D, stride_q_head=_D, stride_k_head=_D, stride_v_head=_D, stride_o_head=_D,
                stride_lse_seq=0, stride_lse_head=0, window_left=0, window_right=0, max_seqlen_q=300,
                stride_seq_lens=2, stride_block_table=batch.table.shape[1], num_page_entries=batch.table.numel(),
                num_pool_rows=rows, num_heads_kv=_HK, batch_size=3, num_listed=0,
                stream="stream",
            ),
        )  # fmt: skip

    def test_dispatch_list_is_every_workgroup_with_queries_longest_first(self):
        new, ctx = [300, 40, 7], [70, 5000, 90]
        with (
            mock.patch.object(fly, "_pick_num_q_tiles", return_value=2),
            mock.patch.object(fly, "get_cu_num", return_value=8),
        ):
            order = fly.extend_fly_order(ctx, new, max(new), _HK, _HQ // _HK, _D)
            self.assertIsNone(
                fly.extend_fly_order([70], [300], 300, _HK, _HQ // _HK, _D)
            )
        rows = fly._block_m(2) // (_HQ // _HK)  # queries per tile
        grid = {
            (tile, head, r)
            for r, n in enumerate(new)
            for tile in range(-(-n // rows))
            for head in range(_HK)
        }
        self.assertEqual(len(order), len(grid))
        self.assertEqual({tuple(x) for x in order[:, :3].tolist()}, grid)
        keys = [ctx[r] + min((t + 1) * rows, new[r]) for t, _, r, _ in order.tolist()]
        self.assertEqual(keys, sorted(keys, reverse=True))

    def test_a_list_that_fits_on_the_gpu_at_once_is_not_built(self):
        with (
            mock.patch.object(fly, "_pick_num_q_tiles", return_value=2),
            mock.patch.object(fly, "get_cu_num", return_value=256),
        ):
            self.assertIsNone(
                fly.extend_fly_order([70, 500], [300, 40], 300, _HK, _HQ // _HK, _D)
            )

    def test_lengths_are_read_at_their_word_stride(self):
        batch = _Batch([20, 9], [4000, 33])
        for lens in (batch.lens, batch.lens.to(torch.int32)):
            bound, _ = self._launch(batch, lens=lens)
            words = bound["ptr_seq_lens"]
            self.assertEqual(words.dtype, torch.int32)
            read = [
                int(words[r * bound["stride_seq_lens"]])
                for r in range(bound["batch_size"])
            ]
            self.assertEqual(read, batch.seq)

    def test_table_may_be_wider_and_taller_than_the_batch(self):
        batch = _Batch([20, 9], [100, 33])
        big = torch.zeros(5, 64, dtype=torch.int32)
        big[:2, : batch.table.shape[1]] = batch.table
        bound, _ = self._launch(batch, table=big)
        self.assertEqual(bound["stride_block_table"], 64)
        self.assertEqual(bound["num_page_entries"], 2 * 64)

    def test_bf8_p_is_a_build_of_its_own(self):
        batch = _Batch([20, 9], [100, 33])
        runs = []
        with mock.patch.object(fly, "_run_compiled", lambda f, *a: runs.append(f)):
            for p_codes in (False, True, False, True):
                with (
                    mock.patch.object(torch.cuda, "current_stream"),
                    mock.patch.object(fly, "_pick_num_q_tiles", return_value=1),
                ):
                    fly.muse_extend_attention_fly_paged_gfx1250(
                        batch.q, batch.k, batch.v, batch.q.to(torch.bfloat16), batch.cu, batch.lens, batch.table,
                        batch.qd, batch.kd, batch.vd, _SCALE, 20, p_codes=p_codes,
                    )  # fmt: skip
        self.assertIsNot(runs[0], runs[1])
        self.assertIs(runs[0], runs[2])
        self.assertIs(runs[1], runs[3])

    def test_warmup_runs_every_build_a_prefill_can_take(self):
        batch = _Batch([20, 9], [100, 33])
        for p_codes in (False, True):
            runs = []
            with (
                mock.patch.object(fly, "_run_compiled", lambda f, *a: runs.append(f)),
                mock.patch.object(torch.cuda, "current_stream"),
            ):
                fly.warm_extend_fly_paged_gfx1250(
                    _HK, _HQ // _HK, _PAGE, _D, p_codes, "cpu"
                )
                warmed = set(runs)
                for tiles in fly.supported_num_q_tiles(_HQ // _HK, _D):
                    with mock.patch.object(
                        fly, "_pick_num_q_tiles", return_value=tiles
                    ):
                        fly.muse_extend_attention_fly_paged_gfx1250(
                            batch.q, batch.k, batch.v, batch.q.to(torch.bfloat16), batch.cu, batch.lens, batch.table,
                            batch.qd, batch.kd, batch.vd, _SCALE, 20, p_codes=p_codes,
                        )  # fmt: skip
            self.assertGreater(len(warmed), 1)
            self.assertEqual(set(runs), warmed)

    def test_bf8_code_constants(self):
        """The arithmetic ``_p_codes`` compiles, in torch: within half a 2-bit mantissa step of 2**x plus the 6 % of a
        linear mantissa, 0 for a masked score, finite for a score above a running maximum that lags by its limit."""
        x = torch.linspace(-27, fly.CODE_RESCALE_LOG2, 30_001, dtype=torch.float64)
        x[0] = -math.inf
        code = (1024.0 / 65535.0 * (x + fly.CODE_P_TOP)).clamp(0, 1).mul(65535).round()
        code = (code.to(torch.int32) >> 8).to(torch.uint8)
        p = code.view(torch.float8_e5m2).double()
        self.assertEqual(float(p[0]), 0.0)
        self.assertTrue(p.isfinite().all())
        p, x = p[1:] / 1.25 / 2**fly.CODE_P_BIAS_LOG2, x[1:]
        ratio = p / 2**x
        self.assertGreater(float(ratio.min()), 0.85)
        self.assertLess(float(ratio.max()), 1.17)
        self.assertLess(abs(float(ratio.mean()) - 1), 0.01)
        self.assertEqual(float(p[(x.abs()).argmin()]), 1.0)

    def test_operands_the_kernel_would_misread_are_refused(self):
        batch = _Batch([20, 9], [100, 33])
        with self.assertRaises(AssertionError):
            self._launch(batch, table=batch.table.long())
        with self.assertRaises(AssertionError):
            self._launch(batch, table=batch.table.t().contiguous().t())
        batch.k = batch.k[:, :, :, : _D // 2]
        with self.assertRaises(AssertionError):
            self._launch(batch)


@unittest.skipUnless(fly is not None and _gfx1250(), "requires a gfx1250 GPU")
class TestKernel(unittest.TestCase):
    # both Q tiles (one 16-row tile per wave up to 1024 tokens of one request), ragged batches with rows past a
    # request's end, one-token and page-aligned requests, no prefix
    CASES = (
        ([300], [150_000]), ([1024], [20_000]), ([1040], [20_000]), ([4096], [20_000]), ([40, 300, 17, 1], [90_000, 3_000, 200_000, 50_000]),
        ([512] * 4, [120_000, 0, 64, 63]), ([2500, 1], [0, 15]),
    )  # fmt: skip

    def _run(self, kernel, batch, *args, **kwargs):
        out = torch.full(batch.q.shape, 7.0, dtype=torch.bfloat16, device="cuda")
        kernel(
            batch.q, batch.k, batch.v, out, batch.cu, batch.lens, batch.table, batch.qd, batch.kd, batch.vd, _SCALE, *args,
            **kwargs,
        )  # fmt: skip
        return out.double()

    def test_warmup_runs(self):
        for p_codes in (False, True):
            fly.warm_extend_fly_paged_gfx1250(
                _HK, _HQ // _HK, _PAGE, _D, p_codes, "cuda"
            )
        torch.cuda.synchronize()

    def test_against_exact_attention(self):
        from sglang.kernels.ops.attention.muse_extend_gfx1250 import (
            muse_extend_attention_gfx1250,
        )

        for new, ctx in self.CASES:
            with self.subTest(new=new, ctx=ctx):
                batch = _Batch(new, ctx, "cuda")
                exact = batch.exact()
                got = self._run(
                    fly.muse_extend_attention_fly_paged_gfx1250, batch, max(new)
                )
                bf8_p = self._run(
                    fly.muse_extend_attention_fly_paged_gfx1250, batch, max(new), True
                )
                triton = self._run(muse_extend_attention_gfx1250, batch)
                self.assertTrue(got.isfinite().all() and bf8_p.isfinite().all())
                for r in range(len(new)):
                    rows = slice(int(batch.cu[r]), int(batch.cu[r + 1]))
                    error, error_bf8_p, reference = (
                        float((x[rows] - exact[rows]).norm() / exact[rows].norm())
                        for x in (got, bf8_p, triton)
                    )
                    self.assertLess(error, 1.5 * reference + 2e-3)
                    # one mantissa bit less: twice the rounding noise of the weights
                    self.assertLess(error_bf8_p, 3 * reference + 2e-3)

    def test_window_against_exact_attention(self):
        """Contexts around the window's edge and far past it: a key too many or too few fails the exact comparison."""
        for new, ctx in (
            ([300], [150_000]),
            ([4096], [20_000]),
            ([2500, 1, 40], [0, 2046, 2047]),
            ([512] * 4, [120_000, 0, 1900, 63]),
        ):
            with self.subTest(new=new, ctx=ctx):
                batch = _Batch(new, ctx, "cuda")
                exact = batch.exact(window=2047)
                for p_codes, limit in ((False, 0.03), (True, 0.06)):
                    got = self._run(
                        fly.muse_extend_attention_fly_paged_gfx1250,
                        batch,
                        max(new),
                        p_codes,
                        window=2047,
                    )
                    self.assertTrue(got.isfinite().all())
                    for r in range(len(new)):
                        rows = slice(int(batch.cu[r]), int(batch.cu[r + 1]))
                        error = (got[rows] - exact[rows]).norm() / exact[rows].norm()
                        self.assertLess(float(error), limit)

    def test_dispatch_list_changes_no_bit(self):
        new, ctx = [2500, 1, 700, 4000], [30_000, 90_000, 150_000, 0]
        batch = _Batch(new, ctx, "cuda")
        order = fly.extend_fly_order(ctx, new, max(new), _HK, _HQ // _HK, _D)
        self.assertIsNotNone(order)
        for p_codes in (False, True):
            grid, listed = (
                self._run(
                    fly.muse_extend_attention_fly_paged_gfx1250,
                    batch,
                    max(new),
                    p_codes,
                    order=o,
                )
                for o in (None, torch.from_numpy(order).cuda())
            )
            self.assertTrue(torch.equal(grid, listed))


if __name__ == "__main__":
    unittest.main()
