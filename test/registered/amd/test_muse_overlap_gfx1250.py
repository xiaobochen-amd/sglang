"""Muse Spark on the overlapping gfx1250 kernels (SGLANG_ROCM_MUSE_OVERLAP).

CPU: a server configuration that the kernels cannot serve is refused at startup, with what it needs. gfx1250, one GPU:
the prefill's dense products and router scores match the BF16 / FP32 products at full and ragged row counts, and experts
laid out by memory die return the same bits as in aiter's order, also after a move between places. The kernels need the
hipcc of HIP 7.18, so the GPU tests run only where SGLANG_ROCM_MUSE_OVERLAP_HIPCC or _CODE_DIR names one or its output.
"""

import types
import unittest
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.rocm_muse_spark import overlap_gfx1250
from sglang.srt.utils.device import is_gfx1250_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=90, suite="base-b-test-1-gpu-small-amd")

_HAS_KERNELS = is_gfx1250_supported() and (
    envs.SGLANG_ROCM_MUSE_OVERLAP_HIPCC.is_set()
    or envs.SGLANG_ROCM_MUSE_OVERLAP_CODE_DIR.is_set()
)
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
        layer = ns(mlp=ns(experts=ns(gfx1250_a8w4=())))
        patches = [
            patch(f"sglang.srt.runtime_context.{name}", return_value=value)
            for name, value in contexts.items()
        ]
        patches.append(
            patch(
                "torch.cuda.get_device_properties",
                return_value=ns(gcnArchName="gfx1250"),
            )
        )
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        return overlap_gfx1250._unsupported(
            ns(layers=[layer] * 3, _ffn_boundaries=[None])
        )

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
        ):
            with self.subTest(name=name):
                needs = self._needs(**{name: value})
                self.assertEqual(len(needs), 1)
                self.assertIn(said, needs[0])


@unittest.skipUnless(_HAS_KERNELS, "requires a gfx1250 GPU and the kernels' compiler")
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
            for rows in (20, 33, 129, 700, 2047, 2048):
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
        for rows in (20, 161, 256, 257, 900, 2048):
            with self.subTest(rows=rows):
                x = self._normal(max(rows, router.FIRST_ROWS), 8192).bfloat16()
                got = scores(x, rows, planes).double().sum(0)
                want = x[:rows].double() @ weight.double().T
                self.assertLess((got - want).norm() / want.norm(), 1e-5)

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


if __name__ == "__main__":
    unittest.main()
