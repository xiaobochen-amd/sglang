"""Muse Spark on MI455X (gfx1250), TP4 / EP4: the layers between the first and the last one on kernels that overlap.

``SGLANG_ROCM_MUSE_OVERLAP=1`` turns it on; without it nothing of this package is imported. ``kernels/`` comes from vLLM
(AMD's Muse Spark kernels), cut down to what is used here; ``decode.py`` and ``prefill.py`` give them SGLang's weights, K
and V pools and page tables. All kernels of a step synchronize through marks and tags in memory, also between the GPUs, so
they serve a stretch of whole layers and not single operators.

What is different from the stock layers:

* The experts take 4-bit inputs, as the checkpoint's quantization config says (stock: 8 bit). The dense matrices, BF16 in
  the checkpoint, are converted to MXFP8, which the config does not ask for. GSM8K (1319 problems, 5 shots) is 94.8%,
  94.8% to 95.1% in three runs of the stock kernels; no other benchmark has been compared.
* The stock forms of these layers' weights are freed and the experts lie in another order, so online weight updates and
  weight export are refused.
* ``SGLANG_ROCM_MUSE_OVERLAP_PAIRED_KV=1`` also changes what the K and V pools of these layers hold (``kernels/runtime.py``,
  PAIRED). Whole pages can still be copied, but not read by another engine: do not attach a hierarchical-cache storage
  backend at run time that servers without the switch share.
* Forward hooks on these layers do not run.

The kernels are built at startup by the hipcc of ROCm 10.1 (HIP 7.16) or later (``SGLANG_ROCM_MUSE_OVERLAP_HIPCC``, else the
one in PATH) and kept in /tmp/sglang_muse_hip_<uid>, in a directory for each version of the compiler.
"""

import torch

from sglang.srt.environ import envs


def _layers_unsupported(layers) -> list[str]:
    """What of the layers' attention the kernels take for granted and do not find."""
    from .kernels.attention_gfx1250 import serves_factors
    from .kernels.attention_window_gfx1250 import WINDOW
    from .kernels.runtime import barrier_behind

    attentions = [layer.self_attn for layer in layers]
    windows = [a.attn.sliding_window_size for a in attentions]
    whole = [i for i, window in enumerate(windows) if window <= 0]
    checks = [
        (
            all(w <= 0 or w == WINDOW - 1 for w in windows),
            f"a sliding window of {WINDOW} tokens",
        ),
        (
            all(
                (a.rotary_emb is not None) == (w > 0)
                for a, w in zip(attentions, windows)
            ),
            "rotary embeddings in the sliding-window layers and in no others",
        ),
        (
            all(
                serves_factors(
                    1.0 if a.attn.k_scale is None else a.attn.k_scale.item(),
                    a.scaling * a.scale_query_by,
                )
                for a in attentions
            ),
            "K scales and an attention scale that keep the scores in FP8's range",
        ),
        (
            all(
                any(barrier_behind(k, len(layers)) for k in range(i, j))
                for i, j in zip(whole, whole[1:])
            ),
            "whole-context layers at least as far apart as the barriers of a step of few rows",
        ),
    ]
    return [need for ok, need in checks if not ok]


def _unsupported(model) -> list[str]:
    """What of the server's configuration these layers cannot serve."""
    from sglang.srt.model_executor.cuda_graph_config import Backend
    from sglang.srt.runtime_context import (
        get_disagg,
        get_exec,
        get_lora,
        get_memory,
        get_model,
        get_parallel,
        get_schedule,
        get_spec,
    )

    from .kernels.runtime import DECODE_ROWS, KV_FORM, MAX_ROWS, PAIRED
    from .prefill import MAX_ROWS as MAX_PREFILL

    parallel, schedule, spec, graph = (
        get_parallel(),
        get_schedule(),
        get_spec(),
        get_exec().graph.cuda_graph_config,
    )
    requests = MAX_ROWS // DECODE_ROWS
    device = torch.cuda.get_device_properties("cuda")
    gpu, units = device.gcnArchName, device.multi_processor_count
    checks = [
        (gpu.startswith("gfx1250"), f"a gfx1250 GPU, not {gpu}"),
        (units >= 256, f"a whole GPU of 256 compute units, not {units}"),
        (
            parallel.tp_size == parallel.moe_ep_size == 4
            and parallel.pp_size == parallel.attn_dp_size == 1,
            "--tp-size 4 --ep-size 4 without PP or DP",
        ),
        (
            all(
                getattr(layer.mlp.experts, "gfx1250_a8w4", None) is not None
                for layer in model.layers[1:-1]
            ),
            "the MXFP4 checkpoint on the A8W4 path",
        ),
        (model._ffn_boundaries is not None, "MUSE_FUSE_FFN_BOUNDARY=1"),
        (get_model().kv_cache_dtype == "fp8_e4m3", "--kv-cache-dtype fp8_e4m3"),
        (
            spec.speculative_algorithm == "DFLASH"
            and spec.speculative_num_draft_tokens == DECODE_ROWS,
            f"--speculative-algorithm DFLASH with {DECODE_ROWS} draft tokens",
        ),
        (
            0 < (schedule.chunked_prefill_size or 0) <= MAX_PREFILL,
            f"--chunked-prefill-size {MAX_PREFILL} or less",
        ),
        (
            schedule.max_prefill_tokens <= MAX_PREFILL,
            f"--max-prefill-tokens {MAX_PREFILL} or less",
        ),
        (
            0 < (schedule.max_running_requests or 0) <= requests,
            f"--max-running-requests {requests} or less",
        ),
        (
            max(graph.decode.bs or [0]) <= requests,
            f"--cuda-graph-max-bs-decode {requests} or less",
        ),
        (
            graph.prefill.backend == Backend.DISABLED,
            "--cuda-graph-backend-prefill disabled",
        ),
        (not schedule.enable_mixed_chunk, "no --enable-mixed-chunk"),
        (not (get_lora().enable_lora or get_lora().lora_paths), "no LoRA"),
    ]
    if KV_FORM == PAIRED:
        checks += [
            (schedule.page_size == 128, "--page-size 128 with paired K and V"),
            (
                get_memory().hicache_storage_backend is None,
                "no --hicache-storage-backend with paired K and V",
            ),
            (
                get_disagg().disaggregation_mode == "null",
                "no PD disaggregation with paired K and V",
            ),
        ]
    else:
        page = schedule.page_size
        checks += [
            (
                page >= 64 and page & (page - 1) == 0,
                "--page-size 64, 128 or a higher power of two",
            )
        ]
    return [need for ok, need in checks if not ok] + _layers_unsupported(model.layers)


def build(model):
    """Collective, behind the loading of the weights: the ``OverlapLayers`` of a ``MuseSpark1xModel``, or None when off."""
    if not envs.SGLANG_ROCM_MUSE_OVERLAP.get():
        return None
    if needs := _unsupported(model):
        raise ValueError("SGLANG_ROCM_MUSE_OVERLAP=1 needs " + "; ".join(needs))
    from .decode import OverlapLayers

    return OverlapLayers(model)
