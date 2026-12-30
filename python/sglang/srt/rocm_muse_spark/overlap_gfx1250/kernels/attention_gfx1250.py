# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
# Taken from vLLM (AMD's Muse Spark kernels, vllm/models/muse_spark/amd/ops/attention_gfx1250); edits are marked "sglang:".
"""Attention for decode steps from the raw projection [Q | K | V | gate] to gated heads: norms,
rotation, cache write and attention over runs of keys; then the merge of the runs. Window and
whole-context layers."""

import functools

import torch

from . import attention_long_gfx1250 as long_context
from . import attention_window_gfx1250 as windows
from .runtime import MAX_ROWS, DecodeBatch, Rows, fill, init_logger

logger = init_logger(__name__)

GROUPS = 256
MAX_QUERY_LEN = 8
MAX_REQUESTS = 64
LONG_BESIDE_ROWS = 128
_HEAD_DIM = 64
_PART = 260
_CLAIMS = 4 * MAX_REQUESTS * 64


@functools.cache
def _parts(device: torch.device) -> torch.Tensor:
    size = 2 * GROUPS * 64 * _PART
    parts = torch.full((size + _CLAIMS,), -1, dtype=torch.int32, device=device)
    parts[size:] = 0
    return parts


class DecodeAttention:
    """Attention of a decode step."""

    def __init__(self, device: torch.device) -> None:
        windows._functions(device.index)
        self._long = long_context.blocker(device) is None
        if self._long:
            long_context._functions(device.index)
        self._ones = [
            torch.full(
                (2, MAX_ROWS * 32 * bytes_ // 4), -1, dtype=torch.int32, device=device
            )
            for bytes_ in (2 * _HEAD_DIM, _HEAD_DIM + _HEAD_DIM // 32)
        ]
        self._uses = [0, 0]
        self._marks = self._windows = self._long_beside = True
        size = max(windows.PLAN_BYTES, long_context.PLAN_BYTES)
        self._plans = torch.zeros(6, size, dtype=torch.uint8, device=device)
        self._planned: dict[tuple, int] = {}

    def refuse_factors(self, scales: list[tuple[float, float]]) -> None:
        factors = [k * s * 1.4426950408889634 for k, s in scales]
        most = max(s for _, s in scales) * 1.4426950408889634
        fits = 0.5 <= min(factors) and max(factors) <= 32 and most <= 1.25
        if (self._long or self._windows) and not fits:
            logger.warning(
                "Muse attention: score factors %g to %g, scores times %g: BF16 queries",
                *(min(factors), max(factors), most),
            )
            self._long = self._windows = False

    def new_step(self) -> None:
        if self._marks:
            for both in self._ones:
                fill(both, -1)
        self._uses = [0, 0]
        self._planned.clear()

    def _output(self, rows: int, in_codes: bool) -> tuple[torch.Tensor, torch.Tensor]:
        size = rows * 32 * (_HEAD_DIM + _HEAD_DIM // 32 if in_codes else 2 * _HEAD_DIM)
        both, mine = self._ones[in_codes][:, : size // 4], self._uses[in_codes] % 2
        self._uses[in_codes] += 1
        return both[mine], both[1 - mine]

    def _plans_for(self, attention, cache: torch.Tensor) -> bool:
        window, rope = attention.attn.sliding_window or 0, attention.rotary_emb
        serves = self._windows and window == windows.WINDOW and rope is not None
        serves |= self._long and not window and rope is None
        return serves and windows.plan_blocker(cache) is None

    def _plan(self, attention, positions, batch: DecodeBatch, beside=False):
        tensors = batch.block_table, batch.seq_lens, batch.starts, batch.slots
        key = bool(attention.attn.sliding_window), *(t.data_ptr() for t in tensors)
        if (at := self._planned.get(key)) is not None:
            return self._plans[at], False
        if (at := len(self._planned)) == self._plans.shape[0]:
            return None
        self._planned[key] = at
        attn, rope = attention.attn, attention.rotary_emb
        norms = attention.rms_norm_eps, attention.scaling, attn._k_scale, attn._v_scale
        if attn.sliding_window:
            windows.window_plan(
                self._plans[at],
                batch.kv_cache,
                *tensors,
                positions,
                rope.cos_sin_cache,
                *norms,
                beside=beside,
            )
        else:
            long_context.long_plan(
                self._plans[at], batch.kv_cache, *tensors, *norms, beside=beside
            )
        return self._plans[at], True

    def __call__(
        self, attention, qkvg: Rows, positions, batch: DecodeBatch, reader
    ) -> Rows:
        _rope, attn, cache = attention.rotary_emb, attention.attn, batch.kv_cache
        requests, rows = batch.seq_lens.shape[0], batch.slots.shape[0]
        out = ones = codes = None
        in_codes = getattr(reader, "takes_codes", False)
        waits = reader is not None and getattr(reader, "waits", True)
        if marks := waits and self._marks:
            out, ones = self._output(rows, in_codes)
            if in_codes:
                out, codes = None, out.view(torch.uint8)
            else:
                out = out.view(torch.bfloat16).view(rows, -1)
        elif in_codes and not waits:
            codes = torch.empty(rows * 32 * 66, dtype=torch.uint8, device=cache.device)
        window = attn.sliding_window or 0
        plan = None
        if self._plans_for(attention, cache):
            plan = self._plan(attention, positions, batch)
        logger.info_once(
            "Muse attention, %s layers: %s; FP8 cache %s, strides %s; output %s",
            "window" if window else "whole-context",
            "kernel of their own" if plan else "BF16 queries, FP16 weights",
            tuple(cache.shape[1:]),
            tuple(cache.stride()),
            "in MXFP8" if codes is not None else "in BF16",
        )
        if plan is not None:
            if out is None and codes is None:
                shape = rows, 32 * _HEAD_DIM
                out = torch.empty(shape, dtype=torch.bfloat16, device=cache.device)
            parts = _parts(cache.device)
        if plan is not None and not window:
            beside = self._long_beside and rows <= LONG_BESIDE_ROWS
            if beside and (qkvg.marks or qkvg.tags is not None):
                logger.info_once(
                    "Muse attention, whole-context layers: beside the projection"
                )
            barrier = plan[1] or not beside
            long_context.long_attention(
                *(qkvg.x, cache, plan[0], rows, parts, out, qkvg, ones, codes),
                barrier=barrier,
            )
        elif plan is not None:
            windows.window_attention(
                *(
                    qkvg.x,
                    cache,
                    plan[0],
                    requests,
                    rows,
                    parts,
                    out,
                    qkvg,
                    ones,
                    codes,
                ),
                barrier=plan[1],
            )
        else:
            raise RuntimeError(
                "Muse attention: no kernel for this layer's cache or factors"
            )
        return Rows(codes if out is None else out, marks=marks, codes=codes)
