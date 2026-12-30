# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# The schedule is taken from vLLM (AMD's Muse Spark kernels, vllm/models/muse_spark/amd/stages and model), changed: SGLang's
# weights and pools, the inner layers only.
"""Verify steps of up to ``FEW_ROWS`` rows, one to four requests: every rank computes all rows of the dense matrices and
holds the whole stream.

A layer: QKV, attention, output matrix -> (its part of every row to all ranks) -> boundary: sum, norms, residual -> router,
pooler, this rank's experts in one launch, unpooler -> (to all ranks) -> boundary. All of these launches overlap; one waits
for the rows of the one in front of it by marks and tags in memory. The experts' launch, the longest, keeps the barrier in
its packet in every fourth layer only (``runtime.keeps_barrier``): launches of several layers are under way at once, and what
they hand on goes round ``SETS`` buffers (``runtime.Turns``)."""

import contextlib
import types
from collections import deque

from .kernels import out_product_codes_gfx1250 as product
from .kernels.boundary_gfx1250 import OneHopBoundary
from .kernels.runtime import (
    BARRIER_EVERY,
    FEW_ROWS,
    Rows,
    clear_tags,
    fills_listed,
    init_logger,
    keeps_barrier,
    set_early_rows,
    starts_early,
)
from .kernels.step_start_gfx1250 import Captures, StepStart

logger = init_logger(__name__)

# inputs of a rank's part of the output matrix, and of the unpooler
HEADS, SIZE = 2048, 4096
# up to here the router's launch brings the unpooler's weights into the L2
FETCH_ROWS = 16
BEHIND_ATTENTION, BEHIND_EXPERTS = 0, 1


class FewRows:
    """The chain on one rank; made collectively."""

    takes_codes = True  # what follows the attention and the experts reads MXFP8 rows (``product``)

    def __init__(self, overlap, cpu_group) -> None:
        self.overlap, device = overlap, overlap.device
        self.comm = OneHopBoundary(overlap.rank, cpu_group, device)
        self.experts = overlap.few_experts
        self.poolers = {
            i: types.SimpleNamespace(
                weight=w.pooler[0], packed_weight_scale=w.pooler[1]
            )
            for i, w in overlap.layers.items()
        }
        self.behind: Rows | None = None
        self.captures: Captures | None = None
        # the draft's context that the next run of layers takes along
        self.beside = None
        self.listed: list = []
        why = StepStart.refusal(overlap.model)
        self.start = None if why else StepStart(overlap.model, overlap.group)
        logger.info("Muse overlap, a step's start in one launch: %s", why or "on")
        for name in product.KERNELS:
            product._function(name, device.index)
        logger.info(
            "Muse overlap: every rank computes all rows of a step of up to %d", FEW_ROWS
        )

    def enter(self, rows: int, ids=None):
        """The buffers of a run of layers set to their start values, in one launch; from a step's tokens ``ids`` on also its
        first rows: (the stream, the rows for the first layer)."""
        with self.fills(ids is None):
            self.begin(rows)
        if ids is None:
            return None
        stream, x = self.start(ids, self.listed)
        self.overlap.step.keep(ids, stream, x)
        return stream, x

    @contextlib.contextmanager
    def fills(self, launch: bool = True):
        """What is filled inside goes into one launch, behind it or (not ``launch``) with the step's start."""
        if self.start is None:
            yield
            return
        with fills_listed() as self.listed:
            yield
        if launch:
            self.start.fill(self.listed)

    def begin(self, rows: int) -> None:
        o = self.overlap
        set_early_rows(rows if rows <= FEW_ROWS else 0)
        o.step.kept = deque([[]], maxlen=2 * BARRIER_EVERY + 1)
        clear_tags()
        for kernel in (self.comm, o.dense, o.attention, o.front, self.experts):
            kernel.new_step()
        if self.beside is not None:
            self.beside, context = None, self.beside
            context.begin_beside()

    def plan(self, positions, batches, span) -> None:
        o, kinds = self.overlap, {}
        for i in span:
            window = bool(o.layers[i].attention.attn.sliding_window)
            kinds.setdefault((window, o._cache(i).form), i)
        o.attention.plan_ahead(
            [o.layers[i].attention for i in kinds.values()],
            positions,
            [batches[k]._replace(kv_cache=o._cache(i)) for (k, _), i in kinds.items()],
        )

    def _send(self, codes, scales, x: Rows, inputs: int) -> None:
        product.send(self.comm, codes, scales, x, inputs, self.overlap.step.real)

    def _cross(self, behind: tuple, stream, edge: int, own_words: bool = False):
        """(the next input, the stream) behind a product that has sent its rows."""
        factors, eps, post_eps = behind
        after, x = self.comm.receive(
            stream, *factors, eps, post_eps, edge, own_words=own_words
        )
        tags, number, _ = self.comm.gate_of(x)
        x = Rows(x, tags, number, codes=self.comm.codes, own_words=own_words)
        self.overlap.step.keep(stream, x, after)
        self.overlap.step.crossed()
        return x, after

    def run(
        self, i: int, positions, x: Rows, stream, batches, last: bool, between=None
    ):
        """One layer: (rows for the next one, the stream behind it). ``between``: launches behind the attention's exchange."""
        o = self.overlap
        w, step = o.layers[i], o.step
        batch = batches[bool(w.attention.attn.sliding_window)]._replace(
            kv_cache=o._cache(i)
        )
        qkvg = o.dense(w.qkvg, x, o.attention)
        heads = o.attention(w.attention, qkvg, positions, batch, self)
        step.keep(x, qkvg, heads, batch)
        self._send(w.output.weight, w.output.packed_weight_scale, heads, HEADS)
        f, stream = self._cross(w.behind_attention, stream, BEHIND_ATTENTION)
        if between is not None:
            between()

        # (the places for rows that are their own marks hold FEW_ROWS)
        assert last or starts_early(), "more rows: one layer at a time"
        codes, scales = w.unpooler
        fetched = codes.data_ptr(), scales.data_ptr(), codes.shape[1]
        self.experts.begin(i, f, fetched if stream.shape[0] <= FETCH_ROWS else None)
        pooled = o.dense(self.poolers[i], f, self.experts)
        mixed = self.experts(i, f, pooled, lay=self.comm.take_used())
        step.keep(f, pooled, mixed)
        self._send(codes, scales, mixed, SIZE)
        # The marks of a layer's codes are reset by the experts of the layer behind it: where these do not, the rows go by tags.
        x, stream = self._cross(
            w.behind_experts,
            stream,
            BEHIND_EXPERTS,
            own_words=not last and self.experts.lays_marks(i + 1),
        )
        return x, stream

    def layers_between(
        self, positions, x: Rows, stream, batches, taps, span=None, ids=None
    ):
        """The layers of ``span``: the stream behind the last one, and behind those in ``taps``. ``behind``: the rows for a layer that
        follows. ``ids``: the step's tokens in place of ``x`` and ``stream``."""
        span, found = self.overlap.span if span is None else span, {}
        if ids is None:
            self.enter(stream.shape[0])
        else:
            stream, x = self.enter(ids.shape[0], ids)
        self.plan(positions, batches, span)
        try:
            for i in span:
                x, stream = self.run(i, positions, x, stream, batches, i == span[-1])
                if i in taps:
                    found[i] = stream
            self.behind = x
        finally:
            set_early_rows(0)
        return stream, found

    def whole(self, ids, positions, batches, captured: list[int], context=None):
        """A step from its tokens on: (the rows behind the final norm, the states behind the layers ``captured`` side by side).
        ``context`` (``draft.DraftContext``): the draft's K and V too, in launches beside the last two layers."""
        rows, count = ids.shape[0], len(self.overlap.model.layers)
        span, captures, between = range(count), None, None
        if captured:
            captures = Captures(len(captured), rows, ids.device)
        self.captures = captures
        if context is not None:
            self.beside = context
        stream, x = self.enter(rows, ids)
        self.plan(positions, batches, span)
        try:
            for i in span:
                last = i == span[-1]
                x, stream = self.run(
                    i, positions, x, stream, batches, last, between if last else None
                )
                if captures is None:
                    continue
                if context is not None:
                    if i in captured:
                        captures.held.append(stream)
                    if i == count - 2:
                        # (its experts' launch has waited for all layers before it, so the five states are there)
                        assert keeps_barrier(i, count)
                        between = context.beside(
                            captures.held,
                            captures.out,
                            positions,
                            batches[context.window_ids].slots,
                        )
                    continue
                if keeps_barrier(i, count):
                    # (the experts' launch of this layer has waited for the layers before it)
                    captures.store(beside=True)
                if i in captured:
                    captures.add(stream)
            if captures is not None:
                captures.store(beside=False)
        finally:
            set_early_rows(0)
        return x.x, None if captures is None else captures.out
