"""Prefill of Muse Spark on the overlapping gfx1250 kernels, up to 8192 rows a step (16384 with
SGLANG_ROCM_MUSE_OVERLAP_PREFILL_ROWS=16384, for --chunked-prefill-size 16384); fewer than 80 rows are filled up with
those of a request that does not exist.

As in SGLang's sequence-parallel prefill, rank r holds the rows [r * n, (r + 1) * n) of the stream. The dense matrices
multiply a rank's own rows, attention runs on all rows of the rank's heads, the experts on all rows of the rank's experts.
"""

import functools
import logging
import types
from typing import NamedTuple

import torch
import torch.distributed as dist

from sglang.srt.environ import envs
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.rocm_muse_spark.sequence_parallel import sp_gather
from sglang.srt.runtime_context import get_parallel

from .kernels import dense_prompt_gfx1250 as dense
from .kernels import experts_prompt_gfx1250 as experts
from .kernels import muse_exchange_gfx1250 as exchange
from .kernels import router_prompt_gfx1250 as router
from .kernels.prefill_attention_gfx1250 import PromptAttention

logger = logging.getLogger(__name__)

WORLD, HIDDEN, POOLED = exchange.WORLD, exchange.HIDDEN, exchange.POOLED
FEWEST, MAX_ROWS = 80, envs.SGLANG_ROCM_MUSE_OVERLAP_PREFILL_ROWS.get()
TILE = 64


def weight_of(norm) -> torch.Tensor | None:
    if not norm.has_weight:
        return None
    weight = norm.weight.detach().float()
    return (
        weight + norm.gain_center if norm.zero_centered_gamma else weight
    ).contiguous()


class Rows8(NamedTuple):
    codes: torch.Tensor
    scales: torch.Tensor
    pairs: bool


class Factors(NamedTuple):
    post: torch.Tensor | None
    post_first: bool
    post_eps: float
    alpha: torch.Tensor
    beta: torch.Tensor
    following: torch.Tensor
    following_eps: float


class Matrix(NamedTuple):
    codes: torch.Tensor
    scales: torch.Tensor


def gathered(weight: torch.Tensor, dim: int) -> torch.Tensor:
    """The BF16 parts of all ranks along ``dim``."""
    group, weight = get_parallel().tp_group, weight.contiguous()
    parts = [torch.empty_like(weight) for _ in range(group.world_size)]
    dist.all_gather(parts, weight, group=group.device_group)
    return torch.cat(parts, dim)


def product(x: Rows8, w: Matrix, y: torch.Tensor | None = None) -> torch.Tensor:
    if y is None:
        y = torch.empty(
            (x.scales.shape[0], w.codes.shape[0]),
            dtype=torch.bfloat16,
            device=x.codes.device,
        )
    dense.product(x.codes, x.scales, w.codes, w.scales, y)
    return y


def scores(rows: torch.Tensor, n: int, planes: torch.Tensor) -> torch.Tensor:
    """The router for the first ``n`` of ``rows``, which are at least as many as the smallest build takes."""
    if n >= router.FIRST_ROWS:
        return router.scores(rows[:n], planes)
    return router.scores(rows[: router.FIRST_ROWS], planes)[:, :n].contiguous()


class Prefill:
    """Collective: built with the ``OverlapLayers``, whose weights it shares."""

    def __init__(self, owner) -> None:
        group = get_parallel().tp_group
        self.owner, self.rank, self.device = owner, group.rank_in_group, owner.device
        self.exchange = exchange.PromptExchange(
            self.rank, group.cpu_group, self.device, MAX_ROWS
        )
        self.attention = PromptAttention(self.device)
        most = MAX_ROWS // WORLD
        rows = range(FEWEST // WORLD, most + 1)
        for codes in (w.codes for w in owner.whole[owner.span[0]]):
            for build in dict.fromkeys(dense.plan(n, *codes.shape)[2] for n in rows):
                dense._function(build, self.device.index)
        router.warm_up(most, self.device.index)
        for near in {w.experts.near for w in owner.layers.values()}:
            experts.warm_up(self.device.index, near, MAX_ROWS)
        one = torch.ones(HIDDEN, dtype=torch.float32, device=self.device)
        first = owner.model.layers[owner.span[0]].self_attn.pre_attn_norm
        self.enter = Factors(
            None, True, 1e-8, one, torch.zeros_like(one), weight_of(first), first.eps
        )
        self.slots = {}
        for i in owner.span:
            moe = owner.model.layers[i].mlp
            there = torch.full(
                (moe.num_experts,), -1, dtype=torch.int32, device=self.device
            )
            n = moe.num_local_experts
            there[moe.local_expert_start : moe.local_expert_start + n] = torch.arange(
                n, dtype=torch.int32, device=self.device
            )
            self.slots[i] = there

    def _rows8(self, n: int, columns: int) -> Rows8:
        new = functools.partial(torch.empty, dtype=torch.uint8, device=self.device)
        return Rows8(new((n + n % 2, columns)), new((n, columns // 32)), True)

    def _batches(self, forward_batch, fill: int = 0) -> list:
        backend, bs = get_attn_backend(), forward_batch.batch_size
        fm = backend.forward_metadata
        if backend.muse_reuse_extend_metadata and backend.page_size > 1:
            tables, starts = (fm.kv_indices, fm.swa_page_table), fm.qo_indptr[: bs + 1]
        else:
            tables = backend._build_extend_unified_page_table(
                bs,
                forward_batch.seq_lens,
                forward_batch.req_pool_indices,
                int(forward_batch.seq_lens_cpu.max()),
            )
            starts = torch.zeros(bs + 1, dtype=torch.int32, device=self.device)
            starts[1:] = torch.cumsum(forward_batch.extend_seq_lens.to(torch.int32), 0)
        loc, seq = (
            forward_batch.out_cache_loc.long(),
            forward_batch.seq_lens[:bs].to(torch.int32),
        )
        found = []
        for window in (False, True):
            table, slots = tables[0], loc
            if window and backend.use_sliding_window_kv_pool:
                table, slots = (
                    tables[1],
                    backend.swa_kv_pool.full_to_swa_index_mapping[loc].long(),
                )
            table, lens, begins = table.to(torch.int32), seq, starts
            if fill:
                # A request of its own for the rows that fill the step up; they are stored nowhere.
                table = torch.nn.functional.pad(table, (0, 0, 0, 1))
                lens = torch.nn.functional.pad(seq, (0, 1), value=fill)
                begins = torch.cat((starts, starts[-1:] + fill))
                slots = torch.nn.functional.pad(slots, (0, fill), value=-1)
            meta = types.SimpleNamespace(
                block_table=table, seq_lens=lens, query_start_loc=begins
            )
            found.append((meta, slots))
        return found

    def _cross(
        self,
        x: Rows8,
        w: Matrix,
        stream,
        factors,
        own: int,
        following,
        codes: Rows8 | None,
    ) -> torch.Tensor:
        ex, rows = self.exchange, x.scales.shape[0]
        out = torch.empty_like(stream)
        branch = product(x, w, ex.branches[:rows])
        to = codes or Rows8(None, None, False)
        ex.cross(
            branch,
            stream,
            out,
            factors,
            rows,
            following,
            to.codes,
            to.scales,
            True,
            to.pairs,
        )
        return out

    def _layer(
        self,
        i: int,
        tokens: int,
        x: Rows8,
        stream,
        positions,
        batches,
        reader: Matrix | None,
    ):
        ex, w, whole = self.exchange, self.owner.layers[i], self.owner.whole[i]
        moe, att, n = self.owner.model.layers[i].mlp, w.attention, x.scales.shape[0]
        own = min(n, tokens - self.rank * n)
        meta, slots = batches[bool(att.attn.sliding_window)]
        cache, eps = self.owner._cache(i), att.rms_norm_eps

        y = product(x, whole.qkvg)
        views = ex.views(tokens)
        layer = types.SimpleNamespace(
            sliding_window=att.attn.sliding_window or None,
            impl=types.SimpleNamespace(scale=att.scaling),
            _k_scale=att.attn._k_scale,
            _v_scale=att.attn._v_scale,
        )
        self.attention.plan(layer, views.queries, cache, meta, views.attended)
        turn = (
            None
            if att.rotary_emb is None
            else att.rotary_emb.cos_sin_cache.view(-1, exchange.HEAD)
        )
        ex.heads_out(y, positions, turn, slots, cache, eps, tokens, i)
        held = self.attention.beside(
            layer, views.queries, cache, meta, views.attended, ex.arrived
        )
        gated = self._rows8(n, HIDDEN)
        ex.heads_back(
            views.attended_rows, y, *gated[:2], eps, tokens, i, True, gated.pairs
        )
        rows = torch.empty(
            (max(n, router.FIRST_ROWS), HIDDEN),
            dtype=torch.bfloat16,
            device=self.device,
        )
        f = rows[:n]
        x = self._rows8(n, HIDDEN)
        summed = self._cross(gated, whole.output, stream, w.across_attention, own, f, x)

        pooled = product(x, whole.pooler)
        routing = exchange.Routing(
            self.slots[i],
            logits=scores(rows, n, w.planes),
            bias=moe.expert_bias,
            multiplier=moe.router_multiplier or 1.0,
            scale=moe.route_scale,
            small=moe.route_eps,
        )
        a = ex.rows_out(
            pooled,
            w.front_norm,
            routing,
            moe.pre_expert_norm.eps,
            tokens,
            i,
            True,
            TILE,
        )
        e = w.experts
        if self.owner.counting and moe.expert_load is not None:
            moe.counts_own_experts = True
            moe.expert_load[
                moe.local_expert_start : moe.local_expert_start + moe.num_local_experts
            ] += a.count
        mid = experts.up(
            a.rows, a.scales, e.w13, e.scale13, a.count, a.first, a.gather, e.near
        )
        out = experts.down(*mid, e.w2, e.scale2, a.count, a.first, e.near)
        sums = self._rows8(n, POOLED)
        ex.sums_back(
            out,
            a.row,
            a.coef,
            w.expert_norm,
            moe.post_expert_norm.eps,
            *sums[:2],
            tokens,
            i,
            sums.pairs,
            experts.ended(self.device),
        )
        f = (
            torch.zeros((n, HIDDEN), dtype=torch.bfloat16, device=self.device)
            if reader is None
            else None
        )
        x = None if reader is None else self._rows8(n, HIDDEN)
        stream = self._cross(sums, whole.unpooler, summed, w.across_experts, own, f, x)
        self.held.append(
            (held, y, gated, routing.logits, pooled, out, mid, sums, summed)
        )
        del self.held[:-3]
        return f, x, stream

    def sharded(
        self,
        positions,
        stream,
        forward_batch,
        tokens: int,
        tap,
        span=None,
        fill: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The layers of ``owner.span`` on this rank's rows of the FP32 stream; ``tap(i, stream)`` behind each of them.
        Returns the stream and the next layer's BF16 input."""
        n, span = stream.shape[0], span or self.owner.span
        own = min(n, tokens - self.rank * n)
        self.owner.set_scales()
        self.attention.new_step()
        batches, self.held = self._batches(forward_batch, fill), []
        x = self._rows8(n, HIDDEN)
        before, stream = stream.contiguous(), torch.empty_like(stream)
        first = self.owner.model.layers[span[0]].self_attn.pre_attn_norm
        enter = (
            self.enter
            if span[0] == self.owner.span[0]
            else self.enter._replace(following=weight_of(first))
        )
        self.exchange.cross(
            before.to(torch.bfloat16),
            before,
            stream,
            enter,
            own,
            None,
            *x[:2],
            pairs=x.pairs,
        )
        f = None
        for i in span:
            reader = None if i == span[-1] else self.owner.whole[i + 1].qkvg
            f, x, stream = self._layer(i, tokens, x, stream, positions, batches, reader)
            if own < n:
                stream[own:] = 0
            tap(i, stream)
        if own < n:
            f[own:] = 0
        return stream, f

    def replicated(
        self, positions, stream, forward_batch, _, tap, span=None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The same for a stream that every rank holds whole, as SGLang's own layers have it in small steps."""
        rows = stream.shape[0]
        fill = max(0, FEWEST - rows)
        tokens = rows + fill
        n = -(-tokens // WORLD)
        whole = torch.nn.functional.pad(stream, (0, 0, 0, n * WORLD - rows))
        positions = torch.nn.functional.pad(positions[:rows], (0, fill))
        mine = whole[self.rank * n : (self.rank + 1) * n]
        mine, f = self.sharded(
            positions,
            mine,
            forward_batch,
            tokens,
            lambda i, x: tap(i, x, rows),
            span,
            fill,
        )
        return sp_gather(mine, rows), sp_gather(f, rows)
