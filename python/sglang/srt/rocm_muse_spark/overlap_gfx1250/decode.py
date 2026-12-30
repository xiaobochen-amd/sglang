"""Verify steps of Muse Spark on the overlapping gfx1250 kernels, and the weights that they and the prefill share.

Row g of a step belongs to rank g % 4: the owner holds its residual stream and multiplies it with the pooler and unpooler.
All kernels between two layers synchronize through marks and tags in memory, so the layers 1 .. n - 2 run on them as one
block; the first and the last layer, whose experts the checkpoint keeps in BF16, stay on the stock code.
"""

import contextlib
import logging
import types
from collections import deque
from typing import NamedTuple

import torch
import torch.distributed as dist
from aiter.ops.shuffle import shuffle_mxfp8_bpreshuffle_scale, shuffle_weight

from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.rocm_muse_spark.expert_placement import register_post_placement
from sglang.srt.rocm_muse_spark.sequence_parallel import sp_gather
from sglang.srt.runtime_context import get_parallel

from . import edges
from .kernels import dense_fp8_gfx1250 as dense
from .kernels import front_gfx1250 as front
from .kernels import owned_gfx1250 as owned
from .kernels.attention_gfx1250 import DecodeAttention
from .kernels.expert_down_gfx1250 import expert_down
from .kernels.expert_down_gfx1250 import prepare as prepare_expert_down
from .kernels.near_weights_gfx1250 import BLOCK, _blocks, die_of, place_
from .kernels.out_product_owner_gfx1250 import SendsToOwners
from .kernels.runtime import (
    CHECK,
    DECODE_ROWS,
    MAX_ROWS,
    DecodeBatch,
    KVPools,
    Rows,
    clear_tags,
    fills_together,
    mxfp8_rows,
)
from .prefill import MAX_ROWS as MAX_PREFILL
from .prefill import Factors, Matrix, Prefill, gathered, weight_of

logger = logging.getLogger(__name__)

# Expert weights lie by memory die, which no stock kernel reads.
NEAR = not CHECK


class _Experts(NamedTuple):
    w13: torch.Tensor
    w2: torch.Tensor
    scale13: torch.Tensor
    scale2: torch.Tensor
    near: bool = False


class _Layer(NamedTuple):
    qkvg: types.SimpleNamespace
    output: types.SimpleNamespace
    pooler: tuple[torch.Tensor, torch.Tensor]
    unpooler: tuple[torch.Tensor, torch.Tensor]
    attention: types.SimpleNamespace
    planes: torch.Tensor
    table: torch.Tensor
    expert_norm: torch.Tensor
    front_norm: torch.Tensor
    behind_attention: tuple
    behind_experts: tuple
    experts: _Experts
    across_attention: object
    across_experts: object


class _Whole(NamedTuple):
    """A layer's dense matrices, whole on every rank: columns and inputs of all ranks."""

    qkvg: tuple
    output: tuple
    pooler: tuple
    unpooler: tuple


class _Step:
    """The part of vLLM's ``Stages`` that the kernels ask for."""

    def __init__(self) -> None:
        self.real = None
        self.kept: deque[list] = deque([[]], maxlen=5)

    def keep(self, *tensors) -> None:
        self.kept[-1].append(tensors)

    def crossed(self) -> None:
        self.kept.append([])


def _quantized(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[N, K] BF16 as MXFP8 in the order of AITER's preshuffled GEMM: codes, scales of 32 inputs."""
    codes, scales = [], []
    largest = torch.finfo(torch.float8_e4m3fn).max
    for part in weight.split(1024):
        blocks = part.float().view(part.shape[0], -1, 32)
        most = blocks.abs().amax(-1).clamp(min=torch.finfo(torch.float32).tiny)
        power = (torch.ceil(torch.log2(most / largest)) + 127).clamp(0, 254)
        codes.append(
            (blocks / torch.exp2(power - 127)[..., None])
            .view_as(part)
            .to(torch.float8_e4m3fn)
        )
        scales.append(power.to(torch.uint8))
    packed = shuffle_mxfp8_bpreshuffle_scale(
        torch.cat(scales).contiguous().view(torch.float8_e8m0fnu)
    )
    return shuffle_weight(
        torch.cat(codes).contiguous(), layout=(16, 16)
    ).contiguous(), packed.contiguous()


def _planes(weight: torch.Tensor) -> torch.Tensor:
    """[3, N, K] BF16 planes whose sum is the FP32 weight."""
    first = weight.to(torch.bfloat16)
    rest = weight - first.float()
    second = rest.to(torch.bfloat16)
    return torch.stack(
        [first, second, (rest - second.float()).to(torch.bfloat16)]
    ).contiguous()


def _experts_of(experts) -> _Experts:
    w13, w2, s13, s2, _ = experts.gfx1250_a8w4
    size = experts.expert_hidden_size

    def seen(t: torch.Tensor, stride: int) -> torch.Tensor:
        t = t.view(torch.uint8)
        per = t.numel() // experts.num_local_experts
        shape = (experts.num_local_experts, stride, per // stride)
        return torch.empty(0, dtype=torch.uint8, device=t.device).set_(
            t.untyped_storage(), t.storage_offset(), shape, (per, 1, stride)
        )

    return _Experts(
        seen(w13, size * 8), seen(w2, size * 8), seen(s13, size), seen(s2, size)
    )


def _factors(post, gate, following) -> tuple:
    alpha, beta = gate._coefficients(
        gate.gate.detach().view(-1).float() / gate.temperature
    )
    weights = (
        weight_of(post),
        beta.contiguous(),
        alpha.contiguous(),
        weight_of(following),
    )
    return weights, following.eps, post.eps


def _down_height(rows: int, near: bool) -> int:
    if near:
        return 16 if rows <= 104 else 32 if rows <= 200 else 64
    return 16 if rows <= 64 else 32


class OverlapLayers:
    """The layers ``span`` of the model, on every rank."""

    def __init__(self, model) -> None:
        group = get_parallel().tp_group
        self.rank, cpu_group = group.rank_in_group, group.cpu_group
        self.device = device = torch.device("cuda", torch.cuda.current_device())
        self.step, self.model = _Step(), model
        self.span = range(1, len(model.layers) - 1)
        maps: list = [None] * owned.WORLD
        own = [
            (m.local_expert_start, m.num_local_experts)
            for m in (model.layers[i].mlp for i in self.span)
        ]
        dist.all_gather_object(maps, own, group=cpu_group)
        self.layers: dict[int, _Layer] = {}
        self.whole: dict[int, _Whole] = {}
        for n, i in enumerate(self.span):
            theirs = []
            for start, count in (m[n] for m in maps):
                there = torch.full((front.EXPERTS,), -1, dtype=torch.int32)
                there[start : start + count] = torch.arange(count, dtype=torch.int32)
                theirs.append(there)
            self.layers[i] = self._layer(i, front.owner_map(theirs).to(device))
        self.attention = DecodeAttention(device)
        self.scales_set = False
        self.counting = True  # rows per expert, until the experts are placed
        self.rows = owned.OwnedRows(self.rank, cpu_group, device)
        self.product = SendsToOwners(self.step, self.rows)
        self.dense = dense.Dense(self.step, device)
        self.front = front.Front(device)
        self.front.share(front.SharedRows(self.rank, cpu_group, device))
        self.pooled = dense._Turns(device, (owned.OWN_ROWS, owned.SIZE), torch.bfloat16)
        self.marked = front.MarkedRows(device) if NEAR else None
        prepare_expert_down(device)
        self.ready = torch.ones(32 * owned.MAX_ROWS, dtype=torch.int32, device=device)
        self.prefill = Prefill(self)
        register_post_placement(self._placed)
        model._derived_weight_cache_error = "Online weight updates are not supported with SGLANG_ROCM_MUSE_OVERLAP: its kernels run on converted copies."
        if NEAR:
            model._weight_export_error = "Weight export is not supported with SGLANG_ROCM_MUSE_OVERLAP: the original forms of the weights are freed."
            self._drop_stock_weights()
        logger.info(
            "Muse overlap: layers %d to %d run on the overlapping kernels",
            self.span[0],
            self.span[-1],
        )

    def for_step(self, forward_batch, rows: int, sp):
        """What runs the layers of ``span`` in a step of ``rows`` rows, and how the stream is sharded then (``sp``: as the
        stock layers would have it)."""
        mode = forward_batch.forward_mode
        if rows == 0:
            return None, sp
        if (
            mode.is_target_verify()
            and rows == forward_batch.batch_size * DECODE_ROWS
            and rows <= MAX_ROWS
        ):
            return self._checked_verify if CHECK else self._verify, None
        if (
            mode == ForwardMode.EXTEND
            and rows <= MAX_PREFILL
            and not torch.cuda.is_current_stream_capturing()
        ):
            return self._checked_extend if CHECK else self._extend, sp
        if CHECK:
            return None, sp
        raise RuntimeError(
            f"SGLANG_ROCM_MUSE_OVERLAP has no kernels for a step of {rows} rows ({mode}, {forward_batch.batch_size} requests)"
        )

    def _verify(
        self, positions, stream, attn_input, forward_batch, sp, captured, packer
    ):
        stream, taps = self.layers_between(
            positions, attn_input, stream, forward_batch, captured
        )
        behind = self.model.layers[self.span.stop].self_attn.pre_attn_norm
        if edges.ENABLED and captured and all(i in self.span for i in captured):
            tapped = [taps[i] for i in self.span if i in captured]
            left = edges.leave(stream, tapped, behind)
            if left is not None:
                return (
                    stream,
                    *left,
                )  # (the captures side by side: AuxHiddenStates as one tensor)
        attn_input = self.model.layers[self.span.stop].self_attn_input_norm(stream)
        return (
            stream,
            attn_input,
            [taps[i].to(torch.bfloat16) for i in self.span if i in captured],
        )

    def _extend(
        self, positions, stream, attn_input, forward_batch, sp, captured, packer
    ):
        def tap(i: int, rows: torch.Tensor, whole: int | None = None) -> None:
            if i in captured:
                rows = rows.to(torch.bfloat16)
                rows = rows if whole is None else sp_gather(rows, whole)
                packer.slot_of(rows.shape, torch.bfloat16).copy_(rows)

        run = self.prefill.replicated if sp is None else self.prefill.sharded
        return *run(positions, stream, forward_batch, sp and sp.num_tokens, tap), []

    def _layer(self, i: int, owners: torch.Tensor) -> _Layer:
        layer = self.model.layers[i]
        att, moe = layer.self_attn, layer.mlp
        following = self.model.layers[i + 1].self_attn.pre_attn_norm

        def matrix(codes: torch.Tensor, scales: torch.Tensor) -> types.SimpleNamespace:
            return types.SimpleNamespace(weight=codes, packed_weight_scale=scales)

        whole = self.whole[i] = _Whole(
            Matrix(*_quantized(gathered(att.qkv_proj.weight.data, 0))),
            Matrix(*_quantized(gathered(att.o_proj.weight.data, 1))),
            Matrix(*_quantized(moe.pre_expert_proj.weight.data)),
            Matrix(*_quantized(moe.post_expert_proj.weight.data)),
        )
        columns = att.qkv_proj.weight.shape[0]
        own = slice(self.rank * columns, (self.rank + 1) * columns)

        one = torch.ones(1, device=self.device)
        window = 2048 if att.attn.sliding_window_size > 0 else 0
        attention = types.SimpleNamespace(
            rotary_emb=att.rotary_emb,
            rms_norm_eps=att.norm_eps,
            scaling=att.scaling * att.scale_query_by,
            attn=types.SimpleNamespace(
                sliding_window=window, _k_scale=one, _v_scale=one
            ),
        )
        router = moe.router.weight.data.float()
        planes = _planes(
            router if router.shape[0] == moe.num_experts else router.t().contiguous()
        )
        behind_attention = _factors(
            layer._fused_attn_boundary._post_norm,
            layer.post_attention_residual_gate,
            layer._fused_attn_boundary._pre_norm,
        )
        behind_experts = _factors(
            layer.post_feedforward_layernorm,
            layer.post_feedforward_residual_gate,
            following,
        )
        across = [
            Factors(post, True, post_eps, alpha, beta, follow, eps)
            for (post, beta, alpha, follow), eps, post_eps in (
                behind_attention,
                behind_experts,
            )
        ]
        return _Layer(
            matrix(whole.qkvg.codes[own], whole.qkvg.scales[own]),
            matrix(*whole.output),
            whole.pooler,
            whole.unpooler,
            attention,
            planes,
            front.route_table(moe.expert_bias, owners),
            weight_of(moe.post_expert_norm),
            weight_of(moe.pre_expert_norm),
            behind_attention,
            behind_experts,
            self._placed_by_die(moe.experts),
            *across,
        )

    def _drop_stock_weights(self) -> None:
        """The other forms of these layers' dense matrices: no other kernel serves the layers when the experts lie by die."""
        before = torch.cuda.memory_allocated()
        for layer in (self.model.layers[i] for i in self.span):
            att, moe = layer.self_attn, layer.mlp
            for linear in (
                att.qkv_proj,
                att.o_proj,
                moe.pre_expert_proj,
                moe.post_expert_proj,
            ):
                linear.weight.data = linear.weight.data.new_empty(0)
            for owner, names in (
                (
                    att,
                    (
                        "ulysses_qkv_weight",
                        "ulysses_o_weight",
                        "ulysses_qkv_fp8",
                        "ulysses_o_fp8",
                    ),
                ),
                (att.qkv_proj, ("small_m_fp8_weight", "small_m_tiled_weight")),
                (att.o_proj, ("small_m_fp8_weight", "small_m_tiled_weight")),
                (moe.pre_expert_proj, ("small_m_fp8_weight", "small_m_tiled_weight")),
                (moe.post_expert_proj, ("small_m_fp8_weight", "small_m_tiled_weight")),
                (
                    moe,
                    (
                        "router_pooler_packed_weight",
                        "router_pooler_fp8_weight",
                        "router_pooler_shard_weight",
                        "router_weight_ek",
                    ),
                ),
            ):
                for name in names:
                    if getattr(owner, name, None) is not None:
                        setattr(owner, name, None)
            moe.sharded_proj_ready = False
        torch.cuda.empty_cache()
        logger.info(
            "Muse overlap: %.1f GiB of other forms of the weights freed, %.1f GiB in use",
            (before - torch.cuda.memory_allocated()) / 2**30,
            torch.cuda.memory_allocated() / 2**30,
        )

    def _placed_by_die(self, stored) -> _Experts:
        experts = _experts_of(stored)
        return experts._replace(near=NEAR and place_(experts.w13, experts.w2))

    @staticmethod
    def _reordered(experts: _Experts, start: int, src) -> None:
        """Weights by die lie by the number of the expert's place: a copy from another place may need its pairs of
        blocks turned."""
        count = experts.w13.shape[0]
        for weight in (experts.w13, experts.w2):
            blocks = _blocks(weight)
            per = len(blocks) // count
            die = die_of(torch.arange(count) * per * BLOCK).tolist()
            for p in range(count):
                if (
                    src[start + p] != start + p
                    and die[p] != die[src[start + p] % count]
                ):
                    here = blocks[p * per : (p + 1) * per].view(per // 2, 2, BLOCK)
                    here.copy_(here.flip(1).clone())

    @torch.no_grad()
    def _placed(self, moe, src) -> None:
        """The experts of a layer changed places: the router's rows and biases are numbered anew."""
        self.counting = False
        i = next((i for i in self.span if self.model.layers[i].mlp is moe), None)
        if i is None:
            return
        router = moe.router.weight.data.float()
        w = self.layers[i]
        w.planes.copy_(
            _planes(
                router
                if router.shape[0] == moe.num_experts
                else router.t().contiguous()
            )
        )
        w.table[:, 0].copy_(moe.expert_bias.float().view(torch.int32))
        if w.experts.near:
            self._reordered(w.experts, moe.local_expert_start, src)

    def set_scales(self) -> None:
        """The cache's scales, known with the first batch only, and where the pools lie."""
        backend = get_attn_backend()
        self._cache = lambda i: KVPools(
            *(t.view(-1, 4, 64) for t in backend.token_to_kv_pool.get_kv_buffer(i)),
            backend.page_size,
        )
        if not self.scales_set:
            for i in self.span:
                radix, attn = (
                    self.model.layers[i].self_attn.attn,
                    self.layers[i].attention.attn,
                )
                for name in ("k_scale", "v_scale"):
                    own = getattr(radix, name)
                    scale = getattr(backend, name) if own is None else own
                    setattr(attn, "_" + name, scale.detach().float().view(1).clone())
            kinds = [self.layers[i].attention for i in self.span]
            self.attention.refuse_factors(
                [(a.attn._k_scale.item(), a.scaling) for a in kinds]
            )
            assert self.attention._long and self.attention._windows, (
                "no attention kernels for these scales"
            )
            self.scales_set = True

    def batches(self, forward_batch) -> list:
        """What the attention kernels read, for each layer kind: [whole context, window]."""
        backend = get_attn_backend()
        fm, loc = backend.forward_metadata, forward_batch.out_cache_loc.long()
        self.set_scales()
        seq = fm.verify_seqlen_k_i32
        if seq is None:
            seq = (forward_batch.seq_lens + DECODE_ROWS).to(torch.int32)
        found = []
        for window in (False, True):
            table, slots = fm.kv_indices, loc
            if window and backend.use_sliding_window_kv_pool:
                table = fm.swa_page_table
                slots = backend.swa_kv_pool.full_to_swa_index_mapping[loc].long()
            found.append(
                DecodeBatch(
                    None,
                    table.to(torch.int32),
                    seq,
                    fm.qo_indptr[: seq.shape[0] + 1],
                    DECODE_ROWS,
                    slots,
                )
            )
        return found

    def first(self, x: torch.Tensor):
        """The stock boundary's BF16 rows as the kernels take them."""
        return Rows(x, codes=(edges.mxfp8_rows if edges.ENABLED else mxfp8_rows)(x))

    def begin(self) -> None:
        self.step.kept = deque([[]], maxlen=5)
        with (
            fills_together(edges.fill_many)
            if edges.ENABLED
            else contextlib.nullcontext()
        ):
            clear_tags()
            for kernel in (self.dense, self.attention, self.front, self.pooled):
                if (start := getattr(kernel, "new_step", None)) is not None:
                    start()
        self.rows.begin()
        if self.marked is not None:
            self.marked.begin()

    def run(
        self,
        i: int,
        positions,
        x,
        stream,
        batches,
        first: bool,
        last: bool,
        tapped: int | None,
    ):
        """One layer: (rows for the next one, this rank's stream, everybody's stream when tapped)."""
        w, step = self.layers[i], self.step
        batch = batches[bool(w.attention.attn.sliding_window)]._replace(
            kv_cache=self._cache(i)
        )
        rows = batch.slots.shape[0]
        qkvg = self.dense(w.qkvg, x, self.attention)
        heads = self.attention(w.attention, qkvg, positions, batch, self.product)
        step.keep(x, qkvg, heads)
        self.product(w.output, heads, i, 1)
        there = Rows(x.x, self.ready, 1) if first else None
        factors, eps, post_eps = w.behind_attention
        own, f = self.rows.own_sum(None, stream, factors, eps, post_eps, rows, there)
        step.keep(stream, own, f)
        step.crossed()
        return self._experts(w, rows, f, own, last, tapped)

    def _experts(self, w: _Layer, rows: int, f, stream, last: bool, tapped: int | None):
        moe, step = self.model.layers[self.span[0]].mlp, self.step
        if rows > front.FEW_ROWS:
            self.front.scores(f.x, w.planes, None, (f.tags, f.number))
        pooled = dense.whole(*w.pooler, f, None, True, into=self.pooled)
        if rows <= front.FEW_ROWS:
            self.front.scores(f.x, w.planes, None, (f.tags, f.number))
        picked = self.front.rows(
            None,
            pooled.x,
            w.table,
            w.front_norm,
            moe.pre_expert_norm.eps,
            multiplier=moe.router_multiplier or 1.0,
            factor=moe.route_scale,
            division_eps=moe.route_eps,
            real=step.real,
            pooled_ready=True,
            beside=True,
            shared=rows,
        )
        e, height = w.experts, 64 if rows > 288 else 16
        marks = (
            self.marked.take()
            if e.near and rows * front.TOP_K <= front.MARKED_ROUTES
            else None
        )
        act = self.front(
            picked, e.w13, e.scale13, tile_rows=height, near=e.near, marks=marks
        )
        tables = act.codes, act.scales, act.hist
        out = expert_down(
            *tables,
            e.w2,
            e.scale2,
            _down_height(rows, e.near),
            near=e.near,
            beside=marks is not None,
        )
        factors, eps, post_eps = w.behind_experts
        behind = self.rows.behind_experts(
            out,
            act.row_of_route,
            picked.coef,
            w.expert_norm,
            moe.post_expert_norm.eps,
            w.unpooler,
            stream,
            factors,
            eps,
            post_eps,
            tap=tapped,
            marks=marks and (*marks, act.start[-1:]),
            tagged=last or not self.dense.by_words(rows),
        )
        step.keep(f, stream, picked, act, out, behind)
        step.crossed()
        return behind.x, behind.stream, behind.tapped

    def layers_between(self, positions, x, stream, forward_batch, taps: list[int]):
        """The layers 1 .. n - 2: everybody's stream behind the last one, and behind those in ``taps``."""
        batches, found = self.batches(forward_batch), {}
        rows = self.first(x)
        self.begin()
        used = 0
        for i in self.span:
            last = i == self.span[-1]
            tapped = used if last or i in taps else None
            used += tapped is not None
            rows, stream, everybody = self.run(
                i, positions, rows, stream, batches, i == self.span[0], last, tapped
            )
            if tapped is not None:
                found[i] = everybody
        return found[self.span[-1]], found

    # SGLANG_ROCM_MUSE_OVERLAP_CHECK

    def _checked_verify(
        self, positions, stream, attn_input, forward_batch, sp, captured, packer
    ):
        taps = []

        def ours(i: int, before: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            self.begin()
            batches = self.batches(forward_batch)
            return self.run(
                i, positions, self.first(x), before, batches, True, True, 0
            )[-1]

        def keep(i: int, after: torch.Tensor) -> None:
            if i in captured:
                taps.append(after.to(torch.bfloat16))

        return *self._checked(
            ours, keep, positions, stream, attn_input, forward_batch, None
        ), taps

    def _checked_extend(
        self, positions, stream, attn_input, forward_batch, sp, captured, packer
    ):
        def ours(i: int, before: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            run = self.prefill.replicated if sp is None else self.prefill.sharded
            return run(
                positions,
                before,
                forward_batch,
                sp and sp.num_tokens,
                lambda *_: None,
                range(i, i + 1),
            )[0]

        def keep(i: int, after: torch.Tensor) -> None:
            if i in captured:
                packer.slot_of(after.shape, torch.bfloat16).copy_(after)

        return *self._checked(
            ours, keep, positions, stream, attn_input, forward_batch, sp
        ), []

    def _checked(self, ours, keep, positions, stream, attn_input, forward_batch, sp):
        """The stock layers; each of ours runs from the stock layer's own input."""
        rows = stream.shape[0] if sp is None else sp.num_tokens
        own = (
            stream.shape[0]
            if sp is None
            else min(stream.shape[0], rows - self.rank * stream.shape[0])
        )
        for i in self.span:
            before, x = (
                stream.clone(),
                self.model.layers[i].self_attn_input_norm(stream),
            )
            stream, attn_input, _ = self.model.layers[i](
                positions,
                stream,
                forward_batch,
                attn_input=x,
                ffn_boundary=self.model._ffn_boundaries[i],
                sp=sp,
            )
            result = ours(i, before, x)
            if not torch.cuda.is_current_stream_capturing():
                torch.cuda.synchronize()
                start, stock, off = (t[:own].double() for t in (before, stream, result))
                change, off = stock - start, off - stock
                logger.info(
                    "Muse overlap check, %s, layer %d, %d rows: difference / change of the stream %.4f (worst row %.4f), "
                    "cosine %.6f, finite %s",
                    forward_batch.forward_mode,
                    i,
                    rows,
                    off.norm() / change.norm(),
                    (off.norm(dim=1) / change.norm(dim=1)).max(),
                    torch.nn.functional.cosine_similarity(
                        (off + change).flatten(), change.flatten(), 0
                    ),
                    bool(result[:own].isfinite().all()),
                )
            keep(i, stream)
        return stream, self.model.layers[self.span.stop].self_attn_input_norm(stream)
