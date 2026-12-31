# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Taken from vLLM (AMD's Muse Spark kernels, vllm/models/muse_spark/amd/tail and vllm/models/ergo/amd/tail), changed: it
# takes SGLang's draft model, embedded rows, K and V pools and compact token table.
"""The layers of the DFlash2 draft on kernels that overlap, for 1 to 64 requests (``SGLANG_ROCM_MUSE_OVERLAP=1``).

They stand in for ``DFlashDraftModel.forward`` on a verify step's rows. The draft's K and V pools are BF16
(``--speculative-draft-kv-cache-dtype bf16``); a run of 32 tokens of the compact window lies side by side in them, so the
window starts at a multiple of 32 tokens (``WINDOW_STEP``)."""

import torch

from .kernels import draft_attention_gfx1250 as draft_attention
from .kernels.draft_runtime import cleared_tags
from .kernels.runtime import CHECK, DECODE_ROWS, init_logger

logger = init_logger(__name__)

WINDOW_STEP = 32
H = 8192
JOINT_ROWS = range(129, 385)

_COMPUTE, _STREAM, _MOVER = "compute_bound", "bandwidth_bound", "data mover"
_TILES: dict[tuple[int, int], tuple] = {
    (50512, 8192): (
        (16, _STREAM, (16, 128, 128, 3, 2)),
        (32, _STREAM, (32, 256, 128, 3, 4)),
        (64, _STREAM, (64, 256, 128, 3, 4)),
        (128, _MOVER, (128, 256, 128, 3, 2, 2)),
        (192, _MOVER, (192, 256, 128, 2, 2, 4)),
        (256, _MOVER, (256, 256, 128, 2, 2, 4)),
        (384, _MOVER, (192, 256, 128, 2, 2, 4)),
        (512, _MOVER, (256, 256, 128, 2, 2, 4)),
    ),
    (14336, 8192): (
        (8, _STREAM, (16, 64, 256, 3, 2)),
        (64, _STREAM, (64, 64, 256, 3, 4)),
        (128, _STREAM, (128, 64, 128, 3, 4)),
        (256, _STREAM, (128, 128, 128, 3, 4)),
        (384, _MOVER, (192, 128, 128, 3, 2, 2)),
        (512, _MOVER, (256, 128, 128, 3, 2, 2)),
    ),
    (8192, 7168): (
        (128, None, ()),
        (256, _STREAM, (128, 64, 128, 3, 4)),
        (512, _STREAM, (128, 128, 128, 3, 4)),
    ),
    (2048, 8192): (
        (128, None, ()),
        (256, _STREAM, (32, 64, 512, 3, 4)),
        (512, _STREAM, (64, 64, 256, 4, 4)),
    ),
    (2560, 8192): (
        (128, None, ()),
        (192, _COMPUTE, (32, 64, 256, 5, 2, 1)),
        (320, _STREAM, (64, 64, 256, 4, 4)),
        (512, _COMPUTE, (64, 128, 128, 6, 4)),
    ),
    (8192, 2048): (
        (128, None, ()),
        (256, _STREAM, (64, 128, 256, 3, 4)),
        (512, _COMPUTE, (128, 128, 128, 4, 4)),
    ),
}


def product(x: torch.Tensor, weight: torch.Tensor, y=None) -> torch.Tensor:
    """`x @ weight.T` in BF16."""
    from aiter.ops.triton.gemm.basic.gemm_a16w16 import gemm_a16w16

    shape, rows = (weight.shape[0], weight.shape[1]), x.shape[0]
    tiles = _TILES.get(shape, ())
    kind, tile = next(((k, t) for last, k, t in tiles if rows <= last), (None, ()))
    if kind is None:
        from aiter.ops.triton.utils.gemm_config_utils import get_gemm_config

        m, (n, k) = rows, shape
        config, _ = get_gemm_config("GEMM-A16W16", m, n, k, backend="gluon")
        if config.get("kernel_type") == "compute_bound":
            config = dict(config, REGISTER_STORE=2)
        return gemm_a16w16(x, weight, y=y, config=dict(config))
    if kind == _MOVER:
        from aiter.ops.flydsl.gemm_a16w16_tdm import gemm_a16w16_tdm

        names = (
            "block_m",
            "block_n",
            "block_k",
            "stages",
            "m_waves",
            "n_waves",
            "split_k",
        )
        options = dict(zip(names, tile))
        return gemm_a16w16_tdm(x, weight.t(), y, interleave=True, **options)
    names = (
        "BLOCK_M",
        "BLOCK_N",
        "BLOCK_K",
        "NUM_BUFFERS",
        "num_warps",
        "waves_per_eu",
    )
    config = {"waves_per_eu": 0, "REGISTER_STORE": 2 if kind == _COMPUTE else 0}
    config.update(zip(names, tile))
    return gemm_a16w16(x, weight, y=y, config=config, kernel_type=kind)


class DraftBlock:
    """One layer of the draft."""

    def __init__(self, layer, turn: torch.Tensor) -> None:
        a, m = layer.self_attn, layer.mlp
        self.attn, self.turn = a, turn
        self.wqkv, self.wo = a.qkv_proj.weight.data, a.o_proj.weight.data
        self.gate_up, self.down = m.gate_up_proj.weight.data, m.down_proj.weight.data
        self.norm_in = layer.input_layernorm.weight.data.float()
        self.norm_post = layer.post_attention_layernorm.weight.data.float()
        self.q_norm = a.q_norm.weight.data.float()
        self.k_norm = a.k_norm.weight.data.float()
        self.eps = layer.input_layernorm.variance_epsilon
        self.convs = [
            (c.kernel_projection.weight.data, *c.base_kernel.data.float())
            for c in (layer.attention_conv, layer.mlp_conv)
        ]
        self.score_bound = draft_attention.score_bound(
            self.q_norm, self.k_norm, a.scaling
        )

    def refusal(self) -> str | None:
        weights = (self.wqkv, self.wo, self.gate_up, self.down)
        weights += tuple(c[0] for c in self.convs)
        if any(w.dtype != torch.bfloat16 or not w.is_contiguous() for w in weights):
            return "weights that are not BF16"
        a = self.attn
        if (
            a.qkv_proj.bias is not None
            or a.v_scale is not None
            or a.attention_sink_bias is not None
        ):
            return "a bias, a scale of V or attention sinks"
        if (a.sliding_window_size or -1) <= 0:
            return "a layer that attends to its whole context"
        if self.score_bound > draft_attention.MAX_SCORE:
            return f"attention scores up to 2^{self.score_bound:.0f}"
        return None

    def mlp(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = product(x, self.gate_up).chunk(2, dim=-1)
        return product(torch.nn.functional.silu(gate) * up, self.down)


class DraftHead:
    """The draft's choice of tokens behind its layers: the head's product, then candidates and walk in one launch, which
    draws with SGLang's coins. Created collectively."""

    def __init__(self, model, head: torch.Tensor, comm, tp_group, scale, cap) -> None:
        from .kernels.select_walk_gfx1250 import SelectWalk

        selector = model.candidate_selector
        self.head, self.comm = head, comm
        self.project = selector.hidden_projection.weight.data
        self.walk = SelectWalk(
            selector.predecessor_codebook.data,
            selector.successor_codebook.data,
            tp_group.cpu_group,
            head.device,
            scale,
            cap,
        )
        self.hidden = torch.zeros(
            64 * DECODE_ROWS,
            self.project.shape[0],
            dtype=torch.bfloat16,
            device=head.device,
        )

    @staticmethod
    def refusal(model, head, scale, cap) -> str | None:
        from .kernels.best_tokens_gfx1250 import SHARD, WORLD
        from .kernels.select_walk_gfx1250 import CANDIDATES, RANK

        selector = getattr(model, "candidate_selector", None)
        if selector is None or selector.top_k != CANDIDATES:
            return "no selector with 16 candidates"
        tables = (selector.predecessor_codebook, selector.successor_codebook)
        weights = (*tables, selector.hidden_projection.weight, head)
        if any(x.dtype != torch.bfloat16 or not x.is_contiguous() for x in weights):
            return "weights that are not BF16"
        if any(tuple(x.shape) != (SHARD * WORLD, RANK) for x in tables):
            return "the pair tables"
        if (
            tuple(head.shape) != (SHARD, H)
            or selector.hidden_projection.bias is not None
        ):
            return "the head"
        if scale is None or cap is None or model.shift_label:
            return "logits without a scale or a cap"
        return None

    def __call__(
        self, rows, anchors, slots, coins, table, force_greedy, resolved, out
    ) -> None:
        from .kernels import gemm_gfx1250 as small

        logger.info_once(
            "Muse overlap serves the draft's head and walk, %d rows", rows.shape[0]
        )
        gate = self.comm.gate(rows)
        if gate[0]:  # beside the last exchange
            self.comm.keep(rows)
            tags = (self.comm.gate_tags(), gate[1], None)
            hidden = small.gemm(rows, self.project, self.hidden[: len(rows)], gate=tags)
        else:
            hidden = small.gemm(rows, self.project, self.hidden[: len(rows)])
        logits = product(rows, self.head)
        self.walk(
            logits, hidden, anchors, slots, coins, table, force_greedy, resolved, out
        )


class DraftContext:
    """The draft's K and V of a verify step's rows, from the target's states behind five layers: for all rows, also those
    whose tokens are not accepted (a later step writes their places again before it reads them)."""

    def __init__(self, model, fc: torch.Tensor, comm, wide, tp_group, turn) -> None:
        from .kernels.draft_context_gfx1250 import ContextByState, ContextChain

        self.fc, self.turn, self.layers = fc, turn, list(model.layers)
        first = self.layers[0].self_attn
        self.kv = torch.cat(
            [x.self_attn.qkv_proj.weight.data[first.q_size :] for x in self.layers]
        )
        self.norm = model.hidden_norm.weight.data.float()
        self.k_norms = torch.stack(
            [x.self_attn.k_norm.weight.data.float() for x in self.layers]
        )
        self.eps = model.hidden_norm.variance_epsilon
        self.chain = ContextChain(comm, fc.device, wide)
        self.many = ContextByState(self.chain, fc, tp_group.cpu_group)
        self.caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.window_ids = False

    @staticmethod
    def weight_of(model, tp_group) -> torch.Tensor | None:
        """This rank's rows of the projection of the five states."""
        from .kernels.draft_context_gfx1250 import OWN

        fc = getattr(getattr(model, "fc", None), "weight", None)
        if fc is None or getattr(model.fc, "bias", None) is not None:
            return None
        if fc.shape[0] == OWN * tp_group.world_size:
            fc = fc.data[tp_group.rank_in_group * OWN :][:OWN]
        return fc.data

    @staticmethod
    def refusal(model, tp_group) -> str | None:
        from .kernels.draft_context_gfx1250 import OWN, TAPS

        fc = DraftContext.weight_of(model, tp_group)
        if (
            fc is None
            or tuple(fc.shape) != (OWN, TAPS * H)
            or fc.dtype != torch.bfloat16
        ):
            return "the projection of the target's states"
        if len(model.layers) != 5 or getattr(model, "hidden_norm", None) is None:
            return "the number of layers or the states' norm"
        return None

    def bind(self, pool) -> None:
        """The draft's K and V pools, once they are there."""
        self.caches = [
            tuple(pool.get_kv_buffer(x.self_attn.attn.layer_id)) for x in self.layers
        ]
        # Whether its places go by the ids of the target's sliding window, else by those of the whole context.
        self.window_ids = pool.follows_target_swa_ids

    def begin_beside(self) -> None:
        """In the list of what the target's first launch fills."""
        from .kernels.runtime import fill

        self.chain.comm.new_step()
        for words in cleared_tags():
            fill(words, 0)

    def beside(self, states: list, out, positions, slots):
        """In the target's step, behind a launch that has waited for the five ``states``: puts them side by side into ``out`` and
        projects them. Returns what is to be launched one exchange later: the rest of the chain."""
        chain = self.chain
        assert out.shape[0] <= chain.max_rows and self.caches
        projected = chain.project(out, self.fc, chain.gather(states, out))
        args = (self.kv, self.norm, self.k_norms, self.turn, positions, slots)
        return lambda: chain.store(projected, *args, self.caches, self.eps)

    def __call__(
        self, states: torch.Tensor, positions: torch.Tensor, slots: torch.Tensor
    ) -> None:
        """Behind the target's layers, from the five states of a row side by side."""
        comm = self.chain.comm
        comm.begin()
        args = (
            self.norm,
            self.k_norms,
            self.turn,
            positions,
            slots,
            self.caches,
            self.eps,
        )
        if states.shape[0] > self.chain.max_rows:
            self.many(states, self.kv, *args)
        else:
            self.chain(states, self.fc, self.kv, *args)


class VerifySteps:
    """What follows the target's layers, for 1 to 64 requests: the head's product, then check, acceptance and next token in
    one launch, then the draft's K and V. The worker calls it as it calls the one-request launch of the monokernel."""

    MOST = 64

    def __init__(
        self,
        head: torch.Tensor,
        context: DraftContext,
        tp_group,
        scale,
        cap,
        block: bool,
    ) -> None:
        from .kernels.verify_topk_gfx1250 import TopKVerify

        self.head, self.context = head, context
        self.check = TopKVerify(tp_group.cpu_group, head.device, scale, cap, block)

    def bind(self, pool) -> None:
        self.context.bind(pool)

    def run(
        self, x, taps, positions, slots, forced: int = 0, stored: bool = False, **rest
    ) -> None:
        """``stored``: the target's step has written the draft's K and V."""
        from sglang.kernels.ops.gemm.lmhead_splitk_fp32 import lmhead_fp32

        rows = x.shape[0]
        logger.info_once(
            "Muse overlap serves head, check and the draft's context, %d rows", rows
        )
        self.check(lmhead_fp32(x, self.head), forced, **rest)
        if not stored:
            self.context(taps, positions.reshape(-1), slots.reshape(-1))


class DraftBlocks:
    """The draft's layers on verify steps, created collectively before the KV pools are sized."""

    def __init__(self, model, tp_group, window: int) -> None:
        from .kernels import chiplets_gfx1250 as chiplets
        from .kernels.draft_attention_chain_gfx1250 import DraftAttentionChain
        from .kernels.draft_exchange_gfx1250 import _EMBED, DraftExchange
        from .kernels.draft_half_gfx1250 import FeedForwardHalf
        from .kernels.draft_tile_gfx1250 import TileProducts
        from .kernels.draft_wide_gfx1250 import WideProducts
        from .kernels.peers import function

        self.check = CHECK
        self.device = device = model.norm.weight.device
        turn = model.layers[0].self_attn.rotary_emb.cos_sin_cache
        turn = turn.view(turn.shape[0], -1).to(torch.bfloat16)
        self.most = window + WINDOW_STEP
        self.blocks = [DraftBlock(layer, turn) for layer in model.layers]
        self.next_norms = [b.norm_in for b in self.blocks[1:]]
        self.next_norms.append(model.norm.weight.data.float())
        self.comm = DraftExchange(tp_group.rank_in_group, tp_group.cpu_group, device)
        self.half = FeedForwardHalf(self.comm, device)
        self.products = DraftAttentionChain(self.comm, device)
        self.wide = WideProducts(device)
        self.tiles = TileProducts(device)
        draft_attention.prepare(device)
        chiplets.prepare(device)
        self.embed = function(_EMBED, "embed", device.index)
        self.starts = torch.arange(
            0, 64 * DECODE_ROWS + 1, DECODE_ROWS, dtype=torch.int32, device=device
        )
        self.counted = torch.arange(64 * DECODE_ROWS, dtype=torch.int32, device=device)
        self.places: dict[int, torch.Tensor] = {}
        # the rows of the graphs in which these layers run
        self.recorded: set[int] = set()
        self.head: DraftHead | None = None
        self.verify: VerifySteps | None = None
        self.tp_group = tp_group

    def add_verify(
        self, model, head: torch.Tensor, scale: float, cap: float, block: bool
    ) -> str | None:
        """Collective: ``verify`` for a target with this head, logit scale and cap, with block verification or token by
        token; or why there is none."""
        from .kernels.best_tokens_gfx1250 import SHARD
        from .kernels.verify_topk_gfx1250 import CANDIDATES

        selector = getattr(model, "candidate_selector", None)
        if selector is None or selector.top_k != CANDIDATES:
            return f"no selector with {CANDIDATES} candidates"
        if (
            tuple(head.shape) != (SHARD, H)
            or head.dtype != torch.bfloat16
            or not head.is_contiguous()
        ):
            return f"the target's head {head.dtype} {tuple(head.shape)}"
        if (why := DraftContext.refusal(model, self.tp_group)) is not None:
            return why
        fc = DraftContext.weight_of(model, self.tp_group)
        context = DraftContext(
            model, fc, self.comm, self.wide, self.tp_group, self.blocks[0].turn
        )
        self.verify = VerifySteps(head, context, self.tp_group, scale, cap, block)
        return None

    @staticmethod
    def refusal(model, tp_group) -> str | None:
        """Why the kernels cannot serve this draft (the same on every rank), or None."""
        from .kernels.draft_exchange_gfx1250 import BLOCK, CHANNELS, TAPS, WORLD
        from .kernels.draft_half_gfx1250 import FeedForwardHalf
        from .kernels.draft_products_gfx1250 import DraftProducts
        from .kernels.draft_tile_gfx1250 import TileProducts
        from .kernels.draft_wide_gfx1250 import WideProducts

        if tp_group.world_size != WORLD:
            return f"{tp_group.world_size} GPUs"
        first = model.layers[0]
        convs = first.attention_conv, first.mlp_conv
        if any(c is None for c in convs) or any(
            (c.taps, c.group_size, c.block_size) != (TAPS, CHANNELS, BLOCK)
            for c in convs
        ):
            return "the convolutions"
        if not first.self_attn.use_table_qk_norm_rope or model.use_hc:
            return "the rotation or the connections"
        empty = torch.empty(0)
        for layer in model.layers:
            b = DraftBlock(layer, empty)
            if (why := b.refusal()) is not None:
                return why
            if not (
                DraftProducts.takes(b.wqkv, b.wo)
                and all(FeedForwardHalf.takes(c[0], b.gate_up, b.down) for c in b.convs)
                and all(
                    WideProducts.takes(form, w)
                    for form, w in (
                        ("qkv", b.wqkv),
                        ("gated", b.gate_up),
                        ("down", b.down),
                        *(("coefs", c[0]) for c in b.convs),
                    )
                )
            ):
                return "the shapes of the weights"
            if (why := TileProducts.refusal(b.gate_up, b.down)) is not None:
                return why
        return None

    def serves(self, embeds: torch.Tensor | None, forward_batch) -> bool:
        from .kernels.draft_exchange_gfx1250 import BLOCK, MAX_ROWS

        rows = 0 if embeds is None else embeds.shape[0]
        return (
            0 < rows <= MAX_ROWS
            and rows % BLOCK == 0
            and embeds.dtype == torch.bfloat16
            and embeds.is_contiguous()
            and forward_batch.forward_mode.is_target_verify()
            and forward_batch.seq_lens.shape[0] * DECODE_ROWS == rows
        )

    def _first(self, embeds: torch.Tensor, clears) -> tuple[torch.Tensor, torch.Tensor]:
        """The residual stream and the first layer's input, from rows that are embedded already."""
        import struct

        from .kernels.peers import launch

        n, ids = embeds.shape[0], self.counted
        at = embeds.data_ptr()
        if (table := self.places.get(at)) is None:
            table = self.places[at] = torch.tensor([at], device=self.device)
        residual = torch.empty(n, H, dtype=torch.float32, device=self.device)
        out = torch.empty(n, H, dtype=torch.bfloat16, device=self.device)
        weight, eps = self.blocks[0].norm_in, self.blocks[0].eps
        tensors = (ids, table, weight, residual, out)
        args = struct.pack("<6Q3if", *(t.data_ptr() for t in tensors), 0, -1, n, 1, eps)
        args += struct.pack("<2i", n, len(clears))
        groups = n
        for x in clears:
            args += struct.pack("<2q", x.data_ptr(), x.nbytes)
            groups += -(-x.nbytes // (256 * 1024))
        args += bytes(16 * (4 - len(clears)))
        self.comm.keep(residual, out, embeds)
        launch(self.embed, args + bytes(16), groups, 512, self.device, False)
        return residual, out

    def attention_args(self, positions: torch.Tensor, forward_batch) -> list[tuple]:
        """What the attention kernels read, for each layer."""
        from sglang.srt.model_executor.forward_context import get_attn_backend

        backend = get_attn_backend()
        requests = forward_batch.seq_lens.shape[0]
        seq_lens = forward_batch.seq_lens
        out = []
        for b in self.blocks:
            a = b.attn
            cache = backend.token_to_kv_pool.get_kv_buffer(a.attn.layer_id)
            out.append(
                (
                    tuple(cache),
                    backend.req_to_token,
                    forward_batch.req_pool_indices,
                    seq_lens,
                    self.starts[: requests + 1],
                    DECODE_ROWS,
                    b.q_norm,
                    b.k_norm,
                    a.q_norm.variance_epsilon,
                    a.scaling,
                    positions,
                    b.turn,
                    # (SGLang counts the keys in front of a row, the kernels the row itself too)
                    a.sliding_window_size + 1,
                    not _both_ways(a),
                    self.most,
                )
            )
        return out

    def _attention_half(self, block, args, x, residual, first):
        products, rows = self.products, x.shape[0]
        front = (0, 0) if first else self.comm.gate(x)
        emptied = self.comm.emptied() if front[0] and self.half.serves(rows) else front
        project, before, behind = block.convs[0]
        enter = self.half.enter if self.half.serves(rows) else products.enter
        x, coefs, gate = enter(x, project, before, barrier=first)
        products.qkv(x, block.wqkv, gate)
        products.attention(*args, before=front)
        requests = args[3].shape[0]
        products.output(block.wo, behind, coefs, args[4][requests:], emptied)
        return self.comm.receive(residual, block.norm_post, block.eps, edge=0)

    def __call__(self, embeds, positions, forward_batch) -> torch.Tensor:
        from .kernels import chiplets_gfx1250 as chiplets

        comm, eps, rows = self.comm, self.blocks[0].eps, embeds.shape[0]
        args = self.attention_args(positions, forward_batch)
        requests = forward_batch.seq_lens.shape[0]
        chain = rows <= self.products.MAX_ROWS and self.products.takes_requests(
            requests
        )
        logger.info_once("Muse overlap serves the draft's layers, %d rows", rows)
        comm.new_step()
        clears = cleared_tags()
        if torch.cuda.is_current_stream_capturing():
            self.recorded.add(rows)
            chiplets.let_all_chiplets_overlap(self.device)
        residual, x = self._first(embeds, clears)
        half = self.half if self.half.serves(rows) else None
        if chain:
            self.products.begin(rows)
        wide = self.wide if rows in self.wide.ROWS else None
        matrix = wide or (lambda form, x, w: product(x, w))
        inner = self.tiles if self.tiles.serves(rows) else wide
        joint = self.products if rows in JOINT_ROWS else None

        def enter(x, project, before, first=False):
            if joint is not None:
                return joint.enter_wide(x, project, before, barrier=first)
            coefs = matrix("coefs", x, project)
            return comm.convolve(x, coefs, before), coefs

        for i, (block, next_norm) in enumerate(zip(self.blocks, self.next_norms)):
            if chain:
                residual, x = self._attention_half(block, args[i], x, residual, i == 0)
            else:
                project, before, behind = block.convs[0]
                h, coefs = enter(x, project, before, i == 0)
                qkv = matrix("qkv", h, block.wqkv)
                h = product(draft_attention.draft_attention(qkv, *args[i]), block.wo)
                residual, x = comm.add_norm(
                    h, coefs, behind, residual, block.norm_post, eps, edge=0
                )
            project, before, behind = block.convs[1]
            if half is not None:
                weights = (project, before, behind, block.gate_up, block.down)
                half(x, *weights, chained=chain)
                residual, x = comm.receive(residual, next_norm, eps, edge=1)
                continue
            if wide is not None and chain:
                h, coefs, _ = self.products.enter(
                    x, project, before, barrier=False, matrix=True
                )
            else:
                h, coefs = enter(x, project, before)
            if inner is None:
                h = block.mlp(h)
            else:
                h = inner("down", inner("gated", h, block.gate_up), block.down)
            residual, x = comm.add_norm(
                h, coefs, behind, residual, next_norm, eps, edge=1
            )
        return x

    def compare(self, ours: torch.Tensor, stock: torch.Tensor) -> None:
        """SGLANG_ROCM_MUSE_OVERLAP_CHECK: both results of an eager step, each request's worst row."""
        torch.cuda.synchronize()
        a, b = ours.double(), stock.double()
        off = (a - b).norm(dim=1) / b.norm(dim=1)
        cosine = torch.nn.functional.cosine_similarity(a, b, 1)
        logger.info(
            "Muse overlap check, draft, %d rows: difference / size %.4f (worst row %.4f), worst cosine %.6f, finite %s",
            *(len(a), off.mean(), off.max(), cosine.min(), bool(a.isfinite().all())),
        )


def _both_ways(attention) -> bool:
    from sglang.srt.layers.radix_attention import AttentionType

    return attention.attn_type == AttentionType.ENCODER_ONLY


def build(model, tp_group, window: int | None, pool_dtype, head) -> DraftBlocks | None:
    """Collective, before the draft's KV pool is made: the draft's layers, or None with the reason in the log."""
    why = None
    if window is None:
        why = "no --speculative-draft-window-size"
    elif pool_dtype != torch.bfloat16:
        why = f"--speculative-draft-kv-cache-dtype bf16, not {pool_dtype}"
    why = why or DraftBlocks.refusal(model, tp_group)
    first = tp_group.rank_in_group == 0
    if first:
        logger.info("Muse overlap, the draft's layers: %s", why or "on")
    if why:
        return None
    blocks = DraftBlocks(model, tp_group, window)
    model._derived_weight_cache_error = "Online weight updates are not supported with SGLANG_ROCM_MUSE_OVERLAP: the draft's kernels run on converted copies."
    scale = model.draft_config.output_multiplier
    cap = model.draft_config.final_logit_softcapping
    if head is None:
        why = "no head to sample from"
    else:
        why = DraftHead.refusal(model, head, scale, cap)
    if first:
        logger.info("Muse overlap, the draft's head and walk: %s", why or "on")
    if why is None:
        blocks.head = DraftHead(model, head, blocks.comm, tp_group, scale, cap)
    return blocks


__all__ = ["WINDOW_STEP", "DraftBlocks", "build", "product"]
