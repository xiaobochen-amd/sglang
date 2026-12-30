"""The layers of Muse Spark's DFlash2 draft on kernels that overlap (SGLANG_ROCM_MUSE_OVERLAP_DRAFT=1, default off).

A half layer's input convolution, matrices and output convolution are the draft's own (``models/dflash.py``). Here one
launch exchanges the ranks' partial rows, convolves them, adds the residual and norms the next input, and the next
half's coefficients and input convolution run beside it, row by row as the exchange finishes them. SiLU(gate) x value is
one launch for 17 to 32 requests. The residual is FP32 (the stock layers round it to BF16 behind every half).

SGLANG_ROCM_MUSE_OVERLAP_DRAFT=check: outside of graphs the stock layers run too, their rows go on and the difference is
logged.
"""

import logging
import os

import torch

from sglang.srt.runtime_context import get_parallel

from .kernels.draft_gfx1250 import BLOCK, WORLD, Boundary, Enter, FeedForward, H
from .kernels.runtime import fill

logger = logging.getLogger(__name__)

_SWITCH = os.environ.get("SGLANG_ROCM_MUSE_OVERLAP_DRAFT", "0")
ENABLED, CHECK = _SWITCH in ("1", "check"), _SWITCH == "check"


def _refusal(model) -> str | None:
    from sglang.srt.models.dflash import DFlashAttention, _is_plain_rmsnorm

    layers, parallel = model.layers, get_parallel()
    norms = [n for a in layers for n in (a.input_layernorm, a.post_attention_layernorm)]
    if parallel.tp_size != WORLD or parallel.pp_size != 1:
        return "not four ranks"
    if any(
        type(a.self_attn) is not DFlashAttention
        or a.self_attn.attention_sink_bias is not None
        or a.post_self_attn_layernorm is not None
        or a.post_feedforward_layernorm is not None
        for a in layers
    ):
        return "another kind of layer"
    for conv in (c for a in layers for c in (a.attention_conv, a.mlp_conv)):
        if conv is None or (conv.taps, conv.group_size, conv.block_size) != (
            2,
            16,
            BLOCK,
        ):
            return "the convolutions"
        if conv.kernel_projection.weight.dtype != torch.bfloat16:
            return "the convolutions' matrices"
    if model.use_hc or not all(_is_plain_rmsnorm(n) for n in (*norms, model.norm)):
        return "the norms"
    if len({n.variance_epsilon for n in (*norms, model.norm)}) != 1:
        return "norms of different epsilon"
    if any(
        m.bias is not None or m.weight.dtype != torch.bfloat16
        for a in layers
        for m in (a.self_attn.o_proj, a.mlp.gate_up_proj, a.mlp.down_proj)
    ):
        return "matrices that are not BF16 or have a bias"
    return None


def build(model):
    """Collective, behind the loading of the draft: its ``DraftLayers``, or None when off or not served."""
    if not ENABLED:
        return None
    if why := _refusal(model):
        logger.warning(
            "Muse overlap: the draft's layers stay on the stock kernels: %s", why
        )
        return None
    return DraftLayers(model)


class DraftLayers:
    def __init__(self, model) -> None:
        group = get_parallel().tp_group
        device = torch.device("cuda", torch.cuda.current_device())
        self.layers = list(model.layers)
        self.eps = model.norm.variance_epsilon
        norms = [a.input_layernorm for a in self.layers[1:]] + [model.norm]
        # (behind the attention, behind the feed-forward), and [2, 2, H] convolution kernels in FP32
        self.norms = [
            (
                a.post_attention_layernorm.weight.detach().float(),
                n.weight.detach().float(),
            )
            for a, n in zip(self.layers, norms)
        ]
        self.tables = [
            tuple(
                c.base_kernel.detach().float() for c in (a.attention_conv, a.mlp_conv)
            )
            for a in self.layers
        ]
        gates, tags, mail = 2 * 32 * 512, 2 * 32 * Enter.GROUPS, 32 * 256
        self.tags = torch.zeros(gates + tags + mail, dtype=torch.int32, device=device)
        gates, tags, mail = self.tags.split((gates, tags, mail))
        self.boundary = Boundary(
            group.rank_in_group, group.cpu_group, device, gates.view(2, -1)
        )
        self.enter = Enter(self.boundary, device, tags.view(2, -1))
        first = self.layers[0].mlp
        self.feed_forward = (
            FeedForward(device, mail)
            if FeedForward.takes(first.gate_up_proj.weight, first.down_proj.weight)
            else None
        )
        logger.info(
            "Muse overlap: the draft's %d layers run on the overlapping kernels, up to %d rows",
            len(self.layers),
            Enter.MAX_ROWS,
        )

    def serves(self, x: torch.Tensor) -> bool:
        rows = x.shape[0]
        return (
            0 < rows <= Enter.MAX_ROWS
            and rows % BLOCK == 0
            and x.dtype == torch.bfloat16
            and x.shape[1] == H
        )

    @staticmethod
    def checks() -> bool:
        return CHECK and not torch.cuda.is_current_stream_capturing()

    @staticmethod
    def compare(ours: torch.Tensor, stock: torch.Tensor) -> None:
        a, b = ours.double(), stock.double()
        off = (a - b).norm(dim=1) / b.norm(dim=1)
        logger.info(
            "Muse overlap check, draft, %d rows: difference / rows %.4f (worst row %.4f), finite %s",
            *(
                a.shape[0],
                (a - b).norm() / b.norm(),
                off.max(),
                bool(a.isfinite().all()),
            ),
        )

    def _mlp(self, mlp, x: torch.Tensor) -> torch.Tensor:
        """This rank's partial rows of the feed-forward."""
        joint = self.feed_forward
        if joint is not None and joint.serves(x.shape[0]):
            gated = joint("gated", x, mlp.gate_up_proj.weight)
            return joint("down", gated, mlp.down_proj.weight)
        gated = mlp.act_fn(mlp.gate_up_proj(x)[0])
        return mlp.down_proj(gated, skip_all_reduce=True)[0]

    def __call__(self, positions, embedded: torch.Tensor, forward_batch):
        """The normed rows behind the last layer (BF16)."""
        fill(self.tags, 0)
        self.boundary.new_step()
        residual, x = embedded.float(), self.layers[0].input_layernorm(embedded)
        for layer, norms, tables in zip(self.layers, self.norms, self.tables):
            for edge, conv in enumerate((layer.attention_conv, layer.mlp_conv)):
                before, behind = tables[edge]
                h, coefs = self.enter(x, conv.kernel_projection.weight, before)
                if edge == 0:
                    h = layer.self_attn(positions, h, forward_batch, reduce=False)
                else:
                    h = self._mlp(layer.mlp, h)
                residual, x = self.boundary(
                    h.contiguous(), coefs, behind, residual, norms[edge], self.eps, edge
                )
        return x
