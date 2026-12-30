"""The last layer of a prefill step for the rows whose logits are read (``SGLANG_MUSE_LAST_ROWS=1``, default off).

Behind the last layer a prefill step reads one row a request, the last one: for its next token. Of the other rows this
layer has to leave K and V in the cache; their attention output, experts and residual stream have no reader, unless the
batch returns input logprobs, or something captures the last layer's hidden states. ``serve`` projects and stores all
rows' Q, K and V as the stock layer does, and runs the attention and everything behind it for the last rows only, as a
decode step would (every rank holds these rows; no sequence parallelism). Their arithmetic is that of the narrow batch's
kernels, as it is for the same token in a prompt with a shorter uncached part.
"""

import logging
import os

import torch

from sglang.srt.distributed import tensor_model_parallel_all_reduce
from sglang.srt.layers.logits_processor import extend_reads_input_logprobs
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel

from . import sequence_parallel as ulysses

logger = logging.getLogger(__name__)
# "check": the stock layer runs as well and serves the step; the difference is logged.
CHECK = os.environ.get("SGLANG_MUSE_LAST_ROWS", "0") == "check"
ENABLED = CHECK or os.environ.get("SGLANG_MUSE_LAST_ROWS", "0") == "1"


def applies(model, forward_batch, rows: int, sp) -> bool:
    """Whether only the last row of each request leaves the last layer of this step (of ``rows`` rows)."""
    lens = forward_batch.extend_seq_lens_cpu
    layer = model.layers[-1]
    captured = model.layers_to_capture
    return (
        ENABLED
        and forward_batch.forward_mode == ForwardMode.EXTEND
        and forward_batch._original_forward_mode in (None, ForwardMode.EXTEND)
        and forward_batch.spec_info is None
        and not forward_batch.is_prefill_only
        and not torch.cuda.is_current_stream_capturing()
        and lens is not None
        and min(lens) > 0
        and sum(lens) == rows
        # nothing to gain where most rows are read
        and rows >= 64 + 4 * len(lens)
        and not extend_reads_input_logprobs(forward_batch)
        and len(model.layers) - 1 not in captured
        and (captured or not forward_batch.capture_hidden_mode.need_capture())
        and not model.keeps_last_hidden_states
        and layer.is_moe_layer
        and (
            sp is None or (not sp.verify and ulysses.ulysses_prepared(layer.self_attn))
        )
        and getattr(get_attn_backend(), "extend_last_rows_applies", lambda _: False)(
            layer.self_attn.attn
        )
    )


def serve(layer, positions, stream, attn_input, forward_batch, sp, boundary, dtype):
    """``layer`` behind which only the last rows go on: their final norm [requests, H] and their places [requests]."""
    last = torch.cumsum(forward_batch.extend_seq_lens, 0).long() - 1
    if CHECK:
        _keep_routes(layer.mlp)
    if sp is None:
        output = layer.self_attn(positions, attn_input, forward_batch, last=last)
        stream = stream[last]
    else:
        output, stream = _sharded(
            layer.self_attn, positions, stream, attn_input, forward_batch, sp, last
        )
    normed = layer.behind_attention(
        stream, output, forward_batch, ffn_boundary=boundary, pre_norm_dtype=dtype
    )[1]
    return normed, last


def _sharded(attention, positions, stream, x, forward_batch, sp, last):
    """(attention output, stream) [requests, H] of the last rows on every rank, from this rank's token shard."""
    group = get_parallel().tp_group
    world, rows = group.world_size, x.shape[0]
    width = attention.q_size + 2 * attention.kv_size
    qkv = ulysses._qkv_projection(attention, x, None).view(rows, world, -1)
    send = qkv.new_empty((world, rows, width))
    ulysses._copy_rows(send, qkv[:, :, :width].transpose(0, 1))
    q, k, v = (
        ulysses._all_to_all(send, group)
        .view(world * rows, width)[: sp.num_tokens]
        .split([attention.q_size, attention.kv_size, attention.kv_size], dim=-1)
    )
    q, k = attention.qk_norm_rope(positions, q, k)
    # The stream and all ranks' gates of the last rows are on the rank that holds the row; the others add zeros.
    here = last - group.rank_in_group * rows
    held = ((here >= 0) & (here < rows))[:, None]
    here = here.clamp(0, rows - 1)
    gate = qkv[here][:, :, width:].flatten(1)
    mine = torch.cat((stream[here].float(), gate.float()), 1)
    mine = tensor_model_parallel_all_reduce(torch.where(held, mine, 0.0))
    stream, gate = mine.split((stream.shape[1], gate.shape[1]), 1)
    gate = gate.unflatten(1, (world, -1))[:, group.rank_in_group].to(qkv.dtype)
    return attention.last_rows_output(
        q[last], k, v, gate.contiguous(), forward_batch
    ), stream.contiguous()


def spread(normed: torch.Tensor, last: torch.Tensor, rows: int) -> torch.Tensor:
    """[rows, H] with ``normed`` in the rows ``last``; the logits processor reads no others (they are not written)."""
    return normed.new_empty((rows, normed.shape[1])).index_copy_(0, last, normed)


_routes: list[torch.Tensor] = []


def _keep_routes(moe) -> None:
    """The experts [rows, 8] of the next calls of ``moe`` go to ``_routes`` (the check only)."""
    if getattr(moe.run_experts, "keeps_routes", False):
        return
    run = moe.run_experts

    def kept(x, scores, ids, *args, **kwargs):
        _routes.append(ids.long())
        return run(x, scores, ids, *args, **kwargs)

    kept.keeps_routes = True
    moe.run_experts = kept


def compare(stock: torch.Tensor, normed: torch.Tensor, last: torch.Tensor) -> None:
    """Logs how far the last rows are from the stock layer's, apart for rows that both send to the same experts."""
    rows, stock, normed = len(stock), stock[last].float(), normed.float()
    off = (stock - normed).norm(dim=1) / stock.norm(dim=1)
    same, routes = torch.ones_like(off, dtype=torch.bool), _routes[-2:]
    _routes.clear()
    if len(routes) == 2:
        mine, theirs = routes[0], routes[1][last]
        same = (mine[:, :, None] == theirs[:, None, :]).any(2).all(1)

    def worst(of: torch.Tensor) -> float:
        return float(off[of].max()) if bool(of.any()) else 0.0

    logger.info(
        "Muse last rows check: %d of %d rows, relative difference %.2e (median row %.2e, worst %.2e with the same experts, %.2e in %d rows with others), all finite %s",
        len(last),
        rows,
        float((stock - normed).norm() / stock.norm()),
        float(off.median()),
        worst(same),
        worst(~same),
        int((~same).sum()),
        bool(normed.isfinite().all()),
    )
