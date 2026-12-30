# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Taken from vLLM (AMD's Muse Spark kernels, vllm/models/muse_spark/amd/ops/experts_gfx1250), changed: the experts of a step of up to
# FEW_ROWS rows only, on SGLang's weights (``ExpertWeights``); no AITER kernels, no switches.
"""Routed experts as whole experts on each rank, for steps of few rows in which every rank computes all rows: router, picks and
inputs in MXFP4, and the experts' one launch."""

from typing import Any, NamedTuple

import torch

from .expert_layer_bf16_gfx1250 import FEW as PLAIN_ROWS
from .expert_layer_bf16_gfx1250 import PackedExpertLayer
from .expert_layer_gfx1250 import ExpertLayer
from .front_gfx1250 import Front
from .runtime import FEW_ROWS, Rows, keeps_barrier


class ExpertWeights(NamedTuple):
    """What a layer's experts need. ``table``: ``front.route_table`` of the router's biases and this rank's own map (local number
    or -1). ``experts``: w13, scale13, w2, scale2, near. A layer with BF16 experts has ``packed`` instead, both matrices as
    ``pack_experts`` leaves them, and serves up to PLAIN_ROWS rows."""

    planes: torch.Tensor
    table: torch.Tensor
    front_norm: torch.Tensor
    front_eps: float
    multiplier: float
    factor: float
    division_eps: float
    experts: Any
    expert_norm: torch.Tensor
    expert_eps: float
    copies: int = 0
    packed: tuple[torch.Tensor, torch.Tensor] | None = None


def _ready(rows: Rows) -> tuple[torch.Tensor, int] | None:
    return None if rows.tags is None else (rows.tags, rows.number)


class WholeExperts:
    """The experts of a decode step of few rows, each whole on one rank. ``layers``: the weights by layer number; ``stages``: ``real``
    and ``keep``, as the other kernels ask for them; ``count``: the model's layers."""

    def __init__(
        self,
        stages: Any,
        layers: dict[int, ExpertWeights],
        count: int,
        rank: int,
        device: torch.device,
        front: Front | None = None,
    ) -> None:
        self.stages, self.layers, self.count, self.rank = stages, layers, count, rank
        self.front = Front(device) if front is None else front
        self.owns_front = front is None
        self.device, self.layer = device, ExpertLayer(device)
        self.packed: PackedExpertLayer | None = None
        if any(w.packed is not None for w in layers.values()):
            self.packed = PackedExpertLayer(device)
        self.tally: torch.Tensor | None = None
        self.begun: torch.Tensor | None = None

    def ring(self, copies: int) -> None:
        """Every layer has this many experts of the rank before it behind its own."""
        self.tally = torch.zeros(64, dtype=torch.int32, device=self.device)
        self.front.numbers()
        self.layer.ring(copies, self.rank)
        if self.packed is not None:
            self.packed.ring(copies, self.rank)
        self.layers = {i: w._replace(copies=copies) for i, w in self.layers.items()}

    def lays_marks(self, layer: int) -> bool:
        """Whether the experts of ``layer`` fill what they are given as ``lay``."""
        return layer in self.layers and self.layers[layer].packed is None

    def new_step(self) -> None:
        """Behind ``set_early_rows``."""
        self.begun = None
        if self.owns_front:
            self.front.new_step()
        self.layer.new_step()
        if self.packed is not None:
            self.packed.new_step()

    def begin(self, i: int, f: Rows, ahead: tuple[int, int, int] | None = None) -> None:
        """The router in front of the pooler. ``ahead``: the unpooler's weights it fetches meanwhile."""
        assert self.begun is None
        w = self.layers[i]
        self.front.scores(f.x, w.planes, self.stages.real, _ready(f), ahead=ahead)
        self.begun = f.x

    def __call__(
        self,
        i: int,
        f: Rows,
        pooled: Rows,
        *,
        codes: bool = True,
        lay: tuple[int, int] = (0, 0),
    ) -> Rows:
        """This rank's sums over its experts, every row. ``lay``: address and bytes that the launch fills with ones for a later one (the
        exchange's marks)."""
        w, rows = self.layers[i], f.x.shape[0]
        plain = w.packed is not None
        assert 0 < rows <= (PLAIN_ROWS if plain else FEW_ROWS) and pooled.parts == 1
        if self.begun is not f.x:
            self.front.scores(f.x, w.planes, self.stages.real, _ready(f), beside=True)
        self.begun = None
        routed = self.front.rows(
            None,
            pooled.x[:rows],
            w.table,
            w.front_norm,
            w.front_eps,
            multiplier=w.multiplier,
            factor=w.factor,
            division_eps=w.division_eps,
            real=self.stages.real,
            pooled_ready=pooled.marks or _ready(pooled),
            beside=pooled.marks or pooled.tags is not None,
            plain=plain,
            copies=w.copies,
        )
        self.stages.keep(f, pooled, routed)
        if plain:
            assert self.packed is not None and lay == (0, 0)
            mixed, buffers = self.packed(
                routed,
                *w.packed,
                w.expert_norm,
                w.expert_eps,
                codes=codes,
                tally=self.tally,
            )
            self.stages.keep(buffers)
            return mixed
        e = w.experts
        mixed, buffers = self.layer(
            routed,
            *(e.w13, e.scale13, e.w2, e.scale2),
            w.expert_norm,
            w.expert_eps,
            codes=codes,
            near=e.near,
            marks=codes,
            lay=lay,
            barrier=keeps_barrier(i, self.count),
            tally=self.tally,
        )
        self.stages.keep(buffers)
        return mixed
