# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Taken from vLLM (AMD's Muse Spark kernels, vllm/models/muse_spark/amd/expert_copies and more_weights), changed: SGLang's weights and
# settings; the copies are brought again when SGLang's expert placement has moved experts.
"""Copies of the first COPIES routed experts of each GPU on the next of the four GPUs. The routes of a step are dealt out over both
places, the same way on all ranks, so the busiest rank has fewer experts to compute."""

import ctypes
import logging
import time

import torch
import torch.distributed as dist

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_schedule

from .kernels import expert_moves_gfx1250 as kernels
from .kernels.expert_layer_bf16_gfx1250 import packed_order
from .kernels.hip import _check, _hip, _IpcHandle
from .kernels.near_weights_gfx1250 import DOWN, UP, block_order, follows_rule

logger = logging.getLogger(__name__)

RANKS, PLACES, BLOCK, COPIES = 4, 64, kernels.BLOCK, 32
# w13, w2 lie by die, the scales in the order of the experts
_KINDS = UP, DOWN, None, None
_PACKED = "packed", "packed"  # w13, w2 of BF16 experts (``pack_experts``), by die too
_WORDS = BLOCK // 8
_TRIES = 8
# For more requests the memory is worth more to the KV cache, and a step has rows enough for even loads.
FEW_REQUESTS = 32


def wanted() -> int:
    """How many experts of a GPU have a copy on the next one; 0: none."""
    choice = envs.SGLANG_ROCM_MUSE_OVERLAP_EXPERT_COPIES.get()
    if choice is None:
        most = get_schedule().max_running_requests
        choice = COPIES if most is not None and most <= FEW_REQUESTS else 0
    if choice not in (0, COPIES):
        raise ValueError(
            f"SGLANG_ROCM_MUSE_OVERLAP_EXPERT_COPIES={choice}: 0 or {COPIES}"
        )
    return choice


def _memory(size: int, by_die: bool, device: torch.device) -> torch.Tensor:
    """New memory; ``by_die``: such whose blocks lie on the dies by rule (a few pieces in a hundred do not: another try)."""
    others = []
    torch.cuda.empty_cache()
    for _ in range(_TRIES):
        new = torch.empty(size, dtype=torch.uint8, device=device)
        if not by_die or follows_rule(new):
            break
        others.append(new)
    return new


@torch.no_grad()
def make_room(experts, copies: int) -> None:
    """The expert weights of a layer in larger memory, with places for ``copies`` more behind them."""
    whole = []
    for old, kind in zip(experts.gfx1250_a8w4[:4], _KINDS):
        size, start = (
            n * old.element_size() for n in (old.numel(), old.storage_offset())
        )
        room = size // PLACES * (PLACES + copies)
        new = _memory(room, kind is not None, old.device)
        all_ = torch.empty(0, dtype=torch.uint8, device=old.device).set_(
            old.untyped_storage()
        )
        new[:size] = all_[start : start + size]
        new[size:] = 0
        view = torch.empty(0, dtype=old.dtype, device=old.device)
        view.set_(new.untyped_storage(), 0, old.shape, old.stride())
        if hasattr(old, "is_shuffled"):
            view.is_shuffled = old.is_shuffled
        whole.append(view)
    experts.gfx1250_a8w4 = (*whole, experts.gfx1250_a8w4[4])


def _export(pointer: int) -> tuple[bytes, int]:
    hip, p, z = _hip(), ctypes.c_void_p, ctypes.c_size_t
    start, size, handle = p(), z(), _IpcHandle()
    hip.hipMemGetAddressRange.argtypes = [ctypes.POINTER(p), ctypes.POINTER(z), p]
    _check(
        hip.hipMemGetAddressRange(ctypes.byref(start), ctypes.byref(size), pointer),
        "address range",
    )
    _check(hip.hipIpcGetMemHandle(ctypes.byref(handle), start), "IPC handle")
    return ctypes.string_at(
        ctypes.addressof(handle), ctypes.sizeof(handle)
    ), pointer - start.value


def _open(raw: bytes) -> int:
    there = ctypes.c_void_p()
    handle = _IpcHandle.from_buffer_copy(raw)
    _check(_hip().hipIpcOpenMemHandle(ctypes.byref(there), handle, 1), "IPC open")
    return there.value


def _blocks(
    sizes: list[int], copies: int, device: torch.device, kinds: tuple
) -> tuple[torch.Tensor, ...]:
    """Of every 16 KB of the copied experts: the tensor, the block with the owner, the block here, the expert, the number in it."""
    out: list[list[torch.Tensor]] = [[] for _ in range(5)]
    first = 0
    for i, (size, kind) in enumerate(zip(sizes, kinds)):
        n = size // BLOCK
        assert n * BLOCK == size
        if kind is None:
            order = torch.arange((PLACES + copies) * n, device=device)
        elif kind == "packed":
            order = packed_order(n, range(PLACES + copies), device)
        else:
            order = block_order(kind, device, PLACES + copies)
        order = order.view(PLACES + copies, n)
        expert = torch.arange(copies, device=device)[:, None].expand(copies, n)
        number = first + torch.arange(n, device=device)[None].expand(copies, n)
        columns = (
            torch.full_like(expert, i),
            order[:copies],
            order[PLACES:],
            expert,
            number,
        )
        for to, x in zip(out, columns):
            to.append(x.reshape(-1))
        first += n
    return tuple(torch.cat(x) for x in out)


class Copies:
    """The copies this rank holds of the experts of the rank before it, in all ``layers``: {layer: (w13, w2, scale13, scale2)}, or
    {layer: (w13, w2)} packed, each tensor with room for them (``make_room``, ``pack_experts``) and laid out by die."""

    def __init__(self, layers: dict[int, tuple], copies: int, rank: int, group) -> None:
        self.copies, self.rank, self.group = copies, rank, group
        first = next(iter(layers.values()))
        kinds = _KINDS if len(first) == len(_KINDS) else _PACKED
        self.numbers = {i: n for n, i in enumerate(layers)}
        tensors = [t for four in layers.values() for t in four]
        self.device = tensors[0].device
        kernels.prepare(self.device)
        torch.cuda.synchronize(self.device)
        exported: list = [None] * RANKS
        dist.all_gather_object(
            exported, [_export(t.data_ptr()) for t in tensors], group=group
        )
        # They stay open: placement brings copies again.
        self.from_ = torch.tensor(
            [_open(raw) + at for raw, at in exported[rank - 1]], device=self.device
        ).view(-1, len(kinds))
        self.here = torch.tensor(
            [t.data_ptr() for t in tensors], device=self.device
        ).view_as(self.from_)
        places = PLACES + copies * (
            kinds == _PACKED
        )  # (the packed ones' room is counted in)
        self.sizes = [t.numel() * t.element_size() // places for t in first]
        self.blocks = _blocks(self.sizes, copies, self.device, kinds)

    def bring(self, layers) -> None:
        """Collective: the copies in ``layers`` anew, compared with the originals by their checksums."""
        start, numbers = time.monotonic(), [self.numbers[i] for i in layers]
        which, owners, ours, expert, number = self.blocks
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.group)  # the owner has its experts in place
        sums = torch.zeros(
            2, len(numbers), self.copies, dtype=torch.int64, device=self.device
        )
        for n, i in enumerate(numbers):
            there, own = self.from_[i][which] + owners * BLOCK, self.here[i][which]
            kernels.copy_blocks(torch.stack((there, own + ours * BLOCK), 1))
            for k, place in enumerate((owners, ours)):
                blocks = torch.stack((own + place * BLOCK, number * _WORDS, expert), 1)
                kernels.sum_blocks(blocks, sums[k, n])
        given, got = sums.cpu()
        every: list = [None] * RANKS
        dist.all_gather_object(every, (given, got), group=self.group)
        if not all(torch.equal(every[r][1], every[r - 1][0]) for r in range(RANKS)):
            raise RuntimeError(
                "Muse expert copies: the copies differ from the originals"
            )
        logger.info(
            "Muse expert copies: %d experts of each GPU in %d layers lie on the next one too, %.1f GiB a GPU, in %.2f s",
            self.copies,
            len(numbers),
            sum(self.sizes) * self.copies * len(self.numbers) / 2**30,
            time.monotonic() - start,
        )
