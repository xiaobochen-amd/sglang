# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Marks, tags and `Rows` taken from vLLM (AMD's Muse Spark kernels, vllm/models/muse_spark/amd/stages).
"""What the kernels share: how they see SGLang's K and V pools, and the marks and tags in memory by which a kernel that
runs beside the one before it knows which rows are there."""

import contextlib
import ctypes
import functools
import logging
import math
from typing import Any, NamedTuple

import torch
import torch.distributed as dist

from sglang.srt.environ import envs

# Both sets of kernels run, the stock layers' results go on, and the difference of each layer is logged.
CHECK = envs.SGLANG_ROCM_MUSE_OVERLAP_CHECK.get()
# How the K and V pools hold a token's rows. SPLIT, SGLang's own form: K in the K pool, V in the V pool. PAIRED: K and V
# side by side, a page's first 64 tokens in the K pool's page and the others in the V pool's. The stock kernels read SPLIT.
SPLIT, PAIRED = 1, 2
KV_FORM = (
    PAIRED if envs.SGLANG_ROCM_MUSE_OVERLAP_PAIRED_KV.get() and not CHECK else SPLIT
)

DECODE_ROWS = 8  # rows of a request in a verify step
MAX_ROWS = 64 * DECODE_ROWS
PAUSED_ROWS = 16
# Up to FEW_ROWS a step's launches overlap across layers: only every BARRIER_EVERY-th layer keeps a barrier (``keeps_barrier``),
# so what a kernel writes for a later one needs SETS places in turn (``Turns``), not two.
FEW_ROWS = 39
BARRIER_EVERY = 4
SETS = 2 * BARRIER_EVERY


class _Logger(logging.LoggerAdapter):
    @functools.lru_cache(maxsize=None)
    def _once(self, level: int, message: str, *args: Any) -> None:
        self.log(level, message, *args)

    def info_once(self, message: str, *args: Any, scope: str | None = None) -> None:
        self._once(logging.INFO, message, *args)


def init_logger(name: str) -> _Logger:
    return _Logger(logging.getLogger(name), {})


class KVPools:
    """A layer's K and V pools [tokens, 4 heads, 64] in FP8, as the cache [pages, 4, page, 128] the kernels ask for."""

    dtype = torch.uint8

    def __init__(
        self, key: torch.Tensor, value: torch.Tensor, page: int, form: int = KV_FORM
    ) -> None:
        for pool in (key, value):
            assert (
                pool.element_size() == 1
                and pool.is_contiguous()
                and pool.shape[1:] == (4, 64)
            )
        assert form == SPLIT or page == 128, (
            "K and V in pairs: pages of 128 tokens only"
        )
        # Both are kept: the kernels reach the V pool by its distance from the K pool only.
        self.key, self.value = key, value
        self.page, self.form, self.device = page, form, key.device
        self.shape = torch.Size((key.shape[0] // page, 4, page, 128))
        self.far = value.data_ptr() - key.data_ptr()

    def stride(self, dim: int | None = None):
        strides = (
            self.page * 256,
            *((128, 512) if self.form == PAIRED else (64, 256)),
            1,
        )
        return strides if dim is None else strides[dim]

    def data_ptr(self) -> int:
        return self.key.data_ptr()

    def element_size(self) -> int:
        return 1

    def numel(self) -> int:
        return 2 * self.key.numel()


def far_of(cache: KVPools) -> int:
    """Bytes from the K pool to the V pool; another number in every layer."""
    return cache.far


class DecodeBatch(NamedTuple):
    kv_cache: KVPools | None
    block_table: torch.Tensor
    seq_lens: torch.Tensor
    starts: torch.Tensor
    longest: int
    slots: torch.Tensor


class Rows(NamedTuple):
    x: torch.Tensor
    tags: torch.Tensor | None = None
    number: int = 0
    marks: bool = False
    parts: int = 1
    codes: torch.Tensor | None = None
    own_words: bool = False


def mxfp8_rows(x: torch.Tensor) -> torch.Tensor:
    """[M, K] BF16 as MXFP8 in one block of bytes: all codes, then all exponents, one for 32 values."""
    blocks = x.float().view(x.shape[0], -1, 32)
    most = blocks.abs().amax(-1).clamp(min=torch.finfo(torch.float32).tiny)
    power = torch.ceil(torch.log2(most / torch.finfo(torch.float8_e4m3fn).max)).clamp(
        -127, 127
    )
    codes = (blocks * torch.exp2(-power)[..., None]).view_as(x).to(torch.float8_e4m3fn)
    return torch.cat(
        (codes.view(torch.uint8).flatten(), (power + 127).to(torch.uint8).flatten())
    )


def current_raw_stream(device: int) -> int:
    return torch.cuda.current_stream(device).cuda_stream


def share_addresses(own: list[int], rank: int, cpu_group) -> list[int]:
    """Collective: every rank's addresses of these blocks of device memory, [block 0 of rank 0, of rank 1, .., block 1 ..]."""
    from .hip import _check, _hip, _IpcHandle

    hip, mine = _hip(), []
    get_range = hip.hipMemGetAddressRange
    get_range.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
    ]
    for p in own:
        base, size, handle = ctypes.c_void_p(), ctypes.c_size_t(), _IpcHandle()
        _check(get_range(ctypes.byref(base), ctypes.byref(size), p), "address range")
        _check(hip.hipIpcGetMemHandle(ctypes.byref(handle), base), "IPC handle")
        mine.append(
            (
                ctypes.string_at(ctypes.addressof(handle), ctypes.sizeof(handle)),
                p - base.value,
            )
        )
    everyone: list = [None] * dist.get_world_size(cpu_group)
    dist.all_gather_object(everyone, mine, group=cpu_group)
    out = []
    for b, p in enumerate(own):
        for r, theirs in enumerate(everyone):
            if r == rank:
                out.append(p)
                continue
            raw, offset = theirs[b]
            there = ctypes.c_void_p()
            _check(
                hip.hipIpcOpenMemHandle(
                    ctypes.byref(there), _IpcHandle.from_buffer_copy(raw), 1
                ),
                "IPC open",
            )
            out.append(there.value + offset)
    return out


_TAG_WORDS = 2**18
_tags: list[tuple[torch.Tensor, list[int]]] = []
_recorded = False


def tag_set(device: torch.device, *shape: int) -> torch.Tensor:
    """Zeros [shape] int32 for tags that go by number, for as long as the process lives."""
    size = -(-math.prod(shape) // 64) * 64
    if (
        not _tags
        or _tags[-1][0].device != device
        or _tags[-1][1][0] + size > _TAG_WORDS
    ):
        if _recorded:
            raise RuntimeError(
                "Muse: a new buffer of tags behind the first recorded step"
            )
        _tags.append((torch.zeros(_TAG_WORDS, dtype=torch.int32, device=device), [0]))
    words, end = _tags[-1]
    end[0] += size
    return words[end[0] - size :][: math.prod(shape)].view(shape)


def cleared_tags() -> tuple[torch.Tensor, ...]:
    """The tags of all kernels, for a launch of the step's start that clears them itself."""
    global _recorded
    _recorded = _recorded or torch.cuda.is_current_stream_capturing()
    return tuple(words for words, _ in _tags)


def clear_tags() -> None:
    for words in cleared_tags():
        fill(words, 0)


_fills: list[tuple[torch.Tensor, int]] | None = None


def fill(x: torch.Tensor, value: int) -> None:
    if _fills is None:
        x.view(torch.int32).fill_(value)
    else:
        _fills.append((x, value))


@contextlib.contextmanager
def fills_listed():
    """Inside, ``fill`` only lists what it is asked for: for one launch that fills all of it."""
    global _fills
    assert _fills is None
    _fills = listed = []
    try:
        yield listed
    finally:
        _fills = None


_early_rows = 0


def set_early_rows(rows: int) -> None:
    """The step's rows if it keeps the barrier in some layers only, else 0. Before any kernel's ``new_step``."""
    global _early_rows
    assert 0 <= rows <= FEW_ROWS
    _early_rows = rows


def starts_early() -> bool:
    """Whether this step keeps the experts' barrier in some layers only (`BARRIER_EVERY`)."""
    return _early_rows > 0


def barrier_behind(layer: int, layers: int) -> bool:
    """Whether a step of few rows has a barrier in ``layer``, behind its attention, in a model of ``layers`` layers."""
    last = layers - 2
    return layer <= 1 or layer % BARRIER_EVERY == last % BARRIER_EVERY


def keeps_barrier(layer: int, layers: int) -> bool:
    """Whether the experts of ``layer`` wait for every launch before them, in a model of ``layers`` layers."""
    return not starts_early() or barrier_behind(layer, layers)


def rows_to_mark(x: torch.Tensor) -> torch.Tensor:
    return x[..., :_early_rows, :] if starts_early() else x


class Turns:
    """SETS places for rows of ``row_bytes`` (behind ``head`` bytes) that say by themselves when they are there: the reader
    waits until a word is no longer ``value``. The kernel that writes a place resets the one written ``later`` uses before."""

    def __init__(
        self,
        device,
        row_bytes: int,
        head: int = 0,
        value: int = -1,
        later: int = BARRIER_EVERY,
    ) -> None:
        self.row_bytes, self.head, self.value, self.later = (
            row_bytes,
            head,
            value,
            later,
        )
        self.memory = torch.empty(
            SETS * self._size(FEW_ROWS), dtype=torch.uint8, device=device
        )
        self.uses, self.full = 0, [False] * SETS

    def _size(self, rows: int) -> int:
        return -(-(self.head + rows * self.row_bytes) // 512) * 512

    def new_step(self) -> None:
        self.uses, self.full = 0, [starts_early()] * SETS
        if starts_early():
            fill(self.memory[: SETS * self._size(_early_rows)], self.value)

    def next(self) -> tuple[torch.Tensor, torch.Tensor]:
        """(the place to write, reset; the place to reset)"""
        mine, again = self.uses % SETS, (self.uses - self.later) % SETS
        if not self.full[mine]:
            raise RuntimeError(
                "Muse: the marks of this buffer were not reset before use; restart the server"
            )
        self.uses += 1
        self.full[mine], self.full[again] = False, True
        size = self._size(_early_rows)
        used = self.head + _early_rows * self.row_bytes
        return self.memory[mine * size :][:used], self.memory[again * size :][:used]
