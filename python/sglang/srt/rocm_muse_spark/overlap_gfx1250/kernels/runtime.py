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

    def __init__(self, key: torch.Tensor, value: torch.Tensor, page: int) -> None:
        for pool in (key, value):
            assert (
                pool.element_size() == 1
                and pool.is_contiguous()
                and pool.shape[1:] == (4, 64)
            )
        assert KV_FORM == SPLIT or page == 128, (
            "K and V in pairs: pages of 128 tokens only"
        )
        self.key, self.page, self.device = key, page, key.device
        self.shape = torch.Size((key.shape[0] // page, 4, page, 128))
        self.far = value.data_ptr() - key.data_ptr()

    def stride(self, dim: int | None = None):
        strides = (
            self.page * 256,
            *((128, 512) if KV_FORM == PAIRED else (64, 256)),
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


def clear_tags() -> None:
    global _recorded
    _recorded = _recorded or torch.cuda.is_current_stream_capturing()
    for words, _ in _tags:
        fill(words, 0)


_later: list | None = None  # fills to make together (``fills_together``)


def fill(x: torch.Tensor, value: int) -> None:
    if _later is not None:
        _later.append((x, value))
        return
    x.view(torch.int32).fill_(value)


@contextlib.contextmanager
def fills_together(launch):
    """``launch(regions)`` makes the fills of the block at its end."""
    global _later
    _later = []
    try:
        yield
        regions = _later
    finally:
        _later = None
    if regions:
        launch(regions)
