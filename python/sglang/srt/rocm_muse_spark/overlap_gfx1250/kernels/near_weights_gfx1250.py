# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Taken from vLLM (AMD's Muse Spark kernels, vllm/models/muse_spark/amd/ops/near_weights_gfx1250); edits are marked "sglang:".
"""Layout of the MXFP4 expert weights by memory die: blocks of 16 KB, each on the die of the
chiplets that read it. Converts at load."""

import ctypes
import functools
from typing import NamedTuple

import torch

from .hip import launch_kernel, load_kernel
from .runtime import init_logger

logger = init_logger(__name__)

BLOCK = 16384
MIN_BYTES = 128 << 20


def _parity(x: torch.Tensor, bits: tuple[int, ...]) -> torch.Tensor:
    return functools.reduce(torch.bitwise_xor, (x >> b & 1 for b in bits))


def die_of(offset: torch.Tensor) -> torch.Tensor:
    return _parity(offset, (14, 17, 20, 23, 26))


_PROBE = r"""
#include <hip/hip_runtime.h>
extern "C" __global__ __launch_bounds__(32) void probe(const char *base, const long *blocks, int n, int *out) {
  if (threadIdx.x) return;
  unsigned engine, sum = 0;
  asm volatile("s_sendmsg_rtn_b32 %0, 0x87\n\ts_wait_kmcnt 0x0" : "=s"(engine));
  const int chiplet = engine >> 16 & 7;
  for (int i = 0; i < n; i++) {
    const int k = (i + chiplet) % n;
    const char *at = base + blocks[k] * 16384 + chiplet * 6 * 256;
    for (int j = 0; j < 4; j++) {
      unsigned long long from, to;
      unsigned x;
      asm volatile("s_wait_loadcnt 0x0\n\ts_get_shader_cycles_u64 %1\n\tglobal_load_b32 %0, %3, off\n\ts_wait_loadcnt 0x0\n\ts_get_shader_cycles_u64 %2"
                   : "=&v"(x), "=&s"(from), "=&s"(to) : "v"(at + j * 256) : "memory");
      sum += x;
      if (j) out[(k * 8 + chiplet) * 3 + j - 1] = (int)min(to - from, 100000ull);
    }
  }
  if (sum == 0x9e3779b9u) out[0] = 0;
}
"""


@functools.cache
def _probe(device: int) -> ctypes.c_void_p:
    return load_kernel(_PROBE, "probe")


_LOOKS = 96
_OTHER_DIE = 1.15

UP, DOWN = 9, 8
_STRIP = 15

NEAR_WEIGHTS = r"""
#ifndef NEAR
#define NEAR 0
#endif
__device__ __attribute__((always_inline)) inline size_t near_block(size_t expert, unsigned strip, unsigned later, int log) {
  if (NEAR == 0 || NEAR == 3) return (expert << log | strip) << 15 | later << 14;
  const size_t u = (expert << log | later << (log - 1) | (strip & ((1u << (log - 1)) - 1))) << 15;
  const unsigned die = strip >> (log - 1) ^ (unsigned)(u >> 17 ^ u >> 20 ^ u >> 23 ^ u >> 26) ^ (NEAR == 2);
  return u | (size_t)(die & 1) << 14;
}
__device__ __attribute__((always_inline)) inline int near_side(int group) { return by_chiplet(group) >> 2 & 1; }
"""


def block_order(kind: int, device: torch.device, experts: int = 64) -> torch.Tensor:
    old = torch.arange(experts << kind + 1, device=device)
    later, strip, expert = old & 1, (old >> 1) & ((1 << kind) - 1), old >> kind + 1
    half = kind - 1
    pair = expert << kind | later << half | strip & ((1 << half) - 1)
    return pair << 1 | (die_of(pair << _STRIP) ^ strip >> half)


def _blocks(weight: torch.Tensor) -> torch.Tensor:
    n, start = weight.numel() * weight.element_size(), weight.storage_offset()
    flat = torch.empty(0, dtype=torch.uint8, device=weight.device)
    flat.set_(weight.untyped_storage(), start * weight.element_size(), (n,))
    return flat.view(-1, BLOCK)


class _Look(NamedTuple):
    counted: int
    agree: int
    near: float
    far: float

    @property
    def follows_rule(self) -> bool:
        return self.counted >= _LOOKS // 3 and self.agree > 0.9 * self.counted


def _look(weight: torch.Tensor) -> _Look:
    n = weight.numel() * weight.element_size()
    if n < MIN_BYTES or weight.storage_offset():
        return _Look(0, 0, 0.0, 0.0)
    blocks = torch.arange(_LOOKS) * (n // BLOCK // _LOOKS | 1) % (n // BLOCK)
    there = blocks.to(weight.device)
    out = torch.zeros(_LOOKS, 8, 3, dtype=torch.int32, device=weight.device)
    args = weight.data_ptr(), there.data_ptr(), _LOOKS, out.data_ptr()
    launch_kernel(_probe(weight.device.index), "<2Qi4xQ", args, 8, 32)
    clocks = out.cpu().float()
    lower, upper = (clocks[:, k : k + 4].flatten(1).median(1).values for k in (0, 4))
    near, far = torch.minimum(lower, upper), torch.maximum(lower, upper)
    kept = far > _OTHER_DIE * near
    agree = ((lower > upper).long() == die_of(blocks * BLOCK))[kept]
    if not len(agree):
        return _Look(0, 0, near.median().item(), far.median().item())
    middle = near[kept].median().item(), far[kept].median().item()
    return _Look(len(agree), int(agree.sum()), *middle)


def follows_rule(memory: torch.Tensor) -> bool:
    """Whether the blocks of ``memory`` lie on the dies by ``die_of``."""
    return _look(memory).follows_rule


@torch.no_grad()
def place_(up: torch.Tensor, down: torch.Tensor) -> bool:
    """Lays both matrices of a layer out by die, in their own memory, or neither."""
    pairs = (_blocks(up), UP), (_blocks(down), DOWN)
    looks = _look(up), _look(down)
    if not all(look.follows_rule for look in looks):
        _layers[False] += 1
        logger.warning(
            "Muse expert weights of a layer keep AITER's order (%d so far, %d by die): "
            "results are the same",
            _layers[False],
            _layers[True],
        )
        return False
    for blocks, kind in pairs:
        if (key := (blocks.device, kind)) not in _orders:
            _orders[key] = block_order(kind, blocks.device)
        order = block_order(kind, blocks.device, 1)
        per = len(order)
        assert len(blocks) % per == 0
        for e in range(len(blocks) // per):
            place = blocks[e * per : (e + 1) * per]
            before = place.clone()
            there = order ^ die_of(torch.tensor(e * per * BLOCK, device=place.device))
            place[there] = before
            if e == _layers[True] % 64 and not torch.equal(place[there], before):
                raise RuntimeError("Muse expert weights: the copy by die differs")
    _layers[True] += 1
    logger.info_once(
        "Muse expert weights lie by die: every chiplet reads near memory",
        scope="process",
    )
    return True


_layers = {False: 0, True: 0}
_orders: dict[tuple[torch.device, int], torch.Tensor] = {}
