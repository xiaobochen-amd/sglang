"""The decode step's small launches around the draft and verify graphs of Muse Spark, joined.

With the overlapping kernels (SGLANG_ROCM_MUSE_OVERLAP) the graphs of a DFlash step leave little time between them, and the
launches there count. ``JOINED`` is on with them and off otherwise. It turns on
the fused preparation, commit and copies of the worker, the attention backend and the scheduler, and the GLUE_ parts below. Where
SGLANG_MUSE_GLUE_FOLD (a sum of 1, 2, 4, .. in the order below) or the switch of a single launch (``joined``) is set, it decides
instead.

- GLUE_RELAY: the next step of one request reads the lengths / bonus token the last one published in place (its batch rows
  unchanged) instead of gathering them back from the relay buffers. The scatters into the relay buffers stay.
- GLUE_CONST: a constant count is written to its graph slot once, not every step.
- GLUE_DRAFT: the draft prep launch also writes the draft graph's input slots, the draft pool's write ids and, for one
  request, the draft attention's verify metadata (four launches less). The overlapping draft of several requests does not
  read that metadata.
- GLUE_VERIFY: the verify metadata launch also writes the verify graph's input slots and the sliding-window write ids (three
  launches less).
- GLUE_RNG: a sampled step draws its uniforms once: the accept's coins and the next draft block's in one launch, outside the
  draft graph (which then seeds no generator: five launches become one). The same distribution, another random stream.
- GLUE_HOST: a step's tokens and accept lengths go to the host as tagged words a kernel stores into pinned memory, which the
  scheduler polls, instead of a copy and two event records (a ~7 us GPU bubble on gfx1250).
- 64, only through SGLANG_MUSE_GLUE_FOLD: the HIP pack of a sampled verify's support without spare slots
  (kernels/ops/speculative/dflash_sparse_verify.py).

All but GLUE_RNG and 64 are integer copies only: every output is bitwise the served launches'. SGLANG_MUSE_GLUE_CHECK=<n>: the first n
joined steps run the served launches too and compare (a mismatch raises).
"""

import logging
import os

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

JOINED = envs.SGLANG_ROCM_MUSE_OVERLAP.get()
_GLUE = int(os.environ.get("SGLANG_MUSE_GLUE_FOLD", "63" if JOINED else "0"))
GLUE_RELAY, GLUE_CONST, GLUE_DRAFT, GLUE_VERIFY, GLUE_RNG, GLUE_HOST = (bool(_GLUE >> bit & 1) for bit in range(6))
GLUE_CHECK = int(os.environ.get("SGLANG_MUSE_GLUE_CHECK", "0"))

DRAFT_SLOTS = ("input_ids", "positions", "out_cache_loc", "req_pool_indices", "seq_lens")

_scalars = {}
_last_write = {}
_left = {}
_said = set()


def joined(name: str) -> bool:
    """SGLANG_MUSE_<name>, the switch of one joined launch, where it is set; else ``JOINED``."""
    value = os.environ.get("SGLANG_MUSE_" + name)
    return JOINED if value is None else value == "1"


def say_once(key: str, msg: str, *args) -> None:
    if key not in _said:
        _said.add(key)
        logger.info("Muse step glue: " + msg, *args)


def say_switch(name: str, what: str) -> None:
    """One line per process when the opt-in switch ``name`` first takes effect, so that a run's log can prove it did."""
    if name not in _said:
        _said.add(name)
        logger.info("%s takes effect: %s", name, what)


def const_scalar(value: int, dtype: torch.dtype, device) -> torch.Tensor:
    """A 0-dim device constant, made once per value; never written in place."""
    key = (value, dtype, str(device))
    t = _scalars.get(key)
    if t is None:
        t = _scalars[key] = torch.full((), value, dtype=dtype, device=device)
    return t


def slot_holds(buf: torch.Tensor, key) -> bool:
    """The last write of ``buf``'s memory noted here was ``key``'s, and nothing wrote it in place since. The draft's and
    the target's registries share their slots (views of one pool tensor, so of one version counter)."""
    if buf.is_inference():
        return False
    e = _last_write.get(buf.data_ptr())
    return e is not None and _root(e[0]) is _root(buf) and e[0].shape == buf.shape and e[1] == key and e[2] == buf._version


def _root(t: torch.Tensor) -> torch.Tensor:
    return t if t._base is None else t._base


def note_slot(buf: torch.Tensor, key) -> None:
    if not buf.is_inference():
        _last_write[buf.data_ptr()] = (buf, key, buf._version)


def held(indices: torch.Tensor, values: torch.Tensor):
    """A relay entry readable in place, or None (another dtype: the gather would return the buffer's)."""
    if not GLUE_RELAY or values.dtype != torch.int64 or values.is_inference():
        return None
    return indices, values, values._version


def take_held(entry, indices: torch.Tensor):
    if entry is None or entry[0] is not indices or entry[1]._version != entry[2]:
        return None
    return entry[1]


def checking(site: str) -> bool:
    left = _left.get(site, GLUE_CHECK)
    if left <= 0:
        return False
    _left[site] = left - 1
    if left == 1:
        logger.info("SGLANG_MUSE_GLUE_CHECK: %s: %d folded steps compared equal", site, GLUE_CHECK)
    return True


def expect_equal(site: str, name: str, folded: torch.Tensor, served: torch.Tensor) -> None:
    if not torch.equal(folded, served):
        bad = (folded != served).nonzero()[:4].flatten().tolist()
        raise RuntimeError(f"SGLANG_MUSE_GLUE_CHECK: {site}: {name} differs at {bad}: {folded.flatten()[:16].tolist()} vs {served.flatten()[:16].tolist()}")