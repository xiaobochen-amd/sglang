"""SGLANG_MUSE_GLUE_FOLD: the decode step's small launches around the draft and verify graphs, folded (default 0: off).

A bit mask, for a one-request DFlash step (every other step takes the served launches):

- 1: the next step reads the lengths / bonus token the last one published in place (its batch rows unchanged) instead of
  gathering them back from the relay buffers. The scatters into the relay buffers stay.
- 2: a constant count is written to its graph slot once, not every step.
- 4: the draft prep launch (SGLANG_MUSE_DRAFT_PREP_ONE) also writes the draft graph's input slots, the draft pool's write
  ids and the draft attention's verify metadata (four launches less).
- 8: the verify metadata launch (SGLANG_MUSE_VERIFY_META_FOLD) also writes the verify graph's input slots and the
  sliding-window write ids (three launches less).
- 16: a sampled step draws its uniforms once: the accept's coins and the next draft block's in one launch, outside the draft
  graph (which then seeds no generator: five launches become one). The same distribution, another random stream.
- 32: a step's tokens and accept length go to the host as tagged words a kernel stores into pinned memory, which the
  scheduler polls, instead of a copy and two event records (a ~7 us GPU bubble on gfx1250).
- 64: each rank's sampled-verify support is exactly the top-k wide (no 16 spare slots, 64 rows for top-k 64 instead of
  128), so the commit sorts half the candidates. The pack takes the lowest ids among equal logits, so the merged top-k is
  the same tokens, except where two different logits round to one softcapped value right at the k-th place.

Bits 1 - 8 and 32 are integer copies only: every output is bitwise the served launches'. SGLANG_MUSE_GLUE_CHECK=<n>: the first n folded steps run
the served launches too and compare (a mismatch raises).
"""

import logging
import os

import torch

logger = logging.getLogger(__name__)

GLUE = int(os.environ.get("SGLANG_MUSE_GLUE_FOLD", "0"))
GLUE_RELAY, GLUE_CONST, GLUE_DRAFT, GLUE_VERIFY, GLUE_RNG, GLUE_HOST, GLUE_TOPK = (bool(GLUE & (1 << b)) for b in range(7))
GLUE_CHECK = int(os.environ.get("SGLANG_MUSE_GLUE_CHECK", "0"))
# SGLANG_MUSE_VFOLD: bit mask of bitwise folds around a one-request DFlash step (default 0).
#   1: the verify metadata launch loads every slot source before its first store.
#   2: the draft prep writes the bonus token in front of the draft walk's output, so the verify block is not copied.
#   4: the lm_head argmax launch advances the monokernel step epoch (EPOCH_HANDOFF) instead of a separate add.
#   8: the sparse commit launch loads every accept / commit input before its merge.
VFOLD = int(os.environ.get("SGLANG_MUSE_VFOLD", "0"))
VFOLD_META_HOIST, VFOLD_DRAFT_IN_PLACE, VFOLD_EPOCH_IN_LMHEAD, VFOLD_COMMIT_HOIST = (
    bool(VFOLD & (1 << b)) for b in range(4)
)
# The monokernel step epoch (int32, element 0), set by the monokernel forward before the logits processor. The launch
# that advances it takes it; if it is still set afterwards, the forward adds it itself, in the same stream position.
EPOCH_HANDOFF = [None]


def take_epoch():
    ep = EPOCH_HANDOFF[0]
    EPOCH_HANDOFF[0] = None
    return ep

DRAFT_SLOTS = ("input_ids", "positions", "out_cache_loc", "req_pool_indices", "seq_lens")

_scalars = {}
_last_write = {}
_left = {}
_said = set()


def say_once(key: str, msg: str, *args) -> None:
    if key not in _said:
        _said.add(key)
        logger.info("SGLANG_MUSE_GLUE_FOLD: " + msg, *args)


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