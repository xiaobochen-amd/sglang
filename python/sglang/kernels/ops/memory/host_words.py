"""A step's few output words to the host without a copy or an event (SGLANG_MUSE_GLUE_FOLD & 32).

The kernel stores every word as ``tag << 32 | value`` (64-bit stores, each whole) into pinned host memory; the reader polls
until every word carries the step's tag. The launch is ordered on its stream like the copy it replaces, so a complete set of
words also says that everything launched before it is done, which is what ``copy_done`` stands for.
"""

import time

import torch
import triton
import triton.language as tl

MAX_WORDS = 16
_SLOTS = 16  # steps in flight at most: far above the overlap scheduler's two


@triton.jit(do_not_specialize=["n", "tag"])
def _host_words_kernel(src_ptr, dst_ptr, n, tag):
    i = tl.arange(0, 16)
    m = i < n
    v = tl.load(src_ptr + i, mask=m, other=0) & 0xFFFFFFFF
    tl.store(dst_ptr + i, (tag.to(tl.int64) << 32) | v, mask=m)


class HostWords:
    """``copy_done`` of a step whose words a kernel stores: ``synchronize`` waits for them, then fills ``tokens`` (int64)
    and ``lens`` (int32), the host tensors handed out with it."""

    def __init__(self, words, tag: int, tokens: torch.Tensor, lens: torch.Tensor):
        self._words, self._tag, self._tokens, self._lens = words, tag, tokens, lens

    def query(self) -> bool:
        if self._words is None:
            return True
        w = self._words
        if not bool(((w >> 32) == self._tag).all()):
            return False
        v = w & 0xFFFFFFFF
        n = self._tokens.numel()
        self._tokens.view(-1).numpy()[:] = v[:n]
        self._lens.view(-1).numpy()[:] = v[n:]
        self._words = None
        return True

    def synchronize(self) -> None:
        while not self.query():
            time.sleep(20e-6)

    def wait(self, stream=None) -> None:
        self.synchronize()


class HostWordRing:
    def __init__(self):
        self._pinned = None
        self._tag = 0

    def put(self, region: torch.Tensor, tokens_shape, lens_shape) -> tuple:
        """``region``: int64 words, the tokens then one int32 accept length in the last word's low half (its high half
        is not read). Returns (tokens, lens, done), the host tensors valid once ``done`` is."""
        words, out = self.reserve(region, tokens_shape, lens_shape)
        launch_host_words(words)
        return out

    def reserve(self, region: torch.Tensor, tokens_shape, lens_shape) -> tuple:
        """``put`` without its launch: ``(words, (tokens, lens, done))``, where ``words`` are the stores' args
        (``launch_host_words``, or an extra program of a launch that follows the writers of ``region``)."""
        n = int(region.numel())
        assert region.dtype == torch.int64 and region.is_contiguous() and 1 < n <= MAX_WORDS
        if self._pinned is None:
            self._pinned = torch.zeros((_SLOTS, MAX_WORDS), dtype=torch.int64, pin_memory=True)
            self._np = self._pinned.numpy()
        self._tag += 1
        assert self._tag < 1 << 31
        slot = self._tag % _SLOTS
        tokens = torch.empty(tokens_shape, dtype=torch.int64)
        lens = torch.empty(lens_shape, dtype=torch.int32)
        words = (region, self._pinned[slot], n, self._tag)
        return words, (tokens, lens, HostWords(self._np[slot, :n], self._tag, tokens, lens))


def launch_host_words(words: tuple) -> None:
    region, dst, n, tag = words
    _host_words_kernel[(1,)](region, dst, n, tag, num_warps=1)


# One ring a process: the scheduler's copy_to_cpu and the worker's folded stores (SGLANG_MUSE_SK_HOST_WORDS) share
# its tags and slots.
RING = HostWordRing()
