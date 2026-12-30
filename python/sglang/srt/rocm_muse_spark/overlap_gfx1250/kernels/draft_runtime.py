# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Taken from vLLM (AMD's Muse Spark kernels, vllm/models/muse_spark/amd/stages), changed: tags of the draft's own.
"""Tags of the draft's kernels: apart from the target's (``runtime.tag_set``), because the draft's first launch sets its own
to zero while another GPU may still run the target's last layer."""

import math

import torch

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
        words.fill_(0)
