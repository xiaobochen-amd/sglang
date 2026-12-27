"""Debug only (SGLANG_MUSE_OPLOG=<file>): log every aten op the host issues over two decode cycles (from decode
forward SGLANG_MUSE_OPLOG_STEP, default 200) with its sglang call sites, to map a GPU-only trace's eager ops to code
without a CPU-activity profiler. Off: one env lookup at import, nothing else."""
import os
import sys

import torch
from torch.utils._python_dispatch import TorchDispatchMode

_PATH = os.environ.get("SGLANG_MUSE_OPLOG", "")
_STEP = int(os.environ.get("SGLANG_MUSE_OPLOG_STEP", "200"))
_SKIP = ("/torch/", "muse_oplog.py", "/contextlib.py", "/threading.py")


class _OpLog(TorchDispatchMode):
    def __init__(self, f):
        super().__init__()
        self.f = f

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        fr, sites = sys._getframe(1), []
        while fr is not None and len(sites) < 4:
            fn = fr.f_code.co_filename
            if "/sglang/" in fn and not any(s in fn for s in _SKIP):
                sites.append(f"{fn.split('/sglang/', 1)[-1]}:{fr.f_lineno}:{fr.f_code.co_name}")
            fr = fr.f_back
        shape = next((tuple(a.shape) for a in args if isinstance(a, torch.Tensor)), None)
        self.f.write(f"{func}\t{shape}\t{' < '.join(sites)}\n")
        return func(*args, **(kwargs or {}))


_state = {"n": 0, "mode": None, "f": None}


def on_decode_forward(rank: int) -> None:
    """Call once per decode forward (worker thread); opens at _STEP, closes two forwards later."""
    if not _PATH:
        return
    _state["n"] += 1
    n = _state["n"]
    if n == _STEP:
        f = open(f"{_PATH}.rank{rank}", "w")
        mode = _OpLog(f)
        mode.__enter__()
        _state.update(mode=mode, f=f)
        f.write(f"# open at decode forward {n}\n")
    elif n == _STEP + 2 and _state["mode"] is not None:
        _state["f"].write(f"# close at decode forward {n}\n")
        _state["mode"].__exit__(None, None, None)
        _state["f"].close()
        _state.update(mode=None, f=None)
