# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Taken from vLLM (AMD's kernels, models/ergo/amd/ops/boundary_gfx1250 and layers/fused_moe/rocm_moe_down_gfx1250).
"""Builds, loads and launches the HIP kernels of this package. A kernel is built at its first use, under the hash of its
text and options; one found in SGLANG_ROCM_MUSE_OVERLAP_CODE_DIR is not built."""

import ctypes
import functools
import hashlib
import os
import re
import struct
import subprocess
import tempfile

import torch

from sglang.srt.environ import envs

from .rocm_placement_gfx1250 import placement_flags
from .rocm_replay_gfx1250 import replay_waits_needed, without_replay_waits
from .runtime import init_logger

logger = init_logger(__name__)

_UNCACHED = 0x3

DEADLINE = r"""#ifndef PATIENCE
#define PATIENCE 6000000000ull
#endif
struct Deadline {
  int looks = 0;
  unsigned long long first = 0;
  __device__ __forceinline__ void check() {
    if (++looks & 255) return;
    const unsigned long long now = wall_clock64();
    if (!first) first = now;
    if (now - first > PATIENCE) asm volatile("s_trap 2");
  }
};
"""


_DEFINES: list[str] = []
_PRELOAD = ("-mllvm", "-amdgpu-kernarg-preload-count=16")


class _IpcHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_char * 64)]


@functools.cache
def _hip() -> ctypes.CDLL:
    path = os.path.join(os.path.dirname(torch.__file__), "lib", "libamdhip64.so")
    lib = ctypes.CDLL(path if os.path.exists(path) else _loaded_hip())
    p = ctypes.c_void_p
    lib.hipExtMallocWithFlags.argtypes = [
        ctypes.POINTER(p),
        ctypes.c_size_t,
        ctypes.c_uint,
    ]
    lib.hipMemsetD32.argtypes = [p, ctypes.c_int, ctypes.c_size_t]
    lib.hipIpcGetMemHandle.argtypes = [ctypes.POINTER(_IpcHandle), p]
    lib.hipIpcOpenMemHandle.argtypes = [ctypes.POINTER(p), _IpcHandle, ctypes.c_uint]
    lib.hipModuleLoadData.argtypes = [ctypes.POINTER(p), ctypes.c_char_p]
    lib.hipModuleGetFunction.argtypes = [ctypes.POINTER(p), p, ctypes.c_char_p]
    lib.hipModuleLaunchKernel.argtypes = [p] + [ctypes.c_uint] * 7 + [p, p, p]
    u32, size = ctypes.c_uint32, ctypes.c_size_t
    lib.hipExtModuleLaunchKernel.argtypes = [p, *[u32] * 6, size, *[p] * 5, u32]
    return lib


def _loaded_hip() -> str:
    with open("/proc/self/maps") as f:
        return next(x.split()[-1] for x in f if "libamdhip64.so" in x)


def _check(rc: int, what: str) -> None:
    if rc != 0:
        raise RuntimeError(f"{what} failed: HIP error {rc}")


@functools.cache
def compile_hip(
    source: str, spills_checked: int = 0, flags: tuple[str, ...] = ()
) -> bytes:
    options = [*_PRELOAD, *_DEFINES, *flags, *placement_flags(source)]
    keep_waits = replay_waits_needed()
    built_from = source + repr(options) + ("" if keep_waits else "without replay waits")
    key = hashlib.sha256(built_from.encode()).hexdigest()[:16]
    built = os.path.join(envs.SGLANG_ROCM_MUSE_OVERLAP_CODE_DIR.get(), f"{key}.co")
    if os.path.exists(built):
        with open(built, "rb") as f:
            return f.read()
    root = os.path.join(tempfile.gettempdir(), f"sglang_muse_hip_{os.getuid()}")
    path = os.path.join(root, f"{key}.co")
    if not os.path.exists(path):
        os.makedirs(root, mode=0o700, exist_ok=True)
        base = os.path.join(root, f"{key}.{os.getpid()}")
        with open(base + ".hip", "w") as f:
            f.write(source)
        cmd = [
            envs.SGLANG_ROCM_MUSE_OVERLAP_HIPCC.get(),
            "--genco",
            "--offload-arch=gfx1250",
            "-O3",
            "-w",
            *options,
        ]
        cmd += [
            "-Rpass-analysis=kernel-resource-usage",
            base + ".hip",
            "-o",
            base + ".co",
        ]
        run = subprocess.run(cmd, capture_output=True, text=True)
        if run.returncode:
            raise RuntimeError(
                f"{cmd[0]} cannot build a gfx1250 kernel of SGLANG_ROCM_MUSE_OVERLAP. These kernels need the hipcc of HIP "
                f"7.18 or later (SGLANG_ROCM_MUSE_OVERLAP_HIPCC) or prebuilt ones (SGLANG_ROCM_MUSE_OVERLAP_CODE_DIR, {key}.co):\n"
                f"{run.stderr[-4000:]}"
            )
        spills = [int(n) for n in re.findall(r"VGPRs Spill: (\d+)", run.stderr)]
        used = [int(n) for n in re.findall(r" VGPRs: (\d+)", run.stderr)]
        logger.info("HIP kernels %s: registers %s, spilled %s", key, used, spills)
        if not spills or max(spills) > spills_checked:
            raise RuntimeError(f"HIP kernels {key}: spilled registers {spills}")
        if not keep_waits:
            with open(base + ".co", "rb") as f:
                code = without_replay_waits(f.read())
            with open(base + ".co", "wb") as f:
                f.write(code)
        os.replace(base + ".co", path)
    with open(path, "rb") as f:
        return f.read()


def load_kernel(
    source: str, name: str, defines: tuple[str, ...] = ()
) -> ctypes.c_void_p:
    """Kernel `name` of `source`, for the current GPU."""
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    code = compile_hip(source, 0, defines)
    _check(_hip().hipModuleLoadData(ctypes.byref(module), code), "module load")
    rc = _hip().hipModuleGetFunction(ctypes.byref(fn), module, name.encode())
    _check(rc, f"kernel {name}")
    return fn


def launch_kernel(
    fn: ctypes.c_void_p, form: str, args: tuple, groups: int, threads: int
):
    packed = struct.pack(form, *args)
    buf = ctypes.create_string_buffer(packed, len(packed))
    size = ctypes.c_size_t(len(packed))
    extra = (ctypes.c_void_p * 5)(
        1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3
    )
    stream, grid = (
        torch.cuda.current_stream().cuda_stream,
        (groups, 1, 1, threads, 1, 1),
    )
    rc = _hip().hipModuleLaunchKernel(
        fn, *grid, 0, stream, None, ctypes.addressof(extra)
    )
    _check(rc, "launch")
