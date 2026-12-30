# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Taken from vLLM (AMD's kernels, vllm/models/ergo/amd/ops/markov_gfx1250), cut down to its helpers.
"""Memory of every GPU that this one reads and writes, and launches of HIP kernels that take one packed struct."""

import ctypes
import functools

import torch
import torch.distributed as dist

from .hip import _check, _hip, _IpcHandle, compile_hip

_UNCACHED = 0x3


def map_peers(
    size: int, cpu_group, device: torch.device, value: int = 0
) -> torch.Tensor:
    hip = _hip()
    rank = dist.get_rank(cpu_group)
    world = dist.get_world_size(cpu_group)
    ptr = ctypes.c_void_p()
    rc = hip.hipExtMallocWithFlags(ctypes.byref(ptr), size, _UNCACHED)
    _check(rc, "mailbox allocation")
    _check(hip.hipMemsetD32(ptr, value, size // 4), "mailbox reset")
    torch.cuda.synchronize(device)
    handle = _IpcHandle()
    _check(hip.hipIpcGetMemHandle(ctypes.byref(handle), ptr), "IPC handle")
    raw = ctypes.string_at(ctypes.addressof(handle), ctypes.sizeof(handle))
    addrs = []
    for r, src in enumerate(sorted(dist.get_process_group_ranks(cpu_group))):
        box = [raw if r == rank else None]
        dist.broadcast_object_list(box, src=src, group=cpu_group, device="cpu")
        if r == rank:
            addrs.append(ptr.value)
            continue
        peer, p = _IpcHandle(), ctypes.c_void_p()
        ctypes.memmove(ctypes.addressof(peer), box[0], ctypes.sizeof(peer))
        _check(hip.hipIpcOpenMemHandle(ctypes.byref(p), peer, 1), "IPC open")
        addrs.append(p.value)
    assert len(addrs) == world
    return torch.tensor(addrs, dtype=torch.int64, device=device)


def map_tensor(x: torch.Tensor, cpu_group, device: torch.device) -> torch.Tensor:
    """The addresses of every rank's `x`, readable here (collective)."""
    hip = _hip()
    p, z = ctypes.c_void_p, ctypes.c_size_t
    start, size = p(), z()
    hip.hipMemGetAddressRange.argtypes = [ctypes.POINTER(p), ctypes.POINTER(z), p]
    rc = hip.hipMemGetAddressRange(
        ctypes.byref(start), ctypes.byref(size), x.data_ptr()
    )
    _check(rc, "address range")
    handle = _IpcHandle()
    _check(hip.hipIpcGetMemHandle(ctypes.byref(handle), start), "IPC handle")
    raw = ctypes.string_at(ctypes.addressof(handle), ctypes.sizeof(handle))
    mine = (raw, x.data_ptr() - start.value)
    rank, addrs = dist.get_rank(cpu_group), []
    for r, src in enumerate(sorted(dist.get_process_group_ranks(cpu_group))):
        box = [mine if r == rank else None]
        dist.broadcast_object_list(box, src=src, group=cpu_group, device="cpu")
        if r == rank:
            addrs.append(x.data_ptr())
            continue
        peer, at = _IpcHandle(), p()
        ctypes.memmove(ctypes.addressof(peer), box[0][0], ctypes.sizeof(peer))
        _check(hip.hipIpcOpenMemHandle(ctypes.byref(at), peer, 1), "IPC open")
        addrs.append(at.value + box[0][1])
    return torch.tensor(addrs, dtype=torch.int64, device=device)


@functools.cache
def function(source: str, name: str, device: int) -> ctypes.c_void_p:
    hip = _hip()
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    _check(hip.hipModuleLoadData(ctypes.byref(module), compile_hip(source)), name)
    rc = hip.hipModuleGetFunction(ctypes.byref(fn), module, name.encode())
    _check(rc, f"kernel {name}")
    return fn


def launch(
    fn,
    args: bytes,
    groups: int,
    threads: int,
    device: torch.device,
    beside: bool = False,
) -> None:
    """`beside`: no barrier in front of the launch (hipExtAnyOrderLaunch)."""
    assert len(args) % 8 == 0, "pad the arguments to the size of the struct"
    buf = ctypes.create_string_buffer(args, len(args))
    size = ctypes.c_size_t(len(args))
    extra = (ctypes.c_void_p * 5)(
        1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3
    )
    stream = torch.cuda.current_stream(device).cuda_stream
    if beside:
        grid = (groups * threads, 1, 1, threads, 1, 1)
        rc = _hip().hipExtModuleLaunchKernel(
            fn, *grid, 0, stream, None, ctypes.addressof(extra), None, None, 1
        )
    else:
        rc = _hip().hipModuleLaunchKernel(
            fn, groups, 1, 1, threads, 1, 1, 0, stream, None, ctypes.addressof(extra)
        )
    _check(rc, "launch")
