# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned host memory for receiving a complete weight version off the GPU.

A host arena holds a whole staged version, so it is large (the size of every
weight a rank installs), long-lived, and on the path of a host-to-device copy
that runs while the engine is paused. Several properties follow:

* It is placed on the GPU's NUMA node. A remote node halves the host-to-device
  bandwidth when every GPU of a host copies at once.
* It is page-locked with ``cudaHostRegister`` on memory this module maps, not
  allocated with PyTorch's pinned allocator, which rounds every block up to a
  power of two.
* Its size is checked against a floor of available host memory before anything
  is mapped. Pinned pages cannot be reclaimed, so running the host out of
  memory takes down everything on it.
* Pinning takes seconds per tens of gigabytes, and ``cudaHostRegister`` holds a
  driver lock that stalls every other CUDA call of the process while it runs.
  :meth:`HostArena.pin` therefore registers the arena in small pieces, without
  the GIL, yielding between pieces, so that it can run beside a serving engine.
  A copy must not span two pieces, so copies are split with
  :meth:`HostArena.pieces`.
"""

from __future__ import annotations

import ctypes
import logging
import platform
import threading
import time
from collections.abc import Iterator

import torch

from modelexpress.ucx_utils import _gpu_numa_node
from modelexpress_rl import envs as rl_envs

logger = logging.getLogger("modelexpress.reshard.host_arena")

_HUGE_PAGE_BYTES = 2 << 20
# Each registration holds the driver lock for about 6 ms per piece.
_REGISTRATION_BYTES = 256 << 20
_REGISTRATION_YIELD_S = 0.002
_TOUCH_THREADS = 4
_CUDA_HOST_REGISTER_PORTABLE = 1
_MADV_HUGEPAGE = 14
_MPOL_PREFERRED = 1
_SYS_MBIND = {"x86_64": 237, "aarch64": 235}.get(platform.machine())


def _meminfo_bytes(key: str) -> int:
    with open("/proc/meminfo") as meminfo:
        for line in meminfo:
            if line.startswith(f"{key}:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError(f"/proc/meminfo has no {key}")


def _min_available_bytes() -> int:
    """Host memory that must stay available once the arena is pinned."""
    configured = rl_envs.MX_HOST_STAGING_MIN_AVAILABLE_BYTES
    if configured is not None:
        return configured
    return _meminfo_bytes("MemTotal") // 10


def _libc() -> ctypes.CDLL:
    return ctypes.CDLL(None, use_errno=True)


def _prefer_node(address: int, nbytes: int, node: int) -> bool:
    """Ask the kernel to place the range's pages on ``node`` when they fault."""
    if _SYS_MBIND is None or node < 0 or node >= 64:
        return False
    mask = ctypes.c_ulong(1 << node)
    result = _libc().syscall(
        _SYS_MBIND,
        ctypes.c_void_p(address),
        ctypes.c_ulong(nbytes),
        ctypes.c_int(_MPOL_PREFERRED),
        ctypes.byref(mask),
        ctypes.c_ulong(65),
        ctypes.c_uint(0),
    )
    return result == 0


def _advise_huge_pages(address: int, nbytes: int) -> None:
    # Huge pages make faulting and pinning the arena several times faster.
    _libc().madvise(ctypes.c_void_p(address), ctypes.c_size_t(nbytes), _MADV_HUGEPAGE)


class _CudaRuntime:
    """The process's CUDA runtime through ctypes, which drops the GIL per call.

    PyTorch's bindings keep the GIL through ``cudaHostRegister``, which would
    stall every Python thread of the engine for the whole registration.
    """

    def __init__(self) -> None:
        torch.cuda.init()
        with open("/proc/self/maps") as maps:
            paths = [line.split()[-1] for line in maps if "/libcudart.so" in line]
        if not paths:
            raise RuntimeError("the CUDA runtime library is not loaded")
        library = ctypes.CDLL(paths[0])
        library.cudaHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
        library.cudaHostUnregister.argtypes = [ctypes.c_void_p]
        self._library = library

    def register(self, address: int, nbytes: int) -> None:
        # Portable: pinned for every context of the process, whichever is current.
        error = self._library.cudaHostRegister(address, nbytes, _CUDA_HOST_REGISTER_PORTABLE)
        if error != 0:
            raise RuntimeError(f"cudaHostRegister of {nbytes} host bytes failed: error {error}")

    def unregister(self, address: int) -> None:
        self._library.cudaHostUnregister(address)


class HostArena:
    """One page-locked host buffer near a GPU, as a contiguous uint8 tensor.

    Construction checks the floor and reserves the range; :meth:`pin` faults
    and page-locks it, and may run on another thread.
    """

    def __init__(self, nbytes: int, device_id: int) -> None:
        if isinstance(nbytes, bool) or not isinstance(nbytes, int) or nbytes <= 0:
            raise ValueError("host arena size must be a positive integer")
        available = _meminfo_bytes("MemAvailable")
        floor = _min_available_bytes()
        if available - nbytes < floor:
            raise RuntimeError(
                f"pinning a {nbytes}-byte host staging arena would leave "
                f"{available - nbytes} bytes available, below the "
                f"{floor}-byte floor (MX_HOST_STAGING_MIN_AVAILABLE_BYTES)"
            )
        # torch.empty maps but does not touch the pages, so the placement
        # policy below decides where they land when pin() faults them.
        storage = torch.empty(nbytes + _HUGE_PAGE_BYTES, dtype=torch.uint8)
        start = (-storage.data_ptr()) % _HUGE_PAGE_BYTES
        self.tensor = storage[start : start + nbytes]
        node = _gpu_numa_node(device_id)
        placed = node is not None and _prefer_node(self.tensor.data_ptr(), nbytes, node)
        self.numa_node = node if placed else None
        self._device_id = device_id
        self._registered: list[int] = []
        self._lock = threading.Lock()

    @property
    def nbytes(self) -> int:
        return self.tensor.numel()

    def pieces(self, offset: int, nbytes: int) -> Iterator[tuple[int, int]]:
        """Split ``[offset, offset + nbytes)`` where no copy may cross."""
        end = offset + nbytes
        while offset < end:
            piece_end = min(end, (offset // _REGISTRATION_BYTES + 1) * _REGISTRATION_BYTES)
            yield offset, piece_end
            offset = piece_end

    def pin(self) -> None:
        """Fault the pages near the GPU and page-lock them piece by piece."""
        started = time.perf_counter()
        address, nbytes = self.tensor.data_ptr(), self.nbytes
        _advise_huge_pages(address, nbytes)
        # Faulting here rather than inside cudaHostRegister keeps the driver
        # lock short; zero_ drops the GIL, so the threads fault in parallel.
        step = -(-nbytes // _TOUCH_THREADS // _HUGE_PAGE_BYTES) * _HUGE_PAGE_BYTES
        threads = [
            threading.Thread(target=self.tensor[first : first + step].zero_, daemon=True)
            for first in range(0, nbytes, step)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        torch.cuda.set_device(self._device_id)
        runtime = _CudaRuntime()
        for first, last in self.pieces(0, nbytes):
            with self._lock:
                if self.tensor is None:
                    raise RuntimeError("host staging arena was released while pinning")
                runtime.register(address + first, last - first)
                self._registered.append(address + first)
            time.sleep(_REGISTRATION_YIELD_S)
        logger.info(
            "pinned a %.2f GB host staging arena on NUMA node %s for device %d in %.1fs",
            nbytes / 1e9, self.numa_node, self._device_id, time.perf_counter() - started,
        )

    def release(self) -> None:
        """Unpin the arena. Callers deregister it from any NIC first."""
        with self._lock:
            registered, self._registered = self._registered, []
            self.tensor = None
        if registered:
            runtime = _CudaRuntime()
            for address in registered:
                runtime.unregister(address)


__all__ = ["HostArena"]
