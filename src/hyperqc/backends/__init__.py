"""Execution backends and the backend registry."""
from __future__ import annotations

import threading
from typing import Any, Optional

from .base import Backend
from .cpu import CPUBackend

__all__ = ["Backend", "CPUBackend", "get_cpu_backend", "get_cuda_backend", "get_backend",
           "array_device"]

_lock = threading.Lock()
_cpu: Optional[CPUBackend] = None
_cuda: Any = None
_cuda_checked = False


def get_cpu_backend() -> CPUBackend:
    global _cpu
    with _lock:
        if _cpu is None:
            _cpu = CPUBackend()
        return _cpu


def get_cuda_backend() -> Any:
    """The CUDA backend, or ``None`` when no usable GPU / CuPy exists or the
    configuration excludes GPUs."""
    global _cuda, _cuda_checked
    from ..hardware.capabilities import capabilities

    if not capabilities().has_cuda:
        return None
    with _lock:
        if not _cuda_checked:
            _cuda_checked = True
            try:
                from .cuda import CUDABackend

                _cuda = CUDABackend()
            except Exception:  # noqa: BLE001
                _cuda = None
        return _cuda


def array_device(a: Any) -> str:
    """``"gpu"`` for CuPy arrays, ``"cpu"`` otherwise."""
    return "gpu" if type(a).__module__.split(".")[0] == "cupy" else "cpu"


def get_backend(device: str = "auto") -> Any:
    """Return the tensor backend for a device policy.

    ``"cpu"`` / ``"cuda"`` give the plain single-device backends; ``"auto"``
    and ``"hybrid"`` give the scheduling :class:`~hyperqc.core.dispatcher.Dispatcher`,
    which chooses per operation and can split work across both devices.
    """
    if device == "cpu":
        return get_cpu_backend()
    if device == "cuda":
        be = get_cuda_backend()
        if be is None:
            raise RuntimeError("device='cuda' requested but no usable CUDA device is available")
        return be
    if device in ("auto", "hybrid"):
        from ..core.dispatcher import get_dispatcher

        return get_dispatcher(default_device=device)
    raise ValueError(f"unknown device policy {device!r}")
