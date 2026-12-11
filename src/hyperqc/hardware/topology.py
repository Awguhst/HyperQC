"""CPU thread topology and oversubscription control.

Three independent thread pools live in a PySCF process:

* NumPy's OpenBLAS (pthreads, *process-global* thread count),
* SciPy's OpenBLAS (a second, separate copy with its own pool),
* PySCF's bundled libgomp (OpenMP; the thread count is a *per-calling-thread*
  ICV) which drives libcint / libcvhf / libcc and a serial OpenBLAS.

HyperQC adds a GPU driver thread (mostly blocked inside CUDA calls) and
optional I/O threads.  Letting each pool assume it owns the machine is the
classic oversubscription failure, so every HyperQC task runs under an explicit
budget derived from one number: ``Capabilities.cpu_threads``.
"""
from __future__ import annotations

import contextlib
import sys
import threading
from dataclasses import dataclass
from typing import Iterator, Optional

from threadpoolctl import ThreadpoolController

from .capabilities import capabilities

__all__ = ["ThreadBudget", "thread_budget", "limit_threads", "blas_thread_state",
           "pyscf_blas_kernel_warning"]

_controller_lock = threading.Lock()
_controller_cache: tuple[int, Optional[ThreadpoolController]] = (-1, None)


def _controller() -> ThreadpoolController:
    """The controller for every BLAS/OpenMP pool loaded so far.

    Building one scans the process' shared libraries (about 6 ms here, which
    is most of a small calculation), so it is kept until further modules have
    been imported: PySCF's libgomp appears only with ``pyscf.lib``, SciPy's
    OpenBLAS only with ``scipy.linalg``.
    """
    global _controller_cache
    key = len(sys.modules)
    cached_key, ctl = _controller_cache
    if ctl is None or cached_key != key:
        ctl = ThreadpoolController()
        _controller_cache = (key, ctl)
    return ctl


@dataclass(frozen=True)
class ThreadBudget:
    """How the CPU thread budget is divided while the GPU is also busy."""

    total: int
    #: Threads granted to BLAS/OpenMP inside the single CPU compute worker.
    cpu_compute: int
    #: Cores left for the GPU driver thread (CUDA spins while synchronising).
    gpu_driver: int
    #: Lightweight helper threads (disk prefetch, pinned staging copies).
    io_helpers: int

    def describe(self) -> str:
        return (f"total={self.total}: cpu_compute={self.cpu_compute}, "
                f"gpu_driver={self.gpu_driver}, io_helpers={self.io_helpers}")


def thread_budget(gpu_active: bool, total: Optional[int] = None,
                  logical: Optional[int] = None) -> ThreadBudget:
    """Split the thread budget between CPU compute and GPU feeding.

    With SMT available the GPU driver thread and I/O helpers are placed on the
    sibling hardware threads, so CPU BLAS keeps all physical cores.  Without
    SMT one core is reserved for the GPU driver when the budget allows.
    """
    caps = capabilities()
    total = total or caps.cpu_threads
    logical = logical or caps.logical_cores
    if not gpu_active:
        return ThreadBudget(total=total, cpu_compute=total, gpu_driver=0, io_helpers=1)
    spare_smt = max(0, logical - total)
    if spare_smt >= 1:
        return ThreadBudget(total=total, cpu_compute=total, gpu_driver=1,
                            io_helpers=min(2, max(1, spare_smt - 1)))
    cpu = max(1, total - 1)
    return ThreadBudget(total=total, cpu_compute=cpu, gpu_driver=1, io_helpers=1)


@contextlib.contextmanager
def limit_threads(n: int) -> Iterator[None]:
    """Run the enclosed block with every BLAS/OpenMP pool limited to ``n``.

    Must be entered *in the thread that performs the computation*: OpenMP's
    thread-count is a per-thread setting.  OpenBLAS pools are process-global,
    so nesting different limits from concurrent Python threads is not
    meaningful -- HyperQC keeps a single CPU compute worker for that reason.
    """
    n = max(1, int(n))
    with _controller_lock:
        ctl = _controller()
        limiter = ctl.limit(limits=n)
    try:
        yield
    finally:
        with _controller_lock:
            limiter.restore_original_limits()


@contextlib.contextmanager
def limit_blas_threads(n: Optional[int] = None) -> Iterator[None]:
    """Limit only the BLAS pools (NumPy/SciPy OpenBLAS, MKL ...) to ``n`` threads
    (default: the configured CPU thread budget, i.e. the physical cores).

    OpenMP pools (libcint, PySCF's C kernels) keep their own setting.  Reason:
    on the SMT reference CPU a pthreads OpenBLAS running on all 8 logical
    cores factorised a 1434 x 1434 matrix in 0.14-0.87 s, erratically; limited
    to the 4 physical cores it took 0.03-0.05 s every time.  Integral code, in
    contrast, does not lose from SMT.
    """
    n = max(1, int(n if n is not None else capabilities().cpu_threads))
    with _controller_lock:
        limiter = _controller().limit(limits=n, user_api="blas")
    try:
        yield
    finally:
        with _controller_lock:
            limiter.restore_original_limits()


def blas_thread_state() -> list[dict]:
    """Snapshot of every loaded BLAS/OpenMP pool (for ``hyperqc doctor``)."""
    out = []
    for lib in _controller().info():
        out.append({k: lib.get(k) for k in ("user_api", "internal_api", "version",
                                            "threading_layer", "architecture",
                                            "num_threads", "filepath")})
    return out


#: OpenBLAS kernel families without AVX2/FMA.  Selecting one of these on an
#: AVX2 CPU means the library failed to recognise the processor.
_LEGACY_KERNELS = {"barcelona", "opteron", "opteron_sse3", "athlon", "prescott", "core2",
                   "penryn", "dunnington", "nehalem", "atom", "nano", "bobcat", "generic",
                   "bulldozer", "piledriver", "sandybridge"}


def pyscf_blas_kernel_warning() -> Optional[str]:
    """Detect PySCF's bundled OpenBLAS running a pre-AVX2 kernel on an AVX2 CPU.

    The PySCF 2.x manylinux wheels bundle OpenBLAS 0.3.3 (2018).  That release
    does not know AMD Zen 2+/Intel Alder Lake+ CPU ids and silently falls back
    to e.g. the *Barcelona* (SSE3) kernels, which costs a factor of several in
    every BLAS-bound PySCF C routine.  ``OPENBLAS_CORETYPE=Haswell`` (or
    ``Zen``) in the environment *before Python starts* restores AVX2/FMA
    kernels.  Returns a warning string, or ``None`` if everything is fine.
    """
    caps = capabilities()
    if not caps.has_avx2:
        return None
    for lib in blas_thread_state():
        path = (lib.get("filepath") or "").replace("\\", "/")
        arch = (lib.get("architecture") or "").lower()
        if lib.get("internal_api") == "openblas" and "/pyscf/" in path and arch in _LEGACY_KERNELS:
            return (f"PySCF's bundled OpenBLAS selected the '{lib.get('architecture')}' kernel "
                    "although this CPU supports AVX2/FMA (the bundled OpenBLAS predates this "
                    "CPU).  Start Python with OPENBLAS_CORETYPE=Haswell to restore optimised "
                    "kernels for PySCF's C routines.")
    return None
