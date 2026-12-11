"""Condensed, decision-oriented view of the hardware profile.

:class:`Capabilities` answers the questions the scheduler actually asks
("may I use the GPU?", "how much VRAM may HyperQC use?", "how many CPU threads
is my budget?") after combining the raw :class:`HardwareProfile` with the user
configuration.  It contains no measured performance numbers -- those live in
:mod:`hyperqc.hardware.calibration`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import psutil

from ..config import Config, get_config
from .discovery import HardwareProfile, cupy_or_none, detect

GIB = float(2**30)

__all__ = ["Capabilities", "capabilities"]


@dataclass(frozen=True)
class Capabilities:
    cpu_threads: int
    physical_cores: int
    logical_cores: int
    has_avx2: bool
    has_avx512: bool
    has_fma: bool
    #: CUDA devices HyperQC is allowed and able to use.
    gpu_devices: tuple[int, ...]
    #: HyperQC's device-memory budget per GPU, in bytes.
    vram_budget_bytes: int
    vram_total_bytes: int
    #: HyperQC's host-memory budget in bytes.
    ram_budget_bytes: int
    ram_total_bytes: int
    pinned_budget_bytes: int
    disk_budget_bytes: int
    has_cutensor: bool
    has_gpu4pyscf: bool
    tensor_cores: bool
    tf32_capable: bool
    gpu_name: Optional[str]

    @property
    def has_cuda(self) -> bool:
        return bool(self.gpu_devices)


def _resolve_ram_budget(cfg: Config, prof: HardwareProfile) -> int:
    if cfg.ram_limit_gb != "auto":
        return int(float(cfg.ram_limit_gb) * GIB)
    vm = psutil.virtual_memory()
    # Use at most 70 % of what is available *now* and never more than 60 % of
    # the machine: the OS, the Python heap and PySCF's own buffers need room,
    # and exceeding RAM means uncontrolled swapping (far worse than our own
    # out-of-core tier).
    return int(max(0.25 * GIB, min(0.70 * vm.available, 0.60 * vm.total)))


def _resolve_vram_budget(cfg: Config, prof: HardwareProfile, devices: tuple[int, ...]) -> tuple[int, int]:
    if not devices:
        return 0, 0
    cp = cupy_or_none()
    total = free = 0
    if cp is not None:
        try:
            with cp.cuda.Device(devices[0]):
                free, total = cp.cuda.Device(devices[0]).mem_info
                # memory sitting in CuPy's pool is reusable by us
                free += cp.get_default_memory_pool().free_bytes()
        except Exception:  # noqa: BLE001
            free = total = 0
    if not total:
        g = next((x for x in prof.gpus if x.index == devices[0]), None)
        if g is not None:
            total, free = g.memory_total_bytes, g.memory_free_bytes
    if cfg.vram_limit_gb != "auto":
        return int(min(float(cfg.vram_limit_gb) * GIB, total or float("inf"))), int(total)
    # Leave head-room for the display compositor (consumer GPUs drive the
    # desktop), cuBLAS/cuSOLVER workspaces and CUDA context growth.
    return int(max(0, 0.85 * free - 0.2 * GIB)), int(total)


_cache: dict[tuple, Capabilities] = {}


def capabilities(cfg: Optional[Config] = None, refresh: bool = False) -> Capabilities:
    """Return the capability summary for the current configuration.

    Budgets that depend on *currently free* memory are re-evaluated when
    ``refresh=True``; otherwise the first answer for a given configuration is
    reused so that decisions stay stable during one calculation.
    """
    cfg = cfg or get_config()
    key = (cfg.cpu_threads, tuple(cfg.gpu_devices) if cfg.gpu_devices != "auto" else "auto",
           cfg.ram_limit_gb, cfg.vram_limit_gb, cfg.pinned_limit_gb, cfg.disk_limit_gb,
           cfg.scratch_dir, cfg.device)
    if not refresh and key in _cache:
        return _cache[key]
    prof = detect()
    cpu = prof.cpu
    if cfg.cpu_threads == "auto":
        # Dense BLAS-3 does not profit from SMT siblings; physical cores is the
        # robust default (calibration can refine this).
        threads = max(1, cpu.physical_cores)
    else:
        threads = int(cfg.cpu_threads)

    usable = [g.index for g in prof.usable_gpus]
    if cfg.device == "cpu":
        devices: tuple[int, ...] = ()
    elif cfg.gpu_devices == "auto":
        devices = tuple(usable)
    else:
        devices = tuple(d for d in cfg.gpu_devices if d in usable)

    vram_budget, vram_total = _resolve_vram_budget(cfg, prof, devices)
    ram_budget = _resolve_ram_budget(cfg, prof)
    if cfg.pinned_limit_gb != "auto":
        pinned = int(float(cfg.pinned_limit_gb) * GIB)
    else:
        # Page-locked memory is taken away from the OS page cache and cannot
        # be swapped: keep the pool small (two double-buffer slots are enough).
        pinned = int(min(1.0 * GIB, 0.10 * prof.memory.total_bytes, 0.5 * ram_budget))
    if cfg.disk_limit_gb != "auto":
        disk = int(float(cfg.disk_limit_gb) * GIB)
    else:
        import shutil

        from ..config import scratch_dir

        try:
            free = shutil.disk_usage(scratch_dir(cfg)).free
            if prof.is_wsl:
                # the VHDX is sparse: what is really available is the host drive
                import os

                for host in ("/mnt/c",):
                    if os.path.isdir(host):
                        free = min(free, shutil.disk_usage(host).free)
            # never claim more than half of the free space, nor more than 64 GiB
            disk = int(min(0.5 * free, 64 * GIB))
        except OSError:
            disk = 0
    g0 = next((g for g in prof.gpus if devices and g.index == devices[0]), None)
    caps = Capabilities(
        cpu_threads=threads,
        physical_cores=cpu.physical_cores,
        logical_cores=cpu.logical_cores,
        has_avx2=cpu.has_avx2,
        has_avx512=cpu.has_avx512,
        has_fma=cpu.has_fma,
        gpu_devices=devices,
        vram_budget_bytes=vram_budget,
        vram_total_bytes=vram_total,
        ram_budget_bytes=ram_budget,
        ram_total_bytes=prof.memory.total_bytes,
        pinned_budget_bytes=pinned if devices else 0,
        disk_budget_bytes=disk,
        has_cutensor=bool(prof.software.cutensor_available and devices),
        has_gpu4pyscf=bool(prof.software.gpu4pyscf_available and devices),
        tensor_cores=bool(g0 and g0.tensor_cores),
        tf32_capable=bool(g0 and g0.tf32_capable),
        gpu_name=g0.name if g0 else None,
    )
    _cache[key] = caps
    return caps


def _invalidate(_cfg: Config) -> None:
    _cache.clear()


from ..config import on_change as _on_change  # noqa: E402

_on_change(_invalidate)
