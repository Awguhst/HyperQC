"""Global runtime configuration.

The configuration is a plain dataclass held in a module-level slot.  It is
deliberately *not* spread over environment variables or PySCF's ``__config__``:
every knob that changes numerical behaviour (precision mode above all) must be
visible in one place and be recorded in benchmark output.

``"auto"`` values are resolved lazily against the detected hardware by
:func:`resolve`, so importing :mod:`hyperqc` never touches the GPU.
"""
from __future__ import annotations

import contextlib
import dataclasses
import os
import tempfile
import threading
from dataclasses import dataclass, field
from typing import Any, Iterator, Literal, Union

Auto = Literal["auto"]
DevicePolicy = Literal["auto", "cpu", "cuda", "hybrid"]
PrecisionMode = Literal["strict", "balanced", "experimental_fast"]

_VALID_DEVICE = ("auto", "cpu", "cuda", "hybrid")
_VALID_PRECISION = ("strict", "balanced", "experimental_fast")


@dataclass
class Config:
    """User-facing runtime options (see :func:`hyperqc.configure`)."""

    #: Total CPU threads HyperQC may use (BLAS + OpenMP + workers combined).
    cpu_threads: Union[int, Auto] = "auto"
    #: CUDA device ordinals to use, ``"auto"`` (all visible), or ``[]`` (none).
    gpu_devices: Union[list[int], Auto] = "auto"
    #: Host memory budget in GiB for HyperQC-managed tensors.
    ram_limit_gb: Union[float, Auto] = "auto"
    #: Device memory budget in GiB (per GPU) for HyperQC-managed tensors.
    vram_limit_gb: Union[float, Auto] = "auto"
    #: Upper bound for page-locked host memory in GiB.
    pinned_limit_gb: Union[float, Auto] = "auto"
    #: Default placement policy for operations and methods.
    device: DevicePolicy = "auto"
    #: Numerical policy.  ``strict`` == FP64 everywhere (reference behaviour).
    precision: PrecisionMode = "strict"
    #: Let the scheduler split partitionable work between CPU and GPU.
    adaptive_scheduling: bool = True
    #: Use pinned staging buffers + non-default streams for H2D/D2H copies.
    async_transfers: bool = True
    #: Shorthand: ``True`` upgrades ``precision="strict"`` to ``"balanced"``.
    mixed_precision: bool = False
    #: Allow spilling large tensors to disk (memory-mapped) when RAM is short.
    out_of_core: bool = True
    #: Collect timings / transfer statistics (cheap; on by default).
    profiling: bool = True
    #: Directory for out-of-core tensors.  ``None`` -> ``$HYPERQC_SCRATCH`` or tmp.
    scratch_dir: Union[str, None] = None
    #: Disk budget (GiB) for out-of-core tensors.
    disk_limit_gb: Union[float, Auto] = "auto"
    #: Allow delegating whole methods to GPU4PySCF when it is installed.
    allow_gpu4pyscf: bool = True
    #: Emit a warning whenever a method falls back to stock PySCF.
    warn_on_fallback: bool = True
    #: 0 = silent, 1 = decisions, 2 = per-task detail.
    verbose: int = 0
    #: Free-form overrides for tuning experiments (block sizes etc.).
    tuning: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.device not in _VALID_DEVICE:
            raise ValueError(f"device must be one of {_VALID_DEVICE}, got {self.device!r}")
        if self.precision not in _VALID_PRECISION:
            raise ValueError(
                f"precision must be one of {_VALID_PRECISION}, got {self.precision!r}")
        if self.cpu_threads != "auto" and (not isinstance(self.cpu_threads, int)
                                           or self.cpu_threads < 1):
            raise ValueError("cpu_threads must be 'auto' or a positive integer")
        for name in ("ram_limit_gb", "vram_limit_gb", "pinned_limit_gb", "disk_limit_gb"):
            val = getattr(self, name)
            if val != "auto" and (not isinstance(val, (int, float)) or val <= 0):
                raise ValueError(f"{name} must be 'auto' or a positive number")
        if self.gpu_devices != "auto":
            if not isinstance(self.gpu_devices, (list, tuple)) or any(
                    (not isinstance(d, int)) or d < 0 for d in self.gpu_devices):
                raise ValueError("gpu_devices must be 'auto' or a list of device ordinals")

    @property
    def effective_precision(self) -> PrecisionMode:
        """Precision mode after applying the ``mixed_precision`` shorthand."""
        if self.mixed_precision and self.precision == "strict":
            return "balanced"
        return self.precision

    def as_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


_lock = threading.RLock()
_config = Config()


def get_config() -> Config:
    """Return the live configuration object (mutations should go through
    :func:`configure` so that they are validated)."""
    return _config


def configure(**kwargs: Any) -> Config:
    """Update the global configuration.

    Example::

        hyperqc.configure(cpu_threads="auto", vram_limit_gb=4.0,
                          mixed_precision=False, out_of_core=True)

    Unknown keys raise ``TypeError`` -- silently ignoring a misspelt
    ``precison="strict"`` would be a scientific hazard.
    """
    global _config
    with _lock:
        valid = {f.name for f in dataclasses.fields(Config)}
        unknown = set(kwargs) - valid
        if unknown:
            raise TypeError(f"unknown configuration option(s): {sorted(unknown)}")
        new = dataclasses.replace(_config, **kwargs)
        new.validate()
        _config = new
        _notify(new)
        return new


@contextlib.contextmanager
def config_context(**kwargs: Any) -> Iterator[Config]:
    """Temporarily override configuration options (restored on exit)."""
    global _config
    with _lock:
        saved = _config
    try:
        yield configure(**kwargs)
    finally:
        with _lock:
            _config = saved
            _notify(saved)


_listeners: list[Any] = []


def on_change(callback: Any) -> None:
    """Register ``callback(config)`` to run after every configuration change
    (used by the runtime to rebuild budgets / thread pools)."""
    _listeners.append(callback)


def _notify(cfg: Config) -> None:
    for cb in list(_listeners):
        cb(cfg)


def scratch_dir(cfg: Config | None = None) -> str:
    """Directory used for out-of-core tensors (created on demand)."""
    cfg = cfg or _config
    path = cfg.scratch_dir or os.environ.get("HYPERQC_SCRATCH") or os.path.join(
        tempfile.gettempdir(), "hyperqc_scratch")
    os.makedirs(path, exist_ok=True)
    return path
