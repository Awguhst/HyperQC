"""HyperQC -- adaptive heterogeneous CPU+GPU acceleration runtime for PySCF.

Public entry points::

    import hyperqc
    hyperqc.configure(device="auto", precision="strict")
    mf = hyperqc.accelerate(scf.RHF(mol).density_fit())
    mf.kernel()
    print(hyperqc.performance_report())

Importing this package is cheap and has no side effects on PySCF, NumPy or the
GPU: hardware is probed lazily on first use.
"""
from __future__ import annotations

from typing import Any

from .config import Config, config_context, configure, get_config

__version__ = "0.1.0.dev0"

__all__ = [
    "__version__", "Config", "configure", "get_config", "config_context",
    "accelerate", "performance_report", "reset_profile", "hardware_profile",
    "calibrate", "get_backend", "compatibility_matrix", "HyperQCFallbackWarning",
    "HyperQCPrecisionWarning",
]

_LAZY = {
    "accelerate": ("hyperqc.api", "accelerate"),
    "performance_report": ("hyperqc.diagnostics.reporting", "performance_report"),
    "reset_profile": ("hyperqc.diagnostics.reporting", "reset_profile"),
    "hardware_profile": ("hyperqc.hardware.discovery", "detect"),
    "calibrate": ("hyperqc.hardware.calibration", "run_calibration"),
    "get_backend": ("hyperqc.backends", "get_backend"),
    "compatibility_matrix": ("hyperqc.compatibility", "compatibility_matrix"),
    "HyperQCFallbackWarning": ("hyperqc.errors", "HyperQCFallbackWarning"),
    "HyperQCPrecisionWarning": ("hyperqc.errors", "HyperQCPrecisionWarning"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module 'hyperqc' has no attribute {name!r}")
    import importlib

    value = getattr(importlib.import_module(target[0]), target[1])
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY))
