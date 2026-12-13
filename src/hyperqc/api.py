"""Public entry point: :func:`hyperqc.accelerate`.

``accelerate`` never changes the *method* that is being computed.  It returns

* a HyperQC subclass of the PySCF class when an accelerated implementation
  exists (same attributes, same return values),
* a GPU4PySCF-delegating subclass when the method is delegated,
* the object unchanged -- with a :class:`~hyperqc.errors.HyperQCFallbackWarning`
  -- when neither applies.

Nothing in PySCF is monkey-patched.
"""
from __future__ import annotations

import warnings
from typing import Any, Callable, Optional

from .config import _VALID_DEVICE, _VALID_PRECISION, get_config
from .core.profiler import get_profiler
from .errors import HyperQCFallbackWarning

__all__ = ["accelerate", "is_accelerated"]

_Handler = Callable[[Any, Optional[str], Optional[str]], Optional[Any]]
_handlers: list[tuple[str, _Handler]] = []


def _register(name: str) -> Callable[[_Handler], _Handler]:
    def deco(fn: _Handler) -> _Handler:
        _handlers.append((name, fn))
        return fn
    return deco


def _qualname(obj: Any) -> str:
    cls = type(obj)
    return f"{cls.__module__}.{cls.__qualname__}"


@_register("DF-RMP2")
def _df_rmp2(obj: Any, device: Optional[str], precision: Optional[str]) -> Optional[Any]:
    from pyscf.mp import dfmp2

    if not hasattr(dfmp2, "DFRMP2"):
        # PySCF before 2.10 (its DF-MP2 class was DFMP2 then): the adapter subclasses
        # DFRMP2 and cannot even be imported.  Other methods must not suffer from that.
        if isinstance(obj, getattr(dfmp2, "DFMP2", ())):
            import pyscf

            return _unchanged(obj, f"PySCF {pyscf.__version__} has no pyscf.mp.dfmp2.DFRMP2, "
                                   "which the DF-MP2 adapter builds on; it needs PySCF 2.10 "
                                   "or later")
        return None
    from .adapters import mp as _mp

    if isinstance(obj, _mp.DFRMP2):
        if device is not None:
            obj.hyperqc_device = device
        if precision is not None:
            obj.hyperqc_precision = precision
        return obj
    if type(obj) is not dfmp2.DFRMP2:
        return None
    new = obj.view(_mp.DFRMP2)
    new.hyperqc_device = device
    new.hyperqc_precision = precision
    new.hyperqc_info = {}
    return new


@_register("RCCSD")
def _rccsd(obj: Any, device: Optional[str], precision: Optional[str]) -> Optional[Any]:
    from pyscf.cc import ccsd, dfccsd

    from .adapters import cc as _cc

    if isinstance(obj, (_cc.CCSD, _cc.DFCCSD)):
        if device is not None:
            obj.hyperqc_device = device
        if precision is not None:
            obj.hyperqc_precision = precision
        return obj
    if type(obj) is dfccsd.RCCSD:
        new = obj.view(_cc.DFCCSD)
    elif type(obj) is ccsd.CCSD:
        new = obj.view(_cc.CCSD)
    else:
        return None
    new.hyperqc_device = device
    new.hyperqc_precision = precision
    new.hyperqc_info = {}
    return new


@_register("SCF (GPU4PySCF delegation)")
def _scf(obj: Any, device: Optional[str], precision: Optional[str]) -> Optional[Any]:
    from pyscf.scf import hf

    if not isinstance(obj, hf.SCF):
        return None
    from .adapters import scf as _scf_adapter

    return _scf_adapter.wrap(obj, device, precision)


def is_accelerated(obj: Any) -> bool:
    """True if ``obj`` is a HyperQC adapter object (accelerated or delegating)."""
    return bool(getattr(obj, "_hyperqc_adapter", False)) or type(obj).__module__.startswith(
        "hyperqc.")


def accelerate(obj: Any, device: Optional[str] = None, precision: Optional[str] = None) -> Any:
    """Return a HyperQC-accelerated, PySCF-compatible version of ``obj``.

    Parameters
    ----------
    obj:
        a PySCF method object, e.g. ``scf.RHF(mol).density_fit()`` or
        ``mp.dfmp2.DFMP2(mf)``.
    device:
        ``"auto"`` (measured cost model decides), ``"cpu"``, ``"cuda"`` or
        ``"hybrid"``; ``None`` uses the configured default.
    precision:
        ``"strict"`` (float64, the default), ``"balanced"`` or
        ``"experimental_fast"``; ``None`` uses the configured default.

    Methods without an accelerated implementation are returned unchanged and a
    :class:`~hyperqc.errors.HyperQCFallbackWarning` is emitted (silence it
    with ``hyperqc.configure(warn_on_fallback=False)``); see
    ``hyperqc.compatibility_matrix()`` for the status of every method.
    """
    if device is not None and device not in _VALID_DEVICE:
        raise ValueError(f"device must be one of {_VALID_DEVICE}, got {device!r}")
    if precision is not None and precision not in _VALID_PRECISION:
        raise ValueError(f"precision must be one of {_VALID_PRECISION}, got {precision!r}")
    for _name, handler in _handlers:
        new = handler(obj, device, precision)
        if new is not None:
            return new
    reason = "no accelerated implementation for this method yet"
    try:
        from .compatibility import lookup

        entry = lookup(obj)
        if entry is not None:
            reason = f"compatibility status: {entry['status']}" + (
                f" ({entry['notes']})" if entry.get("notes") else "")
    except Exception:  # noqa: BLE001 - the matrix is advisory
        pass
    return _unchanged(obj, reason, stacklevel=3)


def _unchanged(obj: Any, reason: str, stacklevel: int = 4) -> Any:
    """Return ``obj`` as it is, with the fallback recorded and announced (``stacklevel``
    points the warning at the caller of :func:`accelerate`)."""
    get_profiler().record_fallback(_qualname(obj), reason, "pyscf")
    if get_config().warn_on_fallback:
        warnings.warn(f"HyperQC: {_qualname(obj)} runs on stock PySCF ({reason}).",
                      HyperQCFallbackWarning, stacklevel=stacklevel)
    return obj
