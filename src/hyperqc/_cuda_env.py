"""CUDA user-space library bootstrap.

When the CUDA libraries come from NVIDIA's pip wheels (the layout
``pip install hyperqc[cuda]`` produces) a packaging gap shows up:

* ``cutensor-cu12`` ships ``libcutensor.so.2`` *and* ``libcutensorMg.so.2``;
  CuPy 14's loader pre-loads at most the former while its cuTENSOR extension
  module links against both, so ``import cupyx.cutensor`` fails with
  ``libcutensor[Mg].so.2: cannot open shared object file``.  CuPy then
  contracts without cuTENSOR and GPU4PySCF switches to ``cupy.einsum`` (it
  prints a one-line warning), which is slower.

The fix is a plain ``dlopen`` of the already-installed files with
``RTLD_GLOBAL`` before CuPy's cuTENSOR module is imported.  Nothing outside
the Python environment is modified and nothing happens when the libraries are
absent or already resolvable.
"""
from __future__ import annotations

import ctypes
import glob
import importlib.util
import os
import sys
import threading

_done = False
_lock = threading.Lock()
_notes: list[str] = []


def _package_dir(name: str) -> str | None:
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError):
        return None
    if spec is None:
        return None
    if spec.submodule_search_locations:
        return list(spec.submodule_search_locations)[0]
    if spec.origin:
        return os.path.dirname(spec.origin)
    return None


def ensure_cuda_libraries() -> list[str]:
    """Pre-load pip-installed CUDA libraries that the default loaders miss.

    Idempotent and safe to call when no GPU stack is installed.  Returns a
    list of human-readable notes describing what was done (for ``doctor``).
    """
    global _done
    with _lock:
        if _done:
            return list(_notes)
        _done = True
        if not sys.platform.startswith("linux"):
            return list(_notes)
        libdir = None
        pkg = _package_dir("cutensor")
        if pkg and os.path.isdir(os.path.join(pkg, "lib")):
            libdir = os.path.join(pkg, "lib")
        if libdir is None:
            return list(_notes)
        # order matters: libcutensorMg depends on libcutensor
        for stem in ("libcutensor.so.*", "libcutensorMg.so.*"):
            matches = sorted(glob.glob(os.path.join(libdir, stem)))
            if not matches:
                continue
            try:
                ctypes.CDLL(matches[0], mode=ctypes.RTLD_GLOBAL)
                _notes.append(f"pre-loaded {os.path.basename(matches[0])}")
            except OSError as exc:
                _notes.append(f"could not pre-load {os.path.basename(matches[0])}: {exc}")
        return list(_notes)
