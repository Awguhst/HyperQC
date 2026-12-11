"""Shared pytest fixtures.

GPU-dependent tests are *skipped* (never silently passed) when no usable CUDA
device exists, so a CPU-only run reports exactly which GPU functionality was
not exercised.
"""
from __future__ import annotations

import os

import numpy as np
import pytest

import hyperqc
from hyperqc.hardware.discovery import cupy_or_none


def _has_gpu() -> bool:
    return cupy_or_none() is not None


def _has_gpu4pyscf() -> bool:
    if not _has_gpu():
        return False
    try:
        import gpu4pyscf  # noqa: F401

        return True
    except Exception:  # noqa: BLE001
        return False


def pytest_collection_modifyitems(config, items):
    skip_gpu = pytest.mark.skip(reason="no usable CUDA device / CuPy")
    skip_g4 = pytest.mark.skip(reason="GPU4PySCF not importable")
    has_gpu, has_g4 = _has_gpu(), _has_gpu4pyscf()
    run_slow = os.environ.get("HYPERQC_TEST_SLOW", "0") == "1"
    skip_slow = pytest.mark.skip(reason="slow test (set HYPERQC_TEST_SLOW=1)")
    for item in items:
        if "gpu" in item.keywords and not has_gpu:
            item.add_marker(skip_gpu)
        if "gpu4pyscf" in item.keywords and not has_g4:
            item.add_marker(skip_g4)
        if "slow" in item.keywords and not run_slow:
            item.add_marker(skip_slow)


@pytest.fixture(autouse=True)
def _restore_config():
    """Every test starts from, and leaves behind, the default configuration."""
    from hyperqc import config as _cfg

    saved = _cfg.get_config()
    yield
    _cfg._config = saved
    _cfg._notify(saved)


@pytest.fixture
def rng():
    return np.random.default_rng(20261211)


@pytest.fixture
def cp():
    mod = cupy_or_none()
    if mod is None:
        pytest.skip("no usable CUDA device / CuPy")
    return mod


@pytest.fixture(scope="session")
def has_gpu():
    return _has_gpu()


@pytest.fixture(autouse=True)
def _free_gpu_memory():
    yield
    mod = cupy_or_none()
    if mod is not None:
        mod.get_default_memory_pool().free_all_blocks()


@pytest.fixture(scope="session")
def water():
    from pyscf import gto

    return gto.M(atom="O 0 0 0.117; H 0 0.757 -0.470; H 0 -0.757 -0.470",
                 basis="def2-svp", verbose=0)


@pytest.fixture(scope="session")
def water_dimer():
    from pyscf import gto

    return gto.M(atom="""
        O  -1.551007  -0.114520   0.000000
        H  -1.934259   0.762503   0.000000
        H  -0.599677   0.040712   0.000000
        O   1.350625   0.111469   0.000000
        H   1.680398  -0.373741  -0.758561
        H   1.680398  -0.373741   0.758561""", basis="def2-svp", verbose=0)
