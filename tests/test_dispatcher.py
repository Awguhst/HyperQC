"""Dispatcher: every device policy must give the same numbers."""
from __future__ import annotations

import numpy as np
import pytest

import hyperqc
from hyperqc.core.profiler import get_profiler


@pytest.fixture
def be():
    return hyperqc.get_backend("auto")


def test_cpu_policy_matches_numpy(be, rng):
    a = rng.standard_normal((6, 7, 8))
    b = rng.standard_normal((8, 7, 5))
    got = be.einsum("ijk,kjl->il", a, b, device="cpu")
    assert isinstance(got, np.ndarray)
    np.testing.assert_allclose(got, np.einsum("ijk,kjl->il", a, b), rtol=1e-12)


def test_cpu_only_configuration_never_touches_gpu(rng):
    hyperqc.configure(device="cpu")
    be = hyperqc.get_backend("auto")
    assert be.cuda is None
    a = rng.standard_normal((50, 60))
    np.testing.assert_allclose(be.matmul(a, a.T), a @ a.T, rtol=1e-12)
    w, v = be.eigh(a @ a.T + np.eye(50))
    np.testing.assert_allclose(v @ np.diag(w) @ v.T, a @ a.T + np.eye(50), atol=1e-9)
    with pytest.raises(RuntimeError):
        be.einsum("ij,jk->ik", a, a.T, device="cuda")


def test_unknown_policy_rejected(be, rng):
    a = rng.standard_normal((3, 3))
    with pytest.raises(ValueError):
        be.einsum("ij,jk->ik", a, a, device="fpga")


@pytest.mark.gpu
@pytest.mark.parametrize("policy", ["cpu", "cuda", "hybrid", "auto"])
@pytest.mark.parametrize("expr,shapes", [
    ("ij,jk->ik", [(300, 200), (200, 250)]),
    ("ijab,abkl->ijkl", [(6, 7, 12, 11), (12, 11, 5, 4)]),
    ("Pia,Pjb->iajb", [(40, 5, 9), (40, 6, 8)]),
    ("ijab,jb->ia", [(8, 9, 10, 11), (9, 11)]),           # B much smaller than A
    ("jb,ijab->ia", [(9, 11), (8, 9, 10, 11)]),           # A much smaller than B
    ("pi,pq,qj->ij", [(60, 20), (60, 60), (60, 30)]),
])
def test_all_policies_agree(be, rng, policy, expr, shapes):
    ops = [rng.standard_normal(s) for s in shapes]
    ref = np.einsum(expr, *ops)
    got = be.einsum(expr, *ops, device=policy)
    assert isinstance(got, np.ndarray)                    # host in -> host out
    np.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-11)


@pytest.mark.gpu
def test_device_inputs_give_device_outputs(be, rng, cp):
    a = cp.asarray(rng.standard_normal((40, 30)))
    b = cp.asarray(rng.standard_normal((30, 20)))
    got = be.einsum("ij,jk->ik", a, b)
    assert isinstance(got, cp.ndarray)
    np.testing.assert_allclose(cp.asnumpy(got), cp.asnumpy(a) @ cp.asnumpy(b), rtol=1e-12)
    host = be.einsum("ij,jk->ik", a, b, out="host")
    assert isinstance(host, np.ndarray)


@pytest.mark.gpu
def test_forced_hybrid_really_uses_both_devices(be, rng):
    # large enough (a few 1e10 FLOP) to be cut into several row slices; smaller
    # products are deliberately *not* split even when "hybrid" is requested.
    # The exact slice count follows from rounding the slice height, so only
    # the property that matters is asserted: both devices did real work.
    a = rng.standard_normal((4000, 1500))
    b = rng.standard_normal((1500, 3000))
    get_profiler().reset()
    got = be.einsum("ij,jk->ik", a, b, device="hybrid")
    np.testing.assert_allclose(got, a @ b, rtol=1e-11, atol=1e-9)
    part = be.last_partition
    assert part is not None and part.cpu_jobs > 0 and part.gpu_jobs > 0
    assert part.cpu_jobs + part.gpu_jobs >= 4
    ov = get_profiler().overlap()
    assert ov["both_busy_s"] > 0.0                         # measured, not assumed


@pytest.mark.gpu
def test_small_product_is_not_split_even_if_hybrid_is_requested(be, rng):
    a = rng.standard_normal((300, 200))
    b = rng.standard_normal((200, 250))
    got = be.einsum("ij,jk->ik", a, b, device="hybrid")
    np.testing.assert_allclose(got, a @ b, rtol=1e-11, atol=1e-11)
    part = be.last_partition
    assert part is None or part.cpu_jobs == 0 or part.gpu_jobs == 0


@pytest.mark.gpu
def test_precision_argument_is_explicit(be, rng):
    a = rng.standard_normal((200, 150))
    b = rng.standard_normal((150, 120))
    r64 = be.einsum("ij,jk->ik", a, b, device="cuda")
    assert r64.dtype == np.float64                         # never silently reduced
    r32 = be.einsum("ij,jk->ik", a, b, device="cuda", precision="float32")
    assert r32.dtype == np.float32
    err = np.abs(r32 - r64).max() / np.abs(r64).max()
    assert 1e-9 < err < 1e-4


@pytest.mark.gpu
def test_gpu_tiling_when_operands_exceed_vram_budget(be, rng):
    # 96 MiB of operands + 46 MiB of result against a 64 MiB VRAM budget:
    # whole-operand GPU execution is impossible, tiling must kick in
    hyperqc.configure(vram_limit_gb=0.0625)
    be = hyperqc.get_backend("auto")
    a = rng.standard_normal((3000, 2000))
    b = rng.standard_normal((2000, 2000))
    got = be.einsum("ij,jk->ik", a, b, device="cuda")
    np.testing.assert_allclose(got, a @ b, rtol=1e-11, atol=1e-8)
    choices = [d["choice"] for d in get_profiler().decisions if d["op"] == "einsum"]
    assert "cuda-tiled" in choices or "oom-retry-tiled" in choices


@pytest.mark.gpu
@pytest.mark.parametrize("policy", ["cpu", "cuda", "auto"])
def test_dense_factorisations_agree(be, rng, policy):
    n = 120
    m = rng.standard_normal((n, n))
    a = m @ m.T + n * np.eye(n)
    s = rng.standard_normal((n, n))
    s = s @ s.T + n * np.eye(n)
    w, v = be.eigh(a, device=policy)
    np.testing.assert_allclose(a @ v, v * w, atol=1e-8)
    wg, vg = be.eigh(a, s, device=policy)                  # generalised problem
    np.testing.assert_allclose(a @ vg, (s @ vg) * wg, atol=1e-7)
    np.testing.assert_allclose(vg.T @ s @ vg, np.eye(n), atol=1e-9)
    l = be.cholesky(a, device=policy)
    np.testing.assert_allclose(l @ l.T, a, rtol=1e-12, atol=1e-9)
    rhs = rng.standard_normal((n, 3))
    x = be.solve(a, rhs, assume_a="pos", device=policy)
    np.testing.assert_allclose(a @ x, rhs, atol=1e-9)
    y = be.solve_triangular(l, rhs, lower=True, device=policy)
    np.testing.assert_allclose(l @ y, rhs, atol=1e-9)
    u, sv, vt = be.svd(m, device=policy)
    np.testing.assert_allclose((u * sv) @ vt, m, atol=1e-9)


def test_tensordot_matches_numpy(be, rng):
    a = rng.standard_normal((3, 4, 5))
    b = rng.standard_normal((5, 4, 6))
    np.testing.assert_allclose(be.tensordot(a, b, axes=([1, 2], [1, 0]), device="cpu"),
                               np.tensordot(a, b, axes=([1, 2], [1, 0])), rtol=1e-12)
    np.testing.assert_allclose(be.tensordot(a, b, axes=1, device="cpu"),
                               np.tensordot(a, b, axes=1), rtol=1e-12)


@pytest.mark.gpu
def test_cutensor_is_probed_on_first_use_only(rng, cp):
    """Creating the CUDA backend must not initialise cuTENSOR: its first call
    makes about 0.7 GB of host memory resident, and PySCF subtracts the
    resident set from max_memory when it sizes its blocks."""
    from hyperqc.backends.cuda import CUDABackend
    from hyperqc.hardware.capabilities import capabilities

    be = CUDABackend()
    assert be._cutensor_checked is False
    a = rng.standard_normal((5, 6, 7))
    b = rng.standard_normal((7, 6, 4))
    got = be.to_numpy(be.einsum("ijk,kjl->il", a, b))
    np.testing.assert_allclose(got, np.einsum("ijk,kjl->il", a, b), rtol=1e-12)
    assert be._cutensor_checked is True
    assert be.has_cutensor == capabilities().has_cutensor

