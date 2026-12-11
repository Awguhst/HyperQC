"""Density-fitted integral pipeline against a direct NumPy/PySCF reference."""
from __future__ import annotations

import numpy as np
import pytest

import hyperqc
from hyperqc.kernels import integrals as hi


@pytest.fixture(scope="module")
def dimer_parts(water_dimer):
    """Orbitals, the fitting basis and the reference ``B = (ia|P) (L^-1)^T``."""
    import scipy.linalg as sla
    from pyscf import df, scf
    from pyscf.ao2mo import _ao2mo

    mf = scf.RHF(water_dimer).run(conv_tol=1e-12)
    nocc = water_dimer.nelectron // 2
    occ = np.ascontiguousarray(mf.mo_coeff[:, :nocc])
    vir = np.ascontiguousarray(mf.mo_coeff[:, nocc:])
    auxmol = df.addons.make_auxmol(water_dimer, "cc-pvdz-ri")
    j3c = df.incore.aux_e2(water_dimer, auxmol, "int3c2e", aosym="s2ij")      # (npair, naux)
    mo = np.asarray(np.hstack((occ, vir)), order="F")
    nmo = mo.shape[1]
    ia_p = _ao2mo.nr_e2(np.ascontiguousarray(j3c.T), mo, (0, nocc, nocc, nmo), aosym="s2")
    low = sla.cholesky(auxmol.intor("int2c2e"), lower=True)
    b = sla.solve_triangular(low, ia_p, lower=True)                           # (naux, ov)
    ref = b.T.reshape(nocc, nmo - nocc, -1)
    return water_dimer, auxmol, occ, vir, ref


def _four_index(b: np.ndarray) -> np.ndarray:
    n = b.shape[0] * b.shape[1]
    flat = b.reshape(n, -1)
    return flat @ flat.T


def test_metric_decomposition_reproduces_the_inverse(dimer_parts):
    _mol, auxmol, *_ = dimer_parts
    w, how = hi.decompose_metric(auxmol)
    assert how == "cd"
    j = auxmol.intor("int2c2e")
    np.testing.assert_allclose(w.T @ w @ j, np.eye(j.shape[0]), atol=1e-8)
    assert np.allclose(w, np.tril(w))                  # what the streamed fit relies on


def test_singular_metric_takes_the_eigenvalue_path():
    from pyscf import df, gto

    mol = gto.M(atom="He 0 0 0; He 0 0 1.2", basis="sto-3g", verbose=0)
    # a duplicated fitting function makes the Coulomb metric exactly singular
    aux = df.addons.make_auxmol(mol, {"He": [[0, [1.5, 1.0]], [0, [1.5, 1.0]], [0, [0.4, 1.0]]]})
    w, how = hi.decompose_metric(aux)
    assert how == "eig"
    assert w.shape[0] < aux.nao_nr()                   # dependent combinations dropped
    j = aux.intor("int2c2e")
    np.testing.assert_allclose(j @ (w.T @ w) @ j, j, atol=1e-8)      # a generalised inverse


def test_aux_shell_blocks_are_a_partition(dimer_parts):
    _mol, auxmol, *_ = dimer_parts
    for limit in (1, 7, 40, 10_000):
        blocks = hi.aux_shell_blocks(auxmol, limit)
        assert blocks[0][0] == 0 and blocks[0][2] == 0
        assert blocks[-1][1] == auxmol.nbas and blocks[-1][3] == auxmol.nao_nr()
        for prev, cur in zip(blocks, blocks[1:]):
            assert prev[1] == cur[0] and prev[3] == cur[2]


@pytest.mark.gpu
@pytest.mark.parametrize("c0_rule", ["triangular", "full"])
def test_accumulate_fit_matches_numpy(cp, rng, c0_rule):
    rows, n_raw, naux = 37, 23, 23 if c0_rule == "triangular" else 19
    wt = rng.standard_normal((n_raw, naux))
    if c0_rule == "triangular":
        wt = np.triu(wt)                               # W lower triangular <=> W^T upper
    raw = rng.standard_normal((rows, n_raw))
    out = cp.zeros((rows, naux))
    wt_dev = cp.asarray(wt)
    for f0, f1 in [(0, 5), (5, 6), (6, 17), (17, 23)]:
        blk = cp.ascontiguousarray(cp.asarray(raw[:, f0:f1]))
        hi._accumulate_fit(cp, blk, wt_dev, f0, f1, f0 if c0_rule == "triangular" else 0, out)
    np.testing.assert_allclose(cp.asnumpy(out), raw @ wt, rtol=1e-12, atol=1e-12)


@pytest.mark.gpu
def test_accumulate_fit_rejects_bad_operands(cp):
    out = cp.zeros((4, 6))
    wt = cp.zeros((6, 6))
    with pytest.raises(ValueError):
        hi._accumulate_fit(cp, cp.zeros((4, 6))[:, ::2], wt, 0, 3, 0, out)     # strided
    with pytest.raises(TypeError):
        hi._accumulate_fit(cp, cp.zeros((4, 3), dtype=cp.float32), wt, 0, 3, 0, out)
    with pytest.raises(ValueError):
        hi._accumulate_fit(cp, cp.zeros((4, 3)), wt, 0, 2, 0, out)             # width mismatch


@pytest.mark.parametrize("device,home,streamed", [
    ("cpu", "ram", None), ("cuda", "vram", True), ("cuda", "vram", False), ("cuda", "ram", None),
])
def test_build_ovl_matches_reference(dimer_parts, device, home, streamed, request):
    if device == "cuda":
        request.getfixturevalue("cp")
    mol, auxmol, occ, vir, ref = dimer_parts
    tuning = {"ovl_tile_bytes": 64 * 1024}             # several tiles
    if streamed is not None:
        tuning["ovl_streamed_fit"] = streamed
    with hyperqc.config_context(tuning=tuning):
        b, info = hi.build_ovL(mol, auxmol, occ, vir, device=device, home=home)
        got = b.to_numpy()
        b.close()
    assert info.home == home
    if device == "cuda" and home == "vram":
        assert info.fit_mode == ("streamed" if streamed else "tiled")
    else:
        assert info.fit_mode == "tiled"
    # the fitted tensor itself is fixed by the Cholesky factor, not only (ia|jb)
    np.testing.assert_allclose(got, ref, atol=2e-9)
    np.testing.assert_allclose(_four_index(got), _four_index(ref), atol=1e-10)


@pytest.mark.gpu
def test_stream_blocks_are_capped_in_bytes(cp):
    """The host slots of the integral stream are page-locked, which costs seconds
    per GiB: a block is bounded in bytes, not only in auxiliary functions."""
    from hyperqc.backends import get_cuda_backend

    cuda = get_cuda_backend()
    nao, nocc, nvir = 400, 30, 370
    npair = nao * (nao + 1) // 2
    with hyperqc.config_context(tuning={"ovl_stream_block_bytes": 0}):        # no byte cap
        _dev, unlimited = hi._block_limit(cuda, nao, nocc, nvir)
    with hyperqc.config_context(tuning={"ovl_stream_block_bytes": 16 * 2**20}):
        dev, capped = hi._block_limit(cuda, nao, nocc, nvir)
    assert dev is cuda
    assert capped == min(unlimited, 16 * 2**20 // (npair * 8))
    with hyperqc.config_context(tuning={}):                                    # default: 64 MiB
        _dev, default = hi._block_limit(cuda, nao, nocc, nvir)
    assert capped <= default <= unlimited and default * npair * 8 <= 64 * 2**20
    # a pair list larger than the cap still gets one function per block
    with hyperqc.config_context(tuning={"ovl_stream_block_bytes": 1024}):
        assert hi._block_limit(cuda, nao, nocc, nvir)[1] == 1


@pytest.mark.gpu
def test_build_ovl_with_byte_capped_blocks(dimer_parts, cp):
    mol, auxmol, occ, vir, ref = dimer_parts
    npair = mol.nao_nr() * (mol.nao_nr() + 1) // 2
    with hyperqc.config_context(tuning={"ovl_stream_block_bytes": 10 * npair * 8}):
        b, info = hi.build_ovL(mol, auxmol, occ, vir, device="cuda", home="vram")
        got = b.to_numpy()
        b.close()
    assert info.n_blocks > 5 and info.stream["blocks"] == info.n_blocks
    np.testing.assert_allclose(got, ref, atol=2e-9)


@pytest.mark.gpu
def test_streamed_fit_with_many_small_blocks(dimer_parts, monkeypatch):
    mol, auxmol, occ, vir, ref = dimer_parts
    real = hi._block_limit

    def tiny(cuda, nao, nocc, nvir):
        dev, _n = real(cuda, nao, nocc, nvir)
        return dev, 9                                  # one or two shells per block

    monkeypatch.setattr(hi, "_block_limit", tiny)
    b, info = hi.build_ovL(mol, auxmol, occ, vir, device="cuda", home="vram")
    got = b.to_numpy()
    b.close()
    assert info.fit_mode == "streamed" and info.n_blocks > 10
    np.testing.assert_allclose(got, ref, atol=2e-9)


@pytest.mark.gpu
def test_streamed_fit_float32_output(dimer_parts):
    mol, auxmol, occ, vir, ref = dimer_parts
    b, info = hi.build_ovL(mol, auxmol, occ, vir, device="cuda", home="vram",
                           out_dtype=np.float32)
    got = b.to_numpy()
    b.close()
    assert got.dtype == np.float32 and info.fit_mode == "streamed"
    # accumulated in float64, rounded once at the end
    np.testing.assert_allclose(got, ref.astype(np.float32), rtol=0, atol=2e-7)
