"""Tensor contraction planner / TTGT executor versus numpy.einsum."""
from __future__ import annotations

import numpy as np
import pytest

from hyperqc.kernels import contractions as ctr

CASES = [
    ("ij,jk->ik", [(5, 6), (6, 7)]),
    ("ijab,abkl->ijkl", [(3, 4, 5, 6), (5, 6, 2, 3)]),
    ("iajb,jb->ia", [(3, 5, 4, 6), (4, 6)]),
    ("ijab,klab->ijkl", [(3, 3, 4, 5), (2, 4, 4, 5)]),
    ("pi,pq,qj->ij", [(6, 3), (6, 6), (6, 4)]),
    ("ijkl,ka,lb->ijab", [(3, 3, 4, 4), (4, 5), (4, 6)]),
    ("Pia,Pjb->iajb", [(7, 3, 4), (7, 2, 5)]),
    ("ij,ij->", [(4, 5), (4, 5)]),
    ("ii->i", [(5, 5)]),
    ("ij->ji", [(4, 5)]),
    ("ijk->", [(2, 3, 4)]),
    ("ij,jk", [(3, 4), (4, 5)]),                     # implicit output
    ("ab,bc,cd,de->ae", [(3, 4), (4, 5), (5, 6), (6, 2)]),
    ("i,j->ij", [(4,), (5,)]),                       # outer product
    ("ijx,ix->ij", [(3, 4, 5), (3, 5)]),             # batch index (einsum fallback)
    ("...ij,...jk->...ik", [(2, 3, 4), (2, 4, 5)]),  # ellipsis + batch
    ("ijab,jb->ia", [(3, 4, 5, 6), (4, 6)]),
    ("a,ab,b->", [(4,), (4, 5), (5,)]),
]


@pytest.mark.parametrize("expr,shapes", CASES)
def test_contract_matches_numpy(expr, shapes, rng):
    ops = [rng.standard_normal(s) for s in shapes]
    ref = np.einsum(expr, *ops)
    got = ctr.contract(np, expr, *ops)
    assert np.shape(got) == np.shape(ref)
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)


def test_complex_and_mixed_dtype(rng):
    a = rng.standard_normal((4, 5)) + 1j * rng.standard_normal((4, 5))
    b = rng.standard_normal((5, 3))
    np.testing.assert_allclose(ctr.contract(np, "ij,jk->ik", a, b), a @ b, rtol=1e-13)


def test_parse_errors():
    with pytest.raises(ValueError):
        ctr.parse_subscripts("ij,jk->il", [(2, 3), (3, 4)])   # unknown output index
    with pytest.raises(ValueError):
        ctr.parse_subscripts("ij,jk->ik", [(2, 3), (4, 4)])   # size mismatch
    with pytest.raises(ValueError):
        ctr.parse_subscripts("ij,jk->ik", [(2, 3)])           # operand count


def test_planner_prefers_cheap_order():
    # (ab)(bc)(cd) with a tiny middle dimension: contracting through the
    # small index first is far cheaper than forming the big outer pair
    sizes = {"a": 100, "b": 2, "c": 100, "d": 2}
    plan = ctr.plan_path(["ab", "bc", "cd"], "ad", sizes)
    naive = ctr.flop_count("ab", "bc", sizes) + ctr.flop_count("ac", "cd", sizes)
    assert plan.flops <= naive
    assert len(plan.steps) == 2


def test_planner_matches_opt_einsum_cost(rng):
    oe = pytest.importorskip("opt_einsum")
    expr = "ijab,klab,kc,ld->ijcd"
    shapes = [(4, 4, 9, 9), (4, 4, 9, 9), (4, 7), (4, 7)]
    inputs, out, sizes = ctr.parse_subscripts(expr, shapes)
    plan = ctr.plan_path(inputs, out, sizes)
    _, info = oe.contract_path(expr, *[np.empty(s) for s in shapes], optimize="optimal")
    # same optimum up to the FLOP-count convention (opt_einsum counts
    # multiplications; we count multiply+add = factor 2)
    assert plan.flops <= 2.0 * float(info.opt_cost) * 1.0001


def test_pair_spec_gemm_view(rng):
    a = rng.standard_normal((3, 4, 5, 6))
    b = rng.standard_normal((6, 5, 2))
    inputs, out, sizes = ctr.parse_subscripts("ijab,bak->kij", [a.shape, b.shape])
    spec = ctr.pair_spec(inputs[0], inputs[1], out, sizes)
    assert spec.simple
    assert spec.gemm_dims() == (12, 30, 2)
    am = ctr.as_matrix_a(np, a, spec)
    bm = ctr.as_matrix_b(np, b, spec)
    got = ctr.matrix_to_output(np, am @ bm, spec)
    np.testing.assert_allclose(got, np.einsum("ijab,bak->kij", a, b), rtol=1e-12)


@pytest.mark.gpu
@pytest.mark.parametrize("expr,shapes", CASES)
def test_contract_on_gpu(expr, shapes, rng, cp):
    from hyperqc.backends import get_cuda_backend

    be = get_cuda_backend()
    ops = [rng.standard_normal(s) for s in shapes]
    ref = np.einsum(expr, *ops)
    got = cp.asnumpy(be.einsum(expr, *ops))
    np.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-11)
