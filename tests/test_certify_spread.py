"""lagrangian/certify_spread.py (Frank-Wolfe bound at the fully spread point w = t 1) against dense fp64
brute force on the synthetic problem of test_select_velocity.py (CPU, no MPI, pressure-only setups).

The strips of Kt^-1 = (I + t s C)^-1 are fed through the same per-strip / reduction functions main() uses;
values are checked against the precision-weighted objective f(w) of test_certificates.py, gradients
against its finite differences, and the bounds against the enumerated optimum over k-subsets.
"""
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "lagrangian"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import certify_spread as cs  # noqa: E402
import test_certificates as tc  # noqa: E402
import test_select_velocity as tsv  # noqa: E402

K_BUDGET = 3


def spread(sy, t):
    """Run the certify_spread reductions on the dense synthetic problem, strip by strip."""
    n, nt, s = tsv.N, sy.nt, sy.s
    Kinv = np.linalg.inv(np.eye(n * nt) + t * s * sy.C)
    B = torch.from_numpy(sy.B.copy())
    BtZ = torch.zeros((B.shape[1], B.shape[1]), dtype=torch.float64)
    Z, gD = {}, {}
    for b in reversed(range(n)):  # order must not matter
        strip = torch.from_numpy(np.ascontiguousarray(Kinv[b * nt:(b + 1) * nt]))
        Z[b], gD[b] = cs.strip_terms(strip, b, B, nt, t, BtZ)
    fA, fD, gA, gQ = cs.goal_terms(BtZ, torch.from_numpy(sy.Gq.copy()), Z, t, s)
    G = {"doptimal": np.array([gD[b] for b in range(n)]), "aqoi": np.array([gA[b] for b in range(n)]),
         "qoi": np.array([gQ[b] for b in range(n)])}
    return fA, fD, G


@pytest.fixture(scope="module")
def cases():
    return {name: tsv.Synth(nt, rg) for name, (nt, rg) in tsv.VARIANTS.items()}


@pytest.mark.parametrize("variant", list(tsv.VARIANTS))
def test_values_and_gradients_match_brute_force(cases, variant):
    sy = cases[variant]
    t = K_BUDGET / tsv.N
    fA, fD, G = spread(sy, t)
    w = np.full(tsv.N, t)
    assert tc.rel(fA, tc.f_weighted(sy, "aqoi", "none", w)) < 1e-10
    assert tc.rel(fD, tc.f_weighted(sy, "qoi", "none", w)) < 1e-10
    for obj in ("doptimal", "aqoi", "qoi"):
        fd = np.array([tc.fd_grad(sy, obj, "none", w, i) for i in range(tsv.N)])
        np.testing.assert_allclose(G[obj], fd, rtol=1e-5, atol=1e-8 * np.abs(fd).max(), err_msg=obj)


@pytest.mark.parametrize("variant", list(tsv.VARIANTS))
def test_bounds_dominate_optimum_and_schema(cases, variant):
    sy = cases[variant]
    t = K_BUDGET / tsv.N
    fA, fD, G = spread(sy, t)
    res = cs.spread_bounds(G, fA, fD, t, K_BUDGET)
    assert set(res) == {"aqoi", "qoi", "doptimal", "grads"}
    assert set(res["aqoi"]) == set(res["qoi"]) == {"f_w", "FW_bound", "grad_min", "grad_max"}
    assert set(res["doptimal"]) == {"grad_min", "grad_max", "topk_minus_mean"}
    for obj in ("aqoi", "qoi"):
        opt = tc.opt_k(sy, obj, "none", K_BUDGET)
        # concave relaxation: the Frank-Wolfe value bounds the relaxed, hence the combinatorial, optimum
        assert res[obj]["FW_bound"] >= opt * (1 - 1e-12), obj
    # D: the bound is f(w) + topk_minus_mean; f(w) = log det (I + t s C) from brute force
    fDopt = tc.f_weighted(sy, "doptimal", "none", np.full(tsv.N, t))
    assert fDopt + res["doptimal"]["topk_minus_mean"] >= tc.opt_k(sy, "doptimal", "none", K_BUDGET) * (1 - 1e-12)


def test_rejects_t_inconsistent_with_budget(cases):
    sy = cases["eul_full"]
    fA, fD, G = spread(sy, 0.25)
    with pytest.raises(SystemExit):
        cs.spread_bounds(G, fA, fD, 0.25, K_BUDGET + 1)


def test_certificate_tags_refuse_noise_ratio_designs():
    """A design selected with alpha != 1 is named ..._VP_vnr<alpha> by oed_run.py.  Without the ratio (the
    scripts that build the paired problem with noise_ratio = 1.0, or certify_designs.py without
    --vel-noise-ratio) its tag is refused rather than certified silently under alpha = 1; with
    --vel-noise-ratio <alpha> (files(tag, alpha)) it is accepted and certified at that ratio."""
    assert cs.files("lag_nt256_VP")[4] is True and cs.files("eul_nt420")[4] is False
    for tag in ("lag_nt420_VP_vnr0.0154", "eul_nt256_VP_vnr2"):
        with pytest.raises(ValueError):
            cs.files(tag)
    assert cs.files("lag_nt420_VP_vnr0.0154", 0.0154)[4] is True
    assert cs.files("eul_nt256_VP_vnr2", 2.0)[3] is False
    assert cs.files("lag_nt420_VP_vnr0.0154", 0.0154)[0] == cs.files("lag_nt420_VP")[0]
    for tag, a in (("lag_nt420_VP_vnr0.0154", 0.02), ("lag_nt420_vnr0.0154", 0.0154), ("lag_nt420_VP_vnrx", 1.0)):
        with pytest.raises(ValueError):
            cs.files(tag, a)
