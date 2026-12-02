"""certificates.py and the relaxation gradients of select_velocity.GreedyState against dense fp64 brute force
on the small structured problem of test_select_velocity.py (CPU).

Brute force: the precision-weighted objective f(w) (sensor i's pressure and velocity rows scaled by
sqrt(w_i), i.e. noise covariance I / w_i) from the stacked dense observation operator, finite differences
for its gradient, and the optimum over all k-subsets by enumeration.  Every bound must be >= that optimum.
"""
import itertools
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import certificates as cert  # noqa: E402
import select_velocity as sv  # noqa: E402
import test_select_velocity as tsv  # noqa: E402

OBJECTIVES = ("doptimal", "qoi", "aqoi", "aoptimal")
VELOCITY = ("none", "paired")
N = tsv.N
K_BUDGET = 3


@pytest.fixture(scope="module")
def synth():
    return {name: tsv.Synth(nt, rg) for name, (nt, rg) in tsv.VARIANTS.items()}


def rows_of(sy, velocity, w):
    """Stacked observation operator of the sensors with w > 0, rows scaled by sqrt(w_i)."""
    nt = sy.nt
    blocks = []
    for i in np.nonzero(np.asarray(w) > 0)[0]:
        r = slice(i * nt, (i + 1) * nt)
        F = sy.Fp[r] if velocity == "none" else np.concatenate([sy.Fp[r], sy.Fv[r]])
        blocks.append(np.sqrt(w[i]) * F)
    return np.concatenate(blocks) if blocks else np.zeros((0, sy.Fp.shape[1]))


def f_weighted(sy, objective, velocity, w):
    """Objective of the precision-weighted design w (w = indicator: the ordinary objective)."""
    F = rows_of(sy, velocity, np.asarray(w, dtype=float))
    if F.shape[0] == 0:
        return 0.0
    s = sy.s
    K = np.eye(F.shape[0]) + s * F @ sy.G1 @ F.T
    if objective == "doptimal":
        return np.linalg.slogdet(K)[1]
    if objective == "aoptimal":
        return np.trace(np.linalg.solve(K, F @ sy.G2 @ F.T))
    Bw = F @ sy.G1 @ sy.Fq.T
    red = Bw.T @ np.linalg.solve(K, Bw)
    if objective == "aqoi":
        return np.trace(red)
    return np.linalg.slogdet(sy.Gq)[1] - np.linalg.slogdet(sy.Gq - s * red)[1]


def fd_grad(sy, objective, velocity, w, i, h=1e-4, central=None):
    """d f / d w_i by Richardson-extrapolated finite differences (one-sided at w_i = 0)."""
    w = np.asarray(w, dtype=float)
    central = w[i] > 0 if central is None else central

    def d(hh):
        e = np.zeros_like(w)
        e[i] = hh
        if central:
            return (f_weighted(sy, objective, velocity, w + e) - f_weighted(sy, objective, velocity, w - e)) / (2 * hh)
        return (f_weighted(sy, objective, velocity, w + e) - f_weighted(sy, objective, velocity, w)) / hh

    # Richardson: one-sided error O(h) -> 2 d(h/2) - d(h); central error O(h^2) -> (4 d(h/2) - d(h)) / 3
    return (4.0 * d(h / 2) - d(h)) / 3.0 if central else 2.0 * d(h / 2) - d(h)


def opt_k(sy, objective, velocity, k):
    return max(sy.brute(list(S), objective, velocity) for S in itertools.combinations(range(N), k))


def rel(a, b):
    return abs(a - b) / max(abs(b), 1e-12)


def make_state(sy, objective, velocity, S):
    st = sv.GreedyState(sy.problem(), objective, velocity, torch.float64)
    for c in S:
        st.append(c)
    return st


# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("variant", list(tsv.VARIANTS))
@pytest.mark.parametrize("velocity", VELOCITY)
@pytest.mark.parametrize("objective", OBJECTIVES)
def test_weighted_brute_matches_indicator(synth, variant, velocity, objective):
    sy = synth[variant]
    S = [9, 2, 7]
    w = np.zeros(N)
    w[S] = 1.0
    assert rel(f_weighted(sy, objective, velocity, w), sy.brute(S, objective, velocity)) < 1e-10


@pytest.mark.parametrize("variant", list(tsv.VARIANTS))
@pytest.mark.parametrize("velocity", VELOCITY)
@pytest.mark.parametrize("objective", OBJECTIVES)
def test_candidate_gradient(synth, variant, velocity, objective):
    """last_grad of score(c) = d f / d w_c at w = 1_S, w_c = 0; the gain does not change with want_grad."""
    sy = synth[variant]
    for S in ([], [4], [9, 2, 7]):
        st = make_state(sy, objective, velocity, S)
        w = np.zeros(N)
        w[S] = 1.0
        for c in (1, 6, 10):
            v0 = st.score(c)
            st.want_grad = True
            v1 = st.score(c)
            st.want_grad = False
            assert v0 == v1
            ref = fd_grad(sy, objective, velocity, w, c, h=1e-5)
            assert rel(st.last_grad, ref) < 1e-5, (S, c, st.last_grad, ref)
            # concavity along e_c: the gain never exceeds the gradient
            assert v1 - st.value <= st.last_grad * (1 + 1e-9) + 1e-12


@pytest.mark.parametrize("variant", ["eul_trunc", "lag_trunc"])
@pytest.mark.parametrize("objective", OBJECTIVES)
def test_selected_gradients(synth, variant, objective):
    sy = synth[variant]
    S = [9, 2, 7, 0]
    st = make_state(sy, objective, "none", S)
    got = cert.selected_gradients(st, list(range(len(S))))
    w = np.zeros(N)
    w[S] = 1.0
    for j, c in enumerate(S):
        ref = fd_grad(sy, objective, "none", w, c, h=1e-4, central=True)
        assert rel(got[j], ref) < 1e-6, (objective, c, got[j], ref)


@pytest.mark.parametrize("objective", OBJECTIVES)
@pytest.mark.parametrize("velocity", VELOCITY)
def test_trace_kinv_m_panels(synth, objective, velocity):
    sy = synth["lag_trunc"]
    st = make_state(sy, "aoptimal", velocity, [3, 8, 1])
    n = 3 * sy.nt
    panels = [(c0, min(n, c0 + 4)) for c0 in range(0, n, 4)]
    tr = cert.trace_kinv_m(st, panels[0::2]) + cert.trace_kinv_m(st, panels[1::2])
    g2 = sy.nt * float(st.G2.diagonal().sum()) if velocity == "paired" else 0.0
    assert rel(g2 + tr, st.value) < 1e-12


@pytest.mark.parametrize("variant", list(tsv.VARIANTS))
@pytest.mark.parametrize("velocity", VELOCITY)
@pytest.mark.parametrize("objective", OBJECTIVES)
def test_bounds_dominate_brute_force_optimum(synth, variant, velocity, objective):
    """Every rigorous bound >= OPT_k; the marginal (submodular) bound only for D, where it is rigorous."""
    sy = synth[variant]
    k = K_BUDGET
    opt = opt_k(sy, objective, velocity, k)
    S_greedy, _ = sv.greedy(sv.GreedyState(sy.problem(), objective, velocity, torch.float64), k)
    for size in range(k + 1):
        S = S_greedy[:size]
        st = make_state(sy, objective, velocity, S)
        f_S = st.value
        res = cert.scan_candidates(st, [c for c in range(N) if c not in S])
        gains = np.array([g for _, g, _ in res])
        grads = np.array([d for _, _, d in res])
        assert np.all(np.isfinite(gains)) and np.all(grads >= -1e-12)
        assert cert.frank_wolfe_bound_unsel(f_S, grads, k) >= opt * (1 - 1e-12)
        if velocity == "none" and size:
            sel = cert.selected_gradients(st, list(range(size)))
            gall = np.zeros(N)
            for c, _, d in res:
                gall[c] = d
            for j, c in enumerate(S):
                gall[c] = sel[j]
            w = np.zeros(N)
            w[S] = 1.0
            fw = cert.frank_wolfe_bound(f_S, gall, w, k)
            assert opt * (1 - 1e-12) <= fw <= cert.frank_wolfe_bound_unsel(f_S, grads, k) * (1 + 1e-12)
        if objective == "doptimal":
            assert cert.submodular_bound(f_S, gains, k) >= opt * (1 - 1e-12)


@pytest.mark.parametrize("variant", list(tsv.VARIANTS))
@pytest.mark.parametrize("velocity", VELOCITY)
def test_doptimal_diminishing_returns(synth, variant, velocity):
    """D (with or without the velocity channel) is submodular: no violation along random chains."""
    sy = synth[variant]
    rng = np.random.default_rng(3)
    for _ in range(3):
        order = rng.permutation(N)[:6].tolist()
        G = np.full((6, N), np.nan)
        for j in range(6):
            st = make_state(sy, "doptimal", velocity, order[:j])
            for c, g, _ in cert.scan_candidates(st, [c for c in range(N) if c not in order[:j]]):
                G[j, c] = g
        assert cert.submodularity_violations(G, rtol=1e-9)["violations"] == 0


def test_goal_objectives_are_not_submodular(synth):
    """The diagnostic finds violations for the goal / A objectives on this problem (documents the claim)."""
    sy = synth["lag_trunc"]
    found = {}
    for objective in ("qoi", "aqoi", "aoptimal"):
        n_viol = 0
        for velocity in VELOCITY:
            rng = np.random.default_rng(0)
            for _ in range(4):
                order = rng.permutation(N)[:6].tolist()
                G = np.full((6, N), np.nan)
                for j in range(6):
                    st = make_state(sy, objective, velocity, order[:j])
                    for c, g, _ in cert.scan_candidates(st, [c for c in range(N) if c not in order[:j]]):
                        G[j, c] = g
                n_viol += cert.submodularity_violations(G, rtol=1e-9)["violations"]
        found[objective] = n_viol
    assert all(v > 0 for v in found.values()), found


def oracle_for(sy, velocity):
    nt = sy.nt
    B = []
    for i in range(N):
        r = slice(i * nt, (i + 1) * nt)
        F = sy.Fp[r] if velocity == "none" else np.concatenate([sy.Fp[r], sy.Fv[r]])
        B.append(F @ sy.G1 @ sy.Fq.T)
    return cert.oracle_from_B(np.stack(B), sy.Gq, sy.s)


@pytest.mark.parametrize("variant", list(tsv.VARIANTS))
@pytest.mark.parametrize("velocity", VELOCITY)
def test_oracle_dominates_goal_objectives(synth, variant, velocity):
    sy = synth[variant]
    orc = oracle_for(sy, velocity)
    rng = np.random.default_rng(5)
    for size in (1, 3, 5):
        S = rng.permutation(N)[:size].tolist()
        w = np.zeros(N)
        w[S] = 1.0
        gD, gA, _ = orc.values(orc.H(w))
        assert gD >= sy.brute(S, "qoi", velocity) * (1 - 1e-10)
        assert gA >= sy.brute(S, "aqoi", velocity) * (1 - 1e-10)
        assert gA <= orc.trgq / sy.s * (1 + 1e-12)
    # bounds on the optimum
    k = K_BUDGET
    optD, optA = opt_k(sy, "qoi", velocity, k), opt_k(sy, "aqoi", velocity, k)
    S, rows = orc.greedy_D(k)
    assert min(r["U"] for r in rows) >= optD * (1 - 1e-12)
    fwA = orc.frank_wolfe(k, "A", iters=15)
    fwD = orc.frank_wolfe(k, "D", iters=15)
    assert fwA["best_bound"] >= optA * (1 - 1e-12)
    assert fwD["best_bound"] >= optD * (1 - 1e-12)
    # oracle gradients against finite differences
    w = np.full(N, 0.3)
    _, _, L = orc.values(orc.H(w))
    dD, dA = orc.gradients(L)
    for i in (0, 5):
        e = np.zeros(N)
        e[i] = 1e-6
        p = orc.values(orc.H(w + e))
        m = orc.values(orc.H(w - e))
        assert rel(dD[i], (p[0] - m[0]) / 2e-6) < 1e-5 and rel(dA[i], (p[1] - m[1]) / 2e-6) < 1e-5


def test_topk_and_bounds_helpers():
    assert cert.topk_sum([3, 1, 2], 2) == 5 and cert.topk_sum([1, 2], 5) == 3
    with pytest.raises(ValueError):
        cert.topk_sum([1, np.nan], 1)
    # linear f: FW bound is exact
    g = np.array([3.0, 1.0, 2.0, 0.5])
    w = np.array([0.0, 1.0, 0.0, 1.0])
    assert cert.frank_wolfe_bound(g @ w, g, w, 2) == 5.0
    G = np.array([[1.0, 2.0, np.nan], [0.5, 3.0, 1.0]])
    v = cert.submodularity_violations(G)
    assert v["violations"] == 1 and v["max_ratio"] == 1.5


def test_frank_wolfe_bound_rejects_infeasible_point():
    g = np.ones(4)
    with pytest.raises(ValueError):
        cert.frank_wolfe_bound(1.0, g, np.ones(4), 2)  # sum w = 4 > k = 2
    with pytest.raises(ValueError):
        cert.frank_wolfe_bound(1.0, g, np.array([1.5, 0, 0, 0]), 2)


@pytest.mark.parametrize("variant", ["eul_trunc", "lag_trunc"])
@pytest.mark.parametrize("velocity", VELOCITY)
@pytest.mark.parametrize("objective", OBJECTIVES)
def test_equal_weight_point_is_rescaled_objective(synth, variant, velocity, objective):
    """f(t 1_T) of the relaxation = the objective of T at prior scale t s (x t for the A objectives), which
    certify_relax_lower.py uses to evaluate cheap feasible points of P_k."""
    sys.path.insert(0, os.path.join(ROOT, "lagrangian"))
    from certify_relax_lower import relaxed_value

    sy = synth[variant]
    T, t = [9, 2, 7, 0, 5], 0.6
    w = np.zeros(N)
    w[T] = t
    s0 = sy.s
    try:
        sy.s = t * s0
        st = make_state(sy, objective, velocity, T)
        v = st.value
    finally:
        sy.s = s0
    assert rel(relaxed_value(objective, v, t), f_weighted(sy, objective, velocity, w)) < 1e-9
