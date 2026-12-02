"""Displacement A objectives (adisp: final displacement, ahist: displacement history) against dense
fp64 brute force on the synthetic problem of test_select_velocity.py (lagrangian/DISP_GOAL.md).

Brute force uses the parameter-space operators themselves: D^* m = sum_tau m(., tau) and
(C m)(t'') = sum_{tau <= t''} m(., tau) over all NTQ parameter steps, the dense stacked observation
operator [F_S; V_S], the prior s (I (x) Gamma) and the posterior covariance; it never uses the lag
structure, the time-weight algebra of select_velocity.TimeWeight or the M-derivation formulas of
lagrangian/build_m_weighted.py, which are what is being tested.
"""
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "lagrangian"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import select_velocity as sv  # noqa: E402
import build_m_weighted as bmw  # noqa: E402
import build_m_inputs as bmi  # noqa: E402
import test_select_velocity as tsv  # noqa: E402

NEW = ("adisp", "ahist")
VELOCITY = ("none", "paired")
NTQ, NX, N = tsv.NTQ, tsv.NX, tsv.N


def time_operator(kind, np_steps=NTQ):
    """Rows: output times; columns: parameter steps tau < np_steps."""
    if kind == "ones":
        return np.ones((1, np_steps))  # D^*
    if kind == "hist":
        return np.tril(np.ones((np_steps, np_steps)))  # C
    return np.eye(np_steps)


def full_weight(kind, np_steps=NTQ):
    C = time_operator(kind, np_steps)
    return C.T @ C


class Synth(tsv.Synth):
    def m_weighted(self, objective):
        kind = sv.STDA_WEIGHT[objective]
        return self.Fp @ np.kron(full_weight(kind), self.gam @ self.gam) @ self.Fp.T

    def problem(self, dtype=np.float64, noise_ratio=1.0, objective="aoptimal"):
        p = super().problem(dtype, noise_ratio)
        p.M = torch.as_tensor(self.m_weighted(objective).astype(dtype))
        return p

    def stacked(self, S, velocity):
        nt = self.nt
        rows = np.concatenate([np.arange(i * nt, (i + 1) * nt) for i in S])
        return self.Fp[rows] if velocity == "none" else np.concatenate([self.Fp[rows], self.Fv[rows]])

    def brute_w(self, S, objective, velocity, alpha=1.0):
        """tr(K^-1 F (I (x) Gamma) T^* T (I (x) Gamma) F^*) with T = D^* / C / I in time (x) I in space."""
        if not len(S):
            return 0.0
        Fall = self.stacked(S, velocity)
        nv = Fall.shape[0] // 2 if velocity == "paired" else 0
        noise = np.concatenate([np.ones(Fall.shape[0] - nv), np.full(nv, float(alpha))])
        K = np.diag(noise) + self.s * Fall @ self.G1 @ Fall.T
        T = np.kron(time_operator(sv.STDA_WEIGHT[objective]), np.eye(NX))
        V = Fall @ self.G1 @ T.T
        return np.trace(np.linalg.solve(K, V @ V.T))

    def posterior_trace(self, S, objective, velocity):
        """tr(T Gamma_post T^*) for prior s (I (x) Gamma) and unit noise."""
        T = np.kron(time_operator(sv.STDA_WEIGHT[objective]), np.eye(NX))
        prior = self.s * self.G1
        if not len(S):
            return np.trace(T @ prior @ T.T)
        Fall = self.stacked(S, velocity)
        H = Fall.T @ Fall + np.linalg.inv(prior)
        return np.trace(T @ np.linalg.inv(H) @ T.T)

    def brute_greedy_w(self, objective, velocity, budget):
        S, vals = [], []
        while len(S) < budget:
            v, mc = max((self.brute_w(S + [c], objective, velocity), -c) for c in range(N) if c not in S)
            S.append(-mc)
            vals.append(v)
        return S, vals


@pytest.fixture(scope="module")
def synth():
    return {name: Synth(nt, rg) for name, (nt, rg) in tsv.VARIANTS.items()}


rel = tsv.rel


def state(sy, objective, velocity, dtype=torch.float64, np_dtype=np.float64, **kw):
    return sv.GreedyState(sy.problem(np_dtype, objective=objective, **{k: v for k, v in kw.items() if k == "noise_ratio"}),
                          objective, velocity, dtype, param_steps=NTQ)


# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ("identity", "ones", "hist"))
def test_time_weight_algebra(kind):
    """pair = sum_m T(x_m) W T(y_m)^T and tw = T(y) W against explicit Toeplitz products."""
    rng = np.random.default_rng(3)
    nt, npar = 6, 9
    tw = sv.TimeWeight(kind, nt, npar)
    W = full_weight(kind, npar)[:nt, :nt]
    assert np.allclose(tw.W.numpy(), W) and abs(tw.trace - np.trace(W)) < 1e-12
    X, Y = rng.standard_normal((4, 3, nt)), rng.standard_normal((4, 3, nt))
    T = lambda x: sv.toeplitz(torch.as_tensor(x), nt, nt).numpy()
    ref = np.stack([sum(T(X[b, m]) @ W @ T(Y[b, m]).T for m in range(3)) for b in range(4)])
    assert np.allclose(tw.pair(torch.as_tensor(X), torch.as_tensor(Y)).numpy(), ref, rtol=1e-12, atol=1e-12)
    # broadcast over the batch, as in the per-candidate cross blocks
    ref1 = np.stack([sum(T(X[b, m]) @ W @ T(Y[0, m]).T for m in range(3)) for b in range(4)])
    assert np.allclose(tw.pair(torch.as_tensor(X), torch.as_tensor(Y[:1])).numpy(), ref1, rtol=1e-12, atol=1e-12)
    sym = tw.sym_pair(torch.as_tensor(X[0]), torch.as_tensor(Y[0])).numpy()
    assert np.allclose(sym, ref[0] + ref[0].T, rtol=1e-12, atol=1e-12)
    y = rng.standard_normal((5, nt))
    assert np.allclose(tw.tw(torch.as_tensor(y)).numpy(), np.stack([T(v) @ W for v in y]), rtol=1e-12, atol=1e-12)


def test_hist_weight_needs_param_steps():
    with pytest.raises(ValueError):
        sv.TimeWeight("hist", 6, None)
    with pytest.raises(ValueError):
        sv.TimeWeight("hist", 6, 5)


@pytest.mark.parametrize("variant", list(tsv.VARIANTS))
@pytest.mark.parametrize("velocity", VELOCITY)
@pytest.mark.parametrize("objective", NEW)
def test_objective_and_meaning(synth, variant, velocity, objective):
    """Objective of arbitrary sets and candidate scores equal brute force to 1e-9, and s^2 f is the
    reduction of the posterior trace of the displacement (history)."""
    sy = synth[variant]
    for S in ([4], [9, 2, 7], [0, 11, 5, 3, 8]):
        st = state(sy, objective, velocity)
        for j, c in enumerate(S):
            assert rel(st.score(c), sy.brute_w(S[: j + 1], objective, velocity)) < 1e-9
            st.append(c)
            assert rel(st.value, sy.brute_w(S[: j + 1], objective, velocity)) < 1e-9
        for c in (1, 6, 10):
            assert rel(st.score(c), sy.brute_w(S + [c], objective, velocity)) < 1e-9
        red = sy.posterior_trace([], objective, velocity) - sy.posterior_trace(S, objective, velocity)
        assert rel(sy.s ** 2 * st.value, red) < 1e-8


@pytest.mark.parametrize("variant", list(tsv.VARIANTS))
@pytest.mark.parametrize("velocity", VELOCITY)
@pytest.mark.parametrize("objective", NEW)
def test_greedy_matches_brute_force(synth, variant, velocity, objective):
    sy = synth[variant]
    S, vals = sv.greedy(state(sy, objective, velocity), 5)
    S_ref, vals_ref = sy.brute_greedy_w(objective, velocity, 5)
    assert S == S_ref
    assert max(rel(v, r) for v, r in zip(vals, vals_ref)) < 1e-9


@pytest.mark.parametrize("velocity", VELOCITY)
@pytest.mark.parametrize("objective", NEW)
def test_restart_kt_host_and_single_precision(synth, velocity, objective):
    sy = synth["lag_trunc"]
    S, vals = sv.greedy(state(sy, objective, velocity), 6)
    st = state(sy, objective, velocity)
    for c in S[:3]:
        st.append(c, refresh=False)
    st.refresh()
    assert rel(st.value, vals[2]) < 1e-10
    S2, vals2 = sv.greedy(st, 6)
    assert S2 == S and max(rel(v, r) for v, r in zip(vals2, vals[3:])) < 1e-10
    if velocity == "paired":  # Kt in host memory (the mode used for 420-step paired runs)
        st = sv.GreedyState(sy.problem(objective=objective), objective, velocity, torch.float64, param_steps=NTQ,
                            kt_host=True)
        S3, vals3 = sv.greedy(st, 6)
        assert S3 == S and max(rel(v, r) for v, r in zip(vals3, vals)) < 1e-10
    S4, vals4 = sv.greedy(state(sy, objective, velocity, torch.float32, np.float32), 4)
    assert S4 == S[:4] and max(rel(v, r) for v, r in zip(vals4, vals[:4])) < 2e-4


@pytest.mark.parametrize("objective", NEW)
def test_velocity_noise_ratio(synth, objective):
    sy = synth["eul_trunc"]
    alpha = 0.05
    st = sv.GreedyState(sy.problem(objective=objective, noise_ratio=alpha), objective, "paired", torch.float64,
                        param_steps=NTQ)
    for c in (3, 8, 1):
        st.append(c)
    assert rel(st.value, sy.brute_w([3, 8, 1], objective, "paired", alpha)) < 1e-9


def test_adisp_is_not_aoptimal(synth):
    """Sanity: the three weights give different objectives."""
    sy = synth["eul_full"]
    vals = {o: state(sy, o, "none") for o in ("aoptimal", "adisp", "ahist")}
    for o, st in vals.items():
        st.append(0)
    assert len({round(st.value, 12) for st in vals.values()}) == 3


# ---------------------------------------------------------------------------------------------
# The M derivation (build_m_weighted.py) from the standard-A M and the Lagrangian correction
# ---------------------------------------------------------------------------------------------
def blocks(X, nt):
    n = X.shape[0] // nt
    return X.reshape(n, nt, n, nt).transpose(0, 2, 1, 3)  # [i, j, t, t']


@pytest.mark.parametrize("variant", list(tsv.VARIANTS))
def test_m_derivation(synth, variant):
    """From the Eulerian full-window M (+ a2, gamma2 for Lagrangian pressure) to M^disp, M^hist of the
    variant's window and pressure type: the path the production files take."""
    sy = synth[variant]
    nt, rg = sy.nt, sy.rg
    base = synth["eul_full"]  # Eulerian, all NTQ steps observed: the analogue of M_eul_nt420_2d.h5
    ME = blocks(base.M, NTQ)
    for i in range(N):
        X = ME[i] - (bmi.lagrangian_correction(base.a2, base.gamma2, i, NTQ, rg).transpose(1, 0, 2) if rg else 0.0)
        Q = bmw.disp_from_m(X)
        H = bmw.hist_from_disp(Q, NTQ)
        refQ = blocks(sy.m_weighted("adisp"), nt)[i]
        refH = blocks(sy.m_weighted("ahist"), nt)[i]
        scale_q, scale_h = np.abs(refQ).max(), np.abs(refH).max()
        assert np.abs(Q[:, :nt, :nt] - refQ).max() < 1e-12 * scale_q
        assert np.abs(H[:, :nt, :nt] - refH).max() < 1e-12 * scale_h
        assert np.abs(blocks(sy.M, nt)[i] - X[:, :nt, :nt]).max() < 1e-12 * np.abs(X).max()  # standard A as well


def test_disp_from_raw_and_diag_cumsum():
    """disp_from_m(diag_cumsum(R)) is the 2-D cumulative sum of the raw lag Gram R."""
    rng = np.random.default_rng(5)
    R = rng.standard_normal((3, 7, 7))
    M = bmw.diag_cumsum_np(R)
    assert np.allclose(bmw.disp_from_m(M), bmw.disp_from_raw(R), rtol=1e-13, atol=1e-12)
    ref = np.zeros((3, 7, 7))  # sum over the rectangle, by definition
    for t in range(7):
        for tp in range(7):
            ref[:, t, tp] = R[:, : t + 1, : tp + 1].sum(axis=(1, 2))
    assert np.allclose(bmw.disp_from_raw(R), ref)
    # history from its definition with c(t) = cumulative lag sums of two random lag-vector families
    g1, g2 = rng.standard_normal((7, 4)), rng.standard_normal((7, 4))
    c1, c2 = np.cumsum(g1, 0), np.cumsum(g2, 0)
    cpad = lambda c, t: c[t] if t >= 0 else np.zeros(4)
    npar = 10
    Hd = np.array([[sum((c1[t] - cpad(c1, t - u - 1)) @ (c2[tp] - cpad(c2, tp - u - 1)) for u in range(npar))
                    for tp in range(7)] for t in range(7)])
    Q = c1 @ c2.T
    assert np.allclose(bmw.hist_from_disp(Q, npar), Hd, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------------------------
# Command line: M file attribute check, checkpoint
# ---------------------------------------------------------------------------------------------
def test_cli_and_weight_check(synth, tmp_path):
    import h5py

    sy = synth["lag_trunc"]
    tsv.write_files(sy, tmp_path)
    for obj in NEW:
        with h5py.File(tmp_path / f"M_{obj}.h5", "w") as h:
            d = h.create_dataset("M_matrix", data=sy.m_weighted(obj), chunks=(sy.nt, sy.nt))
            d.attrs["time_weight"] = sv.STDA_WEIGHT[obj]
            d.attrs["param_steps"] = NTQ
    for obj in NEW:
        for velocity in VELOCITY:
            S_ref, vals_ref = sy.brute_greedy_w(obj, velocity, 4)
            ck = tmp_path / f"{obj}_{velocity}.txt"
            S, vals = tsv.cli(tmp_path, obj, velocity, 4, ck, sy,
                              extra=["--h5_store_M", str(tmp_path / f"M_{obj}.h5"), "--param_steps", str(NTQ)])
            assert S == S_ref and max(rel(v, r) for v, r in zip(vals, vals_ref)) < 1e-9
    # the standard-A M file (no time_weight attribute) is refused for adisp, and an adisp file for aoptimal
    with pytest.raises(SystemExit):
        tsv.cli(tmp_path, "adisp", "none", 2, tmp_path / "bad.txt", sy)
    with pytest.raises(SystemExit):
        tsv.cli(tmp_path, "aoptimal", "none", 2, tmp_path / "bad2.txt", sy, extra=["--h5_store_M", str(tmp_path / "M_adisp.h5")])
    with pytest.raises(SystemExit):  # ahist file built for another number of parameter steps
        tsv.cli(tmp_path, "ahist", "none", 2, tmp_path / "bad3.txt", sy,
                extra=["--h5_store_M", str(tmp_path / "M_ahist.h5"), "--param_steps", str(NTQ + 1)])


def test_oed_run_target():
    import oed_run

    cfg = {"criterion": "A", "goal_oriented": False, "target": "displacement", "pressure": "lagrangian",
           "obs_window_steps": 256, "velocity": {"paired": True, "noise_ratio": 0.0154}}
    plan = oed_run.resolve(cfg, exists=lambda p: True)
    assert plan["objective"] == "adisp" and plan["name"] == "adisp_lag_nt256_VP_vnr0.0154"
    assert plan["M"].endswith("/M_disp_lag_nt256_2d.h5")
    sel = plan["commands"]["select"]
    assert sel[0] == "select_velocity.py" and sel[sel.index("--objective") + 1] == "adisp"
    assert sel[sel.index("--h5_store_M") + 1] == plan["M"] and "--lagrangian" in sel
    plan = oed_run.resolve(dict(cfg, target="history", velocity={"paired": False}), exists=lambda p: False)
    assert plan["objective"] == "ahist" and plan["M"].endswith("/M_hist_lag_nt256_2d.h5")
    assert any("build_m_weighted.py" in n for n in plan["notes"]) and plan["commands"]["build_m"] is None
    assert oed_run.resolve(dict(cfg, target="parameter"), exists=lambda p: True)["objective"] == "aoptimal"
    with pytest.raises(oed_run.ConfigError):
        oed_run.resolve(dict(cfg, goal_oriented=True), exists=lambda p: True)
    with pytest.raises(oed_run.ConfigError):
        oed_run.resolve(dict(cfg, target="velocity"), exists=lambda p: True)
