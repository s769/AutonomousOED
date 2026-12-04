"""Prior-draw calibration driver for the pressure + velocity designs (frontier/tools/calib_vp_draws.py), CPU, fp64.

* lapack64 (ctypes LAPACK through numpy's OpenBLAS): potrf / potrs / trtrs / trmm on F-ordered views against
  numpy dense algebra.
* fill_caug: the paired C_aug against an entry-by-entry construction from the definitions
  (Cpv[(i,t),(j,t')] = a[i, j, t - t'] for t >= t', Cvv = Gamma (x) I), Lagrangian correction of a included.
* draw_stage / alpha_stage: against a literal numpy transcription of the Perlmutter script
  (check1_calibration/scripts/calib_vp_draws.py: scipy dpotrf / dtrtrs / dpotrs replaced by numpy dense
  algebra with the same factor convention, same random stream), on a small random SPD problem.
"""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "frontier", "tools"))
sys.path.insert(0, os.path.join(ROOT, "lagrangian"))
import lapack64 as lp  # noqa: E402
import calib_vp_draws as cv  # noqa: E402
import lagr_common as lc  # noqa: E402


def spd(n, rng, shift=1.0):
    G = rng.standard_normal((n, n))
    return G @ G.T / n + shift * np.eye(n)


def test_lapack64():
    rng = np.random.default_rng(0)
    n = 57
    A0 = spd(n, rng)
    A = A0.copy()
    assert lp.potrf(A.T) == 0
    U = np.triu(A.T)
    np.testing.assert_allclose(U.T @ U, A0, atol=1e-12)
    b = rng.standard_normal((n, 4))
    x = np.asfortranarray(b)
    assert lp.potrs(A.T, x) == 0
    np.testing.assert_allclose(A0 @ x, b, atol=1e-11)
    x = np.asfortranarray(b)
    assert lp.trtrs(A.T, x, trans=1) == 0
    np.testing.assert_allclose(U.T @ x, b, atol=1e-11)
    x = np.asfortranarray(b)
    lp.trmm_left(A.T, x, trans=1)
    np.testing.assert_allclose(x, U.T @ b, atol=1e-12)
    with pytest.raises(ValueError):
        lp.potrf(np.ascontiguousarray(A0[:, :50]))


def synthetic(rng, ns=7, k=4, nt=5, ntl=9):
    S = rng.permutation(ns)[:k]
    a_full = rng.standard_normal((ns, ns, ntl))
    gamma = spd(ns, rng, 0.5)
    Np = k * nt
    return S, a_full, gamma, Np


@pytest.mark.parametrize("pressure", ["eul", "lag"])
def test_fill_caug(pressure):
    rng = np.random.default_rng(1)
    ns, k, nt = 7, 4, 5
    S, a_full, gamma, Np = synthetic(rng, ns, k, nt)
    Cp = spd(Np, rng)
    a_pv, g_vv = cv.pv_tensors(a_full, gamma, S, pressure)
    A = np.full((2 * Np, 2 * Np), np.nan)
    cv.fill_caug(A, Cp, a_pv, g_vv, nt)
    ref = np.zeros((2 * Np, 2 * Np))
    ref[:Np, :Np] = Cp
    for i in range(k):
        for j in range(k):
            for t in range(nt):
                for tp in range(nt):
                    if t >= tp:
                        v = a_full[S[i], S[j], t - tp]
                        if pressure == "lag":
                            v -= lc.rho_g() * gamma[S[i], S[j]]
                        ref[i * nt + t, Np + j * nt + tp] = v
                        ref[Np + j * nt + tp, i * nt + t] = v
                    if t == tp:
                        ref[Np + i * nt + t, Np + j * nt + tp] = gamma[S[i], S[j]]
    np.testing.assert_array_equal(A, ref)


def perlmutter_reference(C, B, Kq, s, g2, ratio, Np, nd, seed, alphas, d_obs, q_true):
    """numpy transcription of the Perlmutter calib_vp_draws.py core (factor convention A = U^T U)."""
    N = C.shape[0]
    A = s * C + 1e-8 * np.eye(N)
    U = np.linalg.cholesky(A).T
    X = np.linalg.solve(U.T, s * B)
    S22 = s * Kq - X.T @ X
    S22 = 0.5 * (S22 + S22.T)
    ev, V = np.linalg.eigh(S22)
    V = V * np.sign(V[np.abs(V).argmax(0), np.arange(V.shape[1])])[None, :]   # sign convention of the port
    L22 = V * np.sqrt(np.clip(ev, 0, None))
    rng = np.random.default_rng(seed)
    g = np.sqrt(g2)
    W1 = rng.standard_normal((N, nd))
    W2 = rng.standard_normal((Kq.shape[0], nd))
    E = rng.standard_normal((N, nd))
    E[Np:] *= np.sqrt(ratio)
    Dn = g * (U.T @ W1) + g * E
    Qt = g * (X.T @ W1 + L22 @ W2)
    out = {}
    for alpha in alphas:
        K = s * C + np.diag(np.r_[np.ones(Np), alpha * np.ones(N - Np)])
        Q = s * Kq - s * s * (B.T @ np.linalg.solve(K, B))
        Q = 0.5 * (Q + Q.T)
        qvar = np.trace(Q) / (s * np.trace(Kq))
        qm_real = s * (B.T @ np.linalg.solve(K, d_obs))
        sd = np.sqrt(np.clip(np.diag(Q), 0, None) * g2)
        Qm = s * (B.T @ np.linalg.solve(K, Dn))
        R = Qt - Qm
        inside = np.abs(R) <= 1.96 * sd[:, None]
        rel = np.linalg.norm(R, axis=0) / np.linalg.norm(Qt, axis=0)
        rr = q_true - qm_real
        out[alpha] = dict(qvar=qvar, cov95_mean=inside.mean(), cov_d=inside.mean(0),
                          resid=(R ** 2).sum(0).mean() / (np.trace(Q) * g2), rms_rel=np.sqrt((rel ** 2).mean()),
                          real_cov=(np.abs(rr) <= 1.96 * sd).mean(), real_rel=np.linalg.norm(rr) / np.linalg.norm(q_true))
    return Dn, Qt, ev, out


def test_stages_match_perlmutter_transcription():
    rng = np.random.default_rng(2)
    ns, k, nt, nq = 8, 3, 6, 10
    S, a_full, gamma, Np = synthetic(rng, ns, k, nt)
    a_pv, g_vv = cv.pv_tensors(a_full * 0.1, gamma, S, "eul")
    N = 2 * Np
    # a valid joint covariance: C_aug from the fill, then an SPD joint matrix [[C, B], [B^T, Kq]] by construction
    Cp = spd(Np, rng, 3.0)
    C = np.empty((N, N))
    cv.fill_caug(C, Cp, a_pv, g_vv, nt)
    J = spd(N + nq, rng, 0.3)
    J[:N, :N] = C + 2.0 * np.eye(N)   # keep [[C, B],[B^T, Kq]] PD: replace C block by a PD matrix
    C = J[:N, :N].copy()
    B, Kq = J[:N, N:].copy(), J[N:, N:].copy()
    s, g2, ratio, nd, seed = 3.0, 0.7, 0.0154, 13, 11
    d_obs = rng.standard_normal(N)
    q_true = rng.standard_normal(nq)
    Dn_r, Qt_r, ev_r, ref = perlmutter_reference(C, B, Kq, s, g2, ratio, Np, nd, seed, (1.0, ratio), d_obs, q_true)

    def fill(A):
        A[:] = C

    A = np.empty((N, N))
    dr = cv.draw_stage(A, fill, B, Kq, s, g2, ratio, Np, nd, seed, log=lambda *a: None)
    np.testing.assert_allclose(dr["Dn"], Dn_r, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(dr["Qt"], Qt_r, rtol=1e-9, atol=1e-11)
    assert abs(dr["cond_min_eig"] - ev_r[0]) < 1e-9 and abs(dr["cond_max_eig"] - ev_r[-1]) < 1e-9
    for alpha in (1.0, ratio):
        e = cv.alpha_stage(A, fill, B, Kq, s, g2, alpha, Np, dr["Dn"], dr["Qt"], d_obs, q_true, log=lambda *a: None)
        r = ref[alpha]
        assert e["alpha"] == alpha
        assert abs(e["qvar"] - r["qvar"]) < 1e-12
        assert e["draws"]["cov95_mean"] == pytest.approx(r["cov95_mean"], abs=1e-12)
        np.testing.assert_allclose(e["per_draw"]["cov95"], r["cov_d"], atol=1e-12)
        assert e["draws"]["resid_energy_over_trpost"] == pytest.approx(r["resid"], rel=1e-9)
        assert e["draws"]["rms_rel_err"] == pytest.approx(r["rms_rel"], rel=1e-9)
        assert e["real_truth"]["cov95"] == pytest.approx(r["real_cov"], abs=1e-12)
        assert e["real_truth"]["rel_err"] == pytest.approx(r["real_rel"], rel=1e-9)
        assert e["goal_a_value"] == pytest.approx(np.trace(B.T @ np.linalg.solve(s * C + np.diag(
            np.r_[np.ones(Np), alpha * np.ones(N - Np)]), B)), rel=1e-9)


def test_build_b_velocity_rows():
    rng = np.random.default_rng(3)
    nq, nj, ntq, nt = 2, 3, 7, 4
    aq = rng.standard_normal((nq, nj, ntq))
    Bp = rng.standard_normal((nj * nt, nq * ntq))
    B = cv.build_b(Bp, aq, nt)
    np.testing.assert_array_equal(B[:nj * nt], Bp)
    # Perlmutter construction
    lag = np.arange(ntq)[None, :] - np.arange(nt)[:, None]
    for c in range(nj):
        v = np.where(lag >= 0, aq[:, c, :][:, np.clip(lag, 0, ntq - 1)], 0.0)
        np.testing.assert_array_equal(B[nj * nt + c * nt:nj * nt + (c + 1) * nt], v.transpose(1, 0, 2).reshape(nt, -1))


def test_case_table():
    t = cv.case_table()
    assert len([c for c in t.values() if c["group"] != "velonly"]) == 4 + 2 * 2 * 4 * 2
    vo = {n: c for n, c in t.items() if c["group"] == "velonly"}
    assert len(vo) == 3 * 2 * 2 and all(n.startswith("velonly_") and c["velocity_only"] for n, c in vo.items())
    c = vo["velonly_gV_qoi_nt420_a0.0154"]
    assert c["design"].endswith("/vel_only_a0.0154/designs/gV_qoi_eul_nt420.txt") and c["pressure"] == "eul"
    assert c["nt"] == 420 and c["vel_only_ref"]["branch"] == "gV_qoi"
    assert t["aqoi_eul_nt256_VP"]["design"].endswith("designs/aqoi_eul_nt256_VP.txt")
    assert "/alpha0154/designs/qoi_lag_nt420_VP.txt" in t["a0154_qoi_lag_nt420_VP"]["design"]
    assert t["uniform175_lag_nt420_VP"]["nt"] == 420 and t["uniform175_lag_nt420_VP"]["group"] == "repro"


def test_draw_jitter_fallback():
    """chol(s C + 1e-8 I) fails (C has a slightly negative eigenvalue, as roundoff makes a singular C_aug);
    the draw stage then uses the next jitter and records the failure."""
    rng = np.random.default_rng(4)
    N, nq, Np, s = 12, 5, 6, 2.0
    V, _ = np.linalg.qr(rng.standard_normal((N, N)))
    lam = np.r_[rng.uniform(0.5, 2.0, N - 1), -2e-7 / s]
    C = (V * lam) @ V.T
    C = 0.5 * (C + C.T)
    B = 0.01 * rng.standard_normal((N, nq))
    Kq = spd(nq, rng, 5.0)

    def fill(A):
        A[:] = C

    A = np.empty((N, N))
    dr = cv.draw_stage(A, fill, B, Kq, s, 1.0, 0.0154, Np, 4, 11, log=lambda *a: None, jitters=(1e-8, 1e-6))
    assert dr["jitter"] == 1e-6
    assert len(dr["jitter_failures"]) == 1 and dr["jitter_failures"][0]["jitter"] == 1e-8
    assert dr["jitter_failures"][0]["pivot"] <= 0
    with pytest.raises(RuntimeError):
        cv.draw_stage(A, fill, B, Kq, s, 1.0, 0.0154, Np, 4, 11, log=lambda *a: None, jitters=(1e-8,))


@pytest.mark.parametrize("lower", [False, True])
@pytest.mark.parametrize("trans", [0, 1])
def test_trmm_numpy_fallback(lower, trans):
    rng = np.random.default_rng(5)
    n, m = 23, 3
    u = np.asfortranarray(rng.standard_normal((n, n)))
    T = np.tril(u) if lower else np.triu(u)
    b = rng.standard_normal((n, m))
    x = np.asfortranarray(b)
    lp._trmm_numpy(u, x, lower, trans, 2.0, panel=5)
    np.testing.assert_allclose(x, 2.0 * ((T.T if trans else T) @ b), atol=1e-12)


def test_velocity_only_is_a_selection():
    """Velocity-only C and B are the velocity rows / columns of the p+v C_aug and B_aug."""
    rng = np.random.default_rng(6)
    ns, k, nt = 7, 4, 5
    S, a_full, gamma, Np = synthetic(rng, ns, k, nt)
    for pressure in ("eul", "lag"):
        a_pv, g_vv = cv.pv_tensors(a_full, gamma, S, pressure)
        A = np.full((2 * Np, 2 * Np), np.nan)
        cv.fill_caug(A, spd(Np, rng), a_pv, g_vv, nt)
        V = np.full((Np, Np), np.nan)
        cv.fill_cvv(V, g_vv, nt)
        np.testing.assert_array_equal(V, A[Np:, Np:])
    aq = rng.standard_normal((2, ns, 9))
    Bp = rng.standard_normal((Np, 2 * 9))
    np.testing.assert_array_equal(cv.build_bv(aq[:, S, :], nt), cv.build_b(Bp, aq[:, S, :], nt)[Np:])


def test_velocity_only_stages_brute_force():
    """Stages with zero pressure rows on the velocity-only blocks against (i) the Perlmutter transcription with
    Np = 0 and (ii) a direct dense posterior of the joint law of (velocity data, QoI) selected from the p+v law:
    qvar, the conditional QoI covariance, the draw law (velocity noise at the ratio) and goal A."""
    rng = np.random.default_rng(7)
    ns, k, nt, nq = 8, 3, 6, 10
    S, a_full, gamma, Np = synthetic(rng, ns, k, nt)
    a_pv, g_vv = cv.pv_tensors(a_full * 0.1, gamma, S, "eul")
    N = 2 * Np
    C = np.empty((N, N))
    cv.fill_caug(C, spd(Np, rng, 3.0), a_pv, g_vv, nt)
    J = spd(N + nq, rng, 0.3)
    J[Np:N, Np:N] = C[Np:, Np:] + 1.0 * np.eye(Np)   # velocity block of the joint law: (Gamma (x) I) + I
    Cv, Bv, Kq = J[Np:N, Np:N].copy(), J[Np:N, N:].copy(), J[N:, N:].copy()   # selection: velocity rows only
    s, g2, ratio, nd, seed = 3.0, 0.7, 0.0154, 11, 11
    d_obs = rng.standard_normal(Np)
    q_true = rng.standard_normal(nq)
    Dn_r, Qt_r, ev_r, ref = perlmutter_reference(Cv, Bv, Kq, s, g2, ratio, 0, nd, seed, (1.0, ratio), d_obs, q_true)

    def fill(A):
        A[:] = Cv

    A = np.empty((Np, Np))
    dr = cv.draw_stage(A, fill, Bv, Kq, s, g2, ratio, 0, nd, seed, log=lambda *a: None)
    np.testing.assert_allclose(dr["Dn"], Dn_r, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(dr["Qt"], Qt_r, rtol=1e-9, atol=1e-11)
    # the draw noise is velocity noise at the ratio on every row: E = (Dn - gamma U^T W1) / gamma
    r_ = np.random.default_rng(seed)
    W1 = r_.standard_normal((Np, nd))
    r_.standard_normal((nq, nd))
    E = r_.standard_normal((Np, nd))
    U = np.linalg.cholesky(s * Cv + 1e-8 * np.eye(Np)).T
    np.testing.assert_allclose(dr["Dn"], np.sqrt(g2) * (U.T @ W1 + np.sqrt(ratio) * E), rtol=1e-10, atol=1e-12)
    for alpha in (1.0, ratio):
        e = cv.alpha_stage(A, fill, Bv, Kq, s, g2, alpha, 0, dr["Dn"], dr["Qt"], d_obs, q_true, log=lambda *a: None)
        r = ref[alpha]
        assert abs(e["qvar"] - r["qvar"]) < 1e-12
        np.testing.assert_allclose(e["per_draw"]["cov95"], r["cov_d"], atol=1e-12)
        assert e["real_truth"]["rel_err"] == pytest.approx(r["real_rel"], rel=1e-9)
        # direct: Gamma_post = s Kq - s^2 Bv^T (alpha I + s Cv)^-1 Bv, the Schur complement of the selected law
        Gp = s * Kq - s * s * Bv.T @ np.linalg.inv(alpha * np.eye(Np) + s * Cv) @ Bv
        assert e["qvar"] == pytest.approx(np.trace(Gp) / (s * np.trace(Kq)), rel=1e-11)
        # same as the p+v machinery with the pressure rows given no information (noise variance -> infinity)
        big = np.r_[1e14 * np.ones(Np), alpha * np.ones(Np)]
        Cf = np.zeros((N, N))
        Cf[Np:, Np:] = Cv
        Bf = np.zeros((N, nq))
        Bf[Np:] = Bv
        Gf = s * Kq - s * s * Bf.T @ np.linalg.solve(np.diag(big) + s * Cf, Bf)
        assert np.trace(Gf) / (s * np.trace(Kq)) == pytest.approx(e["qvar"], rel=1e-9)
