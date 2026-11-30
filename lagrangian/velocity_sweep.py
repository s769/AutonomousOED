#!/usr/bin/env python
"""Sparse-velocity study under Lagrangian pressure (175-sensor Cascadia set), CPU only.

Reproduces AutInv compute_map_mp QoI errors without loading G:
    [y_p; y_v] = (I + s C)^{-1} [d_p; d_v],   q_map = s (B_p^T y_p + B_v^T y_v)
with C = [[C_pp, C_pv],[C_vp, C_vv]] over 175 Lagrangian pressure sensors and a
subset V of velocity channels. The pressure block is factorised once, so every
velocity subset costs only a (|V| Nt)^2 solve:
    L L^T = I + s C_pp,  Z = L^{-1} (s C_pv),  M = I + s C_vv - Z^T Z   (velocity | pressure)
    S_V = M[V,V],  y_v = S_V^{-1} (d_v - Z_V^T L^{-1} d_p)
    q_map = s (Eb^T L^{-1} d_p + Rb_V^T y_v),  Eb = L^{-1} B_p,  Rb = B_v - Z^T Eb
Information measures per subset (data independent):
    D gain   = logdet S_V                       (extra EIG on m from V, given pressure)
    QoI var  = tr(Gamma_q - s (Eb^T Eb + Rb_V^T S_V^{-1} Rb_V))
"""
import argparse, json, time
import numpy as np
import h5py
import scipy.linalg as sla
from scipy.linalg import blas, lapack
import lagr_common as lc

ap = argparse.ArgumentParser()
ap.add_argument("--scale", type=float, default=1e4)
ap.add_argument("--nt-obs", type=int, default=None, help="keep only leading nt_obs steps of every obs block")
ap.add_argument("--out", required=True)
ap.add_argument("--n-random", type=int, default=20)
ap.add_argument("--sizes", type=int, nargs="+", default=[1, 2, 5, 10, 20, 40])
ap.add_argument("--validate-only", action="store_true")
ap.add_argument("--cache", default=None)
args = ap.parse_args()
s = args.scale
NT = 420
nt = args.nt_obs or NT
t00 = time.time()


def log(*a):
    print(f"[{time.time() - t00:7.1f}s]", *a, flush=True)


pos = np.loadtxt(lc.POS175, dtype=int)
ns = len(pos)
n = ns * nt
keep = (np.arange(ns)[:, None] * NT + np.arange(nt)[None, :]).reshape(-1)  # leading nt of each block

# ---------------- data ----------------
V = lc.FILES + "/acoustic-elastic-coupled-mw/"
obs = {"noisy": (lc.read_vec(V + "Fm_true_lagrangian_175_sensors_noisy.h5")[keep], lc.read_vec(V + "aug_obs_vec_noisy_175_sensors.h5")[keep]),
       "clean": (lc.read_vec(V + "Fm_true_lagrangian_175_sensors.h5")[keep], lc.read_vec(V + "aug_obs_vec_175_sensors.h5")[keep])}
q_true = lc.read_vec(lc.CFS + "/acoustic-elastic-coupled-mw/F_qm_true.h5")
nq_tot = q_true.size

# ---------------- operators ----------------
a_lag = np.load(lc.FILES + "/a_tensor_175_sensors_lagrangian.npz")["a_tensor"]
aq = np.load(lc.OUT + "/aq_tensor_600_sensors.npz")["aq_tensor"][:, pos, :]
with h5py.File(lc.FILES + "/175_sensor_red_prior.h5", "r") as h:
    gred = h["mat"][:]
with h5py.File(lc.FILES + "/Kq_prior_4.h5", "r") as h:
    gq_diag = h["mat"][:].reshape(nq_tot, nq_tot).diagonal().copy()
log("reading B rows")
with h5py.File(lc.FILES + "/GFqs_prior_4_2d.h5", "r") as h:
    Bd = h["B"]
    Bp = np.empty((n, nq_tot), order="F")
    for a, i in enumerate(pos):
        Bp[a * nt:(a + 1) * nt] = Bd[i * NT:i * NT + nt, :]
Bp -= lc.lagrangian_b_correction(aq, np.arange(ns), nt_obs=nt)
import os
cache = args.cache
have_cache = cache and os.path.exists(cache + "/done")
if have_cache:
    log("loading cached precompute from", cache)
    M = np.load(cache + "/M.npy")
    # caches written before the symmetrisation fix have a valid lower triangle only inside each
    # 4096-row diagonal block; re-mirror lower -> upper there (idempotent for correct caches).
    for j0 in range(0, n, 4096):
        j1 = min(n, j0 + 4096)
        blk = M[j0:j1, j0:j1]
        il = np.tril_indices(j1 - j0, -1)
        blk.T[il] = blk[il]
    Rb = np.load(cache + "/Rb.npy")
    sm = np.load(cache + "/small.npz")
    q0 = {k: sm["q0_" + k] for k in obs}
    ZTu = {k: sm["ZTu_" + k] for k in obs}
    gq_post_p_diag = sm["gq_post_p_diag"]
    logdet_p = float(sm["logdet_p"])
else:
    log("reading C_pp (Lagrangian 175)")
    Cpp, attrs = lc.read_flat_sym(lc.FILES + "/K_prior_4_lagrangian_175_sensors.h5")
    assert attrs["n_obs"] == ns and attrs["obs_steps"] == NT and attrs["noise_added"] == 0
    if nt != NT:
        Cpp = np.asfortranarray(Cpp[np.ix_(keep, keep)])
    log("factorising I + s C_pp, n =", n)
    Cpp *= s
    Cpp.reshape(-1, order="A")[:: n + 1] += 1.0
    L, info = lapack.dpotrf(Cpp, lower=1, overwrite_a=1)
    assert info == 0, info
    del Cpp
    logdet_p = 2 * np.log(L.diagonal()).sum()

    def fwd(b):
        return blas.dtrsm(1.0, L, b, side=0, lower=1, trans_a=0, overwrite_b=1)

    Eb = fwd(Bp)  # L^{-1} B_p   (n, Nq)
    u = {k: sla.solve_triangular(L, d[0], lower=True) for k, d in obs.items()}
    q0 = {k: Eb.T @ u[k] for k in obs}
    gq_post_p_diag = gq_diag - s * np.einsum("ij,ij->j", Eb, Eb)
    log("building C_pv (all 175 velocity channels) and Z = L^{-1} s C_pv")
    Z = np.asfortranarray(lc.pv_block_matrix(a_lag, np.arange(ns), np.arange(ns), nt_obs=nt))
    Z *= s
    Z = fwd(Z)
    del L
    log("M = I + s C_vv - Z^T Z")
    M = np.asarray(blas.dsyrk(-1.0, Z, trans=1, lower=0))  # upper triangle of -Z^T Z
    for j0 in range(0, n, 4096):  # mirror the valid upper triangle into the lower one
        j1 = min(n, j0 + 4096)
        M[j1:, j0:j1] = M[j0:j1, j1:].T
        blk = M[j0:j1, j0:j1]
        iu = np.triu_indices(j1 - j0, 1)
        blk.T[iu] = blk[iu]
    ti = np.arange(nt)
    M.reshape(nt, ns, nt, ns, order="F")[ti, :, ti, :] += s * gred
    M.reshape(-1, order="A")[:: n + 1] += 1.0
    Rb = lc.qv_block_matrix(aq, np.arange(ns), nt_obs=nt)
    Rb -= Z.T @ Eb
    ZTu = {k: Z.T @ u[k] for k in obs}
    del Z, Eb
    if cache:
        os.makedirs(cache, exist_ok=True)
        np.save(cache + "/M.npy", M)
        np.save(cache + "/Rb.npy", Rb)
        np.savez(cache + "/small.npz", gq_post_p_diag=gq_post_p_diag, logdet_p=logdet_p,
                 **{"q0_" + k: q0[k] for k in obs}, **{"ZTu_" + k: ZTu[k] for k in obs})
        open(cache + "/done", "w").write("ok")
log("logdet(K_pp) =", logdet_p)


def qrel(qm):
    return float(np.linalg.norm(q_true - qm) / np.linalg.norm(q_true))


res = {"scale": s, "nt_obs": nt, "logdet_Kpp": float(logdet_p),
       "pressure_only": {k: qrel(s * q0[k]) for k in obs},
       "qoi_var_frac_pressure_only": float(gq_post_p_diag.sum() / gq_diag.sum())}
log("Lagrangian pressure only q_rel:", res["pressure_only"], "(AutInv @1e4, nt=420: noisy 0.4964, clean 0.4652)")
log("QoI posterior variance fraction, pressure only:", res["qoi_var_frac_pressure_only"])
log("precompute done")


def rows(Vset):
    return (np.asarray(Vset)[:, None] * nt + np.arange(nt)[None, :]).reshape(-1)


def evaluate(Vset, with_info=True):
    r = rows(Vset)
    S = M[np.ix_(r, r)]
    c = sla.cho_factor(S, lower=True)
    out = {"V": [int(v) for v in Vset]}
    for k, d in obs.items():
        yv = sla.cho_solve(c, d[1][r] - ZTu[k][r])
        out[k] = qrel(s * (q0[k] + Rb[r].T @ yv))
    if with_info:
        out["dgain"] = float(2 * np.log(np.diag(c[0])).sum())
        X = sla.solve_triangular(c[0], Rb[r], lower=True)
        out["qoi_var_frac"] = float((gq_post_p_diag - s * np.einsum("ij,ij->j", X, X)).sum() / gq_diag.sum())
    return out


prev = json.load(open(args.out)) if os.path.exists(args.out) else {}
log("all 175 velocity channels")
res["all_velocity"] = prev.get("all_velocity") or evaluate(np.arange(ns))
log(res["all_velocity"]["noisy"], res["all_velocity"]["clean"], "(AutInv @1e4: noisy 0.1609, clean 0.1575)")
if args.validate_only:
    json.dump(res, open(args.out, "w"), indent=1)
    raise SystemExit

log("single-channel scan")
res["singles"] = prev.get("singles") or [evaluate([j]) for j in range(ns)]


def greedy(kind, kmax):
    """Greedy velocity placement with block deflation (conditioning on chosen channels).
    kind: D (max logdet gain), goalA (max QoI variance reduction), oracle (min noisy q error; uses truth)."""
    M2 = M.copy(order="F")
    R2 = Rb.copy()
    rr = {k: obs[k][1] - ZTu[k] for k in obs}
    qcur = {k: s * q0[k] for k in obs}
    Vset, trace = [], []
    for step in range(kmax):
        best, best_sc = None, -np.inf
        for j in range(ns):
            if j in Vset:
                continue
            r = slice(j * nt, (j + 1) * nt)
            c = sla.cholesky(M2[r, r], lower=True, check_finite=False)
            if kind == "D":
                sc = 2 * np.log(np.diag(c)).sum()
            else:
                X = sla.solve_triangular(c, R2[r], lower=True, check_finite=False)
                if kind == "goalA":
                    sc = (X * X).sum()
                else:
                    y = sla.solve_triangular(c, rr["noisy"][r], lower=True, check_finite=False)
                    sc = -np.linalg.norm(q_true - (qcur["noisy"] + s * (X.T @ y)))
            if sc > best_sc:
                best, best_sc = j, sc
        r = slice(best * nt, (best + 1) * nt)
        c = sla.cholesky(M2[r, r], lower=True, check_finite=False)
        W = np.asfortranarray(sla.solve_triangular(c, M2[r, :], lower=True, check_finite=False).T)  # (n, nt)
        X = sla.solve_triangular(c, R2[r], lower=True, check_finite=False)
        for k in obs:
            y = sla.solve_triangular(c, rr[k][r], lower=True, check_finite=False)
            qcur[k] = qcur[k] + s * (X.T @ y)
            rr[k] = rr[k] - W @ y
        R2 -= W @ X
        # rank-nt downdate in column chunks (bounded temporaries)
        for j0 in range(0, n, 8192):
            M2[:, j0:j0 + 8192] -= W @ W[j0:j0 + 8192].T
        assert np.abs(M2[r, r]).max() < 1e-8
        Vset.append(best)
        e = evaluate(Vset)
        e["incr_check_noisy"] = qrel(qcur["noisy"])
        trace.append(e)
        log(f"  {kind} k={step + 1} add {best}: noisy {e['noisy']:.4f} (incr {e['incr_check_noisy']:.4f}) clean {e['clean']:.4f} dgain {e['dgain']:.1f} qvar {e['qoi_var_frac']:.4f}")
        res["greedy_" + kind] = trace
        json.dump(res, open(args.out, "w"), indent=1)
    return trace


kmax = max(args.sizes)
log("greedy D-optimal velocity placement (given all pressure)")
greedy("D", kmax)
log("greedy QoI-variance (goal-oriented A) velocity placement")
greedy("goalA", kmax)
log("oracle greedy on noisy q_rel (uses truth; lower bound only)")
greedy("oracle", min(kmax, 20))

# geographic farthest-point sets (lon/lat), deterministic start at most central sensor
xy = np.loadtxt(lc.COORDS600, delimiter=",", skiprows=1)[pos, :2]
xyc = (xy - xy.mean(0)) * np.array([np.cos(np.deg2rad(xy[:, 1].mean())), 1.0])
fps = [int(np.argmin((xyc ** 2).sum(1)))]
while len(fps) < kmax:
    dmin = np.min(((xyc[:, None, :] - xyc[None, fps, :]) ** 2).sum(-1), axis=1)
    fps.append(int(np.argmax(dmin)))
res["geographic"] = [evaluate(fps[:k]) for k in args.sizes]
for e in res["geographic"]:
    log(f"  geographic k={len(e['V'])}: noisy {e['noisy']:.4f} clean {e['clean']:.4f}")
rng = np.random.default_rng(0)
res["random"] = {str(k): [evaluate(sorted(rng.choice(ns, k, replace=False).tolist())) for _ in range(args.n_random)] for k in args.sizes}
for k in args.sizes:
    v = [e["noisy"] for e in res["random"][str(k)]]
    log(f"  random k={k}: noisy q_rel mean {np.mean(v):.4f} min {np.min(v):.4f} max {np.max(v):.4f}")
res["coords_lonlat"] = xy.tolist()
res["pos_in_600"] = pos.tolist()
json.dump(res, open(args.out, "w"), indent=1)
log("wrote", args.out)
