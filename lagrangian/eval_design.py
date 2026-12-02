#!/usr/bin/env python
"""Evaluate sensor designs on the 600-candidate Cascadia problem (CPU, fp64).

Lagrangian pressure by default; --eulerian uses the rebuilt Eulerian K (K_prior_4_2d_rebuilt.h5)
and the Eulerian observation vectors, with no Lagrangian corrections.

For a pressure design S (ids in the 600-candidate list), optional fixed velocity
channels V (positions in the 175-sensor list) and optional observation window
nt_obs < 420, form the joint data-space Hessian K = I + s C and report
  * logdet K                  (regular D-optimal objective, joint)
  * f_goal = -logdet(I - (s Gamma_q)^{-1} H^T K^{-1} H),  H = s B     (goal-oriented D)
  * QoI posterior variance fraction  tr(Gamma_q,post)/tr(Gamma_q)
  * relative QoI MAP error ||q_true - q_map|| / ||q_true|| for noisy and clean data
  * f_goal_gq = logdet Gamma_q - logdet Gamma_q,post (f_goal without the stored inverse) and
    f_goal_a = tr(Gamma_q - Gamma_q,post)/s  (goal-oriented A)
  * f_A = tr[K^{-1} W W^T] and the parameter posterior variance fraction over the control-point
    quadrature (needs control_600_sensors.npz).  APPROXIMATION ONLY: the quadrature is not converged
    in the number of control nodes (two designs swapped rank between 128 and 256 nodes), so these
    numbers must not be used to compare designs; oed_run.py passes --no-w.  The exact standard A
    objective tr(K^-1 G G^*) is what select_velocity.py --objective aoptimal maximises.
--paired adds a velocity channel at every sensor of the design (instead of a fixed --vel-set).
QoI window is always the full 420 s; B keeps all QoI columns.
Matches AutInv compute_map_mp (q_map = s B^T K^{-1} d) -- validated on the 175 set.
"""
import argparse, functools, json, time
import multiprocessing as mp
import numpy as np
import h5py
import scipy.linalg as sla
from scipy.linalg import lapack
import lagr_common as lc

ap = argparse.ArgumentParser()
ap.add_argument("--design", action="append", required=True,
                help="name=path[:k]  (first column = sensor ids, first k rows) or name=uniform175")
ap.add_argument("--vel-set", type=int, nargs="*", default=[])
ap.add_argument("--paired", action="store_true", help="velocity channel at every sensor of each design")
ap.add_argument("--vel-noise-ratio", type=float, default=1.0,
                help="velocity noise variance / pressure noise variance (solver units): noise blockdiag(I, alpha I); "
                     "implemented by whitening the velocity rows (K, B and data rows scaled by alpha^-1/2)")
ap.add_argument("--n-control", type=int, default=128)
ap.add_argument("--tau-stride", type=int, default=4)
ap.add_argument("--no-w", action="store_true", help="skip the standard-A (control-point) metrics")
ap.add_argument("--nt-obs", type=int, default=None)
ap.add_argument("--scale", type=float, default=1e4)
ap.add_argument("--eulerian", action="store_true", help="Eulerian pressure (rebuilt 2-D K, no Lagrangian corrections)")
ap.add_argument("--k-flat", default=lc.FILES + "/K_prior_4_lagrangian.h5", help="AutInv flat K (Lagrangian runs)")
ap.add_argument("--k-2d", default=lc.FILES + "/K_prior_4_2d_rebuilt.h5", help="2-D K_matrix file (Eulerian runs)")
ap.add_argument("--workers", type=int, default=32)
ap.add_argument("--out", required=True)
args = ap.parse_args()
NT, NS = 420, 600
N = NS * NT
nt = args.nt_obs or NT
s = args.scale
t00 = time.time()


def log(*a):
    print(f"[{time.time() - t00:7.1f}s]", *a, flush=True)


pos = np.loadtxt(lc.POS175, dtype=int)
Vset = np.asarray(args.vel_set, dtype=int)
Vd = lc.FILES + "/acoustic-elastic-coupled-mw/"
if args.eulerian:
    dp_all = {"noisy": lc.read_vec(Vd + "Fm_true_600_sensors_noisy.h5"), "clean": lc.read_vec(Vd + "Fm_true.h5")}
else:
    dp_all = {"noisy": lc.read_vec(Vd + "Fm_true_lagrangian_600_sensors_noisy.h5"), "clean": lc.read_vec(Vd + "Fm_true_lagrangian_600_sensors.h5")}
dv_all = {"noisy": lc.read_vec(Vd + "aug_obs_vec_noisy.h5"), "clean": lc.read_vec(Vd + "aug_obs_vec.h5")}
q_true = lc.read_vec(lc.CFS + "/acoustic-elastic-coupled-mw/F_qm_true.h5")
nq = q_true.size
aq = np.load(lc.OUT + "/aq_tensor_600_sensors.npz")["aq_tensor"]
with h5py.File(lc.FILES + "/Kq_prior_4.h5", "r") as h:
    Gq = h["mat"][:].reshape(nq, nq)
with h5py.File(lc.FILES + "/Kq_inv_prior4_1e4_2d.h5", "r") as h:
    Ainv = h["K_matrix"][:] * (1e4 / s)  # stored as (1e4 Gamma_q)^{-1}
LOGDET_GQ = float(np.linalg.slogdet(Gq)[1])
if args.paired and len(Vset):
    raise SystemExit("--paired and --vel-set are mutually exclusive")
import os
ctl = None
if not args.no_w and os.path.exists(lc.OUT + "/control_600_sensors.npz"):
    ctl = lc.load_control(args.n_control)
    taus = lc.control_taus(nt, args.tau_stride)
    c_x = ctl["c"] if args.eulerian else ctl["c"] - lc.rho_g() * ctl["gsc"][:, :, None]
    w_prior = lc.control_prior_trace(ctl["gcc"], args.tau_stride, NT)
if args.paired:
    gamma600 = lc.load_gamma_red()
    a_full = np.load(lc.FILES + "/a_tensor_600_sensors.npz")["a_tensor"]
if len(Vset):
    a600 = np.load(lc.FILES + "/a_tensor_600_sensors.npz")["a_tensor"][:, pos[Vset], :]
    idx600 = np.loadtxt(lc.IDX600, dtype=np.int64)
    with h5py.File(lc.FILES + "/gamma_rstar_175_sensors.h5", "r") as h:
        gm = h["mat"]
        g_rows = np.empty((NS, len(Vset)))
        for i in np.argsort(idx600):
            g_rows[i] = gm[idx600[i], :][Vset]
    if not args.eulerian:
        a600 = a600 - lc.rho_g() * g_rows[:, :, None]  # Lagrangian
    gVV = g_rows[pos[Vset], :]


def read_row(i, cols):
    """Row strip of sensor i restricted to the design columns, shape (nt, len(cols)*nt).
    Workers return only these columns: returning the full 600-sensor strip (850 MB at nt = 420) sent
    3.4x the data through the pool pipe and, for the 2-D file, read 3.4x the chunks from Lustre.
    On a GPU node (32 cores, 224 GiB cgroup cap that also counts page cache) the old full-strip
    read of the 2-D file took ~700 s per 175-sensor design; this one takes ~120 s."""
    if args.eulerian:  # chunked (NT, NT): read only the design's column blocks (~len(cols)/NS of the strip)
        out = np.empty((nt, len(cols) * nt))
        with h5py.File(args.k_2d, "r") as h:
            d = h["K_matrix"]
            for a, j in enumerate(cols):
                out[:, a * nt:(a + 1) * nt] = d[i * NT:i * NT + nt, j * NT:j * NT + nt]
        return out
    with h5py.File(args.k_flat, "r") as h:  # flat: rows are contiguous, read the whole strip
        blk = h["mat"][(i * NT) * N:(i * NT + nt) * N]
    return np.ascontiguousarray(blk.reshape(nt, NS, NT)[:, cols, :nt]).reshape(nt, len(cols) * nt)


def evaluate(name, S):
    S = np.asarray(S, dtype=int)
    if args.paired:  # velocity channels at the design's own sensors
        vids = S
        a_v = a_full[:, S, :] if args.eulerian else a_full[:, S, :] - lc.rho_g() * gamma600[:, S][:, :, None]
        g_vv = gamma600[np.ix_(S, S)]
    elif len(Vset):
        vids, a_v, g_vv = pos[Vset], a600, gVV
    else:
        vids = np.zeros(0, dtype=int)
    k, kv = len(S), len(vids)
    n = (k + kv) * nt
    K = np.empty((n, n), order="F")
    log(f"{name}: reading {k} K row strips ({args.workers} workers)")
    with mp.get_context("fork").Pool(args.workers) as pool:
        for a, blk in enumerate(pool.imap(functools.partial(read_row, cols=S), S.tolist(), chunksize=1)):
            K[a * nt:(a + 1) * nt, :k * nt] = blk
            if (a + 1) % 25 == 0 or a + 1 == k:
                log(f"{name}: K rows {a + 1}/{k}")
    B = np.empty((n, nq))
    with h5py.File(lc.FILES + "/GFqs_prior_4_2d.h5", "r") as h:
        Bd = h["B"]
        for a, i in enumerate(S):
            B[a * nt:(a + 1) * nt] = Bd[i * NT:i * NT + nt, :]
    if not args.eulerian:
        B[:k * nt] -= lc.lagrangian_b_correction(aq, S, nt_obs=nt)
    rows_p = (S[:, None] * NT + np.arange(nt)[None, :]).reshape(-1)
    d = {key: dp_all[key][rows_p] for key in dp_all}
    if kv:
        Cpv = lc.pv_block_matrix(a_v, S, np.arange(kv), nt_obs=nt)
        K[:k * nt, k * nt:] = Cpv
        K[k * nt:, :k * nt] = Cpv.T
        K[k * nt:, k * nt:] = np.kron(g_vv, np.eye(nt))
        B[k * nt:] = lc.qv_block_matrix(aq, vids, nt_obs=nt)
        rows_v = (vids[:, None] * NT + np.arange(nt)[None, :]).reshape(-1)
        d = {key: np.concatenate([d[key], dv_all[key][rows_v]]) for key in d}
        if args.vel_noise_ratio != 1.0:  # whiten the velocity rows: noise blockdiag(I, alpha I) -> I
            w = args.vel_noise_ratio ** -0.5
            K[k * nt:, :] *= w
            K[:, k * nt:] *= w
            B[k * nt:] *= w
            for key in d:
                d[key][k * nt:] *= w
    log(f"{name}: K and B assembled (n = {n}); Cholesky")
    K *= s
    K.reshape(-1, order="A")[:: n + 1] += 1.0
    L, info = lapack.dpotrf(K, lower=1, overwrite_a=1)
    assert info == 0, info
    out = {"name": name, "k": int(k), "vel_set": Vset.tolist(), "paired": bool(args.paired), "nt_obs": nt, "scale": s,
           "vel_noise_ratio": args.vel_noise_ratio if kv else None,
           "pressure": "eulerian" if args.eulerian else "lagrangian",
           "logdet_K": float(2 * np.log(L.diagonal()).sum())}
    log(f"{name}: Cholesky done; triangular solves")
    E = sla.solve_triangular(L, B, lower=True, overwrite_b=True, check_finite=False)  # L^{-1} B
    Mq = s * (E.T @ E)  # = Gamma_q - Gamma_q,post
    out["qoi_var_frac"] = float((np.trace(Gq) - np.trace(Mq)) / np.trace(Gq))
    sign, lad = np.linalg.slogdet(np.eye(nq) - Ainv @ (s * s * (E.T @ E)))
    out["f_goal"] = float(-lad) if sign > 0 else float("nan")
    # The same objective without the stored inverse (Kq_inv_prior4_1e4_2d.h5 x Gamma_q = I only to
    # ~7e-5): logdet Gamma_q - logdet Gamma_q,post, and the goal-oriented A value tr(Gq - Gq_post)/s.
    sign, lad = np.linalg.slogdet(Gq - Mq)
    out["f_goal_gq"] = float(LOGDET_GQ - lad) if sign > 0 else float("nan")
    out["f_goal_a"] = float(np.trace(Mq) / s)
    for key in d:
        u = sla.solve_triangular(L, d[key], lower=True, check_finite=False)
        out[f"qrel_{key}"] = float(np.linalg.norm(q_true - s * (E.T @ u)) / np.linalg.norm(q_true))
    del E
    if ctl is not None:
        W = np.empty((n, c_x.shape[1] * taus.size))
        for a, i in enumerate(S):
            W[a * nt:(a + 1) * nt] = lc.w_pressure_rows(c_x[i], nt, taus)
        for a, j in enumerate(vids):
            W[(k + a) * nt:(k + a + 1) * nt] = lc.w_velocity_rows(ctl["gsc"][j], nt, taus)
        W = sla.solve_triangular(L, W, lower=True, overwrite_b=True, check_finite=False)
        fa = float(np.einsum("ij,ij->", W, W))
        out["f_A"] = fa
        out["param_var_frac"] = float(1.0 - s * fa / w_prior)
        del W
    log(json.dumps(out))
    return out


results = []
for spec in args.design:
    name, path = spec.split("=", 1)
    if path == "uniform175":
        S = pos
    else:
        kk = None
        if ":" in path:
            path, kk = path.rsplit(":", 1)
        S = np.loadtxt(path, usecols=0, ndmin=1).astype(int)[: int(kk) if kk else None]
    results.append(evaluate(name, S))
    json.dump(results, open(args.out, "w"), indent=1)
log("wrote", args.out)
