#!/usr/bin/env python
"""Evaluate many designs under one observation setup, with metric curves over the design size.

The observation setup is named by the OED input tag, e.g. ``eul_nt420``, ``lag_nt256``,
``eul_nt420_VP`` (VP = a velocity channel paired with every pressure sensor).  The script reads
the same K / B / W files that select_sensors uses (only the blocks of the design's sensors), builds
K_S = I + s C_S in fp64, factorises once per design, and reports for every prefix size k:

  logdet      log det K_S                                  (standard D)
  qvar        tr(Gamma_q,post) / tr(Gamma_q)               (goal-oriented A, as a fraction)
  mvar        parameter posterior variance fraction over the control quadrature (standard A)

and, at the sizes in --ks: f_goal (goal-oriented D) and the relative QoI MAP error for the noisy
and clean synthetic data.  Because greedy designs are nested, one Cholesky factor gives all
prefix sizes (leading principal blocks).

eval_design.py assembles the same operators independently of the builder (from the flat K, the
a_tensor and Gamma); use it to validate the input files, and this script for bulk comparisons.
"""
import argparse, json, re, time
import multiprocessing as mp
import numpy as np
import h5py
import scipy.linalg as sla
from scipy.linalg import lapack
import lagr_common as lc

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--design", action="append", required=True, help="name=path (first column = sensor ids, greedy order)")
ap.add_argument("--kmax", type=int, default=64)
ap.add_argument("--ks", type=int, nargs="*", default=[25, 50, 64])
ap.add_argument("--scale", type=float, default=1e4)
ap.add_argument("--k-file", default=None)
ap.add_argument("--b-file", default=None)
ap.add_argument("--w-file", default=None)
ap.add_argument("--workers", type=int, default=24)
ap.add_argument("--out", required=True)
args = ap.parse_args()
m = re.fullmatch(r"(eul|lag)_nt(\d+)(_VP)?", args.tag)
if not m:
    raise SystemExit("tag must look like eul_nt420, lag_nt256 or eul_nt420_VP")
eul, nt, paired = m.group(1) == "eul", int(m.group(2)), bool(m.group(3))
NT, NS = 420, 600
bs = nt * (2 if paired else 1)
s = args.scale
native = eul and nt == NT and not paired
KF = args.k_file or (lc.FILES + "/K_prior_4_2d_rebuilt.h5" if native else f"{lc.OUT}/K_{args.tag}_2d.h5")
BF = args.b_file or (lc.FILES + "/GFqs_prior_4_2d.h5" if native else f"{lc.OUT}/B_{args.tag}.h5")
WF = args.w_file or f"{lc.OUT}/W_{args.tag}.h5"
t00 = time.time()


def log(*a):
    print(f"[{time.time() - t00:7.1f}s]", *a, flush=True)


Vd = lc.FILES + "/acoustic-elastic-coupled-mw/"
if eul:
    dp = {"noisy": lc.read_vec(Vd + "Fm_true_600_sensors_noisy.h5"), "clean": lc.read_vec(Vd + "Fm_true.h5")}
else:
    dp = {"noisy": lc.read_vec(Vd + "Fm_true_lagrangian_600_sensors_noisy.h5"), "clean": lc.read_vec(Vd + "Fm_true_lagrangian_600_sensors.h5")}
dv = {"noisy": lc.read_vec(Vd + "aug_obs_vec_noisy.h5"), "clean": lc.read_vec(Vd + "aug_obs_vec.h5")} if paired else None
q_true = lc.read_vec(lc.CFS + "/acoustic-elastic-coupled-mw/F_qm_true.h5")
nq = q_true.size
with h5py.File(lc.FILES + "/Kq_prior_4.h5", "r") as h:
    trGq = float(np.trace(h["mat"][:].reshape(nq, nq)))
with h5py.File(lc.FILES + "/Kq_inv_prior4_1e4_2d.h5", "r") as h:
    Ainv = h["K_matrix"][:] * (1e4 / s)
with h5py.File(KF, "r") as h:
    d = h["K_matrix"]
    assert d.shape == (NS * bs, NS * bs) and d.chunks == (bs, bs), (d.shape, d.chunks, bs)
with h5py.File(WF, "r") as h:
    w_prior = float(h["G"].attrs["prior_trace"])
    assert h["G"].shape[0] == NS * bs

_S = None


def read_blocks(a):
    """Blocks (a, b) for b <= a of the design held in the global _S."""
    i = _S[a]
    with h5py.File(KF, "r") as h:
        d = h["K_matrix"]
        return a, [d[i * bs:(i + 1) * bs, j * bs:(j + 1) * bs] for j in _S[:a + 1]]


def data_vec(S, key):
    out = np.empty(len(S) * bs)
    for a, i in enumerate(S):
        out[a * bs:a * bs + nt] = dp[key][i * NT:i * NT + nt]
        if paired:
            out[a * bs + nt:(a + 1) * bs] = dv[key][i * NT:i * NT + nt]
    return out


def evaluate(name, S):
    global _S
    S = [int(x) for x in S[:args.kmax]]
    k = len(S)
    n = k * bs
    _S = S
    K = np.zeros((n, n), order="F")
    with mp.get_context("fork").Pool(min(args.workers, k)) as pool:
        for a, blks in pool.imap_unordered(read_blocks, range(k)):
            for b, blk in enumerate(blks):
                K[a * bs:(a + 1) * bs, b * bs:(b + 1) * bs] = blk
    K *= s
    K.reshape(-1, order="A")[:: n + 1] += 1.0
    L, info = lapack.dpotrf(K, lower=1, overwrite_a=1)
    assert info == 0, info
    edges = np.arange(1, k + 1) * bs
    out = {"name": name, "tag": args.tag, "sensors": S, "block_rows": bs,
           "logdet": np.cumsum(2 * np.log(L.diagonal()))[edges - 1].tolist()}
    with h5py.File(BF, "r") as h:
        B = np.empty((n, nq))
        for a, i in enumerate(S):
            B[a * bs:(a + 1) * bs] = h["B"][i * bs:(i + 1) * bs, :]
    E = sla.solve_triangular(L, B, lower=True, overwrite_b=True, check_finite=False)
    out["qvar"] = (1.0 - s * np.cumsum(np.einsum("ij,ij->i", E, E))[edges - 1] / trGq).tolist()
    u = {key: sla.solve_triangular(L, data_vec(S, key), lower=True, check_finite=False) for key in dp}
    out["at"] = {}
    for kk in sorted(set(x for x in args.ks if x <= k)):
        Ek = E[:kk * bs]
        sign, lad = np.linalg.slogdet(np.eye(nq) - Ainv @ (s * s * (Ek.T @ Ek)))
        r = {"f_goal": float(-lad) if sign > 0 else float("nan")}
        for key in u:
            r[f"qrel_{key}"] = float(np.linalg.norm(q_true - s * (Ek.T @ u[key][:kk * bs])) / np.linalg.norm(q_true))
        out["at"][str(kk)] = r
    del E, B
    with h5py.File(WF, "r") as h:
        W = np.empty((n, h["G"].shape[1]))
        for a, i in enumerate(S):
            W[a * bs:(a + 1) * bs] = h["G"][i * bs:(i + 1) * bs, :]
    W = sla.solve_triangular(L, W, lower=True, overwrite_b=True, check_finite=False)
    fa = np.cumsum(np.einsum("ij,ij->i", W, W))[edges - 1]
    out["f_A"] = fa.tolist()
    out["mvar"] = (1.0 - s * fa / w_prior).tolist()
    last = out["at"].get(str(k), {})
    log(f"{name}: k={k} logdet {out['logdet'][-1]:.1f} qvar {out['qvar'][-1]:.4f} mvar {out['mvar'][-1]:.4f} "
        f"f_goal {last.get('f_goal', float('nan')):.1f} qrel {last.get('qrel_noisy', float('nan')):.4f}")
    return out


results = []
for spec in args.design:
    name, path = spec.split("=", 1)
    S = np.loadtxt(path, usecols=0, ndmin=1).astype(int)
    results.append(evaluate(name, S))
    json.dump({"tag": args.tag, "scale": s, "ks": args.ks, "results": results}, open(args.out, "w"))
log("wrote", args.out)
