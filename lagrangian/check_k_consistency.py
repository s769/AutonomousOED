#!/usr/bin/env python
"""Cross-check the K matrices used for OED on a sample of sensor row-strips.

For a few random sensors i (full 420 x 252000 row strip each) compare
  * K_prior_4_2d_rebuilt.h5  (correct Eulerian K for OED)
  * K_prior_4_2d.h5          (known corrupted; reported per (i, j) block)
  * K_prior_4.h5             (AutInv flat Eulerian K)
  * K_prior_4_lagrangian.h5  (AutInv flat Lagrangian K) against the analytic relation, for j in the 175 set,
      C_L[(i,t),(j,s)] = C_E - rho_g sum_{sig<=s} a[i,j,t-sig] - rho_g sum_{tau<=t} a[j,i,s-tau]
                         + rho_g^2 Gamma[i,j] (min(t,s)+1)
    with C_E from the rebuilt file and a, Gamma from a_tensor_600_sensors.npz / gamma_rstar_175_sensors.h5.
"""
import argparse, json
import numpy as np, h5py
import lagr_common as lc

ap = argparse.ArgumentParser()
ap.add_argument("--n-sensors", type=int, default=8)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--sensors", type=int, nargs="*", default=None, help="explicit sensor list instead of a random sample")
ap.add_argument("--out", default=lc.OUT + "/check_k_consistency.json")
args = ap.parse_args()
NT, NS = 420, 600
N = NS * NT
F = lc.FILES
rng = np.random.default_rng(args.seed)
pos = np.loadtxt(lc.POS175, dtype=int)
idx600 = np.loadtxt(lc.IDX600, dtype=np.int64)
sens = sorted(set(rng.choice(NS, args.n_sensors // 2, replace=False).tolist()
                  + rng.choice(pos, args.n_sensors - args.n_sensors // 2, replace=False).tolist()))
if args.sensors:
    sens = sorted(args.sensors)
a = np.load(F + "/a_tensor_600_sensors.npz")["a_tensor"]
rg = lc.rho_g()
tmin = np.minimum(np.arange(NT)[:, None], np.arange(NT)[None, :]) + 1.0
res = []
with h5py.File(F + "/K_prior_4_2d_rebuilt.h5") as hr, h5py.File(F + "/K_prior_4_2d.h5") as ho, \
     h5py.File(F + "/K_prior_4.h5") as hf, h5py.File(F + "/K_prior_4_lagrangian.h5") as hl, \
     h5py.File(F + "/gamma_rstar_175_sensors.h5") as hg:
    for i in sens:
        R = hr["K_matrix"][i * NT:(i + 1) * NT, :]
        Od = ho["K_matrix"][i * NT:(i + 1) * NT, :]
        Fl = hf["mat"][(i * NT) * N:((i + 1) * NT) * N].reshape(NT, N)
        L = hl["mat"][(i * NT) * N:((i + 1) * NT) * N].reshape(NT, N)
        sc = np.abs(R).max()
        d_old = np.abs(Od - R).reshape(NT, NS, NT).max(axis=(0, 2))
        bad = np.flatnonzero(d_old > 1e-9 * sc)
        d_flat = np.abs(Fl - R).max()
        g = hg["mat"][idx600[i], :]  # Gamma[idx600_i, idx175_j], j = 0..174
        CE = R.reshape(NT, NS, NT)[:, pos, :].transpose(1, 0, 2)   # (175, NT, NT)
        CL = L.reshape(NT, NS, NT)[:, pos, :].transpose(1, 0, 2)
        t1 = np.cumsum(lc.toeplitz_lower(a[i, pos, :]), axis=2)                      # sum_{sig<=s} a[i,j,t-sig]
        t2 = np.cumsum(np.swapaxes(lc.toeplitz_lower(a[pos, i, :]), 1, 2), axis=1)   # sum_{tau<=t} a[j,i,s-tau]
        pred = CE - rg * t1 - rg * t2 + rg ** 2 * g[:, None, None] * tmin[None]
        e_l = np.abs(pred - CL).max(axis=(1, 2))
        r = dict(sensor=int(i), in_175=bool(i in set(pos.tolist())), scale=float(sc),
                 old2d_bad_blocks=int(bad.size), old2d_bad_j=bad[:20].tolist(), old2d_max_diff=float(d_old.max()),
                 flat_vs_rebuilt_max_diff=float(d_flat), lag_relation_max_err=float(e_l.max()),
                 lag_scale=float(np.abs(CL).max()), lag_minus_eul_max=float(np.abs(CL - CE).max()))
        print(json.dumps(r), flush=True)
        res.append(r)
json.dump(res, open(args.out, "w"), indent=1)
print("worst: flat-vs-rebuilt %.3e, Lagrangian relation %.3e, old-2d bad blocks total %d of %d" % (
    max(r["flat_vs_rebuilt_max_diff"] for r in res), max(r["lag_relation_max_err"] for r in res),
    sum(r["old2d_bad_blocks"] for r in res), len(res) * NS))
