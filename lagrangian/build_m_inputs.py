#!/usr/bin/env python
"""Derived parameter-space matrices M = G G^* for the other observation setups.

From the exact Eulerian M (build_gram.py, M_eul_nt420_2d.h5) write
  * M_eul_nt<nt>_2d.h5   leading nt steps of every sensor block
  * M_lag_nt<nt>_2d.h5   Lagrangian pressure rows (--lagrangian)

Lagrangian pressure is d_lag = d_eul - rho g dt S m with (S m)(i,t) = sum_{tau<=t} m(x_i, tau), so
F_lag = F - rg S and, Gamma being white in time,
  K_lag = K - rg (S Gamma F^T + F Gamma S^T) + rg^2 S Gamma S^T
  M_lag = M - rg (S Gamma^2 F^T + F Gamma^2 S^T) + rg^2 S Gamma^2 S^T.
Both have the form (check_k_consistency.py, verified there to 6e-13 for K)
  X_L[(i,t),(j,s)] = X_E - rg sum_{sig<=s} a[i,j,t-sig] - rg sum_{tau<=t} a[j,i,s-tau]
                     + rg^2 g[i,j] (min(t,s)+1),     a[., ., lag<0] = 0
with (a, g) = (a_tensor, Gamma_red) for K and (a2_tensor, gamma2) for M, where
  a2[i,j,lag] = <g_i(lag), Gamma e_{x_j}>,  gamma2[i,j] = <Gamma e_{x_i}, Gamma e_{x_j}>.

--check-k applies the same code to K_prior_4_2d_rebuilt.h5 with (a_tensor, gamma_red_600) and compares
whole row strips with the AutInv flat Lagrangian K (K_prior_4_lagrangian.h5).
"""
import argparse, json, os, time
import multiprocessing as mp
import numpy as np
import h5py
import lagr_common as lc

NS, NT = 600, 420
t00 = time.time()


def log(*a):
    print(f"[{time.time() - t00:7.1f}s]", *a, flush=True)


def lagrangian_correction(a, g, i, nt, rg):
    """corr[t, j, s] with X_L = X_E - corr for row sensor i, all column sensors j; t, s < nt."""
    A = np.cumsum(a[i, :, :nt], axis=-1)                              # (NS, nt): A[j, k] = sum_{l<=k} a[i,j,l]
    B = np.cumsum(a[:, i, :nt], axis=-1)                              # (NS, nt): B[j, k] = sum_{l<=k} a[j,i,l]
    Ae = np.concatenate([np.zeros((A.shape[0], 1)), A], axis=1)       # Ae[:, k+1] = A[:, k], Ae[:, 0] = 0
    Be = np.concatenate([np.zeros((B.shape[0], 1)), B], axis=1)
    t = np.arange(nt)[:, None]
    s = np.arange(nt)[None, :]
    # sum_{sig<=s} a[i,j,t-sig] = A[t] - A[t-s-1]  (A[k<0] = 0)
    t1 = A[:, t] - Ae[:, np.clip(t - s, 0, None)]                    # (NS, nt, nt)
    # sum_{tau<=t} a[j,i,s-tau] = B[s] - B[s-t-1]
    t2 = B[:, s] - Be[:, np.clip(s - t, 0, None)]
    tmin = (np.minimum(t, s) + 1.0)[None]
    corr = rg * (t1 + t2) - rg ** 2 * g[i][:, None, None] * tmin    # (NS, nt, nt) [j, t, s]
    return corr.transpose(1, 0, 2)                                   # [t, j, s]


G = {}


def init(src, dset, a_path, a_key, g_path, g_key, nt, lag):
    G.update(src=src, dset=dset, nt=nt, lag=lag, rg=lc.rho_g())
    if lag:
        G["a"] = np.load(a_path)[a_key]
        G["g"] = np.load(g_path)[g_key]


def work(i):
    nt = G["nt"]
    with h5py.File(G["src"], "r") as h:
        blk = h[G["dset"]][i * NT:i * NT + nt, :]
    blk = blk.reshape(nt, NS, NT)[:, :, :nt]
    if G["lag"]:
        blk = blk - lagrangian_correction(G["a"], G["g"], i, nt, G["rg"])
    return i, blk.reshape(nt, NS * nt)


def check_k(args):
    """Apply the relation to the Eulerian K and compare with the AutInv flat Lagrangian K."""
    init(lc.FILES + "/K_prior_4_2d_rebuilt.h5", "K_matrix", lc.FILES + "/a_tensor_600_sensors.npz", "a_tensor",
         lc.OUT + "/gamma_red_600_sensors.npz", "gamma", NT, True)
    N = NS * NT
    res = []
    with h5py.File(lc.FILES + "/K_prior_4_lagrangian.h5", "r") as hl:
        for i in args.check_k:
            _, pred = work(i)
            L = hl["mat"][(i * NT) * N:((i + 1) * NT) * N].reshape(NT, N)
            e = np.abs(pred - L).max()
            r = dict(sensor=i, max_abs_err=float(e), rel=float(e / np.abs(L).max()))
            log(json.dumps(r))
            res.append(r)
    log(f"Lagrangian relation on K (all 600 column sensors): worst rel {max(r['rel'] for r in res):.3e}")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=lc.OUT + "/M_eul_nt420_2d.h5")
    ap.add_argument("--dset", default="M_matrix")
    ap.add_argument("--out", default=None, help="output file (default <lagr_oed>/M_<eul|lag>_nt<nt>_2d.h5)")
    ap.add_argument("--nt-obs", type=int, default=NT)
    ap.add_argument("--lagrangian", action="store_true")
    ap.add_argument("--a", default=lc.OUT + "/a2_tensor_600_sensors.npz")
    ap.add_argument("--a-key", default="a2_tensor")
    ap.add_argument("--gamma", default=lc.OUT + "/gamma2_red_600_sensors.npz")
    ap.add_argument("--gamma-key", default="gamma2")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--check-k", type=int, nargs="*", default=None, help="sensors: verify the relation on K instead")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    if args.check_k is not None:
        res = check_k(args)
        if args.json:
            json.dump(res, open(args.json, "w"), indent=1)
        return
    nt = args.nt_obs
    out = args.out or f"{lc.OUT}/M_{'lag' if args.lagrangian else 'eul'}_nt{nt}_2d.h5"
    if os.path.exists(out):
        raise SystemExit(f"{out} exists")
    with h5py.File(args.src, "r") as h:
        at = dict(h[args.dset].attrs)
        assert h[args.dset].shape == (NS * NT, NS * NT) and at["obs_steps"] == NT
    log(f"writing {out} from {args.src} (nt={nt}, lagrangian={args.lagrangian})")
    ctx = mp.get_context("fork")
    with h5py.File(out + ".tmp", "w") as h, ctx.Pool(args.workers, initializer=init,
                                                     initargs=(args.src, args.dset, args.a, args.a_key, args.gamma,
                                                               args.gamma_key, nt, args.lagrangian)) as pool:
        d = h.create_dataset(args.dset, shape=(NS * nt, NS * nt), dtype=args.dtype, chunks=(nt, nt))
        d.attrs.update(n_obs=NS, obs_steps=nt, reindex=1, factorized=0, prior_scale=1.0, noise_added=0,
                       lagrangian=int(args.lagrangian), source=args.src)
        for b0 in range(0, NS, args.workers):
            for i, blk in pool.map(work, range(b0, min(NS, b0 + args.workers)), chunksize=1):
                d[i * nt:(i + 1) * nt, :] = blk.astype(args.dtype, copy=False)
            if (b0 // args.workers) % 5 == 0:
                log(f"  row block {b0}/{NS}")
    os.rename(out + ".tmp", out)
    log("done", out)


if __name__ == "__main__":
    main()
