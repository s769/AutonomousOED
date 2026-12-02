#!/usr/bin/env python
"""Lower bounds on the optimum of the concave relaxation max_{w in P_k} f(w) from cheap feasible points
(CERTIFICATES.md, section 4, "can the relaxation win?").

For a support T (|T| = m >= k) and equal weights w = (k/m) 1_T (feasible: sum w = k, 0 <= w <= 1), every
sensor's noise precision is scaled by t = k/m, which is the ordinary objective of T at prior scale s' = t s:

    D, goal D:            f(t 1_T) = f_{s'}(T)
    goal A, standard A:   f(t 1_T) = t f_{s'}(T)      (their values carry a 1/s normalisation)

If f(t 1_T) exceeds the best rigorous bound already known for (objective, setup), the relaxation bound
(which is >= max_{P_k} f >= f(t 1_T)) can never improve that certificate.

T = the design (175 sensors) plus its next-best candidates (largest marginal gains at the full design,
from certify_designs.py), for each m in --sizes.  One evaluation per task (GPU); launch with srun -n <ngpu>.
Output: <out-dir>/relax_lower_<objective>_<tag>.json = {m: {t, value_at_s_prime, f_w}}.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "lagrangian"))
import select_velocity as sv  # noqa: E402
from certify_designs import files, split_name  # noqa: E402

SCALED = {"doptimal": False, "qoi": False, "aqoi": True, "aoptimal": True}


def relaxed_value(objective, value_at_s_prime, t):
    """f(t 1_T) from the objective of T evaluated at prior scale t s."""
    return t * value_at_s_prime if SCALED[objective] else value_at_s_prime


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--designs", nargs="+", required=True)
    ap.add_argument("--sizes", type=int, nargs="+", default=[250, 350], help="support sizes m for nt = 256")
    ap.add_argument("--sizes-420", type=int, nargs="+", default=[210, 250],
                    help="support sizes m for nt = 420 (GPU memory; an out-of-memory size is skipped)")
    ap.add_argument("--designs-dir", default=sv.OUT + "/designs")
    ap.add_argument("--runs-dir", default=sv.OUT + "/certificates/runs")
    ap.add_argument("--out-dir", default=sv.OUT + "/certificates/relax_lower")
    ap.add_argument("--r-sq", type=float, default=1e4)
    ap.add_argument("--budget", type=int, default=175)
    ap.add_argument("--vel-noise-ratio", type=float, default=1.0,
                    help="velocity / pressure noise variance ratio alpha for the _VP setups (as certify_designs.py; default 1). Use a separate --out-dir per alpha")
    args = ap.parse_args()
    if not args.vel_noise_ratio > 0:
        ap.error("--vel-noise-ratio must be positive")
    rank = int(os.environ.get("SLURM_PROCID", 0))
    ntasks = int(os.environ.get("SLURM_NTASKS", 1))
    ngpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    dev = torch.device(f"cuda:{int(os.environ.get('SLURM_LOCALID', 0)) % ngpu}" if ngpu else "cpu")
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    torch.set_grad_enabled(False)
    os.makedirs(args.out_dir, exist_ok=True)
    k, s = args.budget, args.r_sq
    gq = None
    work = []
    for name in args.designs:
        for m in (args.sizes_420 if "_nt420" in name else args.sizes):
            work.append((name, m))
    t00 = time.time()
    for i, (name, m) in enumerate(work):
        if i % ntasks != rank:
            continue
        obj, tag = split_name(name)
        out = f"{args.out_dir}/relax_lower_{name}.m{m}.json"
        if os.path.exists(out):
            continue
        kf, bf, mf, lag, paired = files(tag, args.vel_noise_ratio)
        S = np.loadtxt(f"{args.designs_dir}/{name}.txt", usecols=0, ndmin=1).astype(int)[:k]
        z = np.load(f"{args.runs_dir}/{name}.npz")
        last = int(np.nonzero(z["sizes"] == k)[0][0])
        g = np.nan_to_num(z["gains"][last], nan=-np.inf)
        g[S] = -np.inf
        T = [int(c) for c in S] + [int(c) for c in np.argsort(-g)[: m - k]]
        t = k / m
        goal, stda = obj in ("qoi", "aqoi"), obj == "aoptimal"
        prob = sv.H5Problem(kf, t * s, 0, 0, dev, torch.float32, b_path=bf, m_path=mf, need_b=goal, need_m=stda)
        if obj == "qoi":
            if gq is None:
                import h5py
                with h5py.File(sv.FILES + "/Kq_prior_4.h5", "r") as h:
                    gq = h["mat"][:]
            nq = int(round(math.sqrt(gq.size)))
            prob.Gq = torch.as_tensor(gq.reshape(nq, nq), dtype=torch.float64, device=dev)
        if paired:
            vel = dict(a=sv._load_npz(sv.FILES + "/a_tensor_600_sensors.npz", "a_tensor"),
                       gamma=sv._load_npz(sv.OUT + "/gamma_red_600_sensors.npz", "gamma"), lagrangian=lag,
                       rho_g=sv.RHO_G, noise_ratio=args.vel_noise_ratio)
            if goal:
                vel["aq"] = sv._load_npz(sv.OUT + "/aq_tensor_600_sensors.npz", "aq_tensor")
            if stda:
                vel["a2"] = sv._load_npz(sv.OUT + "/a2_tensor_600_sensors.npz", "a2_tensor")
                vel["gamma2"] = sv._load_npz(sv.OUT + "/gamma2_red_600_sensors.npz", "gamma2")
            prob.set_velocity_tensors(**vel)
        st = None
        try:
            st = sv.GreedyState(prob, obj, "paired" if paired else "none", torch.float32, capacity=m,
                                kt_host=stda and paired)
            prob.Gq = None
            for c in T:
                st.append(c, refresh=False)
            st.refresh()
            v = float(st.value)
            res = dict(design=name, objective=obj, tag=tag, m=m, t=t, vel_noise_ratio=(args.vel_noise_ratio if paired else None), s_prime=t * s, value_at_s_prime=v,
                       f_w=relaxed_value(obj, v, t), seconds=round(time.time() - t00, 1))
            json.dump(res, open(out, "w"))
            print(f"[r{rank} {time.time() - t00:7.1f}s] {name} m={m}: f(w)={res['f_w']:.8e}", flush=True)
        except torch.OutOfMemoryError:
            print(f"[r{rank}] {name} m={m}: out of GPU memory", flush=True)
        finally:
            st = None
            prob.close()
            torch.cuda.empty_cache()
    print(f"[r{rank}] done", flush=True)


if __name__ == "__main__":
    main()
