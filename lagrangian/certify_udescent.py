#!/usr/bin/env python
"""Local search for a set S with a smaller submodular bound U(S) = f(S) + (sum of the k largest marginal
gains at S) (CERTIFICATES.md, section 3: OPT_k <= U(S) for ANY S when f is monotone submodular, so the
search may leave the greedy path).  Standard D only (the bound is not valid for the other objectives).

Start: the best prefix of the design (from certify_designs.py).  Each step tries S + c for the --cands
candidates with the largest gains at S (adding a sensor that is redundant with many strong candidates
lowers their gains) and S - j for the last --drops members, keeps the best move if it lowers U, and stops
otherwise.  Every evaluated set is recorded; the minimum over all of them is the bound.

    srun -n 16 --gpus-per-task=1 --gpu-bind=none python lagrangian/certify_udescent.py \
        --design doptimal_eul_nt420 --steps 8 --cands 24 --out-dir <dir>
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
import certificates as cert  # noqa: E402
import select_velocity as sv  # noqa: E402
from certify_designs import files, split_name  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--design", required=True)
    ap.add_argument("--designs-dir", default=sv.OUT + "/designs")
    ap.add_argument("--runs-dir", default=sv.OUT + "/certificates/runs")
    ap.add_argument("--out-dir", default=sv.OUT + "/certificates/udescent")
    ap.add_argument("--r-sq", type=float, default=1e4)
    ap.add_argument("--budget", type=int, default=175)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--cands", type=int, default=24)
    ap.add_argument("--drops", type=int, default=3)
    ap.add_argument("--vel-noise-ratio", type=float, default=1.0,
                    help="velocity / pressure noise variance ratio alpha for the _VP setups (as certify_designs.py; default 1). Use a separate --out-dir per alpha")
    args = ap.parse_args()
    if not args.vel_noise_ratio > 0:
        ap.error("--vel-noise-ratio must be positive")
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    torch.set_grad_enabled(False)
    ngpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    dev = torch.device(f"cuda:{int(os.environ.get('SLURM_LOCALID', 0)) % ngpu}" if ngpu else "cpu")
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    obj, tag = split_name(args.design)
    if obj != "doptimal":
        raise SystemExit("U(S) is a proven bound only for the (submodular) D objective")
    kf, bf, mf, lag, paired = files(tag, args.vel_noise_ratio)
    s, k = float(args.r_sq), int(args.budget)
    os.makedirs(args.out_dir, exist_ok=True)
    t00 = time.time()

    def log(*a):
        if rank == 0:
            print(f"[{time.time() - t00:8.1f}s]", *a, flush=True)

    import h5py
    with h5py.File(kf, "r") as h:
        d = h["K_matrix" if "K_matrix" in h else list(h.keys())[0]]
        n = d.shape[0] // d.chunks[0]
    per = math.ceil(n / size)
    lo, hi = min(n, rank * per), min(n, (rank + 1) * per)
    vel = None
    if paired:
        vel = dict(a=sv._load_npz(sv.FILES + "/a_tensor_600_sensors.npz", "a_tensor"),
                   gamma=sv._load_npz(sv.OUT + "/gamma_red_600_sensors.npz", "gamma"), lagrangian=lag,
                   rho_g=sv.RHO_G, noise_ratio=args.vel_noise_ratio)

    def U_of(S):
        """(U(S), f(S), gains of all candidates outside S) -- every rank returns the same values."""
        prob = sv.H5Problem(kf, s, lo, hi, dev, torch.float32)
        if vel is not None:
            prob.set_velocity_tensors(**vel)
        st = sv.GreedyState(prob, "doptimal", "paired" if paired else "none", torch.float32,
                            capacity=max(len(S), 1))
        for c in S:
            st.append(c, refresh=False)
        st.refresh()
        f = float(st.value)
        loc = cert.scan_candidates(st, [c for c in range(lo, hi) if c not in set(S)])
        st = None
        prob.close()
        allp = comm.allgather(loc)
        g = np.full(n, np.nan)
        for part in allp:
            for c, v, d in part:
                g[c] = v if np.isfinite(v) else d  # a failed Schur block: gradient bound (F3)
        out = g[[c for c in range(n) if c not in set(S)]]
        return f + cert.topk_sum(np.maximum(out, 0.0), k), f, g

    summ = json.load(open(f"{args.runs_dir}/{args.design}.json"))
    S_design = np.loadtxt(f"{args.designs_dir}/{args.design}.txt", usecols=0, ndmin=1).astype(int).tolist()
    S = S_design[: int(summ["U_marg_best_size"])]
    U, f, g = U_of(S)
    hist = [dict(step=0, S=list(S), U=U, f=f, move="start")]
    log(f"{args.design}: start |S|={len(S)} U={U:.8e} (prefix bound {summ['U_marg_best']:.8e})")
    for step in range(1, args.steps + 1):
        gg = np.where(np.isin(np.arange(n), S), -np.inf, np.nan_to_num(g, nan=-np.inf))
        moves = [("add", int(c)) for c in np.argsort(-gg)[: args.cands]]
        moves += [("drop", int(c)) for c in S[-args.drops:]] if S else []
        best = (U, None, None, None)
        for kind, c in moves:
            S2 = S + [c] if kind == "add" else [x for x in S if x != c]
            U2, f2, g2 = U_of(S2)
            hist.append(dict(step=step, S=list(S2), U=U2, f=f2, move=f"{kind} {c}"))
            if U2 < best[0]:
                best = (U2, S2, f2, g2)
        if best[1] is None:
            log(f"step {step}: no move lowers U; stop")
            break
        U, S, f, g = best
        log(f"step {step}: |S|={len(S)} U={U:.8e}")
        if rank == 0:
            json.dump(dict(design=args.design, U_best=min(h["U"] for h in hist), history=hist,
                           vel_noise_ratio=(args.vel_noise_ratio if paired else None)),
                      open(f"{args.out_dir}/udescent_{args.design}.json", "w"), indent=1)
    if rank == 0:
        json.dump(dict(design=args.design, U_best=min(h["U"] for h in hist), history=hist,
                           vel_noise_ratio=(args.vel_noise_ratio if paired else None)),
                  open(f"{args.out_dir}/udescent_{args.design}.json", "w"), indent=1)
    log(f"{args.design}: U_best={min(h['U'] for h in hist):.8e} after {len(hist)} evaluations")


if __name__ == "__main__":
    main()
