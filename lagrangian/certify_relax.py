#!/usr/bin/env python
"""Tighten the Frank-Wolfe (concave relaxation) bound of a pressure-only design by ascent on fractional
sensor weights (CERTIFICATES.md, (B1)).

The relaxation weights w scale the noise precision of every row of a sensor; with support T (the design
plus the next-best candidates) the weighted objective is the ordinary one of the rescaled operators
C_ij -> sqrt(w_i w_j) C_ij, B_i -> sqrt(w_i) B_i, M likewise, so ``select_velocity.GreedyState`` evaluates
f(w) on the support and the candidate gradients (weight 1 in the wrapper = derivative at w_c = 0); the
support gradients are ``certificates.selected_gradients`` / w_j.  Frank-Wolfe on {w in [0, 1]^T, sum w = k}
with a short line search; every iterate gives the valid bound f(w) + top-k(grad over all n) - grad . w.

    srun -n 4 --gpus-per-task=1 --gpu-bind=none python lagrangian/certify_relax.py --design aqoi_lag_nt256 \
        --extra 75 --iters 6 --out-dir <dir>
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


class WeightedProblem:
    """Rescales the blocks of a pressure-only Problem by sqrt sensor weights (weight 1 where w is unset)."""

    def __init__(self, prob, w):
        self.p, self.w = prob, np.asarray(w, dtype=float)
        for a in ("n", "nt", "s", "nqt", "device", "Gq", "a", "gamma", "aq", "a2", "gamma2", "noise_ratio"):
            setattr(self, a, getattr(prob, a, None))

    @property
    def sel(self):
        return self.p.sel

    def register(self, c):
        self.p.register(c)

    def _sw(self, idx):
        return torch.as_tensor(np.sqrt(np.where(self.w[idx] > 0, self.w[idx], 1.0)), device=self.device)

    def _cross(self, x, c):
        sj = self._sw(np.asarray(self.p.sel, dtype=int)).to(x.dtype)
        return x * (sj[:, None, None] * float(self._sw([c])[0]))

    def k_cross(self, c):
        return self._cross(self.p.k_cross(c), c)

    def m_cross(self, c):
        return self._cross(self.p.m_cross(c), c)

    def k_diag(self, c):
        return self.p.k_diag(c) * float(self._sw([c])[0]) ** 2

    def m_diag(self, c):
        return self.p.m_diag(c) * float(self._sw([c])[0]) ** 2

    def b_rows(self, c):
        return self.p.b_rows(c) * float(self._sw([c])[0])

    def host_cache_gb(self):
        return self.p.host_cache_gb()

    def close(self):
        self.p.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--design", required=True)
    ap.add_argument("--designs-dir", default=sv.OUT + "/designs")
    ap.add_argument("--runs-dir", default=sv.OUT + "/certificates/runs", help="certify_designs.py output "
                    "(the gains at the full design pick the extra support candidates)")
    ap.add_argument("--out-dir", default=sv.OUT + "/certificates/relax")
    ap.add_argument("--r-sq", type=float, default=1e4)
    ap.add_argument("--budget", type=int, default=175)
    ap.add_argument("--extra", type=int, default=75, help="support = design + this many next-best candidates")
    ap.add_argument("--iters", type=int, default=6)
    ap.add_argument("--gammas", type=float, nargs="*", default=[0.05, 0.15, 0.35, 0.7])
    args = ap.parse_args()

    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    torch.set_grad_enabled(False)
    ngpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    dev = torch.device(f"cuda:{int(os.environ.get('SLURM_LOCALID', 0)) % ngpu}" if ngpu else "cpu")
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    s, k = float(args.r_sq), int(args.budget)
    obj, tag = split_name(args.design)
    kf, bf, mf, lag, paired = files(tag)
    if paired:
        raise SystemExit("certify_relax.py handles pressure-only setups")
    goal, stda = obj in ("qoi", "aqoi"), obj == "aoptimal"
    os.makedirs(args.out_dir, exist_ok=True)
    t00 = time.time()

    def log(*a):
        if rank == 0:
            print(f"[{time.time() - t00:8.1f}s]", *a, flush=True)

    S = np.loadtxt(f"{args.designs_dir}/{args.design}.txt", usecols=0, ndmin=1).astype(int)[:k]
    run = np.load(f"{args.runs_dir}/{args.design}.npz")
    last = int(np.nonzero(run["sizes"] == k)[0][0])
    gains = np.nan_to_num(run["gains"][last], nan=-np.inf)
    gains[S] = -np.inf
    T = [int(c) for c in S] + [int(c) for c in np.argsort(-gains)[: args.extra]]
    gq = None
    if obj == "qoi":
        import h5py
        with h5py.File(sv.FILES + "/Kq_prior_4.h5", "r") as h:
            gq = h["mat"][:]

    n_all = None

    def evaluate(w, want_grads):
        """f(w) (support = T entries with w > 0), and if asked the gradient for every sensor."""
        nonlocal n_all
        sup = [c for c in T if w[c] > 0]
        import h5py
        with h5py.File(kf, "r") as h:
            d = h["K_matrix" if "K_matrix" in h else list(h.keys())[0]]
            n = d.shape[0] // d.chunks[0]
        n_all = n
        per = math.ceil(n / size)
        lo, hi = min(n, rank * per), min(n, (rank + 1) * per)
        base = sv.H5Problem(kf, s, lo, hi, dev, torch.float32, b_path=bf, m_path=mf, need_b=goal, need_m=stda)
        if gq is not None:
            nq = int(round(math.sqrt(gq.size)))
            base.Gq = torch.as_tensor(gq.reshape(nq, nq), dtype=torch.float64, device=dev)
        prob = WeightedProblem(base, w)
        st = sv.GreedyState(prob, obj, "none", torch.float32, capacity=len(sup))
        for c in sup:
            st.append(c, refresh=False)
        st.refresh()
        if stda:
            nn = len(sup) * st.nt
            panels = [(c0, min(nn, c0 + st.nt)) for c0 in range(0, nn, st.nt)]
            f = comm.allreduce(cert.trace_kinv_m(st, panels[rank::size]), op=MPI.SUM)
        else:
            f = float(st.value)
        grad = None
        if want_grads:
            sset = set(sup)
            loc = cert.scan_candidates(st, [c for c in range(lo, hi) if c not in sset])
            if goal:
                sel = cert.selected_gradients(st, list(range(len(sup)))) if rank == 0 else {}
            else:
                sel = cert.selected_gradients(st, list(range(len(sup)))[rank::size])
            allloc, allsel = comm.gather(loc, root=0), comm.gather(sel, root=0)
            if rank == 0:
                grad = np.full(n, np.nan)
                for part in allloc:
                    for c, _, g in part:
                        grad[c] = g
                for part in allsel:
                    for j, g in part.items():
                        grad[sup[j]] = g / w[sup[j]]
            grad = comm.bcast(grad, root=0)
        st = None
        prob.close()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        return f, grad

    w = np.zeros(1 << 20)  # resized after the first evaluation
    w = np.zeros(600)
    w[S] = 1.0
    hist = []
    best = math.inf
    for it in range(args.iters + 1):
        t0 = time.time()
        f, g = evaluate(w, True)
        ub = cert.frank_wolfe_bound(f, g, w, k)
        best = min(best, ub)
        rec = dict(it=it, f=f, bound=ub, best=best, support=int((w > 0).sum()), seconds=round(time.time() - t0, 1))
        hist.append(rec)
        log(f"{args.design} it={it}: f(w)={f:.8e} FW bound={ub:.8e} best={best:.8e} "
            f"support={rec['support']} ({rec['seconds']}s)")
        if rank == 0:
            json.dump(dict(design=args.design, support=T, history=hist, best_bound=best, w=w.tolist()),
                      open(f"{args.out_dir}/{args.design}.json", "w"), indent=1)
        if it == args.iters:
            break
        gT = np.array([g[c] for c in T])
        v = np.zeros_like(w)
        v[[T[i] for i in np.argsort(-gT)[:k]]] = 1.0
        best_f, best_w = f, None
        for gam in args.gammas:
            w2 = (1 - gam) * w + gam * v
            f2, _ = evaluate(w2, False)
            log(f"   gamma={gam}: f={f2:.8e}")
            if f2 > best_f:
                best_f, best_w = f2, w2
        if best_w is None:
            log("   no ascent on the step grid; stopping")
            break
        w = best_w
    log("done")


if __name__ == "__main__":
    main()
