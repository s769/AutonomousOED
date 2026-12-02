#!/usr/bin/env python
"""Frank-Wolfe bound of the concave relaxation at the fully spread point w = t 1_V (t = k / n), from an
explicit inverse Kt^-1 = (I + t s C_V)^-1 of the all-candidate data covariance (AutonomousInversion
form_K_inv_mp with -pscal t*s on the 600-sensor K file; flat, sensor-major).  CERTIFICATES.md, (B1) / 4b.

With all weights equal to t, K_w = I/t + s C = Kt / t, the posterior cross-covariance of sensor i with the
QoI is Z_i = (Kt^-1 B)_i, and (CERTIFICATES.md, (F2)):

    goal A:  f(w) = t tr(B^T Kt^-1 B),               d f / d w_i = ||Z_i||_F^2
    goal D:  f(w) = log det Gq - log det Gp,  Gp = Gq - t s B^T Kt^-1 B,   d f / d w_i = s tr(Gp^-1 Z_i^T Z_i)
    D:                                               d f / d w_i = (nt - tr (Kt^-1)_ii) / t
    bound:   OPT_k <= f(w) + (sum of the k largest gradients) - t sum_i gradient_i

f(w) is itself a lower bound on max_{P_k} f (section 4b).  MPI ranks take sensor row strips of Kt^-1
(GPU per rank); B (n nt x nqt, fp64) is broadcast from rank 0.

    srun -n 8 --gpus-per-task=1 python lagrangian/certify_spread.py --kinv <Kt^-1 h5> --tag eul_nt256 --t <t> \
        --out <json>
"""
import argparse
import json
import math
import os
import sys
import time

import h5py
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "lagrangian"))
import certificates as cert  # noqa: E402
import select_velocity as sv  # noqa: E402
from certify_designs import files  # noqa: E402


def strip_terms(strip, b, B, nt, t, BtZ):
    """Sensor b's row strip of Kt^-1 (nt, N): returns Z_b = (Kt^-1 B)_b and the D gradient
    (nt - tr (Kt^-1)_bb) / t, and accumulates B_b^T Z_b into BtZ (sum over b: B^T Kt^-1 B)."""
    Zb = strip @ B
    gD = (nt - float(strip[:, b * nt:(b + 1) * nt].diagonal().sum())) / t
    BtZ.addmm_(B[b * nt:(b + 1) * nt].T, Zb)
    return Zb, gD


def goal_terms(BtZ, Gq, Z, t, s):
    """Goal-A / goal-D values at w = t 1 and their gradients from B^T Kt^-1 B and the Z_b (dict b -> Z_b)."""
    dev = BtZ.device
    BtZ = 0.5 * (BtZ + BtZ.T)  # = B^T Kt^-1 B
    Gq = 0.5 * (Gq + Gq.T)
    fA = t * float(BtZ.diagonal().sum())
    Gp = Gq - (t * s) * BtZ
    Lq = torch.linalg.cholesky(Gq)
    Lp = torch.linalg.cholesky(Gp)
    fD_goal = float(2 * torch.log(Lq.diagonal()).sum() - 2 * torch.log(Lp.diagonal()).sum())
    gA, gQ = {}, {}
    for b, Zb in Z.items():
        Zb = Zb.to(dev)
        gA[b] = float((Zb ** 2).sum())
        gQ[b] = s * float((torch.linalg.solve_triangular(Lp, Zb.T, upper=False) ** 2).sum())
    return fA, fD_goal, gA, gQ


def spread_bounds(G, fA, fD_goal, t, k):
    """Output blocks (aqoi, qoi, doptimal, grads) from the gradient arrays G[objective] (length n)."""
    n = len(G["doptimal"])
    w = np.full(n, t)
    if abs(w.sum() - k) > 1e-9 * k:
        raise SystemExit("t n != k")
    return dict(aqoi=dict(f_w=fA, FW_bound=cert.frank_wolfe_bound(fA, G["aqoi"], w, k),
                          grad_min=float(G["aqoi"].min()), grad_max=float(G["aqoi"].max())),
                qoi=dict(f_w=fD_goal, FW_bound=cert.frank_wolfe_bound(fD_goal, G["qoi"], w, k),
                         grad_min=float(G["qoi"].min()), grad_max=float(G["qoi"].max())),
                doptimal=dict(grad_min=float(G["doptimal"].min()), grad_max=float(G["doptimal"].max()),
                              topk_minus_mean=float(cert.topk_sum(G["doptimal"], k) - t * G["doptimal"].sum())),
                grads={key: v.tolist() for key, v in G.items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kinv", required=True)
    ap.add_argument("--tag", required=True, help="pressure-only setup (B file and nt)")
    ap.add_argument("--t", type=float, required=True, help="common weight t = k / n (Kt^-1 = (I + t s C)^-1)")
    ap.add_argument("--r-sq", type=float, default=1e4)
    ap.add_argument("--budget", type=int, default=175)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    torch.set_grad_enabled(False)
    ngpu = torch.cuda.device_count()
    dev = torch.device(f"cuda:{int(os.environ.get('SLURM_LOCALID', 0)) % ngpu}" if ngpu else "cpu")
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    s, t, k = float(args.r_sq), float(args.t), int(args.budget)
    kf, bf, mf, lag, paired = files(args.tag)
    if paired:
        raise SystemExit("pressure-only setups only")
    t00 = time.time()

    def log(*a):
        if rank == 0:
            print(f"[{time.time() - t00:8.1f}s]", *a, flush=True)

    with h5py.File(args.kinv, "r") as h:
        d = h["mat"]
        N = int(round(d.shape[0] ** 0.5))
        nt = int(d.attrs["obs_steps"])
        ps = float(d.attrs["prior_scale"])
        off = int(d.id.get_offset())
    if abs(ps - t * s) > 1e-6 * t * s:
        raise SystemExit(f"{args.kinv}: prior_scale {ps} != t s = {t * s}")
    n = N // nt
    # B (N, nqt) fp64, read by rank 0 and broadcast in pieces
    if rank == 0:
        with h5py.File(bf, "r", rdcc_nbytes=0) as h:
            db = h["B" if "B" in h else list(h.keys())[0]]
            assert db.shape[0] == N, (db.shape, N)
            nqt = db.shape[1]
            Bh = sv.read_chunked(db, 0, N, 0, nqt, np.float64)
    else:
        nqt, Bh = None, None
    nqt = comm.bcast(nqt, root=0)
    if rank:
        Bh = np.empty((N, nqt))
    step = 4096
    for r0 in range(0, N, step):
        comm.Bcast(Bh[r0:r0 + step], root=0)
    B = torch.from_numpy(Bh).to(dev)
    del Bh
    log(f"B {N} x {nqt} on every rank; Kt^-1 {N}^2 (n={n}, nt={nt}), t={t:.6g}")
    fd = os.open(args.kinv, os.O_RDONLY)
    mine = list(range(rank, n, size))
    Z = {}
    gD = {}
    BtZ = torch.zeros((nqt, nqt), dtype=torch.float64, device=dev)
    buf = np.empty((nt, N))
    for j, b in enumerate(mine):
        mv = memoryview(buf).cast("B")
        done, base = 0, off + 8 * b * nt * N
        while done < mv.nbytes:
            done += os.preadv(fd, [mv[done:done + (1 << 30)]], base + done)
        strip = torch.from_numpy(buf).to(dev)  # rows of sensor b
        Zb, gD[b] = strip_terms(strip, b, B, nt, t, BtZ)
        Z[b] = Zb.cpu()
        if rank == 0 and j % 10 == 0:
            log(f"strip {j + 1}/{len(mine)}")
    os.close(fd)
    comm.Allreduce(MPI.IN_PLACE, BtZ_h := BtZ.cpu().numpy(), op=MPI.SUM)
    BtZ = torch.from_numpy(BtZ_h).to(dev)
    with h5py.File(sv.FILES + "/Kq_prior_4.h5", "r") as h:
        Gq = torch.as_tensor(h["mat"][:].reshape(nqt, nqt), dtype=torch.float64, device=dev)
    fA, fD_goal, gA, gQ = goal_terms(BtZ, Gq, Z, t, s)
    allg = comm.gather((gD, gA, gQ), root=0)
    if rank == 0:
        G = {key: np.full(n, np.nan) for key in ("doptimal", "aqoi", "qoi")}
        for dd, aa, qq in allg:
            for b in dd:
                G["doptimal"][b], G["aqoi"][b], G["qoi"][b] = dd[b], aa[b], qq[b]
        res = dict(tag=args.tag, t=t, n=n, nt=nt, kinv=args.kinv, seconds=round(time.time() - t00, 1),
                   **spread_bounds(G, fA, fD_goal, t, k))
        json.dump(res, open(args.out, "w"))
        log(json.dumps({key: res[key] for key in ("aqoi", "qoi", "doptimal")}))


if __name__ == "__main__":
    main()
