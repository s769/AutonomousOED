#!/usr/bin/env python
"""Standard-A objective with a velocity channel at every sensor of a set V (all 600 candidates for the
saturation bound of the certificates, CERTIFICATES.md), at any velocity noise ratio alpha:

    f(V) = nt tr(G2) + tr(Kt^-1 Mt)                      (VELOCITY_SCHUR.md, select_velocity.GreedyState)
    Lam Lam^T = I + s Gamma_red[V, V],  G2 = Lam^-1 Gamma2[V, V] Lam^-T
    u[i, m]  = sqrt(s) sum_j a[i, V_j] Lam^-1[m, j],   u2[i, m] = sum_j a2[i, V_j] Lam^-1[m, j]
    w2       = -sqrt(s) u2 + (s/2) G2 u
    Kt       = I + s (C - diag_cumsum(u_i^T u_i'))                  (= I + s A_S of AutInv K_schur.h5)
    Mt       = M + diag_cumsum(u_i^T w2_i' + w2_i^T u_i')

a, a2 carry the Lagrangian correction (- rho g Gamma_red / Gamma2) for Lagrangian pressure.  With
--vel-noise-ratio alpha (noise blockdiag(I_p, alpha I_v)) the velocity channels are whitened exactly as
select_velocity.Problem.set_velocity_tensors does (a, a2 x alpha^-1/2; Gamma_red, Gamma2 x 1/alpha), so the
formulas above hold unchanged; the matching AutInv operator is make_schur_k.py --vel-noise-ratio alpha.

Modes
  subset   --design FILE [--k K]: V = the first K sensors of the design; Kt and Mt dense on one GPU, f by
           Cholesky.  --greedy-check also evaluates select_velocity.GreedyState (fp64) on the same set.
  kschur   --kschur FILE: compare rows of C - diag_cumsum(u^T u) (V = all 600) with K_schur.h5 (flat);
           the file's vel_noise_ratio / schur_prior_scale attributes must match.
  full     --kinv FILE (form_K_inv_mp of K_schur.h5 at -pscal s): V = all 600, sum(Kt^-1 o Mt) over row
           strips split across MPI ranks (srun -n P, one GPU per rank).  --kschur FILE (optional) checks
           that the K_schur the inverse was formed from has the same alpha and prior scale.
"""
import argparse
import json
import math
import os
import re
import sys
import time

import h5py
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import aoed_paths  # noqa: E402
import select_velocity as sv  # noqa: E402

FILES, OUT = aoed_paths.FILES, aoed_paths.OUT


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("subset", "kschur", "full"))
    ap.add_argument("--tag", required=True, help="eul|lag _nt256|_nt420 (pressure part; velocity at every sensor)")
    ap.add_argument("--design", help="subset mode: design file (first column = sensors)")
    ap.add_argument("--k", type=int, help="subset mode: use only the first K sensors of the design")
    ap.add_argument("--greedy-check", action="store_true", help="subset mode: also GreedyState in fp64")
    ap.add_argument("--kinv", help="full mode: flat K~^-1 from form_K_inv_mp")
    ap.add_argument("--kschur", help="kschur mode (required) / full mode (attribute check): flat K_schur.h5")
    ap.add_argument("--rows", type=int, nargs="*", default=[0, 137, 311, 599])
    ap.add_argument("--out", required=True, help="JSON result")
    ap.add_argument("--r-sq", type=float, default=1e4)
    ap.add_argument("--vel-noise-ratio", type=float, default=1.0,
                    help="alpha = sigma_v^2 / sigma_p^2 (as select_velocity.py --vel_noise_ratio); default 1")
    args = ap.parse_args(argv)
    if not args.vel_noise_ratio > 0:
        ap.error("--vel-noise-ratio must be positive")
    if args.mode == "subset" and not args.design:
        ap.error("subset mode needs --design")
    if args.mode == "kschur" and not args.kschur:
        ap.error("kschur mode needs --kschur")
    if args.mode == "full" and not args.kinv:
        ap.error("full mode needs --kinv")
    return args


def check_kschur_attrs(path, alpha, s):
    """K_schur.h5 must have been built for this alpha and prior scale (make_schur_k.py attributes)."""
    with h5py.File(path, "r") as h:
        at = h["mat"].attrs
        a = float(at.get("vel_noise_ratio", 1.0))
        ps = float(at["schur_prior_scale"]) if "schur_prior_scale" in at else None
    if abs(a / alpha - 1) > 1e-12:
        raise SystemExit(f"{path}: vel_noise_ratio {a!r} != --vel-noise-ratio {alpha!r}")
    if ps is not None and abs(ps / s - 1) > 1e-12:
        raise SystemExit(f"{path}: schur_prior_scale {ps!r} != --r-sq {s!r}")
    return dict(vel_noise_ratio=a, schur_prior_scale=ps)


def main(argv=None):
    args = parse_args(argv)
    rank = int(os.environ.get("SLURM_PROCID", 0))
    size = int(os.environ.get("SLURM_NTASKS", 1))
    ngpu = torch.cuda.device_count()
    dev = torch.device(f"cuda:{int(os.environ.get('SLURM_LOCALID', 0)) % ngpu}")
    torch.cuda.set_device(dev)
    torch.set_grad_enabled(False)
    f64 = torch.float64
    s, rs, alpha = args.r_sq, math.sqrt(args.r_sq), float(args.vel_noise_ratio)
    t00 = time.time()

    def log(*a):
        print(f"[r{rank} {time.time() - t00:7.1f}s]", *a, flush=True)

    m = re.fullmatch(r"(eul|lag)_nt(\d+)", args.tag)
    if m is None:
        raise SystemExit(f"--tag {args.tag}: expected <eul|lag>_nt<nt> (velocity is added at every sensor)")
    eul, nt = m.group(1) == "eul", int(m.group(2))
    native = eul and nt == 420
    cfile = FILES + "/K_prior_4_2d_rebuilt.h5" if native else f"{OUT}/K_{args.tag}_2d.h5"
    mfile = f"{OUT}/M_{args.tag}_2d.h5"

    kschur_attrs = check_kschur_attrs(args.kschur, alpha, s) if args.kschur else None

    p = sv.Problem()
    p.device, p.nt, p.n, p.s = dev, nt, 600, s
    p.set_velocity_tensors(a=sv._load_npz(FILES + "/a_tensor_600_sensors.npz", "a_tensor"),
                           gamma=sv._load_npz(OUT + "/gamma_red_600_sensors.npz", "gamma"),
                           a2=sv._load_npz(OUT + "/a2_tensor_600_sensors.npz", "a2_tensor"),
                           gamma2=sv._load_npz(OUT + "/gamma2_red_600_sensors.npz", "gamma2"),
                           lagrangian=not eul, rho_g=sv.RHO_G, noise_ratio=alpha)

    if args.mode == "subset":
        V = np.loadtxt(args.design, usecols=0, ndmin=1).astype(int).tolist()
        if args.k:
            V = V[: args.k]
    else:
        V = list(range(600))
    k = len(V)
    Vt = torch.as_tensor(V, dtype=torch.long, device=dev)
    Lam = torch.linalg.cholesky(torch.eye(k, dtype=f64, device=dev) + s * p.gamma[Vt][:, Vt])

    def cond(X):  # X: (n, k, nt) -> sum_j X[i, j] Lam^-1[m, j]
        n_ = X.shape[0]
        Y = torch.linalg.solve_triangular(Lam, X.permute(1, 0, 2).reshape(k, n_ * nt), upper=False)
        return Y.view(k, n_, nt).permute(1, 0, 2).contiguous()

    u = rs * cond(p.a[Vt][:, Vt])  # rows i in V (pressure rows of the design = V)
    u2 = cond(p.a2[Vt][:, Vt])
    G2 = torch.linalg.solve_triangular(Lam, torch.linalg.solve_triangular(Lam, p.gamma2[Vt][:, Vt],
                                                                          upper=False).T, upper=False).T
    G2 = 0.5 * (G2 + G2.T)
    w2 = -rs * u2 + (0.5 * s) * torch.einsum("mp,ipt->imt", G2, u)
    first = nt * float(G2.diagonal().sum())
    del u2
    p.a = p.a2 = None
    torch.cuda.empty_cache()
    log(f"{args.mode} {args.tag}: k={k} nt={nt} alpha={alpha:g} first term nt tr(G2) = {first:.12g}")

    def corr_m(b):  # (nt, k nt) correction of the Mt row strip of design position b
        X = torch.einsum("mt,imz->itz", u[b], w2) + torch.einsum("mt,imz->itz", w2[b], u)
        return sv.diag_cumsum(X).permute(1, 0, 2).reshape(nt, k * nt)

    def corr_c(b):  # (nt, k nt): sum_m P(u[b, m], u[i', m])
        return sv.diag_cumsum(torch.einsum("mt,imz->itz", u[b], u)).permute(1, 0, 2).reshape(nt, k * nt)

    def strip2d(d, i, cols=None):  # row strip of sensor i of a 2-D OED file, columns of the sensors `cols`
        x = d[i * nt:(i + 1) * nt, :]
        if cols is not None:
            idx = (np.asarray(cols)[:, None] * nt + np.arange(nt)[None, :]).reshape(-1)
            x = x[:, idx]
        return torch.as_tensor(np.ascontiguousarray(x), device=dev).to(f64)

    def pread_strip(path, b, N):
        with h5py.File(path, "r") as h:
            d = h["mat"]
            assert d.shape[0] == N * N and int(d.attrs["obs_steps"]) == nt, (d.shape, N)
            off = int(d.id.get_offset())
        out = np.empty((nt, N))
        mv = memoryview(out).cast("B")
        fd = os.open(path, os.O_RDONLY)
        done = 0
        while done < mv.nbytes:
            done += os.preadv(fd, [mv[done:done + (1 << 30)]], off + 8 * b * nt * N + done)
        os.close(fd)
        return torch.as_tensor(out, device=dev)

    res = dict(mode=args.mode, tag=args.tag, k=k, nt=nt, s=s, vel_noise_ratio=alpha, first_term=first,
               c_file=cfile, m_file=mfile, kschur_attrs=kschur_attrs)
    N = k * nt
    if args.mode == "subset":
        Kt = torch.empty((N, N), dtype=f64, device=dev)
        Mt = torch.empty((N, N), dtype=f64, device=dev)
        with h5py.File(cfile, "r") as hc, h5py.File(mfile, "r") as hm:
            dc, dm = hc["K_matrix"], hm["M_matrix"]
            for b, i in enumerate(V):
                Kt[b * nt:(b + 1) * nt] = s * (strip2d(dc, i, V) - corr_c(b))
                Mt[b * nt:(b + 1) * nt] = strip2d(dm, i, V) + corr_m(b)
                if b % 25 == 0:
                    log(f"row {b}/{k}")
        Kt.diagonal().add_(1.0)
        Kt = 0.5 * (Kt + Kt.T)
        Mt = 0.5 * (Mt + Mt.T)
        L = torch.linalg.cholesky(Kt)
        del Kt
        torch.cuda.empty_cache()
        Kinv = torch.cholesky_inverse(L)
        del L
        second = float((Kinv * Mt).sum())
        del Kinv, Mt
        torch.cuda.empty_cache()
        res.update(design=args.design, second_term=second, f=first + second)
        log(f"subset f = {first + second:.13g}")
        if args.greedy_check:
            prob = sv.H5Problem(cfile, s, 0, 0, dev, f64, m_path=mfile, need_m=True)
            prob.set_velocity_tensors(a=sv._load_npz(FILES + "/a_tensor_600_sensors.npz", "a_tensor"),
                                      gamma=sv._load_npz(OUT + "/gamma_red_600_sensors.npz", "gamma"),
                                      a2=sv._load_npz(OUT + "/a2_tensor_600_sensors.npz", "a2_tensor"),
                                      gamma2=sv._load_npz(OUT + "/gamma2_red_600_sensors.npz", "gamma2"),
                                      lagrangian=not eul, rho_g=sv.RHO_G, noise_ratio=alpha)
            state = sv.GreedyState(prob, "aoptimal", "paired", f64, capacity=k, kt_host=True)
            for c in V:
                state.append(c, refresh=False)
            state.refresh()
            g = float(state.value)
            res.update(greedy_state_f=g, rel_diff=abs(g - res["f"]) / abs(g))
            log(f"GreedyState f = {g:.13g}, rel diff {res['rel_diff']:.2e}")
    elif args.mode == "kschur":
        with h5py.File(cfile, "r") as hc:
            dc = hc["K_matrix"]
            diffs = {}
            for b in args.rows:
                mine = strip2d(dc, b) - corr_c(b)
                ref = pread_strip(args.kschur, b, N)
                diffs[b] = dict(max_abs=float((mine - ref).abs().max()), max_ref=float(ref.abs().max()),
                                rel=float((mine - ref).abs().max() / ref.abs().max()))
                log(f"row strip {b}: {diffs[b]}")
        res.update(kschur=args.kschur, rows=diffs)
    else:
        tot = 0.0
        with h5py.File(mfile, "r") as hm:
            dm = hm["M_matrix"]
            for b in range(rank, k, size):
                kin = pread_strip(args.kinv, b, N)
                tot += float((kin * (strip2d(dm, b) + corr_m(b))).sum())
                if b < size * 3 or b % 100 == rank:
                    log(f"strip {b}")
        from mpi4py import MPI
        tot = MPI.COMM_WORLD.allreduce(tot, op=MPI.SUM)
        res.update(kinv=args.kinv, kschur=args.kschur, second_term=tot, f=first + tot, ranks=size)
    if rank == 0:
        res["seconds"] = round(time.time() - t00, 1)
        with open(args.out, "w") as fh:
            json.dump(res, fh, indent=1)
        log(json.dumps({k_: v for k_, v in res.items() if k_ != "rows"}))


if __name__ == "__main__":
    main()
