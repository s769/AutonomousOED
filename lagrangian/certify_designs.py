#!/usr/bin/env python
"""A posteriori certificates for greedy designs: marginal gains and relaxation gradients of every candidate
along the greedy prefixes of a design, with the bounds of ``certificates.py`` (see lagrangian/CERTIFICATES.md).

One design at a time on all MPI ranks (one GPU per rank, every rank keeps the retained state of the prefix,
as ``select_velocity.py`` does, and scores its own slice of the candidates):

    srun -n 16 --gpus-per-task=1 --gpu-bind=none python lagrangian/certify_designs.py \
        --design doptimal_eul_nt420 [--design ...] --out-dir <dir> [--stride 5] [--full-stride 25]

At each checkpoint |S| in {0, stride, 2 stride, ..., budget} it records f(S), Delta_c(S) = f(S + c) - f(S)
and the relaxation gradient d f / d w_c at w = 1_S for every candidate c outside S; at the --full-stride
checkpoints (pressure-only setups) also the gradients of the selected sensors.  Output per design:
<out-dir>/<design>.npz (raw arrays), <design>_checkpoints.csv, <design>.json (summary).
"""
import argparse
import csv
import json
import math
import os
import re
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import certificates as cert  # noqa: E402
import select_velocity as sv  # noqa: E402

FILES = sv.FILES
OUT = sv.OUT


def files(tag, vel_noise_ratio=1.0):
    """Operator files of a setup tag <eul|lag>_nt<nt>[_VP][_vnr<alpha>].  A _vnr<alpha> tag (a design selected
    by oed_run.py at velocity noise ratio alpha) is accepted only for _VP and only when vel_noise_ratio equals
    that alpha (certify_designs.py --vel-noise-ratio); otherwise it is refused rather than certified at another
    ratio."""
    m = re.fullmatch(r"(eul|lag)_nt(\d+)(_VP)?(?:_vnr([0-9.eE+-]+))?", tag)
    if not m:
        raise ValueError(f"bad tag {tag}")
    if m.group(4) is not None:
        try:
            a = float(m.group(4))
        except ValueError:
            raise ValueError(f"bad tag {tag}") from None
        if not m.group(3):
            raise ValueError(f"{tag}: _vnr needs the paired velocity setup (_VP)")
        if a != float(vel_noise_ratio):
            raise ValueError(f"{tag} was selected at velocity noise ratio {a:g}: certify it with "
                             f"--vel-noise-ratio {a:g} (got {float(vel_noise_ratio):g})")
    eul, nt, paired = m.group(1) == "eul", int(m.group(2)), bool(m.group(3))
    base = f"{m.group(1)}_nt{nt}"
    native = eul and nt == 420
    k = FILES + "/K_prior_4_2d_rebuilt.h5" if native else f"{OUT}/K_{base}_2d.h5"
    b = FILES + "/GFqs_prior_4_2d.h5" if native else f"{OUT}/B_{base}.h5"
    return k, b, {o: f"{OUT}/{pre}_{base}_2d.h5" for o, pre in M_PREFIX.items()}, (not eul), paired


M_PREFIX = {"aoptimal": "M", "adisp": "M_disp", "ahist": "M_hist"}


def split_name(name):
    for o in sorted(sv.OBJECTIVES, key=len, reverse=True):
        if name.startswith(o + "_"):
            return o, name[len(o) + 1:]
    raise ValueError(f"cannot parse design name {name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--design", action="append", required=True, help="<objective>_<tag> (designs/<name>.txt)")
    ap.add_argument("--designs-dir", default=OUT + "/designs")
    ap.add_argument("--out-dir", default=OUT + "/certificates/runs")
    ap.add_argument("--r-sq", type=float, default=1e4)
    ap.add_argument("--budget", type=int, default=175)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--full-stride", type=int, default=25,
                    help="checkpoints where the selected sensors' gradients are computed too (pressure-only)")
    ap.add_argument("--max-size", type=int, default=None, help="stop after this prefix size (tests)")
    ap.add_argument("--precision", choices=("single", "double"), default="single")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--checkpoints", type=int, nargs="*", default=None,
                    help="explicit prefix sizes (instead of --stride)")
    ap.add_argument("--as", dest="as_", default=None, metavar="OBJECTIVE_TAG",
                    help="evaluate the sensor lists of the --design files under this objective and setup "
                         "(U(S) is a valid bound for any set S); output name <as>__<design>")
    ap.add_argument("--vel-noise-ratio", type=float, default=1.0,
                    help="velocity / pressure noise variance ratio alpha for the _VP setups (noise blockdiag(I, alpha I), "
                         "as select_velocity.py --vel_noise_ratio); default 1")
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
    dtype = torch.float64 if args.precision == "double" else torch.float32
    s, k_budget = float(args.r_sq), int(args.budget)
    os.makedirs(args.out_dir, exist_ok=True)
    t00 = time.time()

    def log(*a):
        if rank == 0:
            print(f"[{time.time() - t00:8.1f}s]", *a, flush=True)

    gq = None
    for dname in args.design:
        name = dname if args.as_ is None else f"{args.as_}__{dname}"
        obj, tag = split_name(dname if args.as_ is None else args.as_)
        out_json = f"{args.out_dir}/{name}.json"
        if os.path.exists(out_json) and not args.redo:
            prev = json.load(open(out_json)).get("vel_noise_ratio")
            if prev is not None and float(prev) != args.vel_noise_ratio:
                raise SystemExit(f"{out_json} was computed with vel_noise_ratio {prev}: use another --out-dir")
            log(f"{name}: done already")
            continue
        S = np.loadtxt(f"{args.designs_dir}/{dname}.txt", usecols=0, ndmin=1).astype(int).tolist()[:k_budget]
        kf, bf, mf, lag, paired = files(tag, args.vel_noise_ratio)
        goal, stda = obj in ("qoi", "aqoi"), obj in sv.STDA_WEIGHT
        mf = mf.get(obj)
        prob = None
        n_probe = None
        import h5py
        with h5py.File(kf, "r") as h:
            d = h["K_matrix" if "K_matrix" in h else list(h.keys())[0]]
            n_probe = d.shape[0] // d.chunks[0]
        per = math.ceil(n_probe / size)
        lo, hi = min(n_probe, rank * per), min(n_probe, (rank + 1) * per)
        prob = sv.H5Problem(kf, s, lo, hi, dev, dtype, b_path=bf, m_path=mf, need_b=goal, need_m=stda)
        if stda:
            sv.check_m_weight(prob.dm.attrs, obj, mf)
        n, nt = prob.n, prob.nt
        if obj == "qoi":
            if gq is None:
                with h5py.File(FILES + "/Kq_prior_4.h5", "r") as h:
                    gq = h["mat"][:]
            nqt = int(round(math.sqrt(gq.size)))
            prob.Gq = torch.as_tensor(gq.reshape(nqt, nqt), dtype=torch.float64, device=dev)
        if paired:
            vel = dict(a=sv._load_npz(FILES + "/a_tensor_600_sensors.npz", "a_tensor"),
                       gamma=sv._load_npz(OUT + "/gamma_red_600_sensors.npz", "gamma"), lagrangian=lag,
                       rho_g=sv.RHO_G, noise_ratio=args.vel_noise_ratio)
            if goal:
                vel["aq"] = sv._load_npz(OUT + "/aq_tensor_600_sensors.npz", "aq_tensor")
            if stda:
                vel["a2"] = sv._load_npz(OUT + "/a2_tensor_600_sensors.npz", "a2_tensor")
                vel["gamma2"] = sv._load_npz(OUT + "/gamma2_red_600_sensors.npz", "gamma2")
            prob.set_velocity_tensors(**vel)
            del vel
        top = min(len(S), args.max_size or len(S))
        state = sv.GreedyState(prob, obj, "paired" if paired else "none", dtype, capacity=max(top, 1),
                               kt_host=stda and paired, param_steps=sv.PARAM_STEPS)
        prob.Gq = None
        cps = sorted(set(range(0, top + 1, args.stride)) | {top}) if args.checkpoints is None \
            else sorted({c for c in args.checkpoints if 0 <= c <= top})
        log(f"{name}: obj={obj} tag={tag} n={n} nt={nt} |S|={len(S)} checkpoints={len(cps)} ranks={size}")
        G = np.full((len(cps), n), np.nan)   # marginal gains
        D = np.full((len(cps), n), np.nan)   # relaxation gradients (unselected)
        DS = np.full((len(cps), n), np.nan)  # relaxation gradients (selected, full-stride checkpoints)
        fvals = np.full(len(cps), np.nan)
        nfail = np.zeros(len(cps), dtype=int)
        rows = []
        pos = 0
        for ci, cp in enumerate(cps):
            t0 = time.time()
            for c in S[pos:cp]:
                state.append(c, refresh=False)
            pos = cp
            state.refresh()
            t_rep = time.time() - t0
            # objective of the prefix
            if stda:
                nn = cp * nt
                panels = [(c0, min(nn, c0 + nt)) for c0 in range(0, nn, nt)]
                part = cert.trace_kinv_m(state, panels[rank::size]) if cp else 0.0
                tr = comm.allreduce(part, op=MPI.SUM)
                g2 = state.tw.trace * float(state.G2.diagonal().sum()) if paired else 0.0
                f_S = g2 + tr
            else:
                f_S = float(state.value)
            taken = set(S[:cp])
            t1 = time.time()
            loc = cert.scan_candidates(state, [c for c in range(lo, hi) if c not in taken])
            t_scan = time.time() - t1
            # selected sensors' gradients (pressure-only, full-stride checkpoints)
            sel = {}
            if (not paired) and cp and (cp % args.full_stride == 0 or cp == top):
                if state.goal:  # one solve with nqt right-hand sides: rank 0 only
                    sel = cert.selected_gradients(state, list(range(cp))) if rank == 0 else {}
                else:
                    sel = cert.selected_gradients(state, list(range(cp))[rank::size])
            allloc = comm.gather(loc, root=0)
            allsel = comm.gather(sel, root=0)
            if rank == 0:
                for part in allloc:
                    for c, v, g in part:
                        G[ci, c] = v if math.isfinite(v) else np.nan
                        D[ci, c] = g
                        if not math.isfinite(v):
                            nfail[ci] += 1
                for part in allsel:
                    for j, g in part.items():
                        DS[ci, S[j]] = g
                fvals[ci] = f_S
                unsel = np.array([c for c in range(n) if c not in taken])
                gains = G[ci, unsel].copy()
                grads = D[ci, unsel].copy()
                # a failed candidate (non-PD Schur block in fp32) gets its gradient as gain bound:
                # Delta_c(S) <= d f / d w_c (concavity along e_c), valid for every objective
                bad = ~np.isfinite(gains)
                gains[bad] = grads[bad]
                neg = int((gains < 0).sum())
                k_top = cert.topk_sum(np.maximum(gains, 0.0), k_budget)
                g_top = cert.topk_sum(np.maximum(grads, 0.0), k_budget)
                row = dict(size=cp, f=f_S, topk_gain=k_top, U_marg=f_S + k_top,
                           max_gain=float(np.max(gains)) if gains.size else 0.0,
                           n_neg_clamped=neg, n_fail=int(bad.sum()),
                           topk_grad_unsel=g_top, FW_unsel=f_S + g_top,
                           sum_grad_sel=None, FW_full=None,
                           replay_s=round(t_rep, 1), scan_s=round(t_scan, 1))
                if cp and not paired and np.isfinite(DS[ci, S[:cp]]).all():
                    gall = np.where(np.isfinite(D[ci]), D[ci], DS[ci])
                    w = np.zeros(n)
                    w[S[:cp]] = 1.0
                    row["sum_grad_sel"] = float(DS[ci, S[:cp]].sum())
                    row["FW_full"] = cert.frank_wolfe_bound(f_S, gall, w, k_budget)
                if cp == 0:
                    row["sum_grad_sel"] = 0.0
                    row["FW_full"] = row["FW_unsel"]
                rows.append(row)
                log(f"{name} |S|={cp}: f={f_S:.8e} U_marg={row['U_marg']:.8e} FW_unsel={row['FW_unsel']:.6e}"
                    f" FW_full={row['FW_full']} fail={row['n_fail']} neg={neg} replay={t_rep:.0f}s scan={t_scan:.0f}s")
                if cp != cps[-1]:  # scratch writes are slow: write the files once, at the end
                    continue
                np.savez(f"{args.out_dir}/{name}.npz", sizes=np.array(cps), S=np.array(S), f=fvals, gains=G,
                         grads=D, grads_sel=DS, nfail=nfail)
                with open(f"{args.out_dir}/{name}_checkpoints.csv", "w", newline="") as fh:
                    wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                    wr.writeheader()
                    wr.writerows(rows)
        if rank == 0:
            fin = rows[-1]["f"]
            u_marg = min(r["U_marg"] for r in rows)
            fw = min([r["FW_unsel"] for r in rows] + [r["FW_full"] for r in rows if r["FW_full"] is not None])
            summ = dict(design=name, objective=obj, tag=tag, r_sq=s, budget=k_budget, size=top,
                        precision=args.precision, ranks=size, f_final=fin,
                        vel_noise_ratio=(args.vel_noise_ratio if paired else None),
                        U_marg_best=u_marg, U_marg_best_size=min(rows, key=lambda r: r["U_marg"])["size"],
                        ratio_marg=fin / u_marg, FW_best=fw, ratio_FW=fin / fw,
                        marg_bound_rigorous=(obj == "doptimal"),
                        violations=cert.submodularity_violations(G),
                        seconds=round(time.time() - t00, 1), checkpoints=rows)
            json.dump(summ, open(out_json, "w"), indent=1)
            log(f"{name}: f={fin:.8e} U_marg={u_marg:.8e} ratio={fin / u_marg:.4f} FW={fw:.6e} "
                f"ratio_FW={fin / fw:.4f} viol={summ['violations']['violations']}/{summ['violations']['pairs']}")
        state = None
        prob.close()
        prob = None
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        comm.Barrier()
    log("done")


if __name__ == "__main__":
    main()
