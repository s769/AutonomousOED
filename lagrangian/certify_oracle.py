#!/usr/bin/env python
"""QoI-sufficient ("oracle nuisance") upper bounds for the goal-oriented objectives of one observation setup,
plus the prior-saturation bound of goal A and a spectral check of the submodularity-ratio route.
See lagrangian/CERTIFICATES.md (sections 4-6).  One GPU per setup, fp64; B is held in GPU memory
(n nt x nqt; 18 GB for 600 x 420 x 8820, twice that with velocity rows).

    srun -n 8 --gpus-per-task=1 --gpu-bind=none python lagrangian/certify_oracle.py --tags <tag> ... \
        --out-dir <dir> [--budget 175] [--fw-iters 60]

Per tag (task i takes tags[i::ntasks]) writes <out-dir>/oracle_<tag>.json:
  goalD: greedy on the submodular oracle g_D with U(S_j) = g_D(S_j) + top-k marginals at every step
         (best = rigorous upper bound on the goal D optimum), Frank-Wolfe bound of the g_D relaxation;
  goalA: Frank-Wolfe bound of the concave g_A relaxation (best iterate), and tr(Gamma_q)/s;
  values of g_D, g_A at the designs of the setup (and uniform175), for reference;
  s * max_i lambda_max(C_ii) (pressure blocks) for the Bian et al. submodularity-ratio bound.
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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import certificates as cert  # noqa: E402
import select_velocity as sv  # noqa: E402

FILES, OUT = sv.FILES, sv.OUT


def tag_files(tag):
    m = re.fullmatch(r"(eul|lag)_nt(\d+)(_VP)?", tag)
    eul, nt, paired = m.group(1) == "eul", int(m.group(2)), bool(m.group(3))
    base = f"{m.group(1)}_nt{nt}"
    native = eul and nt == 420
    k = FILES + "/K_prior_4_2d_rebuilt.h5" if native else f"{OUT}/K_{base}_2d.h5"
    b = FILES + "/GFqs_prior_4_2d.h5" if native else f"{OUT}/B_{base}.h5"
    return k, b, nt, paired


def load_B(b_path, nt_obs, device, log):
    """Per-sensor pressure/QoI cross-covariance (n, nt, nqt) fp64 on the device."""
    with h5py.File(b_path, "r", rdcc_nbytes=0) as h:
        d = h["B" if "B" in h else list(h.keys())[0]]
        N, nqt = d.shape
        n = N // nt_obs
        out = torch.empty((n, nt_obs, nqt), dtype=torch.float64, device=device)
        rows_per = max(1, 16)
        for i0 in range(0, n, rows_per):
            i1 = min(n, i0 + rows_per)
            blk = sv.read_chunked(d, i0 * nt_obs, i1 * nt_obs, 0, nqt, np.float64)
            out[i0:i1] = torch.from_numpy(blk).to(device).view(i1 - i0, nt_obs, nqt)
            if i0 % 160 == 0:
                log(f"  B rows of sensors < {i1} read")
    return out


def velocity_rows(aq, nt, device):
    """cov(v_j(t'), q(t'')) = aq[q, j, t'' - t'] (t'' >= t'), t' < nt: (n, nt, nq ntq)."""
    aq = torch.as_tensor(aq, dtype=torch.float64, device=device)
    nq, n, ntq = aq.shape
    out = torch.empty((n, nt, nq * ntq), dtype=torch.float64, device=device)
    for j in range(n):
        out[j] = sv.toeplitz(aq[:, j], ntq, nt).permute(2, 0, 1).reshape(nt, nq * ntq)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--out-dir", default=OUT + "/certificates/oracle")
    ap.add_argument("--designs-dir", default=OUT + "/designs")
    ap.add_argument("--r-sq", type=float, default=1e4)
    ap.add_argument("--budget", type=int, default=175)
    ap.add_argument("--fw-iters", type=int, default=60)
    ap.add_argument("--fw-iters-D", type=int, default=20)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--greedy-max", type=int, default=None,
                    help="continue the oracle greedy beyond the budget (U(S) is valid for any S)")
    args = ap.parse_args()
    rank = int(os.environ.get("SLURM_PROCID", 0))
    ntasks = int(os.environ.get("SLURM_NTASKS", 1))
    ngpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    dev = torch.device(f"cuda:{int(os.environ.get('SLURM_LOCALID', 0)) % ngpu}" if ngpu else "cpu")
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    torch.set_grad_enabled(False)
    os.makedirs(args.out_dir, exist_ok=True)
    s, k = float(args.r_sq), int(args.budget)
    t00 = time.time()

    def log(*a):
        print(f"[r{rank} {time.time() - t00:8.1f}s]", *a, flush=True)

    with h5py.File(FILES + "/Kq_prior_4.h5", "r") as h:
        gq = h["mat"][:]
    nqt = int(round(math.sqrt(gq.size)))
    gq = gq.reshape(nqt, nqt)
    for tag in args.tags[rank::ntasks]:
        out = f"{args.out_dir}/oracle_{tag}.json"
        res = json.load(open(out)) if os.path.exists(out) else {"tag": tag, "r_sq": s, "budget": k}
        kf, bf, nt, paired = tag_files(tag)
        log(f"{tag}: reading B from {bf}")
        B = load_B(bf, nt, dev, log)
        if paired:
            aq = sv._load_npz(OUT + "/aq_tensor_600_sensors.npz", "aq_tensor")
            B = torch.cat([B, velocity_rows(aq, nt, dev)], 1)
            del aq
        n = B.shape[0]
        Gq = torch.as_tensor(gq, dtype=torch.float64, device=dev)
        Lq = torch.linalg.cholesky(0.5 * (Gq + Gq.T))
        del Gq
        # Z_i = B_i Lq^-T, in place, sensor chunks
        for a in range(0, n, args.chunk):
            blk = B[a: a + args.chunk]
            nc, r, m = blk.shape
            blk.copy_(torch.linalg.solve_triangular(Lq, blk.reshape(nc * r, m).T, upper=False).T.reshape(nc, r, m))
        orc = cert.QoiOracle(B, Lq, s, chunk=args.chunk)
        res["trace_Gq_over_s"] = orc.trgq / s
        log(f"{tag}: Z ready ({n} x {B.shape[1]} x {B.shape[2]}), tr(Gq)/s = {orc.trgq / s:.8e}")

        # reference values at the designs of this setup
        ref = {}
        designs = {f"{o}_{tag}": f"{args.designs_dir}/{o}_{tag}.txt" for o in sv.OBJECTIVES}
        designs["uniform175"] = f"{args.designs_dir}/uniform175.txt"
        for name, path in designs.items():
            if not os.path.exists(path):
                continue
            S = np.loadtxt(path, usecols=0, ndmin=1).astype(int)[:k]
            w = np.zeros(n)
            w[S] = 1.0
            gD, gA, _ = orc.values(orc.H(w))
            ref[name] = dict(gD=gD, gA=gA)
        res["oracle_values_at_designs"] = ref
        json.dump(res, open(out, "w"), indent=1)

        if "goalD_greedy" not in res or (args.greedy_max and len(res["goalD_greedy"]["rows"]) < args.greedy_max + 1):
            Sg, rows = orc.greedy_D(k, log=log, max_size=args.greedy_max)
            best = min(rows, key=lambda r: r["U"])
            res["goalD_greedy"] = dict(S=Sg, rows=rows, U_best=best["U"], U_best_size=best["size"])
            json.dump(res, open(out, "w"), indent=1)
            log(f"{tag}: oracle goal-D bound {best['U']:.8e} at |S|={best['size']}")
        if "goalA_fw" not in res:
            S0 = np.loadtxt(designs[f"aqoi_{tag}"], usecols=0, ndmin=1).astype(int)[:k] \
                if os.path.exists(designs.get(f"aqoi_{tag}", "")) else None
            w0 = None
            if S0 is not None:
                w0 = np.zeros(n)
                w0[S0] = 1.0
            fw = orc.frank_wolfe(k, "A", w0=w0, iters=args.fw_iters, log=log)
            res["goalA_fw"] = dict(best_bound=fw["best_bound"], history=fw["history"],
                                   w_support=int((fw["w"] > 1e-9).sum()))
            json.dump(res, open(out, "w"), indent=1)
        if "goalD_fw" not in res and args.fw_iters_D > 0:
            w0 = np.zeros(n)
            w0[res["goalD_greedy"]["S"][:k]] = 1.0  # the greedy may run beyond k: start from a feasible point
            fw = orc.frank_wolfe(k, "D", w0=w0, iters=args.fw_iters_D, log=log)
            res["goalD_fw"] = dict(best_bound=fw["best_bound"], history=fw["history"])
            json.dump(res, open(out, "w"), indent=1)
        del orc, B, Lq
        torch.cuda.empty_cache()

        # Bian et al. ratio check: s * max_i lambda_max(C_ii) over the pressure diagonal blocks
        if "s_lmax_Cii" not in res:
            with h5py.File(kf, "r", rdcc_nbytes=0) as h:
                d = h["K_matrix" if "K_matrix" in h else list(h.keys())[0]]
                lm = 0.0
                for i in range(d.shape[0] // nt):
                    blk = torch.as_tensor(d[i * nt:(i + 1) * nt, i * nt:(i + 1) * nt], dtype=torch.float64,
                                          device=dev)
                    lm = max(lm, float(torch.linalg.eigvalsh(0.5 * (blk + blk.T))[-1]))
            res["s_lmax_Cii"] = s * lm
            json.dump(res, open(out, "w"), indent=1)
        log(f"{tag}: done")
    log("all done")


if __name__ == "__main__":
    main()
