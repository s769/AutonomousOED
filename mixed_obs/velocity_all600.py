#!/usr/bin/env python
"""Baseline: velocity at all 600 candidates, no pressure (spatial closed forms, CPU).

The velocity channels observe the parameter at the sensor nodes; the prior is white in time, so
K_vv = A (x) I_nt with A = I + s Gamma_red (600 x 600) and

    D     = nt log det A
    aqoi  = tr(B_v^T K^-1 B_v) = tr(A^-1 Q),  Q[j, j'] = sum_{q, lag} aq[q,j,lag] aq[q,j',lag] min(nt, 420 - lag)
    qoi   = log det Gq - log det(Gq - Gv),    Gv = s B_v^T K^-1 B_v = s sum_m P_v(w_m, w_m),  w = Lam^-1 aq
    y     = (A^-1 (x) I) d_v,                 q_map = s B_v^T y  (causal convolution with aq)

Writes a run_study-style branch file (<out>/B0__all600V.json/.npz) so that param_error.py and the
tables treat it like any other design.

--vel-noise-ratio alpha (noise blockdiag(I, alpha I), as run_study.py / eval_sets.py): CascadiaOps whitens the
velocity rows (Gamma_red / alpha, aq and the velocity data x alpha^-1/2, the noisy data file matching alpha), so
the formulas above hold unchanged in whitened form; alpha is recorded in the branch JSON for param_error.py.
alpha = 1 (default) is the previous behaviour.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import channel_ops as co  # noqa: E402

N, NT = 600, 420


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nt", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--s", type=float, default=1e4)
    ap.add_argument("--setup", default=None, help="label (velocity-only does not depend on the pressure type)")
    ap.add_argument("--vel-noise-ratio", type=float, default=1.0,
                    help="velocity / pressure noise variance ratio alpha (whitened velocity rows; default 1)")
    a = ap.parse_args()
    s, nt = a.s, a.nt
    if not a.vel_noise_ratio > 0:
        ap.error("--vel-noise-ratio must be positive")
    # the noisy velocity file of alpha != 1 is stored per pressure type: take it from the setup label
    pressure = "lag" if (a.setup or "").startswith("lag") else "eul"
    ops = co.CascadiaOps(pressure, nt, s=s, device="cpu", vel_noise_ratio=a.vel_noise_ratio)
    gam = ops.gamma.numpy()
    aq = ops.aq.numpy()  # (nq, N, 420)
    nq = aq.shape[0]
    A = np.eye(N) + s * gam
    Lam = np.linalg.cholesky(A)
    D = nt * 2 * np.log(np.diag(Lam)).sum()
    w = np.minimum(nt, NT - np.arange(NT)).astype(float)
    Q = np.einsum("qjl,qkl,l->jk", aq, aq, w)
    aqoi = float(np.trace(np.linalg.solve(A, Q)))
    # Gv via w = Lam^-1 aq, Gv[(q,u),(q',u')] = s sum_m sum_{tau <= min(u,u'), tau < nt} w[m,q,u-tau] w[m,q',u'-tau]
    Wm = np.linalg.solve(Lam, aq.transpose(1, 0, 2).reshape(N, nq * NT))  # (m, q u)
    G = torch.from_numpy((Wm.T @ Wm).reshape(nq, NT, nq, NT).transpose(0, 2, 1, 3).copy())
    for t in range(1, NT):
        G[..., t, 1:] += G[..., t - 1, :-1]
    if nt < NT:
        G[:, :, nt:, nt:] -= G[:, :, : NT - nt, : NT - nt].clone()
    Gv = s * G.permute(0, 2, 1, 3).reshape(nq * NT, nq * NT).numpy()
    Gq = ops.Gq
    ld = lambda M: 2 * np.log(np.diag(np.linalg.cholesky(0.5 * (M + M.T)))).sum()  # noqa: E731
    qoi = float(ld(Gq) - ld(Gq - Gv))
    aqoi_chk = float(np.trace(Gv) / s)
    # realised
    dv = ops.data_v  # (N, nt, 2)
    y = np.linalg.solve(A, dv.reshape(N, -1)).reshape(N, nt, 2)
    qt = ops.q_true
    rec = {"k": N, "doptimal": float(D), "aqoi": aqoi, "qoi": qoi, "qvar": 1 - s * aqoi / np.trace(Gq),
           "aqoi_check_trGv": aqoi_chk, "channel": None, "phase": "branch", "how": "all600V"}
    n2 = 2 * NT
    for e, name in enumerate(("noisy", "clean")):
        conv = np.fft.irfft(np.einsum("qjf,jf->qf", np.fft.rfft(aq, n=n2), np.fft.rfft(y[:, :, e], n=n2)), n=n2)[:, :NT]
        q = s * conv.reshape(-1)
        rec[f"qerr_{name}"] = float(np.linalg.norm(qt - q) / np.linalg.norm(qt))
    os.makedirs(a.out, exist_ok=True)
    out = {"setup": a.setup or f"vel_nt{nt}", "group": "B0", "branch": {"name": "all600V"}, "n_forced": 0, "s": s,
           "nt": nt, "pressure": "none", "steps": [rec], "prefixes": [N], "vel_noise_ratio": a.vel_noise_ratio}
    json.dump(out, open(f"{a.out}/B0__all600V.json", "w"), indent=0)
    np.savez(f"{a.out}/B0__all600V.npz", picks=np.arange(N, 2 * N), prefixes=np.array([N]),
             **{f"y_{N}": y.reshape(N * nt, 2)})
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
