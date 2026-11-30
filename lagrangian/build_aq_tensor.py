#!/usr/bin/env python
"""Build the QoI/velocity cross tensor aq[q, j, lag] = (Gamma F_q^*)_q at mesh index idx_j.

Reads the prior-smoothed p2q tree (p2q_prior_*_reindex) and extracts, for every
QoI vector q, the time series at each sensor mesh index. Analogue of
AutInv build_a_tensor_parallel.py for the QoI operator.
"""
import argparse
import numpy as np
import h5py

ap = argparse.ArgumentParser()
ap.add_argument("--p2q-prior-dir", required=True, help=".../p2q_prior_4_reindex")
ap.add_argument("--indices-file", required=True)
ap.add_argument("--output", required=True)
args = ap.parse_args()

meta = open(f"{args.p2q_prior_dir}/binary/meta_adj").read().split()
nq, n_param, nt = int(meta[0]), int(meta[1]), int(meta[2])
prefix, ext = meta[3], meta[4]
idx = np.loadtxt(args.indices_file, dtype=np.int64).reshape(-1)
aq = np.empty((nq, len(idx), nt))
for q in range(nq):
    with h5py.File(f"{args.p2q_prior_dir}/binary/{prefix}{q:06d}{ext}", "r") as h:
        d = h["vec"]
        assert d.shape[0] == n_param * nt
        for c, j in enumerate(idx):
            aq[q, c, :] = d[j * nt:(j + 1) * nt]
    print(f"qoi {q + 1}/{nq} done; max|aq|={np.abs(aq[q]).max():.3e}", flush=True)
np.savez(args.output, aq_tensor=aq, indices=idx, param_steps=nt, n_param=n_param)
print("wrote", args.output, aq.shape)
