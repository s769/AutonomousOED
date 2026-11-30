#!/usr/bin/env python
"""Reduced prior covariance Gamma[idx, idx] on CPU (sparse LU), Gamma = R^{-1} M R^{-1}.

Same output layout as AutonomousInversion/src/util/prior_solve_unit_indices.py --output
(datasets ``mat`` (k x k) and ``indices``), without needing cuDSS / a GPU.
"""
import argparse, time
import multiprocessing as mp
import numpy as np
import h5py
import scipy.sparse as sp
import scipy.sparse.linalg as spla

ap = argparse.ArgumentParser()
ap.add_argument("--prior", required=True)
ap.add_argument("--mass", required=True)
ap.add_argument("--indices-file", required=True)
ap.add_argument("--output", required=True)
ap.add_argument("--workers", type=int, default=16)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--full-output", default=None,
                help="also write the full columns Gamma e_idx (dataset ``mat``, n x k, contiguous) to this file")
ap.add_argument("--gram-output", default=None,
                help="with --full-output: also write <Gamma e_i, Gamma e_j> (k x k, key ``gamma2``) to this .npz")
args = ap.parse_args()
t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)


def read_csr(path):
    with h5py.File(path, "r") as f:
        indptr, indices, data = f["indptr"][()], f["indices"][()], f["data"][()]
    n = indptr.size - 1
    return sp.csr_matrix((data, indices, indptr), shape=(n, n))


R = read_csr(args.prior)
M = read_csr(args.mass)
n = R.shape[0]
idx = np.loadtxt(args.indices_file, dtype=np.int64).reshape(-1)
log(f"n = {n}, nnz(R) = {R.nnz}, {idx.size} indices; factorising")
lu = spla.splu(R.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
log(f"factorised: nnz(L) = {lu.L.nnz}")


def work(cols):
    rhs = np.zeros((n, len(cols)))
    rhs[idx[cols], np.arange(len(cols))] = 1.0
    x = lu.solve(M @ lu.solve(rhs))
    return cols, (x if args.full_output else x[idx, :])


batches = [list(range(i, min(idx.size, i + args.batch))) for i in range(0, idx.size, args.batch)]
G = np.empty((idx.size, idx.size))
full = np.empty((n, idx.size)) if args.full_output else None
with mp.get_context("fork").Pool(args.workers) as pool:
    for done, (cols, blk) in enumerate(pool.imap_unordered(work, batches)):
        if full is not None:
            full[:, cols] = blk
            blk = blk[idx, :]
        G[:, cols] = blk
        if done % 20 == 0:
            log(f"  {done}/{len(batches)} batches")
# residual check on one column
e = np.zeros(n); e[idx[0]] = 1.0
x = lu.solve(M @ lu.solve(e))
r = R @ x - M @ lu.solve(e)
log(f"solve residual (column 0): {np.linalg.norm(r) / np.linalg.norm(M @ lu.solve(e)):.2e}; asymmetry {np.abs(G - G.T).max() / np.abs(G).max():.2e}")
with h5py.File(args.output, "w") as f:
    f.create_dataset("mat", data=G)
    f.create_dataset("indices", data=idx)
    f.attrs["matrix_type"] = "R_Gamma_Rt"
    f.attrs["full_size"] = n
log("wrote", args.output)
if full is not None:
    with h5py.File(args.full_output, "w") as f:
        d = f.create_dataset("mat", data=full)  # contiguous, row n = mesh node n
        f.create_dataset("indices", data=idx)
        d.attrs["matrix_type"] = "Gamma_columns"
        d.attrs["full_size"] = n
    log("wrote", args.full_output, full.shape)
    if args.gram_output:
        g2 = full.T @ full
        np.savez(args.gram_output, gamma2=g2, indices=idx)
        log("wrote", args.gram_output, f"asymmetry {np.abs(g2 - g2.T).max() / np.abs(g2).max():.2e}")
