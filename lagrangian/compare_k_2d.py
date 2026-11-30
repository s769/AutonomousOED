#!/usr/bin/env python
"""Full block-by-block comparison of two 2-D K_matrix files (e.g. K_prior_4_2d.h5 vs the rebuilt one)."""
import argparse, json, time
import multiprocessing as mp
import numpy as np, h5py

ap = argparse.ArgumentParser()
ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("--out", required=True)
ap.add_argument("--workers", type=int, default=32)
ap.add_argument("--nt", type=int, default=420)
args = ap.parse_args()
NT = args.nt


def work(i):
    with h5py.File(args.a, "r") as ha, h5py.File(args.b, "r") as hb:
        A = ha["K_matrix"][i * NT:(i + 1) * NT, :]
        B = hb["K_matrix"][i * NT:(i + 1) * NT, :]
    ns = A.shape[1] // NT
    d = np.abs(A - B).reshape(NT, ns, NT).max(axis=(0, 2))
    nan = int(np.isnan(A).sum()), int(np.isnan(B).sum())
    bad = np.flatnonzero(~(d == 0))
    return i, float(np.nanmax(d)), bad.tolist(), d[bad].tolist(), nan, float(np.abs(B).max())


with h5py.File(args.a, "r") as h:
    ns = h["K_matrix"].shape[0] // NT
t0 = time.time(); res = []
with mp.get_context("fork").Pool(args.workers) as pool:
    for c, r in enumerate(pool.imap_unordered(work, range(ns), chunksize=1)):
        res.append(r)
        if r[2] or r[4] != (0, 0):
            print(f"sensor {r[0]}: {len(r[2])} differing blocks, max diff {r[1]:.3e}, first j {r[2][:10]}, nan {r[4]}", flush=True)
        if c % 100 == 0:
            print(f"[{time.time() - t0:6.0f}s] {c}/{ns}", flush=True)
res.sort()
nbad = sum(len(r[2]) for r in res)
print(f"differing (i,j) blocks: {nbad} of {ns * ns}; rows affected: {sum(bool(r[2]) for r in res)}; "
      f"max abs diff {max(r[1] for r in res):.3e}; scale {max(r[5] for r in res):.3e}")
json.dump([dict(sensor=r[0], max_diff=r[1], bad_j=r[2], bad_diff=r[3], nan=r[4]) for r in res if r[2] or r[4] != (0, 0)],
          open(args.out, "w"))
