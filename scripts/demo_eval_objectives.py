#!/usr/bin/env python3
"""Independently evaluate f(S)=0.5*logdet(K_S) for demo original/remainder/repair.

Dense slogdet of K_S is not used: |S|=175 and Nt=420 gives a 73,500×73,500
matrix (~21 GB) plus factorization workspace. This script incrementally
Cholesky-factors each set with the same Schur update as d_opt_certificate /
select_sensors (K = I + r_sq C, R = I).

  python scripts/demo_eval_objectives.py --write
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import h5py
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from d_opt_certificate import (  # noqa: E402
    _logdet_from_chol,
    _normalized_info_from_logdet,
    extend_cholesky_with_sensor,
)


def factor_set(h5_dset, Nt, ids, device, dtype, r_sq):
    ids = [int(i) for i in ids]
    n = len(ids)
    size = n * Nt
    bytes_gb = size * size * (4 if dtype == torch.float32 else 8) / 1e9
    print(f"  L workspace {size}x{size} ({bytes_gb:.2f} GB) on {device}")
    L_work = torch.zeros((size, size), dtype=dtype, device=device)
    L_S = L_work[:0, :0]
    S = []
    for i, s in enumerate(ids):
        L_S, _gain = extend_cholesky_with_sensor(
            h5_dset, Nt, L_S, S, s, device, r_sq, dtype, L_workspace=L_work
        )
        S.append(s)
        if (i + 1) % 25 == 0 or i + 1 == n:
            f_now = _normalized_info_from_logdet(_logdet_from_chol(L_S))
            print(f"    {i+1}/{n}  f={f_now:.6f}", flush=True)
    g = _logdet_from_chol(L_S)
    f = _normalized_info_from_logdet(g)
    del L_work, L_S
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return g, f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--k",
        default="/pscratch/sd/s/skw/CDS_SHARED/mw-mesh-420s/files/K_prior_4_2d_rebuilt.h5",
    )
    ap.add_argument("--r_sq", type=float, default=1e4)
    ap.add_argument("--data", default="/pscratch/sd/s/srvenkat/oed_demo/data")
    ap.add_argument("--precision", choices=["single", "double"], default="single")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32 if args.precision == "single" else torch.float64
    print("device", device, "dtype", dtype, flush=True)
    if device.type != "cuda":
        print("WARNING: no CUDA; 73k Cholesky on CPU is not practical.", flush=True)

    pres_path = os.path.join(args.data, "presentation.json")
    pres = json.load(open(pres_path))
    h5f = h5py.File(args.k, "r", rdcc_nbytes=0)
    dset = h5f["K_matrix" if "K_matrix" in h5f else list(h5f.keys())[0]]
    Nt = int(dset.chunks[0])
    print("Nt", Nt, "shape", dset.shape, flush=True)

    orig_ids = json.load(open(os.path.join(args.data, "reference.json")))["order"]
    configs = [("original", orig_ids)]
    for sc, blob in pres["scenarios"].items():
        configs.append((f"{sc}_remainder", blob["retained_ids"]))
        configs.append((f"{sc}_repaired", blob["repair_order"]))

    results = {}
    for name, ids in configs:
        print(f"\n=== {name} n={len(ids)} ===", flush=True)
        g, f = factor_set(dset, Nt, ids, device, dtype, args.r_sq)
        results[name] = {"n": len(ids), "logdet_K": g, "f": f}
        print(name, results[name], flush=True)

    h5f.close()
    out = os.path.join(args.data, "objectives_verified.json")
    with open(out, "w") as f:
        json.dump(
            {
                "device": str(device),
                "precision": args.precision,
                "method": "incremental Cholesky (extend_cholesky_with_sensor); "
                "f=0.5*logdet(K_S); K=I+r_sq*C",
                "r_sq": args.r_sq,
                "Nt": int(Nt),
                "K": args.k,
                "results": results,
            },
            f,
            indent=2,
        )
    print("wrote", out, flush=True)

    if args.write:
        pres["reference"]["logdet_K_checkpoint"] = pres["reference"].get(
            "logdet_K", results["original"]["logdet_K"]
        )
        pres["reference"]["information_gain_f_checkpoint"] = pres["reference"].get(
            "information_gain_f", results["original"]["f"]
        )
        pres["reference"]["logdet_K"] = results["original"]["logdet_K"]
        pres["reference"]["information_gain_f"] = results["original"]["f"]
        pres["reference"]["logdet_K_verified"] = results["original"]["logdet_K"]
        pres["reference"]["information_gain_f_verified"] = results["original"]["f"]
        for sc in pres["scenarios"]:
            rem = results[f"{sc}_remainder"]
            rep = results[f"{sc}_repaired"]
            orig_f = results["original"]["f"]
            ig = pres["scenarios"][sc]["information_gain_f"]
            ig["original"] = orig_f
            ig["remainder"] = rem["f"]
            ig["repaired"] = rep["f"]
            ig["relative_to_original"] = {
                "remainder": rem["f"] / orig_f,
                "repaired": rep["f"] / orig_f,
            }
            ig["recovered_by_replacements"] = rep["f"] - rem["f"]
            ig["monotone_ok"] = bool(rep["f"] + 1e-3 >= rem["f"])
            pres["scenarios"][sc]["source_logdet"]["independently_verified"] = True
            pres["scenarios"][sc]["source_logdet"]["verify_method"] = (
                "incremental Cholesky on rebuilt K, r_sq=1e4, single precision"
            )
            pres["scenarios"][sc]["logdet_K"]["original"] = results["original"][
                "logdet_K"
            ]
            pres["scenarios"][sc]["logdet_K"]["remainder"] = rem["logdet_K"]
            pres["scenarios"][sc]["logdet_K"]["repaired"] = rep["logdet_K"]
            repair_path = os.path.join(args.data, "repairs", f"{sc}.json")
            repair = json.load(open(repair_path))
            repair["information_gain_f"] = ig
            repair["logdet_K"] = pres["scenarios"][sc]["logdet_K"]
            with open(repair_path, "w") as rf:
                json.dump(repair, rf, indent=2)
        with open(pres_path, "w") as f:
            json.dump(pres, f, indent=2)
        print("updated", pres_path, flush=True)


if __name__ == "__main__":
    main()
