#!/usr/bin/env python
"""Tables for frontier/16_fp32_selection_bias.sbatch (results go to $AOED_RESULTS/fp32_selection_bias only).

    python frontier/tools/fp32_bias_collect.py --dir $AOED_RESULTS/fp32_selection_bias

Reads diag/<design>_k<k>.json (fp32_goal_bias.py: gains of the stored pick and of the fp64 pick at the first
step where the stored order and the fp64 re-selection differ) and sel/<name>.txt (select_sensors re-selections,
compared with fp64_reselect/compare/<design>_fp64.txt and the stored design).  Writes tables.md.
"""
import argparse
import glob
import json
import os

import numpy as np

COLS = [("f64", "fp64"), ("f32", "fp32 as selected"), ("f32_g64", "fp32 factor, fp64 goal"),
        ("f32_s64", "fp32 factor, fp64 solve only"), ("f32_m64", "fp32 factor, fp64 accumulation only"),
        ("b64", "fp64 border/Schur, fp32 storage, fp64 goal"), ("b64_g32", "fp64 border, fp32 goal"),
        ("rs32", "fp32 restart path"), ("rb32", "fp32 rebuild rescoring"), ("t32", "emulated TF32 GEMMs")]


def ids(path):
    a = np.loadtxt(path, ndmin=2, comments="#")
    return [int(x) for x in a[:, 0]]


def first_diff(a, b):
    return next((i + 1 for i, (x, y) in enumerate(zip(a, b)) if x != y), None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--fp64-dir", default=os.path.join(os.environ.get("AOED_RESULTS", "."), "fp64_reselect", "compare"))
    ap.add_argument("--designs-dir", default=os.path.join(os.environ.get("AOED_DATA_ROOT", "."), "files", "lagr_oed",
                                                          "designs"))
    a = ap.parse_args()
    out = []
    for f in sorted(glob.glob(f"{a.dir}/diag/*_k*.json")):
        r = json.load(open(f))
        if "gains" not in r or not r["gains"]:
            continue
        d, k = r["design"], r["k"]
        stored = ids(f"{a.designs_dir}/{d}.txt")[k]
        fp64 = ids(f"{a.fp64_dir}/{d}_fp64.txt")[k]
        cols = [c for c in COLS if c[0] in r["variants"]]
        out.append(f"\n### {d}, step {k + 1} (stored pick {stored}, fp64 pick {fp64}; {r['device']})\n")
        out.append("| variant | gain " + str(fp64) + " (fp64 pick) | gain " + str(stored) + " (stored pick) | "
                   "gap (fp64 pick - stored pick) | picks | error of fp64-pick gain | error of stored-pick gain |")
        out.append("|---|---|---|---|---|---|---|")
        g64 = r["gains"][str(fp64)]["f64"], r["gains"][str(stored)]["f64"]
        for v, label in cols:
            ga, gb = r["gains"][str(fp64)][v], r["gains"][str(stored)][v]
            pick = fp64 if ga > gb else stored
            out.append(f"| {label} | {ga:.6g} | {gb:.6g} | {ga - gb:+.4g} | {pick} | {ga - g64[0]:+.3g} | "
                       f"{gb - g64[1]:+.3g} |")
    for f in sorted(glob.glob(f"{a.dir}/sel/*.txt")):
        name = os.path.basename(f)[:-4]
        d = name.rsplit("_", 1)[0]
        S = ids(f)
        ref = ids(f"{a.fp64_dir}/{d}_fp64.txt")
        st = ids(f"{a.designs_dir}/{d}.txt")
        n = len(S)
        out.append(f"\n### re-selection {name}: {n} sensors\n")
        out.append(f"* first step differing from the fp64 re-selection: {first_diff(S, ref)}; "
                   f"sensors changed against it at k = {n}: {len(set(S) - set(ref[:n]))}")
        out.append(f"* first step differing from the stored design: {first_diff(S, st)}; "
                   f"sensors changed against it at k = {n}: {len(set(S) - set(st[:n]))}")
    open(f"{a.dir}/tables.md", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
