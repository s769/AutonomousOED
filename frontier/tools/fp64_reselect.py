#!/usr/bin/env python
"""Study 1: double-precision greedy re-selection of the pressure-only goal designs, and the comparison with
the stored (fp32-arithmetic select_sensors.py) designs.

    python frontier/tools/fp64_reselect.py spec --out DIR          run_study.py specs DIR/fp64_<setup>.json
    python frontier/tools/fp64_reselect.py compare --runs DIR --out DIR2 [--vp DIR3]
    python frontier/tools/fp64_reselect.py {casejson,bgdesign,evaljobs,compare2} ...   round 2 (fp64_reselect2.py,
                                                                                     frontier/09_fp64_reselect2.sbatch)

Route: mixed_obs/block_greedy.py through run_study.py (one group "F64_<obj>" per design: no forced channels,
pressure candidates of all 600 sensors, greedy to 175).  Everything is fp64 and it reads the flat fp64 AutInv
operators K_prior_4[_lagrangian].h5 / GFqs_prior_4.h5 (the 2-D files of the Lagrangian and 256 s setups are
stored in fp32, so a select_velocity.py --precision double run on them would start from fp32-rounded
covariances).  The block greedy keeps W = L_S^-1 K_{S,V}, distributed by columns: 175 x 420 rows x 252,000
columns x 8 B = 148 GB at 420 s (90 GB at 256 s), i.e. ~9 GB per GCD on 2 Frontier nodes.

compare: for every design, the sensors changed at each k (|S64_k \\ S32_k|), the first k where the orders
differ, and the objective of both prefixes at each k (both in fp64: the fp64 greedy's own record and the fp64
re-evaluation of the stored order from sweeps/error_vs_k.csv); writes DIR2/fp64_vs_fp32.csv and summary.json.
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import aoed_paths  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fp64_reselect2 as r2  # noqa: E402  (round 2: casejson, bgdesign, evaljobs, compare2)

# (objective, setup) of the designs to re-select: the four goal-D designs, the 420 s goal-A designs and goal A
# at 256 s Eulerian (aqoi_lag_nt256 was re-run in fp64 on Perlmutter, verification/check3_precision), and the
# Eulerian 420 s D design (the other three D designs were re-run there too).
DESIGNS = [("qoi", s) for s in ("eul_nt420", "lag_nt420", "eul_nt256", "lag_nt256")] + \
          [("aqoi", "eul_nt420"), ("aqoi", "lag_nt420"), ("aqoi", "eul_nt256"), ("doptimal", "eul_nt420")]
PREFIXES = [10, 25, 50, 75, 100, 125, 150, 175]


def spec(out, budget=175, designs=None, file=None):
    """designs: [(objective, setup)] (default DESIGNS, round 1); file: write one spec (single setup) there."""
    designs = DESIGNS if designs is None else designs
    os.makedirs(out, exist_ok=True)
    for setup in sorted({s for _, s in designs}):
        groups = [{"name": f"F64_{o}", "base": "none", "columns": {"p": "all"}, "forced": [], "prefixes": PREFIXES,
                   "branches": [{"name": f"g_{o}", "objective": o, "candidates": "p", "budget": budget}]}
                  for o, s in designs if s == setup]
        path = file or f"{out}/fp64_{setup}.json"
        json.dump({"setup": setup, "groups": groups}, open(path, "w"))
        print(path, [g["name"] for g in groups])


def compare(runs, out, evk_csv, designs_dir, vp_dir=None):
    os.makedirs(out, exist_ok=True)
    evk = {}
    for r in csv.DictReader(open(evk_csv)):
        if r["source"] == "design":
            evk[(r["tag"], r["objective"], int(r["k"]))] = r
    rows, summary = [], {}
    for o, s in DESIGNS:
        f = f"{runs}/{s}/F64_{o}__g_{o}.json"
        if not os.path.exists(f):
            summary[f"{o}_{s}"] = "not run"
            continue
        js = json.load(open(f))
        steps = [r for r in js["steps"] if r.get("phase") == "branch"]
        s64 = [int(r["channel"]) for r in steps]
        s32 = [int(x) for x in np.loadtxt(f"{designs_dir}/{o}_{s}.txt", ndmin=2)[:, 0]]
        first = next((k + 1 for k, (a, b) in enumerate(zip(s64, s32)) if a != b), None)
        for k in range(1, len(s64) + 1):
            moved = len(set(s64[:k]) - set(s32[:k]))
            e = evk.get((s, o, k))
            f32 = float(e[o]) if e else float("nan")
            f64 = float(steps[k - 1][o])
            rows.append({"design": f"{o}_{s}", "k": k, "sensors_changed": moved, "f_fp64_greedy": f64,
                         "f_stored_order_fp64": f32, "rel_diff": (f64 - f32) / abs(f32) if e else float("nan"),
                         "qerr_noisy_fp64_greedy": steps[k - 1].get("qerr_noisy"),
                         "qerr_noisy_stored": float(e["qerr_noisy"]) if e else float("nan")})
        last = [r for r in rows if r["design"] == f"{o}_{s}"][-1]
        summary[f"{o}_{s}"] = {"first_order_difference_k": first, "sensors_changed_at_175": last["sensors_changed"],
                               "max_sensors_changed": max(r["sensors_changed"] for r in rows if r["design"] == f"{o}_{s}"),
                               "rel_diff_at_175": last["rel_diff"], "seconds": js.get("seconds")}
        np.savetxt(f"{out}/{o}_{s}_fp64.txt", np.array([[c, r[o]] for c, r in zip(s64, steps)]), fmt=["%d", "%.12e"],
                   header=f"fp64 block-greedy re-selection ({o}, {s}); columns: sensor id, cumulative objective (fp64)")
    if vp_dir:  # select_velocity --precision double spot checks of velocity designs
        for f in sorted(glob.glob(f"{vp_dir}/*_fp64.txt")):
            name = os.path.basename(f)[: -len("_fp64.txt")]
            ref = f"{designs_dir}/{name}.txt"
            if "_vnr0.0154" in name:
                ref = f"{aoed_paths.OUT}/alpha0154/designs/{name.replace('_vnr0.0154', '')}.txt"
            if not os.path.exists(ref):
                continue
            a = [int(x) for x in np.loadtxt(f, ndmin=2)[:, 0]]
            b = [int(x) for x in np.loadtxt(ref, ndmin=2)[:, 0]]
            summary[name] = {"compared_with": ref, "k": len(a),
                             "first_order_difference_k": next((k + 1 for k, (x, y) in enumerate(zip(a, b)) if x != y), None),
                             "sensors_changed": len(set(a) - set(b[: len(a)]))}
    if rows:
        with open(f"{out}/fp64_vs_fp32.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("spec")
    s.add_argument("--out", required=True)
    s.add_argument("--designs", default=None, help="round 2: comma list obj:setup instead of the round-1 list")
    s.add_argument("--file", default=None, help="round 2: write the (single-setup) spec to this file")
    r2.add_parsers(sub)
    s = sub.add_parser("compare")
    s.add_argument("--runs", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--vp", default=None)
    s.add_argument("--error-vs-k", default=aoed_paths.OUT + "/sweeps/error_vs_k.csv")
    s.add_argument("--designs", default=aoed_paths.OUT + "/designs")
    a = ap.parse_args()
    if a.cmd == "spec":
        spec(a.out, designs=[tuple(x.split(":")) for x in a.designs.split(",")] if a.designs else None, file=a.file)
    elif a.cmd == "compare":
        compare(a.runs, a.out, a.error_vs_k, a.designs, a.vp)
    else:
        r2.run(a)


if __name__ == "__main__":
    main()
