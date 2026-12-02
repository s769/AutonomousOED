#!/usr/bin/env python
"""Tables, design files and plot-ready JSON of the mixed-observation study.

    python collect.py --runs RUNS_DIR --errors ERR.json [ERR2.json ...] --out OUT_DIR

RUNS_DIR/<setup>/<group>__<branch>.json(.npz) from run_study.py (and velocity_all600.py), param-error
JSON files from param_error.py.  Writes
    OUT/mixed_obs_results.csv     one row per (setup, group, branch, prefix)
    OUT/curves_<setup>.json       per-step values of every branch (plot-ready)
    OUT/designs/<setup>__<group>__<branch>.txt   selection order: kind (p|v), candidate index (0..599),
                                                 step, cumulative D, qvar, realised QoI error (noisy)
"""
import argparse
import csv
import glob
import json
import os

N = 600

PRESSURE_SET = {"A_unif": "uniform175", "A_doptimal": "doptimal_{tag}", "A_aqoi": "aqoi_{tag}", "A_qoi": "qoi_{tag}",
                "B1": "none", "B0": "none", "C": "joint"}


def describe(group, branch, tag):
    """(pressure set, velocity set, objective used) for a configuration."""
    obj = branch.get("objective", "")
    name = branch["name"]
    if group.startswith("A_"):
        pset = PRESSURE_SET[group].format(tag=tag)
        vdesc = {"first": f"first n of {pset} order", "geo": "geographic farthest-point (600)"}.get(name, None)
        if vdesc is None:
            if name.startswith("rand"):
                vdesc = f"random order {name[4:]} (600)"
            elif name.startswith("gV_"):
                vdesc = f"greedy {obj} among 600 | pressure"
            elif name.startswith("gS_"):
                vdesc = f"greedy {obj} among the pressure sites | pressure"
            else:
                vdesc = name
        return pset, vdesc, obj or "evaluate"
    if group == "B1":
        vdesc = {"geo": "geographic farthest-point (600)", "rand0": "random order 0 (600)"}.get(name, f"greedy {obj} among 600")
        return "none", vdesc, obj or "evaluate"
    if group == "B0":
        return "none", "all 600", "evaluate"
    if group.startswith("B2_"):
        X = group[3:]
        vdesc = f"B1 greedy {X} (175)"
        pdesc = {f"gP_{X}": f"greedy {X} among 600 | velocity", f"orderP_{X}": f"{X}_{tag} order",
                 "orderP_unif": "uniform175 order"}.get(name, name)
        return pdesc, vdesc, obj or "evaluate"
    if group == "C":
        return f"joint greedy {obj}", f"joint greedy {obj}", obj
    return group, name, obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--errors", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    errs = {}
    for f in a.errors:
        errs.update(json.load(open(f))["errors"])
    os.makedirs(a.out + "/designs", exist_ok=True)
    rows, curves = [], {}
    for setup_dir in sorted(glob.glob(a.runs + "/*/")):
        setup = os.path.basename(setup_dir.rstrip("/"))
        for jf in sorted(glob.glob(setup_dir + "*.json")):
            js = json.load(open(jf))
            group, br = js["group"], js["branch"]
            tag = setup
            steps = js["steps"]
            nf = js["n_forced"]
            pset, vset, obj = describe(group, br, tag)
            # design file (full selection order of this branch, forced part included)
            dname = f"{setup}__{group}__{br['name']}"
            with open(f"{a.out}/designs/{dname}.txt", "w") as fh:
                fh.write("# kind index step D qvar qerr_noisy  (kind p = pressure, v = velocity; index in the 600-candidate list)\n")
                for r in steps:
                    c = r.get("channel")
                    if c is None:
                        continue
                    fh.write(f"{'p' if c < N else 'v'} {c % N} {r['k']} {r['doptimal']:.9e} {r.get('qvar', float('nan')):.9e} "
                             f"{r.get('qerr_noisy', float('nan')):.6f}\n")
            if group == "B0":
                picks = list(range(N, 2 * N))
            else:
                picks = [r["channel"] for r in steps]
            cur = []
            for r in steps:
                k = r["k"]
                ch = picks[:k]
                cur.append({"k": k, "n_p": sum(1 for c in ch if c < N), "n_v": sum(1 for c in ch if c >= N),
                            **{x: r.get(x) for x in ("channel", "doptimal", "aqoi", "qoi", "qvar", "qerr_noisy", "qerr_clean")}})
            curves.setdefault(setup, {})[f"{group}/{br['name']}"] = {"pressure_set": pset, "velocity_set": vset,
                                                                    "objective": obj, "n_forced": nf, "steps": cur}
            for kp in js["prefixes"]:
                r = steps[-1] if group == "B0" else steps[kp - 1]
                c = cur[-1] if group == "B0" else cur[kp - 1]
                key = f"{js['setup']}/{group}/{br['name']}/{kp}"
                e = errs.get(key) or errs.get(f"{js['setup']}/{group}/forced/{kp}", {})
                rows.append({"config": f"{setup}/{group}/{br['name']}/k{kp}", "setup": setup, "group": group,
                             "branch": br["name"], "pressure_set": pset, "velocity_set": vset, "n_p": c["n_p"],
                             "n_v": c["n_v"], "objective_used": obj, "D_logdetK": r["doptimal"], "f_aqoi": r.get("aqoi"),
                             "goalD": r.get("qoi"), "qvar": r.get("qvar"), "qoi_rel_err_noisy": r.get("qerr_noisy"),
                             "qoi_rel_err_clean": r.get("qerr_clean"),
                             "m_int_rel_err_noisy": e.get("m_int_rel_err_noisy"), "m_int_rel_err_clean": e.get("m_int_rel_err_clean"),
                             "m_rel_err_noisy": e.get("m_rel_err_noisy"), "m_rel_err_clean": e.get("m_rel_err_clean")})
    with open(a.out + "/mixed_obs_results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for setup, cv in curves.items():
        json.dump(cv, open(f"{a.out}/curves_{setup}.json", "w"))
    print(f"{len(rows)} rows, {sum(len(v) for v in curves.values())} branches")


if __name__ == "__main__":
    main()
