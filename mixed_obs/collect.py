#!/usr/bin/env python
"""Tables, design files and plot-ready JSON of the mixed-observation study.

    python collect.py --runs RUNS_DIR [RUNS_DIR2 ...] --errors ERR.json [ERR2.json ...] --out OUT_DIR [--manifest M]

RUNS_DIR/<setup>/<group>__<branch>.json(.npz) from run_study.py (and velocity_all600.py), param-error
JSON files from param_error.py.  Writes
    OUT/mixed_obs_results.csv     one row per (setup, group, branch, prefix)
    OUT/curves_<setup>.json       per-step values of every branch (plot-ready)
    OUT/designs/<setup>__<group>__<branch>.txt   selection order: kind (p|v), candidate index (0..599),
                                                 step, cumulative D, qvar, realised QoI error (noisy)

Several runs directories (round 2: the round-1 runs, read only, then the new ones) are read in the order given;
a branch present in two of them is an error.  --manifest (the fp64 re-selection manifest, a json list with keys
name, stored, k_storage, ...) adds the columns precision (fp64: base re-selected in fp64, i.e. a manifest name;
fp32-selected: a stored greedy base; n/a: ad hoc 175, full 600, velocity only), k_storage (manifest) and
counterpart (the other design of an fp64 / stored pair).  Without it the output is unchanged.
"""
import argparse
import csv
import glob
import json
import os

N = 600

RULE = {"first": "first n in the base order", "geo": "geographic farthest-point within the base",
        "allP": "all"}


def describe(group, branch, tag):
    """(base, pressure set, velocity set, subset rule / objective) of a configuration.
    A_<base>: pressure at every base sensor, velocity subset; B_<base>: velocity at every base sensor,
    pressure subset (B_full600: velocity at all 600 eliminated exactly); B0: velocity at all 600 only."""
    name, obj = branch["name"], branch.get("objective", "")
    if group == "B0":
        return "full600", "none", "all 600", "velocity only"
    if group == "B_full600_all":
        return "full600", "all 600", "all 600", "all"
    mode, base = group.split("_", 1)
    base = base.replace("adhoc175", "adhoc175")
    if name.startswith(("gV_", "gP_")):
        rule = f"greedy {obj} within the base (conditioned)"
    elif name.startswith("rand"):
        rule = f"random order {name[4:]} within the base"
    else:
        rule = RULE.get(name, name)
    if mode == "A":
        return base, f"all {base}", rule, rule
    if mode == "V":  # velocity only (make_specs.py --velocity-only): no pressure
        return base, "none", rule, rule
    return base, rule, f"all {base}", rule


def precision_of(base, group, manifest):
    """(precision, k_storage, counterpart) of a base (collect.py --manifest)."""
    by_name = {e["name"]: e for e in manifest if not e.get("superseded")}  # the later entry of a name wins
    if base in by_name or base.startswith("f64_"):
        e = by_name.get(base, {})
        st = str(e.get("stored", ""))
        return "fp64", e.get("k_storage", ""), (os.path.basename(st)[:-4] if st.endswith(".txt") else st)
    if group == "B0" or base in ("adhoc175", "full600"):
        return "n/a", "", ""
    return "fp32-selected", "", ""  # counterpart: the fp64 bases present in the table (main)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, nargs="+", help="runs directories (read in this order)")
    ap.add_argument("--errors", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", default=None, help="fp64 re-selection manifest: precision columns")
    a = ap.parse_args()
    manifest = json.load(open(a.manifest)) if a.manifest else None
    errs = {}
    for f in a.errors:
        errs.update(json.load(open(f))["errors"])
    os.makedirs(a.out + "/designs", exist_ok=True)
    rows, curves = [], {}
    seen = {}
    setup_dirs = [d for r in a.runs for d in sorted(glob.glob(r + "/*/"))]
    for setup_dir in setup_dirs:
        setup = os.path.basename(setup_dir.rstrip("/"))
        for jf in sorted(glob.glob(setup_dir + "*.json")):
            key_b = (setup, os.path.basename(jf))
            if key_b in seen:
                raise SystemExit(f"{jf}: also in {seen[key_b]}")
            seen[key_b] = jf
            js = json.load(open(jf))
            group, br = js["group"], js["branch"]
            tag = setup
            steps = js["steps"]
            nf = js["n_forced"]
            base, pset, vset, obj = describe(group, br, tag)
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
            curves.setdefault(setup, {})[f"{group}/{br['name']}"] = {"base": base, "pressure_set": pset, "velocity_set": vset,
                                                                    "objective": obj, "n_forced": nf, "steps": cur}
            for kp in js["prefixes"]:
                if kp == 0:  # empty design (B_full600 before any pressure): the velocity-only row is B0
                    continue
                r = steps[-1] if group == "B0" else steps[kp - 1]
                c = cur[-1] if group == "B0" else cur[kp - 1]
                key = f"{js['setup']}/{group}/{br['name']}/{kp}"
                e = errs.get(key) or errs.get(f"{js['setup']}/{group}/forced/{kp}", {})
                rows.append({"config": f"{setup}/{group}/{br['name']}/k{kp}", "setup": setup, "group": group,
                             "branch": br["name"], "base": base, "mode": group.split("_")[0], "pressure_set": pset, "velocity_set": vset, "n_p": c["n_p"],
                             "n_v": c["n_v"], "objective_used": obj, "D_logdetK": r["doptimal"], "f_aqoi": r.get("aqoi"),
                             "goalD": r.get("qoi"), "qvar": r.get("qvar"), "qoi_rel_err_noisy": r.get("qerr_noisy"),
                             "qoi_rel_err_clean": r.get("qerr_clean"),
                             "m_int_rel_err_noisy": e.get("m_int_rel_err_noisy"), "m_int_rel_err_clean": e.get("m_int_rel_err_clean"),
                             "m_rel_err_noisy": e.get("m_rel_err_noisy"), "m_rel_err_clean": e.get("m_rel_err_clean")})
                if manifest is not None:
                    rows[-1].update(zip(("precision", "k_storage", "counterpart"), precision_of(base, group, manifest)))
    if manifest is not None:
        pairs = {}
        for r in rows:
            if r["precision"] == "fp64":
                pairs.setdefault(r["counterpart"], set()).add(r["base"])
        for r in rows:
            if r["precision"] == "fp32-selected":
                r["counterpart"] = ",".join(sorted(pairs.get(r["base"], ())))
    with open(a.out + "/mixed_obs_results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for setup, cv in curves.items():
        with open(f"{a.out}/curves_{setup}.json.tmp", "w") as fh:
            json.dump(cv, fh)
        os.replace(f"{a.out}/curves_{setup}.json.tmp", f"{a.out}/curves_{setup}.json")
    print(f"{len(rows)} rows, {sum(len(v) for v in curves.values())} branches")


if __name__ == "__main__":
    main()
