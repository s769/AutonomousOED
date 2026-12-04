#!/usr/bin/env python
"""Checks of the noise-realisation ensemble against the two-column runs (frontier/08_noise_ensemble.sbatch check).

    python frontier/tools/ensemble_check.py orig --ens DIR --sweeps SWEEPS_DIR [--designs a,b] [--tol 1e-8]
        the 'orig' column of DIR (eval_sets --noise-draws ... --orig) against round 1: QoI errors from
        SWEEPS_DIR/error_vs_k.csv (source design, the designs evaluated in their own setup; 10 digits) and from the
        round-1 rows SWEEPS_DIR/runs/k/results_g*.jsonl (full precision), m_int / m_rel from
        SWEEPS_DIR/runs/param_errors*.json (names <setup>/error_vs_k/k_<design>/<k channels>); 'clean' likewise
    python frontier/tools/ensemble_check.py draw --ens DIR --old DIR2 --draw I [--tol 1e-10]
        column noisy_<I> of DIR against the 'noisy' column of a two-column run of the same designs on the data of
        draw I (make_noise_draws.py --export I; eval_sets --p-noisy / --v-noisy): QoI errors of every record,
        the y solutions and (if both have them) the parameter errors

    python frontier/tools/ensemble_check.py velonly --ens DIR --vel-only RESULTS/vel_only_a<alpha> [--tol 1e-8]
        the velocity-only designs of DIR (noise_ensemble_a<alpha>/velonly, ensemble_specs.py) against the runs
        that selected them (vel_only_results.csv of the same alpha, full precision): 'orig' against the noisy and
        'clean' against the clean QoI error at every recorded k, the expected values (D, goal A, qvar, goal D)
        likewise, and m_int / m_rel at the k the csv has a parameter error for (k = 175)

Prints one line per compared value class with the largest relative difference; exits 1 if one exceeds --tol.
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np


def rows(d):
    out = {}
    for f in sorted(glob.glob(f"{d}/results_g*.jsonl")) + sorted(glob.glob(f"{d}/runs/results_g*.jsonl")):
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                out.setdefault(r["name"], r)
    return out


def perr(d):
    out = {}
    for f in sorted(glob.glob(f"{d}/param_errors*.json")) + sorted(glob.glob(f"{d}/runs/param_errors*.json")):
        out.update(json.load(open(f))["errors"])
    return out


def rel(a, b):
    return abs(a - b) / max(abs(b), 1e-300)


def check_orig(a):
    ens, per = rows(a.ens), perr(a.ens)
    ref = {}
    for r in csv.DictReader(open(f"{a.sweeps}/error_vs_k.csv")):
        if r["source"] == "design":
            ref[(r["tag"], r["objective"], int(r["k"]))] = r
    rj = {}  # round-1 eval_sets rows (full precision) of the error_vs_k designs
    for f in sorted(glob.glob(f"{a.sweeps}/runs/k/results_g*.jsonl")):
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                rj.setdefault(r["name"], {int(x["k_channels"]): x for x in r["records"]})
    rp = {}
    for f in sorted(glob.glob(f"{a.sweeps}/runs/param_errors*.json")):
        rp.update(json.load(open(f))["errors"])
    worst = {}
    n = 0
    for name, r in sorted(ens.items()):
        m = r["meta"]
        dn, tag = m["design"], m["eval_tag"]
        obj = dn[: -len(tag) - 1]
        if not dn.endswith("_" + tag) or "_" in obj:
            continue  # only the stored greedy designs in their own setup have round-1 values (k_<design>)
        if a.designs and dn not in a.designs.split(","):
            continue
        cps = int(m.get("channels_per_sensor", 1))
        for rec in r["records"]:
            kc = int(rec["k_channels"])
            k = kc // cps
            rr = ref.get((tag, obj, k))
            if rr is not None:
                for col, rc in (("orig", "noisy"), ("clean", "clean")):
                    d = rel(rec[f"qerr_{col}"], float(rr[f"qerr_{rc}"]))
                    worst[f"qerr_{col} vs error_vs_k.csv"] = max(worst.get(f"qerr_{col} vs error_vs_k.csv", 0), d)
                    n += 1
            r1 = rj.get(f"k_{dn}", {}).get(kc)
            if r1 is not None:
                for kk in [x for x in rec if x.startswith("qerr") and x.endswith("_orig")]:
                    k1 = kk[: -len("orig")] + "noisy"
                    for c0, c1 in ((kk, k1), (kk[: -len("orig")] + "clean", kk[: -len("orig")] + "clean")):
                        if c1 in r1:
                            w = f"{c0.replace('_orig', '_<orig>').replace('_clean', '_<clean>')} vs round-1 jsonl"
                            worst[w] = max(worst.get(w, 0), rel(rec[c0], r1[c1]))
                            n += 1
            key = f"{r['setup']}/error_vs_k/k_{dn}/{kc}"
            pe = per.get(f"{r['setup']}/ens/{name}/{kc}")
            if key in rp and pe:
                for col, rc in (("orig", "noisy"), ("clean", "clean")):
                    for mm in ("m_int_rel_err", "m_rel_err"):
                        d = rel(pe[f"{mm}_{col}"], rp[key][f"{mm}_{rc}"])
                        w = f"{mm}_{col} vs round-1 param_errors"
                        worst[w] = max(worst.get(w, 0), d)
                        n += 1
            if a.verbose and rr is not None:
                print(f"  {name} k={k}: qerr orig {rec['qerr_orig']:.12g} round-1 {float(rr['qerr_noisy']):.12g}"
                      + (f"; m_int orig {pe['m_int_rel_err_orig']:.12g} round-1 {rp[key]['m_int_rel_err_noisy']:.12g}"
                         if (key in rp and pe) else ""))
    return worst, n


def check_draw(a):
    ens, old = rows(a.ens), rows(a.old)
    pe_e, pe_o = perr(a.ens), perr(a.old)
    col = f"noisy_{a.draw:03d}"
    worst, n = {}, 0
    common = sorted(set(ens) & set(old))
    if not common:
        sys.exit("no design in both directories")
    for name in common:
        re_, ro = ens[name], old[name]
        for x, y in zip(re_["records"], ro["records"]):
            assert x["k_channels"] == y["k_channels"]
            for key in y:
                if key.startswith("qerr") and key.endswith("_noisy"):
                    w = key.replace("_noisy", "_<draw>")
                    worst[w] = max(worst.get(w, 0), rel(x[key[: -len("noisy")] + col], y[key]))
                    n += 1
            for o in ("doptimal", "aqoi", "qoi", "qvar"):
                if o in y:
                    worst[o] = max(worst.get(o, 0), rel(x[o], y[o]))
        ye, yo = (glob.glob(f"{d}/y/{name}.npz") + glob.glob(f"{d}/runs/y/{name}.npz") for d in (a.ens, a.old))
        if ye and yo:
            ze, zo = np.load(ye[0]), np.load(yo[0])
            names = json.load(open(ye[0][:-4] + ".json"))["rhs_names"]
            e = names.index(col)
            for kp in zo["prefixes"]:
                for kk in (f"y_{kp}", f"y_extra_{kp}"):
                    if kk in zo.files:
                        A, B = ze[kk][:, e], zo[kk][:, 0]
                        worst["y (max |diff| / max |y|)"] = max(worst.get("y (max |diff| / max |y|)", 0),
                                                                float(np.abs(A - B).max() / np.abs(B).max()))
                        n += 1
        for k, v in pe_o.items():
            if f"/{name}/" in k and k in pe_e:
                for mm in ("m_int_rel_err", "m_rel_err"):
                    w = f"{mm}_<draw>"
                    worst[w] = max(worst.get(w, 0), rel(pe_e[k][f"{mm}_{col}"], v[f"{mm}_noisy"]))
                    n += 1
    return worst, n


def check_velonly(a):
    ens, per = rows(a.ens), perr(a.ens)
    ref = {}
    for r in csv.DictReader(open(f"{a.vel_only}/vel_only_results.csv")):
        ref[(r["setup"], r["branch"], int(r["k"]))] = r
    pairs = [("qerr_orig", "qoi_rel_err_noisy"), ("qerr_clean", "qoi_rel_err_clean"), ("doptimal", "D_logdetK"),
             ("aqoi", "f_aqoi"), ("qvar", "qvar"), ("qoi", "goalD")]
    worst, n = {}, 0
    for name, r in sorted(ens.items()):
        m = r["meta"]
        if not m.get("velocity_only"):
            continue
        br = m["design"].rsplit("_nt", 1)[0]
        if a.designs and m["design"] not in a.designs.split(","):
            continue
        for rec in r["records"]:
            k = int(rec["k_channels"])
            rr = ref.get((r["setup"], br, k))
            if rr is None:
                continue
            for c0, c1 in pairs:
                if c0 in rec and rr.get(c1) not in (None, ""):
                    w = f"{c0} vs {c1} (k = all recorded)"
                    worst[w] = max(worst.get(w, 0), rel(rec[c0], float(rr[c1])))
                    n += 1
            pe = per.get(f"{r['setup']}/ens/{name}/{k}")
            if pe:
                for mm in ("m_int_rel_err", "m_rel_err"):
                    for col, rc in (("orig", "noisy"), ("clean", "clean")):
                        if rr.get(f"{mm}_{rc}") not in (None, ""):
                            w = f"{mm}_{col} vs {mm}_{rc} (k = {k})"
                            worst[w] = max(worst.get(w, 0), rel(pe[f"{mm}_{col}"], float(rr[f"{mm}_{rc}"])))
                            n += 1
            if a.verbose:
                print(f"  {name} k={k}: qerr orig {rec['qerr_orig']:.15g} csv {float(rr['qoi_rel_err_noisy']):.15g}"
                      + (f"; m_int orig {pe['m_int_rel_err_orig']:.15g} csv {rr['m_int_rel_err_noisy']}"
                         if pe and rr.get("m_int_rel_err_noisy") else ""))
    return worst, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("orig", "draw", "velonly"))
    ap.add_argument("--ens", required=True)
    ap.add_argument("--sweeps")
    ap.add_argument("--old")
    ap.add_argument("--draw", type=int)
    ap.add_argument("--vel-only", help="velonly: results/vel_only_a<alpha> (vel_only_results.csv)")
    ap.add_argument("--designs", default=None)
    ap.add_argument("--tol", type=float, default=None)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    worst, n = {"orig": check_orig, "draw": check_draw, "velonly": check_velonly}[a.mode](a)
    tol = a.tol if a.tol is not None else (1e-10 if a.mode == "draw" else 1e-8)
    print(f"{a.mode}: {n} values compared")
    bad = False
    for k, v in sorted(worst.items()):
        print(f"  {k:45s} max rel diff {v:.3e}" + ("  > tol" if v > tol else ""))
        bad |= v > tol
    if not worst:
        print("  nothing to compare")
        bad = True
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
