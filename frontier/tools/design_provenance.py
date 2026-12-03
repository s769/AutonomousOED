#!/usr/bin/env python
"""Provenance of every stored 175-sensor design (round 2, fp64 re-selection).

    python frontier/tools/design_provenance.py --out $AOED_RESULTS/fp64_reselect2/provenance.csv

For each design file in
    $O/designs, $O/alpha0154/designs, $O/vel_noise/designs        (selected on Perlmutter; O = files/lagr_oed)
    $AOED_RESULTS/disp_goal/designs                                (selected on Frontier, round 1, study 6)
($O/disp_goal holds job scripts and cross-evaluations only, no design files) one row with: the setup, objective,
velocity mode and alpha read from the file name and directory; the precision keys exactly as RECORDED in its
.timing.json / .progress.json ("not recorded" when absent: nothing is assumed); where that record came from (a
timing file written by a restart that selected nothing records the precision of that restart, not of the
selection: flagged); a pointer to documents that describe the precision without a machine record; designs that are
byte-identical copies of each other; and whether an fp64 re-selection exists and where (round 1 on Frontier,
Perlmutter's verification/check3_precision, round 2 of this study).
"""
import argparse
import csv
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import aoed_paths  # noqa: E402

O = aoed_paths.OUT
RES = os.environ.get("AOED_RESULTS", os.path.join(os.path.dirname(aoed_paths.FILES), "results"))
R1 = f"{RES}/fp64_reselect"
R2 = f"{RES}/fp64_reselect2"
CHECK3 = f"{O}/verification/check3_precision"

# where the design files are, the machine that selected them, and the alpha a name without _vnr carries
SOURCES = [  # (directory, label, machine, alpha of a paired design whose name has no _vnr suffix)
    (f"{O}/designs", "lagr_oed/designs", "perlmutter", 1.0),
    (f"{O}/alpha0154/designs", "lagr_oed/alpha0154/designs", "perlmutter", 0.0154),
    (f"{O}/vel_noise/designs", "lagr_oed/vel_noise/designs", "perlmutter", 1.0),
    (f"{RES}/disp_goal/designs", "results/disp_goal/designs", "frontier", 1.0),
]
NAME_RE = re.compile(r"^(?P<obj>doptimal|qoi|aqoi|aoptimal|adisp|ahist)_(?P<p>eul|lag)_nt(?P<nt>\d+)"
                     r"(?P<v>_V10|_V20|_VP)?(?:_vnr(?P<vnr>[0-9.e+-]+))?$")
DOC_NOTES = {
    "select_sensors": "verification/check3_precision/README.md: select_sensors.py runs of oed_run.py used "
                      "--precision single (oed_run.py default) - documented, not machine-recorded",
    "rebuilt_175": "designs/PROVENANCE.txt: copied from the owner's runs designs/rebuilt_175 on "
                   "K_prior_4_2d_rebuilt.h5 - precision not documented there",
}


def parse_name(name, default_alpha):
    """(setup, objective, velocity, alpha, vel_channels) of a design name, or None for a non-greedy file."""
    m = NAME_RE.match(name)
    if not m:
        return None
    tag = f"{m['p']}_nt{m['nt']}"
    v = m["v"] or ""
    if v == "_VP":
        alpha = float(m["vnr"]) if m["vnr"] else default_alpha
        return dict(setup=tag + "_VP", objective=m["obj"], velocity="paired", alpha=alpha, vel_channels="")
    if v in ("_V10", "_V20"):  # pressure selection conditioned on a fixed set of velocity channels
        return dict(setup=tag + v, objective=m["obj"], velocity="fixed_set", alpha=1.0, vel_channels=v[2:])
    return dict(setup=tag, objective=m["obj"], velocity="none", alpha=None, vel_channels="")


def canonical(name, info):
    """Name used across the study: alpha = 0.0154 paired designs carry the suffix _vnr0.0154."""
    if info and info["velocity"] == "paired" and info["alpha"] != 1.0 and "_vnr" not in name:
        return f"{name}_vnr{info['alpha']:g}"
    return name


def read_ids(path):
    a = np.loadtxt(path, ndmin=2, comments="#")
    return [int(x) for x in a[:, 0]] if a.size else []


def recorded(path):
    """Precision keys as recorded in the side files of a design."""
    rec, src = {}, []
    for ext in (".timing.json", ".progress.json"):
        f = path + ext
        if os.path.exists(f):
            try:
                d = json.load(open(f))
            except ValueError:
                continue
            got = {k: d[k] for k in ("precision", "factor_arith", "stda_arith", "ranks", "n_start", "n_end",
                                     "selection_seconds", "vel_noise_ratio", "velocity", "objective") if k in d}
            for k, v in got.items():
                rec.setdefault(k, v)
            src.append(os.path.basename(f))
    return rec, src


def command_record(name):
    """Recorded select command of a design (Perlmutter displacement designs: lagr_oed/disp_goal/jobs/cmd_*.txt,
    whose --checkpoint_file names the design): (precision, path) or ("", "")."""
    for f in sorted(glob.glob(f"{O}/disp_goal/jobs/cmd_*.txt")):
        txt = open(f).read().split()
        if "--checkpoint_file" in txt and os.path.basename(txt[txt.index("--checkpoint_file") + 1]) == name + ".txt":
            prec = txt[txt.index("--precision") + 1] if "--precision" in txt else "not recorded"
            return prec, os.path.relpath(f, O)
    return "", ""


def fp64_existing(canon, info):
    """fp64 re-selections that exist for a stored design: [(path, route, machine, k_storage, note)]."""
    out = []
    if not info:
        return out
    o, s = info["objective"], info["setup"]
    f = f"{R1}/compare/{o}_{s}_fp64.txt"  # round 1 block greedy (flat fp64 operators)
    if info["velocity"] == "none" and os.path.exists(f):
        out.append((f, "block_greedy", "frontier", "fp64", "round 1 (01_fp64_reselect.sbatch)"))
    f = f"{R1}/vp/{canon}_fp64.txt"  # round 1 select_velocity on the fp32-stored 2-D K
    if os.path.exists(f):
        out.append((f, "select_velocity", "frontier", "fp32-stored", "round 1 STAGE=vp"))
    f = f"{CHECK3}/greedy64/{canon}_fp64.txt"
    if os.path.exists(f):
        route = "select_velocity" if info["velocity"] == "paired" else "select_sensors"
        kst = "fp64" if s.startswith("eul_nt420") else "fp32-stored"
        out.append((f, route, "perlmutter", kst, "verification/check3_precision (--precision double)"))
    for f in sorted(glob.glob(f"{R2}/designs/f64_{canon}.txt")):
        if len(read_ids(f)) >= 175:
            cj = f[:-4] + ".case.json"
            meta = json.load(open(cj)) if os.path.exists(cj) else {}
            out.append((f, meta.get("route", "?"), "frontier", meta.get("k_storage", "?"), "round 2"))
    return out


def collect():
    rows, seen = [], {}
    for d, label, machine, alpha0 in SOURCES:
        for path in sorted(glob.glob(f"{d}/*.txt")):
            name = os.path.basename(path)[:-4]
            if name == "PROVENANCE":
                continue
            ids = read_ids(path)
            info = parse_name(name, alpha0)
            canon = canonical(name, info)
            rec, src = recorded(path)
            notes = []
            if rec.get("n_start", 0) and rec.get("n_start") == rec.get("n_end"):
                notes.append(f"timing file is from a restart that selected nothing (n_start = n_end = "
                             f"{rec['n_start']}): its precision is that restart's, the selection's is not recorded")
            elif rec.get("n_start"):
                notes.append(f"timing file covers the continuation from k = {rec['n_start']} only")
            if info and not rec.get("precision"):
                if name in ("doptimal_eul_nt420", "qoi_eul_nt420", "aqoi_eul_nt420") and label.endswith("/designs"):
                    notes.append(DOC_NOTES["rebuilt_175"])
                elif info["velocity"] in ("none", "fixed_set") and info["objective"] in ("doptimal", "qoi", "aqoi"):
                    notes.append(DOC_NOTES["select_sensors"])
            key = tuple(ids)
            same = seen.get(key)
            if same is None:
                seen[key] = f"{label}/{name}"
            ex = fp64_existing(canon, info)
            cprec, cfile = command_record(name) if machine == "perlmutter" else ("", "")
            rows.append(dict(
                name=canon, file=path, source=label, machine=machine,
                setup=info["setup"] if info else "", objective=info["objective"] if info else "ad hoc (not greedy)",
                velocity=info["velocity"] if info else "", alpha="" if not info or info["alpha"] is None else f"{info['alpha']:g}",
                n_sensors=len(ids), precision=rec.get("precision", "not recorded"),
                factor_arith=rec.get("factor_arith", "not recorded"), stda_arith=rec.get("stda_arith", "not recorded"),
                record_files=";".join(src) or "none", precision_in_command=cprec or "no command record",
                command_file=cfile, ranks=rec.get("ranks", ""), n_start=rec.get("n_start", ""),
                selection_seconds=rec.get("selection_seconds", ""), same_order_as=same or "",
                fp64_exists="yes" if ex else "no", fp64_files=";".join(e[0] for e in ex),
                fp64_routes=";".join(f"{e[1]}/{e[2]}/{e[3]}" for e in ex), notes=" | ".join(notes)))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=f"{R2}/provenance.csv")
    a = ap.parse_args()
    rows = collect()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    tmp = a.out + ".tmp"
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, a.out)
    print(f"{a.out}: {len(rows)} designs, {sum(r['fp64_exists'] == 'yes' for r in rows)} with an fp64 re-selection")


if __name__ == "__main__":
    main()
