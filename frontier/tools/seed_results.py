#!/usr/bin/env python
"""Seed a Frontier results directory with the finished Perlmutter outputs, so that the restartable drivers
(eval_sets.py skips designs present in any results_g*.jsonl of its --out; run_study.py skips branches whose
<group>__<branch>.json exists) only compute what is missing.  Never overwrites; prints what it copied.

    python frontier/tools/seed_results.py sweeps SRC_SWEEPS_DIR DST_DIR [--pressure-only] [--suffix _pm] [--refresh]
    python frontier/tools/seed_results.py mixed  SRC_RUNS_DIR   DST_RUNS_DIR

sweeps: copies runs/<study>/results_g*.jsonl (as results_g<i>_pm.jsonl), runs/continue/, runs/window/q/ and
runs/param_errors_*.json.  --pressure-only keeps only the rows of pressure-only designs (names without _VP /
_PV), which do not depend on the velocity noise ratio: used to seed the alpha = 1 directory from the
alpha = 0.0154 sweeps (whose velocity rows must be recomputed at alpha = 1).  --suffix replaces the "_pm" of the
copied file names (results_g<i><suffix>.jsonl).  --refresh (for a source that is still growing, e.g. the round-2
sweeps2_a0.0154 directory seeding sweeps2_a1) rewrites a seeded file whose source rows have changed, and with
--pressure-only also writes the pressure-only parameter errors of the source to
runs/param_errors<suffix>_pressure_only.json.
mixed: copies <setup>/<group>__<branch>.json/.npz.
"""
import glob
import json
import os
import shutil
import sys


def copy_new(src, dst, refresh=False):
    if os.path.exists(dst) and not (refresh and open(src, "rb").read() != open(dst, "rb").read()):
        return 0
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst + ".tmp")
    os.replace(dst + ".tmp", dst)
    return 1


def pressure_only(name):
    return "_VP" not in name and "_PV_" not in name


def write_new(out, text, refresh=False):
    if os.path.exists(out) and not (refresh and open(out).read() != text):
        return 0
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out + ".tmp", "w") as fh:
        fh.write(text)
    os.replace(out + ".tmp", out)
    return 1


def sweeps(src, dst, p_only, suffix="_pm", refresh=False):
    n = 0
    for study in ("window", "k", "random", "loss", "loo"):
        for f in sorted(glob.glob(f"{src}/runs/{study}/results_g*.jsonl")):
            out = f"{dst}/runs/{study}/{os.path.basename(f)[:-6]}{suffix}.jsonl"
            if os.path.exists(out) and not refresh:
                continue
            rows = [x for x in open(f) if x.strip()]
            if p_only:
                rows = [x for x in rows if pressure_only(json.loads(x)["name"])]
            if rows:
                n += write_new(out, "".join(rows), refresh)
    extra = glob.glob(f"{src}/runs/continue/*/*")
    if not p_only:  # parameter-error files mix pressure-only and velocity designs (at the source's alpha)
        extra += glob.glob(f"{src}/runs/param_errors_*.json")
    elif refresh:  # the pressure-only part of them, in one file
        errs = {}
        for f in sorted(glob.glob(f"{src}/runs/param_errors_*.json")):
            errs.update({k: v for k, v in json.load(open(f))["errors"].items() if pressure_only(k)})
        if errs:
            meta = {"note": "pressure-only designs (independent of the velocity noise ratio)", "source": src}
            n += write_new(f"{dst}/runs/param_errors{suffix}_pressure_only.json",
                           json.dumps({"meta": meta, "errors": errs}, indent=1), refresh)
    extra += [f for f in glob.glob(f"{src}/runs/window/q/*") if not p_only or pressure_only(os.path.basename(f))]
    for f in extra:
        if os.path.isfile(f):
            n += copy_new(f, dst + f[len(src):], refresh)
    print(f"seeded {n} files into {dst}")


def mixed(src, dst):
    n = 0
    for f in sorted(glob.glob(f"{src}/*/*__*.json")) + sorted(glob.glob(f"{src}/*/*__*.npz")):
        n += copy_new(f, dst + f[len(src):])
    print(f"seeded {n} files into {dst}")


if __name__ == "__main__":
    if len(sys.argv) < 4 or sys.argv[1] not in ("sweeps", "mixed"):
        sys.exit(__doc__)
    if sys.argv[1] == "sweeps":
        suf = sys.argv[sys.argv.index("--suffix") + 1] if "--suffix" in sys.argv else "_pm"
        sweeps(sys.argv[2].rstrip("/"), sys.argv[3].rstrip("/"), "--pressure-only" in sys.argv, suf,
               "--refresh" in sys.argv)
    else:
        mixed(sys.argv[2].rstrip("/"), sys.argv[3].rstrip("/"))
