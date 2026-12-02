#!/usr/bin/env python
"""Seed a Frontier results directory with the finished Perlmutter outputs, so that the restartable drivers
(eval_sets.py skips designs present in any results_g*.jsonl of its --out; run_study.py skips branches whose
<group>__<branch>.json exists) only compute what is missing.  Never overwrites; prints what it copied.

    python frontier/tools/seed_results.py sweeps SRC_SWEEPS_DIR DST_DIR [--pressure-only]
    python frontier/tools/seed_results.py mixed  SRC_RUNS_DIR   DST_RUNS_DIR

sweeps: copies runs/<study>/results_g*.jsonl (as results_g<i>_pm.jsonl), runs/continue/, runs/window/q/ and
runs/param_errors_*.json.  --pressure-only keeps only the rows of pressure-only designs (names without _VP /
_PV), which do not depend on the velocity noise ratio: used to seed the alpha = 1 directory from the
alpha = 0.0154 sweeps (whose velocity rows must be recomputed at alpha = 1).
mixed: copies <setup>/<group>__<branch>.json/.npz.
"""
import glob
import json
import os
import shutil
import sys


def copy_new(src, dst):
    if os.path.exists(dst):
        return 0
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst + ".tmp")
    os.replace(dst + ".tmp", dst)
    return 1


def pressure_only(name):
    return "_VP" not in name and "_PV_" not in name


def sweeps(src, dst, p_only):
    n = 0
    for study in ("window", "k", "random", "loss", "loo"):
        for f in sorted(glob.glob(f"{src}/runs/{study}/results_g*.jsonl")):
            out = f"{dst}/runs/{study}/{os.path.basename(f)[:-6]}_pm.jsonl"
            if os.path.exists(out):
                continue
            rows = [x for x in open(f) if x.strip()]
            if p_only:
                rows = [x for x in rows if pressure_only(json.loads(x)["name"])]
            if rows:
                os.makedirs(os.path.dirname(out), exist_ok=True)
                with open(out + ".tmp", "w") as fh:
                    fh.writelines(rows)
                os.replace(out + ".tmp", out)
                n += 1
    extra = glob.glob(f"{src}/runs/continue/*/*")
    if not p_only:  # parameter-error files mix pressure-only and velocity designs (at the source's alpha)
        extra += glob.glob(f"{src}/runs/param_errors_*.json")
    extra += [f for f in glob.glob(f"{src}/runs/window/q/*") if not p_only or pressure_only(os.path.basename(f))]
    for f in extra:
        if os.path.isfile(f):
            n += copy_new(f, dst + f[len(src):])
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
        sweeps(sys.argv[2].rstrip("/"), sys.argv[3].rstrip("/"), "--pressure-only" in sys.argv)
    else:
        mixed(sys.argv[2].rstrip("/"), sys.argv[3].rstrip("/"))
