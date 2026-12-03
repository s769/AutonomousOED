#!/usr/bin/env python
"""Write the run_study.py spec of the mixed-observation study for one setup.

Model (owner's): a base network; either (A) every base sensor measures pressure and a subset of n_v
base sensors also measures velocity, or (B) every base sensor measures velocity and a subset of n_p
base sensors also measures pressure.  No channel outside the base.

Bases: adhoc175 (O/designs/uniform175.txt, an ad hoc 175-sensor selection), the greedy 175-sensor
designs <obj>_<tag> and <obj>_<tag>_VP (obj = doptimal, aqoi), and the full 600 network.
Channel ids: pressure at candidate i = i, velocity at candidate j = 600 + j.

Group A_<base>: forced = pressure at every base sensor (base order); branches choose the velocity
subset within the base: greedy (gV_<obj>, conditioned on the pressure data and the velocity already
chosen), first n in base order (first), geographic farthest-point within the base (geo), random
orders of the base (rand<k>).
Group B_<base>: forced = velocity at every base sensor; branches choose the pressure subset the
same way (gP_<obj>, first, geo, rand<k>).
Group B_full600: velocity at all 600 eliminated exactly (velocity_cond.py), pressure subset of the
600 (budget 300).  Group A_full600 (optional, --with-a600): forced pressure at all 600, then velocity.

--fp64-manifest M (round 2): for every manifest entry with "differs" true whose stored design is one of the
greedy bases of this spec (O/designs/<obj>_<tag>[_VP].txt, obj in --base-objs), the groups A_<name> and B_<name>
(name = the entry's "name", f64_<stored name>) with the base read from the entry's "file" and the branch set of
the stored counterpart; --fp64-only keeps only these groups.  Without --fp64-manifest the output is unchanged.
"""
import argparse
import json
import os
import sys

import numpy as np

N = 600
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import aoed_paths  # noqa: E402  (data locations; AOED_DATA_ROOT redirects them)

O = aoed_paths.OUT
COORDS600 = aoed_paths.MESH + "/mw-mesh-300m-sens-12x50-latlon.csv"
PREFIXES = [0, 1, 2, 5, 10, 20, 40, 80, 175]


def order(name, designs=O + "/designs"):
    return [int(x) for x in np.loadtxt(f"{designs}/{name}.txt", ndmin=2)[:, 0]]


def geo_order(base):
    """Farthest-point order within ``base`` (lon/lat, lon scaled by cos lat), starting at the base
    sensor nearest the base centroid (as lagrangian/velocity_sweep.py)."""
    xy = np.loadtxt(COORDS600, delimiter=",", skiprows=1)[:, :2][base]
    xyc = (xy - xy.mean(0)) * np.array([np.cos(np.deg2rad(xy[:, 1].mean())), 1.0])
    fps = [int(np.argmin((xyc ** 2).sum(1)))]
    dmin = ((xyc - xyc[fps[0]]) ** 2).sum(1)
    while len(fps) < len(base):
        j = int(np.argmax(dmin))
        fps.append(j)
        dmin = np.minimum(dmin, ((xyc - xyc[j]) ** 2).sum(1))
    return [int(base[j]) for j in fps]


def rand_order(base, seed):
    return [int(base[j]) for j in np.random.default_rng(seed).permutation(len(base))]


def base_groups(bname, base, objs=("doptimal", "aqoi"), n_random=3, budget=None):
    budget = budget or len(base)
    V = lambda lst: [N + j for j in lst]  # noqa: E731
    orders = {"first": base, "geo": geo_order(np.array(base))}
    orders.update({f"rand{r}": rand_order(np.array(base), r) for r in range(n_random)})
    out = []
    for kind in ("A", "B"):
        forced = base if kind == "A" else V(base)
        cand = V(base) if kind == "A" else list(base)
        tag = "gV" if kind == "A" else "gP"
        br = [{"name": f"{tag}_{o}", "objective": o, "candidates": cand, "budget": budget} for o in objs]
        br += [{"name": nm, "forced": (V(o) if kind == "A" else o)[:budget]} for nm, o in orders.items()]
        out.append({"name": f"{kind}_{bname}", "base": bname, "columns": sorted(base + V(base)), "forced": forced,
                    "prefixes": PREFIXES, "branches": br})
    return out


def load_manifest(path):
    """The fp64 re-selection manifest: a json list of entries with keys name, stored, file, setup, objective,
    velocity, alpha, differs, first_diff_k, k_storage, route, machine (frontier/tools/fp64_round2.py)."""
    with open(path) as fh:
        man = json.load(fh)
    if not isinstance(man, list):
        raise ValueError(f"{path}: expected a json list of design entries")
    return man


def stored_name(entry):
    """Stored design name of a manifest entry ("stored" is a design file path or a bare name)."""
    st = str(entry["stored"])
    return os.path.basename(st)[:-4] if st.endswith(".txt") else st


def fp64_bases(manifest, base_names, designs=None):
    """[(fp64 name, stored base name, design file)] of the manifest entries that differ from a round-1 base in base_names.
    A stored path must be the base file O/designs/<base>.txt itself (e.g. the alpha = 0.0154 _VP re-selections
    in alpha0154/designs are not bases of this study); a bare stored name of a velocity design must have alpha 1
    or none."""
    designs = designs or O + "/designs"
    last = {e["name"]: i for i, e in enumerate(manifest)}  # a later entry of the same name supersedes an earlier one
    out = []
    for e in (e for i, e in enumerate(manifest) if last[e["name"]] == i):
        if not e.get("differs"):
            continue
        sn = stored_name(e)
        if sn not in base_names:
            continue
        st = str(e["stored"])
        if st.endswith(".txt"):
            if os.path.realpath(st) != os.path.realpath(f"{designs}/{sn}.txt"):
                continue
        elif e.get("velocity", "none") != "none" and e.get("alpha") not in (None, 1, 1.0):
            continue
        name = str(e["name"])
        if not name.replace("_", "").replace(".", "").isalnum() or name in base_names or "__" in name:
            raise ValueError(f"manifest name {name!r} cannot be used as a base name")
        out.append((name, sn, str(e["file"])))
    if len({n for n, _, _ in out}) != len(out):
        raise ValueError("duplicate manifest names")
    return out


def specs(tag, with_a600=False, b600_budget=300, base_objs=("doptimal", "aqoi"), goal_d_all=False, n_random_600=1,
          suffix_600="", fp64_manifest=None, fp64_only=False):
    """Defaults reproduce the original study.  Extensions (frontier/README.md, study 3): more design bases
    (base_objs, e.g. + qoi, aoptimal), the goal-D rule for every base (goal_d_all), the full-600 branches to
    b600_budget channels with n_random_600 random orders; suffix_600 is appended to the full-600 branch names
    so that longer runs never collide with (and are never skipped because of) the original 300-channel ones."""
    groups = []
    bases = [("adhoc175", order("uniform175"))]
    for o in base_objs:
        bases.append((f"{o}_{tag}", order(f"{o}_{tag}")))
        bases.append((f"{o}_{tag}_VP", order(f"{o}_{tag}_VP")))
    def objs_of(bname):
        return ("doptimal", "aqoi", "qoi") if (bname == "adhoc175" or goal_d_all) else ("doptimal", "aqoi")

    for bname, base in bases:
        groups += base_groups(bname, base, objs=objs_of(bname))
    fp64_groups = []
    if fp64_manifest is not None:  # round 2: the fp64 re-selection of a stored base, same branch set
        names = [b for b, _ in bases if b != "adhoc175"]
        for fname, sname, path in fp64_bases(fp64_manifest, names):
            base = [int(x) for x in np.loadtxt(path, ndmin=2)[:, 0]]
            if len(base) != len(dict(bases)[sname]) or len(set(base)) != len(base) or not set(base) <= set(range(N)):
                raise ValueError(f"{path}: not a {len(dict(bases)[sname])}-sensor design")
            gs = base_groups(fname, base, objs=objs_of(sname))
            for g in gs:  # informational keys (run_study.py reads name, base, columns, forced, prefixes, branches)
                g["counterpart"] = sname
                g["precision"] = "fp64"
            fp64_groups += gs
    full = list(range(N))
    pre600 = sorted(set(PREFIXES + [300, b600_budget]))
    x = suffix_600
    rands = [{"name": f"rand{r}{x}", "forced": rand_order(np.array(full), r)[:b600_budget]} for r in range(n_random_600)]
    geo = geo_order(np.array(full))
    groups.append({"name": "B_full600", "base": "full600", "velocity_conditioned": "all", "columns": full, "forced": [],
                   "prefixes": pre600,
                   "branches": [{"name": f"gP_{o}{x}", "objective": o, "candidates": full, "budget": b600_budget}
                                for o in ("doptimal", "aqoi") + (("qoi",) if goal_d_all else ())]
                   + [{"name": f"geo{x}", "forced": geo[:b600_budget]}] + rands})
    # endpoint: velocity and pressure at all 600 (= the all600_<tag>_VP case)
    groups.append({"name": "B_full600_all", "base": "full600", "velocity_conditioned": "all", "columns": full,
                   "forced": [], "prefixes": [N], "branches": [{"name": "allP", "forced": full}]})
    if with_a600:
        groups.append({"name": "A_full600", "base": "full600", "columns": full + [N + j for j in full], "forced": full,
                       "prefixes": pre600,
                       "branches": [{"name": f"gV_{o}{x}", "objective": o, "candidates": [N + j for j in full],
                                     "budget": b600_budget} for o in ("doptimal", "aqoi") + (("qoi",) if goal_d_all else ())]
                       + [{"name": f"geo{x}", "forced": [N + j for j in geo[:b600_budget]]}]
                       + [{"name": b["name"], "forced": [N + j for j in b["forced"]]} for b in rands]})
    if fp64_only:
        groups = []
    return {"setup": tag, "groups": groups + fp64_groups}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--out", required=True)
    ap.add_argument("--groups", default=None, help="comma list of group names to keep")
    ap.add_argument("--with-a600", action="store_true")
    ap.add_argument("--b600-budget", type=int, default=300, help="channels chosen on the full 600 network")
    ap.add_argument("--n-random-600", type=int, default=1, help="random orders on the full 600 network")
    ap.add_argument("--suffix-600", default="", help="appended to the full-600 branch names (e.g. _n600)")
    ap.add_argument("--base-objs", default="doptimal,aqoi", help="greedy designs used as bases (comma list)")
    ap.add_argument("--goal-d-all", action="store_true", help="goal-D (qoi) subset rule for every base")
    ap.add_argument("--fp64-manifest", default=None,
                    help="round 2: add the fp64 re-selections of the stored bases (json list, see the module doc)")
    ap.add_argument("--fp64-only", action="store_true", help="with --fp64-manifest: only the fp64 base groups")
    a = ap.parse_args()
    if a.fp64_only and not a.fp64_manifest:
        ap.error("--fp64-only needs --fp64-manifest")
    sp = specs(a.tag, with_a600=a.with_a600, b600_budget=a.b600_budget, base_objs=tuple(a.base_objs.split(",")),
               goal_d_all=a.goal_d_all, n_random_600=a.n_random_600, suffix_600=a.suffix_600,
               fp64_manifest=load_manifest(a.fp64_manifest) if a.fp64_manifest else None, fp64_only=a.fp64_only)
    if a.groups:
        keep = a.groups.split(",")
        sp["groups"] = [g for g in sp["groups"] if g["name"] in keep]
    tmp = f"{a.out}.tmp{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(sp, fh)
    os.replace(tmp, a.out)
    print(a.out, [g["name"] for g in sp["groups"]])
