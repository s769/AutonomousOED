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
"""
import argparse
import json

import numpy as np

N = 600
O = "/pscratch/sd/s/skw/CDS_SHARED/mw-mesh-420s/files/lagr_oed"
COORDS600 = "/global/homes/s/srvenkat/mesh_generation/mw-mesh-300m-sens-12x50-latlon.csv"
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


def specs(tag, with_a600=False, b600_budget=300):
    groups = []
    bases = [("adhoc175", order("uniform175"))]
    for o in ("doptimal", "aqoi"):
        bases.append((f"{o}_{tag}", order(f"{o}_{tag}")))
        bases.append((f"{o}_{tag}_VP", order(f"{o}_{tag}_VP")))
    for bname, base in bases:
        objs = ("doptimal", "aqoi", "qoi") if bname == "adhoc175" else ("doptimal", "aqoi")
        groups += base_groups(bname, base, objs=objs)
    full = list(range(N))
    pre600 = PREFIXES + [300]
    geo = geo_order(np.array(full))
    groups.append({"name": "B_full600", "base": "full600", "velocity_conditioned": "all", "columns": full, "forced": [],
                   "prefixes": pre600,
                   "branches": [{"name": f"gP_{o}", "objective": o, "candidates": full, "budget": b600_budget}
                                for o in ("doptimal", "aqoi")]
                   + [{"name": "geo", "forced": geo[:b600_budget]},
                      {"name": "rand0", "forced": rand_order(np.array(full), 0)[:b600_budget]}]})
    # endpoint: velocity and pressure at all 600 (= the all600_<tag>_VP case)
    groups.append({"name": "B_full600_all", "base": "full600", "velocity_conditioned": "all", "columns": full,
                   "forced": [], "prefixes": [N], "branches": [{"name": "allP", "forced": full}]})
    if with_a600:
        groups.append({"name": "A_full600", "base": "full600", "columns": full + [N + j for j in full], "forced": full,
                       "prefixes": pre600,
                       "branches": [{"name": f"gV_{o}", "objective": o, "candidates": [N + j for j in full],
                                     "budget": b600_budget} for o in ("doptimal", "aqoi")]
                       + [{"name": "geo", "forced": [N + j for j in geo[:b600_budget]]},
                          {"name": "rand0", "forced": [N + j for j in rand_order(np.array(full), 0)[:b600_budget]]}]})
    return {"setup": tag, "groups": groups}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--out", required=True)
    ap.add_argument("--groups", default=None, help="comma list of group names to keep")
    ap.add_argument("--with-a600", action="store_true")
    a = ap.parse_args()
    sp = specs(a.tag, with_a600=a.with_a600)
    if a.groups:
        keep = a.groups.split(",")
        sp["groups"] = [g for g in sp["groups"] if g["name"] in keep]
    json.dump(sp, open(a.out, "w"))
    print(a.out, [g["name"] for g in sp["groups"]])
