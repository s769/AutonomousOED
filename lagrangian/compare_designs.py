#!/usr/bin/env python
"""Compare the designs of the 2^5 knob study (configs/matrix32): how does each knob move the sensors?

For every design size k in --sizes and every pair of configs:
  jaccard   |S1 n S2| / |S1 u S2| of the first k sensors
  dist_km   symmetric mean nearest-neighbour distance between the two sensor sets (0 = identical;
            neighbouring candidates on the 12 x 50 grid are roughly 10-20 km apart)
and, per knob, the statistics over the 16 pairs of configs that differ in that knob only.

Writes one JSON (designs, coordinates, pair matrices, knob effects) used by the report page.
"""
import argparse, glob, itertools, json, os
import numpy as np
import lagr_common as lc

ap = argparse.ArgumentParser()
ap.add_argument("--designs-dir", default=lc.OUT + "/designs")
ap.add_argument("--sizes", type=int, nargs="*", default=[25, 50, 100, 175])
ap.add_argument("--xeval-dir", default=lc.OUT + "/xeval", help="cross_eval_gpu.py outputs (xeval_<tag>_<objective>.json)")
ap.add_argument("--out", default=lc.OUT + "/matrix32_compare.json")
args = ap.parse_args()

OBJ = {("D", False): "doptimal", ("D", True): "qoi", ("A", True): "aqoi", ("A", False): "aoptimal"}
KNOBS = ["criterion", "goal", "pressure", "window", "velocity"]
configs = []
for crit, goal, press, nt, paired in itertools.product("DA", (False, True), ("eul", "lag"), (420, 256), (False, True)):
    tag = f"{press}_nt{nt}" + ("_VP" if paired else "")
    configs.append({"criterion": crit, "goal": goal, "pressure": press, "window": nt, "velocity": paired,
                    "tag": tag, "name": f"{OBJ[(crit, goal)]}_{tag}",
                    "label": f"{crit}{'-goal' if goal else '-std'} {press} {nt}s {'p+v' if paired else 'p'}"})

xy = np.loadtxt(lc.COORDS600, delimiter=",", skiprows=1)[:, :2]  # lon, lat
lat0 = np.deg2rad(xy[:, 1].mean())
km = np.column_stack([(xy[:, 0] - xy[:, 0].mean()) * 111.32 * np.cos(lat0), (xy[:, 1] - xy[:, 1].mean()) * 110.57])
D = np.linalg.norm(km[:, None, :] - km[None, :, :], axis=-1)

for c in configs:
    path = f"{args.designs_dir}/{c['name']}.txt"
    c["sensors"] = np.loadtxt(path, usecols=0, ndmin=1).astype(int).tolist() if os.path.exists(path) else []
    c["n"] = len(c["sensors"])


def pair(a, b, k):
    A, B = a["sensors"][:k], b["sensors"][:k]
    if len(A) < k or len(B) < k:
        return None
    sa, sb = set(A), set(B)
    d = D[np.ix_(A, B)]
    return {"jaccard": len(sa & sb) / len(sa | sb), "shared": len(sa & sb),
            "dist_km": 0.5 * (d.min(axis=1).mean() + d.min(axis=0).mean())}


# baselines: uniform*.txt (uniform175 = the ad hoc, hand-picked 175-sensor set, not a regular grid)
baselines = {}
for f in sorted(glob.glob(f"{args.designs_dir}/uniform*.txt")):
    name = os.path.basename(f)[:-4]
    if name != "PROVENANCE" and name not in {c["name"] for c in configs}:
        baselines[name] = np.loadtxt(f, usecols=0, ndmin=1).astype(int).tolist()

out = {"configs": configs, "baselines": baselines, "coords_lonlat": xy.tolist(), "sizes": args.sizes, "pairs": {}, "knobs": {}}
n = len(configs)
for k in args.sizes:
    J = [[None] * n for _ in range(n)]
    Dm = [[None] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            p = pair(configs[i], configs[j], k)
            if p:
                J[i][j], Dm[i][j] = round(p["jaccard"], 4), round(p["dist_km"], 2)
    out["pairs"][str(k)] = {"jaccard": J, "dist_km": Dm}
    eff = {}
    for knob in KNOBS:
        rows = []
        for i in range(n):
            for j in range(i + 1, n):
                if all((configs[i][q] == configs[j][q]) != (q == knob) for q in KNOBS):
                    p = pair(configs[i], configs[j], k)
                    if p:
                        rows.append({"a": configs[i]["name"], "b": configs[j]["name"], **p})
        if rows:
            eff[knob] = {"n_pairs": len(rows),
                         "jaccard_mean": float(np.mean([r["jaccard"] for r in rows])),
                         "jaccard_min": float(np.min([r["jaccard"] for r in rows])),
                         "jaccard_max": float(np.max([r["jaccard"] for r in rows])),
                         "shared_mean": float(np.mean([r["shared"] for r in rows])),
                         "dist_km_mean": float(np.mean([r["dist_km"] for r in rows])),
                         "pairs": rows}
    out["knobs"][str(k)] = eff

# random baseline: two independent uniform random k-subsets of the 600 candidates
rng = np.random.default_rng(0)
out["random_baseline"] = {}
for k in args.sizes:
    js, ds = [], []
    for _ in range(200):
        A, B = rng.choice(600, k, replace=False), rng.choice(600, k, replace=False)
        js.append(len(set(A) & set(B)) / len(set(A) | set(B)))
        d = D[np.ix_(A, B)]
        ds.append(0.5 * (d.min(axis=1).mean() + d.min(axis=0).mean()))
    out["random_baseline"][str(k)] = {"jaccard": float(np.mean(js)), "dist_km": float(np.mean(ds))}

# cross-evaluation: value[setup tag][objective][design][k], and the same relative to the design that
# was selected for exactly that setup and objective ("own" design): efficiency = value / own value.
out["xeval"], out["efficiency"] = {}, {}
for f in sorted(glob.glob(f"{args.xeval_dir}/xeval_*.json")):
    z = json.load(open(f))
    tag, obj = z["tag"], z["objective"]
    out["xeval"].setdefault(tag, {})[obj] = z["values"]
    own = z["values"].get(f"{obj}_{tag}", {})
    out["efficiency"].setdefault(tag, {})[obj] = {
        d: {k: (v / own[k] if k in own and own[k] else None) for k, v in vals.items()} for d, vals in z["values"].items()}
json.dump(out, open(args.out, "w"))

print("designs present:", sum(1 for c in configs if c["n"]), "of", n, "; sizes:", {c["name"]: c["n"] for c in configs if c["n"] < max(args.sizes)})
for k in args.sizes:
    print(f"\nk = {k}  (random baseline: Jaccard {out['random_baseline'][str(k)]['jaccard']:.3f}, distance {out['random_baseline'][str(k)]['dist_km']:.1f} km)")
    for knob, e in out["knobs"][str(k)].items():
        print(f"  {knob:10s} {e['n_pairs']:2d} pairs: shared {e['shared_mean']:5.1f}/{k}  Jaccard mean {e['jaccard_mean']:.3f} "
              f"[{e['jaccard_min']:.3f}, {e['jaccard_max']:.3f}]  distance {e['dist_km_mean']:5.1f} km")
print("wrote", args.out)
