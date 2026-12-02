#!/usr/bin/env python
"""Compare velocity designs selected at two velocity/pressure noise ratios (alpha = sigma_v^2 / sigma_p^2).

For every velocity setup (tag <eul|lag>_nt<420|256>_VP) and objective, with the new designs in --new-dir and
the reference designs in --old-dir (same file names <objective>_<tag>.txt):

  sets      at each size k: sensors moved (k - |S_new[:k] n S_old[:k]|), Jaccard index, symmetric mean
            nearest-neighbour distance (km) between the two first-k sets
  expected  from cross_eval_gpu.py outputs: the value of the new design, the reference design (registered
            in the new cross-evaluation as a1_<objective>_<tag>), the pressure-only design of the same
            objective and window (<objective>_<p>_nt<steps>), and the baselines, all evaluated at the new
            alpha (--xeval-new); and, from --xeval-old, the reference design evaluated at the old alpha.
            gain = new / reference - 1 under the new alpha (all four objectives: larger = better).

    python compare_alpha.py --new-dir <alpha0154>/designs --old-dir <lagr_oed>/designs \
        --xeval-new <alpha0154>/xeval --xeval-old <lagr_oed>/xeval --out alpha_compare.json
"""
import argparse, glob, json, os, sys
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import aoed_paths  # noqa: E402  (data locations; AOED_DATA_ROOT redirects them)

TAGS = [f"{p}_nt{nt}_VP" for p in ("eul", "lag") for nt in (420, 256)]
OBJS = ["doptimal", "qoi", "aqoi", "aoptimal"]


def set_metrics(a, b, k, dist=None):
    """Sensors moved, Jaccard and (with a distance matrix) the symmetric mean nearest-neighbour distance
    between the first k entries of two greedy orders; None if either order is shorter than k."""
    A, B = list(a)[:k], list(b)[:k]
    if len(A) < k or len(B) < k:
        return None
    sa, sb = set(A), set(B)
    out = {"moved": k - len(sa & sb), "jaccard": len(sa & sb) / len(sa | sb)}
    if dist is not None:
        d = dist[np.ix_(A, B)]
        out["dist_km"] = float(0.5 * (d.min(axis=1).mean() + d.min(axis=0).mean()))
    return out


def km_matrix(coords_csv):
    xy = np.loadtxt(coords_csv, delimiter=",", skiprows=1)[:, :2]  # lon, lat
    lat0 = np.deg2rad(xy[:, 1].mean())
    km = np.column_stack([(xy[:, 0] - xy[:, 0].mean()) * 111.32 * np.cos(lat0), (xy[:, 1] - xy[:, 1].mean()) * 110.57])
    return np.linalg.norm(km[:, None, :] - km[None, :, :], axis=-1)


def load_xeval(d):
    vals = {}
    for f in sorted(glob.glob(f"{d}/xeval_*.json")):
        if ".part" in f:
            continue
        z = json.load(open(f))
        vals.setdefault(z["tag"], {})[z["objective"]] = z["values"]
    return vals


def read_design(path):
    return np.loadtxt(path, usecols=0, ndmin=1).astype(int).tolist() if os.path.exists(path) else []


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--new-dir", required=True)
    ap.add_argument("--old-dir", required=True)
    ap.add_argument("--xeval-new", required=True)
    ap.add_argument("--xeval-old", default=None)
    ap.add_argument("--ref-prefix", default="a1_", help="name prefix of the reference designs in --xeval-new")
    ap.add_argument("--sizes", type=int, nargs="*", default=[25, 50, 100, 175])
    ap.add_argument("--coords", default=aoed_paths.MESH + "/mw-mesh-300m-sens-12x50-latlon.csv")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    dist = km_matrix(args.coords) if os.path.exists(args.coords) else None
    xn = load_xeval(args.xeval_new)
    xo = load_xeval(args.xeval_old) if args.xeval_old else {}
    out = {"sizes": args.sizes, "sets": {}, "expected": {}, "summary": []}
    for tag in TAGS:
        base = tag[:-3]
        for obj in OBJS:
            name = f"{obj}_{tag}"
            new, old = read_design(f"{args.new_dir}/{name}.txt"), read_design(f"{args.old_dir}/{name}.txt")
            out["sets"][name] = {str(k): set_metrics(new, old, k, dist) for k in args.sizes}
            for eobj in OBJS:
                v = xn.get(tag, {}).get(eobj, {})
                row = {"new": v.get(name, {}), "ref": v.get(args.ref_prefix + name, {}),
                       "pressure_only": v.get(f"{obj}_{base}", {}), "ref_at_old_alpha": xo.get(tag, {}).get(eobj, {}).get(name, {})}
                for b in sorted(n for n in v if n.startswith("uniform")):
                    row[b] = v[b]
                row["gain_vs_ref"] = {k: (row["new"][k] / row["ref"][k] - 1.0) if row["ref"].get(k) and k in row["new"] else None
                                      for k in map(str, args.sizes)}
                out["expected"].setdefault(name, {})[eobj] = row
            m = out["sets"][name].get("175")
            own = out["expected"][name][obj]
            out["summary"].append({"design": name, "moved_175": m and m["moved"], "jaccard_175": m and m["jaccard"],
                                   "own_value_new": own["new"].get("175"), "own_value_ref": own["ref"].get("175"),
                                   "own_gain_175": own["gain_vs_ref"].get("175"),
                                   "ref_value_at_old_alpha": own["ref_at_old_alpha"].get("175")})
    json.dump(out, open(args.out, "w"), indent=1)
    for r in out["summary"]:
        print(r)
    print("wrote", args.out)
    return out


if __name__ == "__main__":
    main()
