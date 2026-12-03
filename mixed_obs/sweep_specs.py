#!/usr/bin/env python
"""Design lists (eval_sets.py specs) of the four sweep studies, and their index files.

    python sweep_specs.py --out DIR [--designs O/designs]

Setups: pressure eul | lag, window nt (leading nt samples of every channel, as the AutInv nt256
cases), velocity: none ("P") or a velocity channel at every design sensor ("PV", eliminated
exactly with velocity_cond.py, so every design is pressure-sized).  Channel ids: pressure at
sensor i = i, velocity at sensor j = 600 + j.

1. window  (window_<p>_g<g>.json): T in WINDOWS, networks adhoc175, aqoi/doptimal selected at 420 s
   and at 256 s (P designs for P, _VP designs for PV), all600; last prefix, y solved, q kept.
2. error_vs_k (k_<tag>.json): the 32 greedy designs in greedy order, every prefix recorded
   (PV: pressure and velocity of a sensor are consecutive channels, recorded per sensor), y solved
   at KS.  The continuation beyond 175 is a run_study.py spec (continue_<tag>.json).
3. random (random_<tag>.json): N_RANDOM random 175-subsets of the 600 (seed SEED_RANDOM, the same
   subsets for every setup), last prefix, y solved.
4. loss (loss_<tag>.json): bases adhoc175, aqoi_<tag>, doptimal_<tag>; r in R_LOSS sensors removed,
   N_DRAWS draws each (seed SEED_LOSS; positions in the base's sorted sensor list, the same draws for
   every base and setup); "top": the first r of the greedy order; PV setups also "vfail" (pressure
   kept at every base sensor, velocity lost at the removed ones).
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
WINDOWS = [30, 60, 90, 120, 150, 180, 210, 256, 300, 360, 420]
KS = [1, 2, 5, 10, 25, 50, 75, 100, 125, 150, 175]
OBJS = ("doptimal", "qoi", "aqoi", "aoptimal")
TAGS = [f"{p}_nt{nt}{v}" for p in ("eul", "lag") for nt in (420, 256) for v in ("", "_VP")]
N_RANDOM, SEED_RANDOM = 200, 20261201
R_LOSS, N_DRAWS, SEED_LOSS = (5, 10, 20, 40), 20, 20261202
BUDGET = 175


def order(name, designs):
    return [int(x) for x in np.loadtxt(f"{designs}/{name}.txt", ndmin=2)[:, 0]]


def setup_of(tag):
    """'lag_nt420_VP' -> ('lag_nt420', True)."""
    return (tag[:-3], True) if tag.endswith("_VP") else (tag, False)


def design(name, group, setup, sensors, pv, **kw):
    """P: pressure channels of ``sensors`` in order; PV: the same, velocity at the same sensors eliminated."""
    d = {"name": name, "group": group, "setup": setup, "seq": [int(c) for c in sensors]}
    if pv:
        d["vcond"] = sorted(int(c) for c in sensors)
    d.update(kw)
    return d


def pairs(sensors):
    """Explicit pressure + velocity channels per sensor, in order (prefix 2k = first k sensors)."""
    return [c for i in sensors for c in (int(i), N + int(i))]


def random_subsets(n=N_RANDOM, size=BUDGET, seed=SEED_RANDOM):
    rng = np.random.default_rng(seed)
    return np.array([np.sort(rng.choice(N, size, replace=False)) for _ in range(n)], dtype=np.int64)


def loss_draws(rs=R_LOSS, n=N_DRAWS, base_size=BUDGET, seed=SEED_LOSS):
    """{r: (n, r) positions in the sorted base} with one generator, r in the given order."""
    rng = np.random.default_rng(seed)
    return {r: np.array([np.sort(rng.choice(base_size, r, replace=False)) for _ in range(n)]) for r in rs}


# ---------------------------------------------------------------------------------------------
def window_designs(p, designs, objs=("aqoi", "doptimal")):
    out = []
    nets = {"adhoc175": (order("uniform175", designs),) * 2}
    for o in objs:
        for sel in (420, 256):
            nets[f"{o}{sel}"] = (order(f"{o}_{p}_nt{sel}", designs), order(f"{o}_{p}_nt{sel}_VP", designs))
    nets["all600"] = (list(range(N)),) * 2
    for T in WINDOWS:
        for net, (sP, sPV) in nets.items():
            for mode, S in (("P", sP), ("PV", sPV)):
                out.append(design(f"w_{p}_T{T}_{mode}_{net}", "window", f"{p}_nt{T}", S, mode == "PV", record="last",
                                  solve="last", keep_q=True,
                                  meta={"study": "window", "pressure": p, "T": T, "mode": mode, "network": net}))
    return out


def k_design(name, tag, S, meta):
    """One error-vs-k design: every prefix recorded, y solved at KS (PV: per sensor, pressure + velocity)."""
    setup, pv = setup_of(tag)
    if pv:
        return {"name": name, "group": "error_vs_k", "setup": setup, "seq": pairs(S),
                "record": [2 * k for k in range(1, len(S) + 1)], "solve": [2 * k for k in KS], "meta": meta}
    return {"name": name, "group": "error_vs_k", "setup": setup, "seq": S, "record": "all", "solve": KS, "meta": meta}


def k_designs(tag, designs):
    return [k_design(f"k_{o}_{tag}", tag, order(f"{o}_{tag}", designs),
                     {"study": "error_vs_k", "tag": tag, "objective": o}) for o in OBJS]


def continue_spec(tag, designs, budget=125, check=10):
    """run_study.py spec: force the 175-sensor design, then greedy pressure picks among the other
    candidates with the same objective; plus a from-scratch greedy of ``check`` picks to compare
    with the first picks of the design file."""
    groups = []
    for o in ("aqoi", "doptimal"):
        S = order(f"{o}_{tag}", designs)
        groups.append({"name": f"C_{o}", "base": f"{o}_{tag}", "columns": {"p": "all"}, "forced": S,
                       "prefixes": [0, 25, 50, 75, 100, 125],
                       "branches": [{"name": f"g_{o}", "objective": o, "candidates": "p", "budget": budget}]})
        groups.append({"name": f"V_{o}", "base": "none", "columns": {"p": "all"}, "forced": [], "prefixes": [check],
                       "branches": [{"name": f"g_{o}", "objective": o, "candidates": "p", "budget": check}]})
    return {"setup": tag, "groups": groups}


def random_designs(tag, subsets):
    setup, pv = setup_of(tag)
    return [design(f"r_{tag}_{i:03d}", "random", setup, S, pv, record="last", solve="last",
                   meta={"study": "random", "tag": tag, "subset": i}) for i, S in enumerate(subsets)]


def loss_base(tag, label, S, draws, m0, top=None):
    """Sensor-loss designs of one base design S (greedy order; names l_<tag>_<label>_...).  Random removals:
    for draw j at r, the sensors at positions draws[r][j] of the base's sensors sorted by id.  top: the order
    whose first r sensors are the top-r removals (None: no top-r designs)."""
    setup, pv = setup_of(tag)
    Ss = np.sort(np.array(S))
    out = [design(f"l_{tag}_{label}_r0", "loss", setup, S, pv, record="last", meta={**m0, "kind": "none", "r": 0})]
    for r, D in draws.items():
        for j, pos in enumerate(D):
            lost = set(Ss[pos].tolist())
            keep = [c for c in S if c not in lost]
            out.append(design(f"l_{tag}_{label}_rand_r{r}_{j:02d}", "loss", setup, keep, pv, record="last",
                              meta={**m0, "kind": "random", "r": r, "draw": j}))
            if pv:  # velocity of the lost sensors fails, pressure everywhere
                out.append({"name": f"l_{tag}_{label}_vfail_r{r}_{j:02d}", "group": "loss", "setup": setup,
                            "seq": list(S), "vcond": sorted(keep), "record": "last",
                            "meta": {**m0, "kind": "vfail_random", "r": r, "draw": j}})
    if top is None:
        return out
    S = [int(c) for c in top]
    assert sorted(S) == sorted(Ss.tolist()), "the top-r order must be a permutation of the base"
    if not pv:  # one sequence in reverse greedy order gives every top-r removal
        out.append({"name": f"l_{tag}_{label}_top", "group": "loss", "setup": setup, "seq": S[::-1],
                    "record": [len(S) - r for r in R_LOSS], "meta": {**m0, "kind": "top", "r": list(R_LOSS)}})
    else:
        for r in R_LOSS:
            keep = S[r:]
            out.append(design(f"l_{tag}_{label}_top_r{r}", "loss", setup, keep, True, record="last",
                              meta={**m0, "kind": "top", "r": r}))
            out.append({"name": f"l_{tag}_{label}_vfailtop_r{r}", "group": "loss", "setup": setup, "seq": list(S),
                        "vcond": sorted(keep), "record": "last", "meta": {**m0, "kind": "vfail_top", "r": r}})
    return out


def loss_designs(tag, designs, draws, objs=("aqoi", "doptimal"), adhoc_rank=None):
    """adhoc_rank: optional sensor order of the ad hoc set, most important first (leave-one-out ranking,
    loo_ranking()); it adds the top-r removals for the ad hoc base (kind "top")."""
    bases = {"adhoc175": order("uniform175", designs)}
    for o in objs:
        bases[o] = order(f"{o}_{tag}", designs)
    out = []
    for bname, S in bases.items():
        # top-r for the ad hoc set needs a ranking (leave-one-out): loo_designs / loo_ranking
        top = adhoc_rank if bname == "adhoc175" else S
        out += loss_base(tag, bname, S, draws, {"study": "loss", "tag": tag, "base": bname}, top=top)
    return out


def loo_designs(tag, designs):
    """Leave-one-out designs of the ad hoc 175 set: one design per sensor, without that sensor (PV setups:
    pressure and velocity of the sensor both removed).  Their values against the intact set give the
    ranking used for the ad hoc top-r removals (loo_ranking)."""
    setup, pv = setup_of(tag)
    S = order("uniform175", designs)
    return [design(f"lo_{tag}_adhoc175_{i:03d}", "loo", setup, [c for c in S if c != i], pv, record="last",
                   meta={"study": "loo", "tag": tag, "base": "adhoc175", "removed": int(i)}) for i in sorted(S)]


def loo_ranking(rows, tag, metric="aqoi"):
    """Sensors of the ad hoc set ordered by the loss of ``metric`` when each is removed alone (largest loss
    first; ties by sensor id).  rows: eval_sets results (dicts with name, meta, records) of loo_designs(tag)."""
    vals = {}
    for r in rows:
        m = r.get("meta", {})
        if m.get("study") == "loo" and m.get("tag") == tag:
            vals[int(m["removed"])] = float(r["records"][-1][metric])
    if not vals:
        raise ValueError(f"no leave-one-out results for {tag}")
    # doptimal / aqoi / qoi: larger is better, so the most important sensor leaves the smallest value
    return [i for i, _ in sorted(vals.items(), key=lambda kv: (kv[1], kv[0]))]


# ---------------------------------------------------------------------------------------------
# fp64 re-selections of stored designs (manifest of frontier/tools/fp64_reselect.py), ADDED to the sweeps
FP64_KEYS = ("name", "stored", "file", "setup", "objective", "velocity", "alpha", "differs", "first_diff_k", "k_storage")


def fp64_entries(path, objs=OBJS):
    """Manifest entries usable in the sweeps: (used, skipped).  An entry is used when it ``differs`` from its
    stored design and that stored design is a sweep network / base / error-vs-k design: objective in OBJS
    (window networks and loss bases: in ``objs``), setup in the 4 pressure setups, velocity "none" (the P
    design <obj>_<setup>) or "paired" at alpha = 1 (the _VP design of lagr_oed/designs; the alpha = 0.0154
    re-selections of alpha0154/designs are not sweep designs).  Used entries get tag, seq (sensor ids in
    selection order, column 1 of ``file``) and sha256 of ``file``."""
    import hashlib

    used, skipped = [], []
    for e in json.load(open(path)):
        miss = [k for k in FP64_KEYS if k not in e]
        if miss:
            raise ValueError(f"{path}: entry {e.get('name')} lacks {miss}")
        tag = e["setup"] + ("_VP" if e["velocity"] == "paired" else "")
        stored = os.path.basename(str(e["stored"]))
        stored = stored[:-4] if stored.endswith(".txt") else stored
        why = None
        if not e["differs"]:
            why = "same order as the stored design (differs false)"
        elif e["velocity"] not in ("none", "paired"):
            why = f"velocity {e['velocity']!r}"
        elif e["velocity"] == "paired" and (e["alpha"] is None or float(e["alpha"]) != 1.0):
            why = f"paired re-selection at alpha = {e['alpha']}: its stored design is not a sweep design"
        elif tag not in TAGS or e["objective"] not in OBJS:
            why = f"objective {e['objective']} / setup {tag} not in the sweeps"
        elif stored != f"{e['objective']}_{tag}":
            why = f"stored design {e['stored']} is not {e['objective']}_{tag}"
        if why is None:
            S = [int(x) for x in np.loadtxt(e["file"], ndmin=2)[:, 0]]
            if len(S) != BUDGET or len(set(S)) != BUDGET or not all(0 <= c < N for c in S):
                why = f"{e['file']}: {len(S)} sensors ({len(set(S))} distinct), expected {BUDGET} distinct ids"
        sha = hashlib.sha256(open(e["file"], "rb").read()).hexdigest() if os.path.isfile(e["file"]) else None
        if why is not None:
            skipped.append({"name": e["name"], "reason": why, "sha256": sha})
            continue
        used.append({**{k: e[k] for k in FP64_KEYS}, "tag": tag, "seq": S, "sha256": sha})
    return used, skipped


def fp64_meta(e):
    return {"precision": "fp64", "design": e["name"], "stored": e["stored"], "k_storage": e["k_storage"],
            "first_diff_k": e["first_diff_k"]}


def fp64_window_designs(p, entries, objs=OBJS):
    """Window networks f64_<obj><sel> (P mode for a pressure-only re-selection, PV mode for a paired one;
    meta network <obj><sel> as the stored network, precision fp64)."""
    out = []
    for T in WINDOWS:
        for e in entries:
            pe, nt = e["setup"].split("_")
            if pe != p or e["objective"] not in objs:
                continue
            net, mode = f"{e['objective']}{nt[2:]}", ("PV" if e["velocity"] == "paired" else "P")
            out.append(design(f"w_{p}_T{T}_{mode}_f64_{net}", "window", f"{p}_nt{T}", e["seq"], mode == "PV",
                              record="last", solve="last", keep_q=True,
                              meta={"study": "window", "pressure": p, "T": T, "mode": mode, "network": net,
                                    **fp64_meta(e)}))
    return out


def fp64_k_designs(tag, entries):
    return [k_design(f"k_{e['name']}", tag, e["seq"],
                     {"study": "error_vs_k", "tag": tag, "objective": e["objective"], **fp64_meta(e)})
            for e in entries if e["tag"] == tag]


def fp64_loss_designs(tag, entries, draws, objs=OBJS):
    """Sensor-loss bases f64_<obj>: the same draws (positions in the base's sorted sensor list) and the same
    top-r rule (first r of its own greedy order) as the stored base."""
    out = []
    for e in entries:
        if e["tag"] == tag and e["objective"] in objs:
            m0 = {"study": "loss", "tag": tag, "base": e["objective"], **fp64_meta(e)}
            out += loss_base(tag, f"f64_{e['objective']}", e["seq"], draws, m0, top=e["seq"])
    return out


def write_index(idx):
    subsets = random_subsets()
    np.savetxt(f"{idx}/random_subsets.txt", subsets, fmt="%d",
               header=f"{N_RANDOM} random 175-subsets of the 600 candidates (sorted ids per row); "
                      f"numpy default_rng({SEED_RANDOM}), rng.choice(600, 175, replace=False) per row")
    draws = loss_draws()
    with open(f"{idx}/loss_draws.txt", "w") as f:
        f.write(f"# r draw positions (0-based, in the base design's sensors sorted by id); numpy default_rng({SEED_LOSS}),"
                f" for r in {list(R_LOSS)}: {N_DRAWS} x rng.choice(175, r, replace=False)\n")
        for r, D in draws.items():
            for j, pos in enumerate(D):
                f.write(f"{r} {j} " + " ".join(map(str, pos)) + "\n")
    return subsets, draws


def main_fp64(out, manifest, objs, velocity_only):
    """Specs of the fp64 additions only (the stored designs' runs stay in the round-1 directory), plus
    specs/fp64_designs.json (used and skipped entries).  Refuses to continue when a design file listed by an
    earlier prep has changed (its finished results would be skipped by eval_sets.py although stale)."""
    sp, idx = out + "/specs", out + "/index"
    os.makedirs(sp, exist_ok=True)
    os.makedirs(idx, exist_ok=True)
    used, skipped = fp64_entries(manifest, objs)
    book = f"{sp}/fp64_designs.json"
    if os.path.exists(book):
        old = {e["name"]: e for e in json.load(open(book))["used"]}
        bad = [e["name"] for e in used + skipped if e["name"] in old and old[e["name"]]["sha256"] != e["sha256"]]
        if bad:
            sys.exit(f"design files changed since the last prep: {bad}; remove their rows from {out}/runs first")
    import glob

    for f in glob.glob(f"{sp}/*.json"):  # rewritten below: no spec of an earlier prep is left behind
        if os.path.basename(f) != "fp64_designs.json":
            os.remove(f)
    _, draws = write_index(idx)
    n, seeded = {}, []

    def vel(d):
        return d["meta"].get("mode") == "PV" or d["meta"].get("tag", "").endswith("_VP")

    def dump(name, ds):
        for d in ds:
            key = (d["meta"]["design"], d["meta"]["study"])
            n[key] = n.get(key, 0) + 1
        seeded.extend(d["name"] for d in ds if velocity_only and not vel(d))
        ds = [d for d in ds if vel(d) or not velocity_only]
        if ds:
            with open(f"{sp}/{name}.json.tmp", "w") as f:
                json.dump({"setup": None, "s": 1e4, "designs": ds}, f)
            os.replace(f"{sp}/{name}.json.tmp", f"{sp}/{name}.json")
            print(name, len(ds))

    for p in ("eul", "lag"):
        ds = fp64_window_designs(p, used, objs)
        for T in WINDOWS:
            dump(f"window_{p}_T{T}", [d for d in ds if d["meta"]["T"] == T])
    for tag in TAGS:
        dump(f"k_{tag}", fp64_k_designs(tag, used))
        ld = fp64_loss_designs(tag, used, draws, objs)  # draws 0-9 (+ top, r = 0) first, 10-19 in a second file
        dump(f"loss_{tag}", [d for d in ld if d["meta"].get("draw", 0) < N_DRAWS // 2])
        dump(f"loss2_{tag}", [d for d in ld if d["meta"].get("draw", 0) >= N_DRAWS // 2])
    if velocity_only:  # the pressure-only additions come from the alpha = 0.0154 directory (seed_results.py)
        with open(f"{sp}/seeded_names.txt.tmp", "w") as f:
            f.write("".join(x + "\n" for x in seeded))
        os.replace(f"{sp}/seeded_names.txt.tmp", f"{sp}/seeded_names.txt")
    for e in used:
        e["n_designs"] = {st: n.get((e["name"], st), 0) for st in ("window", "error_vs_k", "loss")}
    rec = {"manifest": os.path.abspath(manifest), "objs": list(objs), "velocity_only": velocity_only,
           "note": "velocity_only: the pressure-only additions are evaluated once (alpha = 0.0154 directory) and "
                   "seeded here (they do not depend on alpha)",
           "used": [{k: v for k, v in e.items() if k != "seq"} for e in used], "skipped": skipped}
    with open(book + ".tmp", "w") as f:
        json.dump(rec, f, indent=1)
    os.replace(book + ".tmp", book)
    print(f"fp64 additions: {len(used)} designs used, {len(skipped)} skipped; {sum(n.values()) - len(seeded)} evaluations "
          f"in the specs" + (f", {len(seeded)} pressure-only ones to be seeded" if velocity_only else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--designs", default=O + "/designs")
    ap.add_argument("--objs", default="aqoi,doptimal",
                    help="greedy designs used as window networks and sensor-loss bases (comma list; the original "
                         "study used aqoi,doptimal; frontier/ adds qoi,aoptimal)")
    ap.add_argument("--loo", action="store_true", help="also write loo_<tag>.json (leave-one-out of the ad hoc set)")
    ap.add_argument("--loo-results", default=None,
                    help="directory with the eval_sets results of the loo specs: adds the ad hoc top-r removals "
                         "(ranked by --loo-metric) to the loss specs")
    ap.add_argument("--loo-metric", default="aqoi", choices=("aqoi", "doptimal", "qoi"))
    ap.add_argument("--fp64-manifest", default=None,
                    help="manifest (json list) of fp64 re-selections: write ONLY the specs that add them as window "
                         "networks, error-vs-k designs and sensor-loss bases (entries with differs true whose stored "
                         "design is a sweep design), and specs/fp64_designs.json")
    ap.add_argument("--fp64-velocity-only", action="store_true",
                    help="with --fp64-manifest: only the velocity (paired) additions (the pressure-only ones do not "
                         "depend on alpha and are evaluated in one directory)")
    a = ap.parse_args()
    objs = tuple(a.objs.split(","))
    if a.fp64_manifest:
        if a.loo or a.loo_results:
            sys.exit("--fp64-manifest writes the fp64 additions only: no --loo / --loo-results")
        return main_fp64(a.out, a.fp64_manifest, objs, a.fp64_velocity_only)
    loo_rows = None
    if a.loo_results:
        import glob

        loo_rows = [json.loads(line) for f in sorted(glob.glob(f"{a.loo_results}/results_g*.jsonl"))
                    for line in open(f) if line.strip()]
    sp = a.out + "/specs"
    os.makedirs(sp, exist_ok=True)
    idx = a.out + "/index"
    os.makedirs(idx, exist_ok=True)

    def dump(name, setup, ds):
        json.dump({"setup": setup, "s": 1e4, "designs": ds}, open(f"{sp}/{name}.json", "w"))
        print(name, len(ds))

    for p in ("eul", "lag"):
        ds = window_designs(p, a.designs, objs)
        dump(f"window_{p}_all600", None, [d for d in ds if d["meta"]["network"] == "all600"])
        for T in WINDOWS:
            dump(f"window_{p}_T{T}", None, [d for d in ds if d["meta"]["network"] != "all600" and d["meta"]["T"] == T])
    subsets, draws = write_index(idx)
    for tag in TAGS:
        dump(f"k_{tag}", None, k_designs(tag, a.designs))
        dump(f"random_{tag}", None, random_designs(tag, subsets))
        rank = loo_ranking(loo_rows, tag, a.loo_metric) if loo_rows is not None else None
        ld = loss_designs(tag, a.designs, draws, objs, adhoc_rank=rank)  # draws 0-9 (+ top, r = 0) first, 10-19 in a second file
        if a.loo:
            dump(f"loo_{tag}", None, loo_designs(tag, a.designs))
        dump(f"loss_{tag}", None, [d for d in ld if d["meta"].get("draw", 0) < N_DRAWS // 2])
        dump(f"loss2_{tag}", None, [d for d in ld if d["meta"].get("draw", 0) >= N_DRAWS // 2])
        if tag.endswith("nt420"):
            json.dump(continue_spec(tag, a.designs), open(f"{sp}/continue_{tag}.json", "w"))


if __name__ == "__main__":
    main()
