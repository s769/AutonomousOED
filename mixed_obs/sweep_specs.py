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


def k_designs(tag, designs):
    setup, pv = setup_of(tag)
    out = []
    for o in OBJS:
        S = order(f"{o}_{tag}", designs)
        meta = {"study": "error_vs_k", "tag": tag, "objective": o}
        if pv:
            out.append({"name": f"k_{o}_{tag}", "group": "error_vs_k", "setup": setup, "seq": pairs(S),
                        "record": [2 * k for k in range(1, len(S) + 1)], "solve": [2 * k for k in KS], "meta": meta})
        else:
            out.append({"name": f"k_{o}_{tag}", "group": "error_vs_k", "setup": setup, "seq": S, "record": "all",
                        "solve": KS, "meta": meta})
    return out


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


def loss_designs(tag, designs, draws, objs=("aqoi", "doptimal"), adhoc_rank=None):
    """adhoc_rank: optional sensor order of the ad hoc set, most important first (leave-one-out ranking,
    loo_ranking()); it adds the top-r removals for the ad hoc base (kind "top")."""
    setup, pv = setup_of(tag)
    bases = {"adhoc175": order("uniform175", designs)}
    for o in objs:
        bases[o] = order(f"{o}_{tag}", designs)
    out = []
    for bname, S in bases.items():
        Ss = np.sort(np.array(S))
        m0 = {"study": "loss", "tag": tag, "base": bname}
        out.append(design(f"l_{tag}_{bname}_r0", "loss", setup, S, pv, record="last",
                          meta={**m0, "kind": "none", "r": 0}))
        for r, D in draws.items():
            for j, pos in enumerate(D):
                lost = set(Ss[pos].tolist())
                keep = [c for c in S if c not in lost]
                out.append(design(f"l_{tag}_{bname}_rand_r{r}_{j:02d}", "loss", setup, keep, pv, record="last",
                                  meta={**m0, "kind": "random", "r": r, "draw": j}))
                if pv:  # velocity of the lost sensors fails, pressure everywhere
                    out.append({"name": f"l_{tag}_{bname}_vfail_r{r}_{j:02d}", "group": "loss", "setup": setup,
                                "seq": list(S), "vcond": sorted(keep), "record": "last",
                                "meta": {**m0, "kind": "vfail_random", "r": r, "draw": j}})
        if bname == "adhoc175":
            if adhoc_rank is None:
                continue  # top-r for the ad hoc set needs a ranking (leave-one-out): loo_designs / loo_ranking
            S = [int(c) for c in adhoc_rank]
            assert sorted(S) == sorted(Ss.tolist()), "ranking must be a permutation of the ad hoc set"
        if not pv:  # one sequence in reverse greedy order gives every top-r removal
            out.append({"name": f"l_{tag}_{bname}_top", "group": "loss", "setup": setup, "seq": S[::-1],
                        "record": [len(S) - r for r in R_LOSS], "meta": {**m0, "kind": "top", "r": list(R_LOSS)}})
        else:
            for r in R_LOSS:
                keep = S[r:]
                out.append(design(f"l_{tag}_{bname}_top_r{r}", "loss", setup, keep, True, record="last",
                                  meta={**m0, "kind": "top", "r": r}))
                out.append({"name": f"l_{tag}_{bname}_vfailtop_r{r}", "group": "loss", "setup": setup, "seq": list(S),
                            "vcond": sorted(keep), "record": "last", "meta": {**m0, "kind": "vfail_top", "r": r}})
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
    a = ap.parse_args()
    objs = tuple(a.objs.split(","))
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
