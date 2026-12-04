#!/usr/bin/env python
"""Velocity-only designs (frontier/19_vel_only.sbatch): validation spec and numbers, design files, per-k table,
README.

    python frontier/tools/vel_only.py check-spec --out SPEC --setup eul_nt256
    python frontier/tools/vel_only.py check --dir RESULTS/vel_only_a<alpha> --alpha A --round1 RESULTS/mixed_obs_a<alpha>
    python frontier/tools/vel_only.py collect --dir RESULTS/vel_only_a<alpha> --alpha A

check-spec: group V_check (velocity channels only, nothing forced) with the branches adhoc175 (velocity at the ad hoc
175 sites in file order, the forced phase of the round-1 group B_adhoc175) and all600 (velocity at all 600 sites in
index order; end point = the round-1 B0 run of velocity_all600.py, an independent closed form).
check: relative differences against round 1, the Lagrangian-setup branch against the Eulerian one, the window
dependence of the greedy orders -> <dir>/validation/validation.json.
collect: <dir>/designs/<branch>_<setup>.txt (sensor id = channel - 600, cumulative objective), <dir>/vel_only_results.csv
(every k of every branch), <dir>/README.md.
"""
import argparse
import csv
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "mixed_obs"))
N = 600
OBJ_KEYS = ("doptimal", "aqoi", "qoi", "qerr_noisy", "qerr_clean")


def dump(obj, path):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1)
    os.replace(tmp, path)


def cmd_check_spec(a):
    import make_specs as ms
    adhoc = ms.order("uniform175")
    V = lambda lst: [N + int(j) for j in lst]  # noqa: E731
    grp = {"name": "V_check", "base": "full600", "columns": V(range(N)), "forced": [], "prefixes": [175, 600],
           "branches": [{"name": "adhoc175", "forced": V(adhoc)}, {"name": "all600", "forced": V(range(N))}]}
    dump({"setup": a.setup, "groups": [grp]}, a.out)
    print(a.out)


def errors(paths):
    e = {}
    for f in sorted(paths):
        e.update(json.load(open(f))["errors"])
    return e


def rel(x, y):
    return abs(x - y) / abs(y) if y else abs(x - y)


def picks(js):
    return [r["channel"] - N for r in js["steps"] if r.get("phase") == "branch"]


def cmd_check(a):
    D, R1 = a.dir, a.round1
    V = f"{D}/validation"
    out = {"alpha": a.alpha}
    ev = errors(glob.glob(f"{V}/param_errors*.json"))
    e1 = errors(glob.glob(f"{R1}/param_errors*.json"))
    t = "eul_nt256"
    p = f"{V}/runs/{t}/V_check__adhoc175.json"
    if os.path.exists(p):
        new = json.load(open(p))["steps"]
        old = [r for r in json.load(open(f"{R1}/runs/{t}/B_adhoc175__first.json"))["steps"] if r.get("phase") == "forced"]
        assert [r["channel"] for r in new] == [r["channel"] for r in old]
        d = {k: max(rel(x[k], y[k]) for x, y in zip(new, old)) for k in OBJ_KEYS}
        m = {}
        for c in ("noisy", "clean"):
            x = ev.get(f"{t}/V_check/adhoc175/175", {}).get(f"m_int_rel_err_{c}")
            y = e1.get(f"{t}/B_adhoc175/forced/175", {}).get(f"m_int_rel_err_{c}")
            m[f"m_int_rel_err_{c}"] = None if None in (x, y) else dict(new=x, round1=y, rel_diff=rel(x, y))
        out["adhoc175_vs_round1_B_adhoc175_forced"] = dict(k=len(new), max_rel_diff_over_k=d, at_175={
            k: dict(new=new[-1][k], round1=old[-1][k]) for k in OBJ_KEYS}, **m)
    p = f"{V}/runs/{t}/V_check__all600.json"
    if os.path.exists(p):
        x = json.load(open(p))["steps"][-1]
        y = json.load(open(f"{R1}/runs/{t}/B0__all600V.json"))["steps"][-1]
        r = {k: dict(new=x[k], round1_B0=y[k], rel_diff=rel(x[k], y[k])) for k in OBJ_KEYS}
        for c in ("noisy", "clean"):
            xm = ev.get(f"{t}/V_check/all600/600", {}).get(f"m_int_rel_err_{c}")
            ym = e1.get(f"{t}/B0/all600V/600", {}).get(f"m_int_rel_err_{c}")
            r[f"m_int_rel_err_{c}"] = None if None in (xm, ym) else dict(new=xm, round1_B0=ym, rel_diff=rel(xm, ym))
        out["all600_vs_round1_B0"] = dict(k=x["k"], **r)
    pl, pe = f"{V}/runs/lag_nt256/V_full600__gV_doptimal.json", f"{D}/runs/eul_nt256/V_full600__gV_doptimal.json"
    if os.path.exists(pl) and os.path.exists(pe):
        L, E = json.load(open(pl)), json.load(open(pe))
        out["lagrangian_vs_eulerian_gV_doptimal_nt256"] = dict(
            same_order=picks(L) == picks(E),
            max_rel_diff={k: max(rel(x[k], y[k]) for x, y in zip(L["steps"], E["steps"])) for k in OBJ_KEYS})
    win = {}
    for br in ("gV_doptimal", "gV_aqoi", "gV_qoi"):
        f2, f4 = f"{D}/runs/eul_nt256/V_full600__{br}.json", f"{D}/runs/eul_nt420/V_full600__{br}.json"
        if os.path.exists(f2) and os.path.exists(f4):
            p2, p4 = picks(json.load(open(f2))), picks(json.load(open(f4)))
            diff = [k + 1 for k in range(min(len(p2), len(p4))) if p2[k] != p4[k]]
            win[br] = dict(same_order=p2 == p4, first_diff_k=diff[0] if diff else None,
                           common_at_175=len(set(p2) & set(p4)))
    if win:
        out["window_256_vs_420"] = win
    os.makedirs(V, exist_ok=True)
    dump(out, f"{V}/validation.json")
    print(json.dumps(out, indent=1))


COLS = ["config", "setup", "group", "branch", "alpha", "k", "n_p", "n_v", "channel", "sensor", "objective_used",
        "D_logdetK", "f_aqoi", "goalD", "qvar", "qoi_rel_err_noisy", "qoi_rel_err_clean", "m_int_rel_err_noisy",
        "m_int_rel_err_clean", "m_rel_err_noisy", "m_rel_err_clean"]
RULE = {"geo": "geographic farthest-point order of the 600 sites", "rand0": "random order (seed 0)",
        "rand1": "random order (seed 1)", "rand2": "random order (seed 2)"}


def cmd_collect(a):
    D = a.dir
    errs = errors(glob.glob(f"{D}/param_errors*.json"))
    os.makedirs(f"{D}/designs", exist_ok=True)
    rows, designs = [], []
    for jf in sorted(glob.glob(f"{D}/runs/*/V_full600__*.json")):
        js = json.load(open(jf))
        setup, br = js["setup"], js["branch"]
        obj = br.get("objective")
        rule = f"greedy {obj}" if obj else RULE.get(br["name"], br["name"])
        col2 = obj or "doptimal"
        steps = [r for r in js["steps"] if r.get("phase") == "branch"]
        fn = f"{D}/designs/{br['name']}_{setup}.txt"
        with open(fn + ".tmp", "w") as fh:
            fh.write(f"# velocity-only design ({rule}), {setup}, alpha = {a.alpha}; columns: sensor id "
                     f"(channel - 600), cumulative {col2} (fp64 block greedy)\n")
            for r in steps:
                fh.write(f"{r['channel'] - N} {r[col2]:.12e}\n")
        os.replace(fn + ".tmp", fn)
        designs.append((os.path.basename(fn), len(steps), rule))
        for r in steps:
            k = r["k"]
            e = errs.get(f"{setup}/V_full600/{br['name']}/{k}", {})
            rows.append(dict(config=f"{setup}/V_full600/{br['name']}/k{k}", setup=setup, group="V_full600",
                             branch=br["name"], alpha=a.alpha, k=k, n_p=0, n_v=k, channel=r["channel"],
                             sensor=r["channel"] - N, objective_used=rule, D_logdetK=r["doptimal"], f_aqoi=r["aqoi"],
                             goalD=r["qoi"], qvar=r.get("qvar"), qoi_rel_err_noisy=r["qerr_noisy"],
                             qoi_rel_err_clean=r["qerr_clean"], m_int_rel_err_noisy=e.get("m_int_rel_err_noisy"),
                             m_int_rel_err_clean=e.get("m_int_rel_err_clean"), m_rel_err_noisy=e.get("m_rel_err_noisy"),
                             m_rel_err_clean=e.get("m_rel_err_clean")))
    with open(f"{D}/vel_only_results.csv.tmp", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    os.replace(f"{D}/vel_only_results.csv.tmp", f"{D}/vel_only_results.csv")
    val = json.load(open(f"{D}/validation/validation.json")) if os.path.exists(f"{D}/validation/validation.json") else {}
    n_err = sum(r["m_int_rel_err_noisy"] is not None for r in rows)
    L = [f"# Velocity-only designs (alpha = {a.alpha})", "",
         "Velocity at a subset of the 600 candidate sites, **no pressure channel**.  Produced by "
         "`frontier/19_vel_only.sbatch` (mixed_obs/run_study.py, group `V_full600` of `mixed_obs/make_specs.py "
         "--velocity-only`): candidates = the 600 velocity channels (channel 600 + j = velocity at site j), nothing "
         "forced, greedy D (`gV_doptimal`), goal A (`gV_aqoi`) and goal D (`gV_qoi`) to 175 channels, and the "
         "geographic (`geo`) and random (`rand0..2`) orders of the 600 sites truncated to 175.  Windows 256 s and "
         f"420 s, velocity noise ratio alpha = {a.alpha} (sigma_v^2 / sigma_p^2), prior scale s = 1e4.", "",
         "Eulerian setup names only: without pressure, K = (I + s Gamma_red) (x) I_nt and the QoI and data terms "
         "do not involve the pressure type, so `eul_nt<T>` and `lag_nt<T>` give the same designs and values "
         "(checked below on one branch).", "",
         "The block greedy works in fp64 throughout (fp64 operators, fp64 factorisations); there is no fp32 "
         "storage and no fp32 E0 solve in this route.", "",
         "## Files", "",
         "* `designs/<branch>_<setup>.txt`: one line per pick in selection order, column 1 = sensor id "
         "(channel - 600), column 2 = cumulative objective of the branch (D for geo / rand).",
         "* `vel_only_results.csv`: every k = 1..175 of every branch: D (`D_logdetK` = log det K), goal A "
         "(`f_aqoi`, `qvar`), goal D (`goalD`), realised QoI error (`qoi_rel_err_noisy` / `_clean`), and at the "
         "solved prefixes k = 1, 2, 5, 10, 20, 40, 80, 175 the time-integrated parameter error "
         "(`m_int_rel_err_*`, mixed_obs/param_error.py; `m_rel_err_*` is the other, space-time error, a separate "
         f"column).  {len(rows)} rows, {n_err} with a time-integrated error.",
         "* `mixed_format/`: the same runs through mixed_obs/collect.py (`mixed_obs_results.csv` at the solved "
         "prefixes, `curves_<setup>.json`, `designs/` in the kind / index format of the mixed study).",
         "* `runs/`, `specs/`, `logs/`, `param_errors_f*.json`: raw outputs; `validation/`: checks below.", "",
         "| design file | picks | rule |", "|---|---|---|"]
    L += [f"| {f} | {n} | {r} |" for f, n, r in designs]
    L += ["", "## Not covered", "",
          "* standard A, adisp, ahist: neither as selection rule nor as evaluated objective (the block greedy has "
          "D, goal A, goal D only; the cross-evaluation code has no velocity-only setup);",
          "* uncertainty maps / posterior variance fields; prior-draw calibration;",
          "* designs beyond 175 velocity channels (the n_v = 600 end point is the round-1 run B0 in "
          f"`../mixed_obs_a{a.alpha}/`).", "", "## Validation", ""]
    if val:
        x = val.get("all600_vs_round1_B0")
        if x:
            L.append("* Velocity at all 600 sites through this route (branch `all600` of `validation/`) against the "
                     "round-1 B0 run (velocity_all600.py, spatial closed forms): relative differences " +
                     ", ".join(f"{k} {v['rel_diff']:.1e}" for k, v in x.items() if isinstance(v, dict)) + ".")
        x = val.get("adhoc175_vs_round1_B_adhoc175_forced")
        if x:
            L.append("* Velocity at the ad hoc 175 sites, every k = 1..175, against the forced phase of round-1 "
                     "B_adhoc175: max relative differences " +
                     ", ".join(f"{k} {v:.1e}" for k, v in x["max_rel_diff_over_k"].items()) +
                     "".join(f"; {c} at k = 175 {x[c]['rel_diff']:.1e}" for c in ("m_int_rel_err_noisy",
                                                                                 "m_int_rel_err_clean") if x.get(c)) + ".")
        x = val.get("lagrangian_vs_eulerian_gV_doptimal_nt256")
        if x:
            L.append(f"* Lagrangian setup (lag_nt256, gV_doptimal) against the Eulerian one: same order "
                     f"{x['same_order']}, max relative differences " +
                     ", ".join(f"{k} {v:.1e}" for k, v in x["max_rel_diff"].items()) + "." +
                     ("" if x["max_rel_diff"]["qerr_noisy"] == 0 else
                      "  The noisy QoI error differs only through the data: at alpha = 0.0154 the noisy velocity "
                      "data file is stored per pressure type (vel_noise/data/aug_obs_vec_noisy_{eul,lag}_a0.0154.h5) "
                      "and the two copies differ at that level; the model terms are identical."))
        x = val.get("window_256_vs_420")
        if x:
            L.append("* Greedy order, 256 s against 420 s: " + "; ".join(
                f"{b}: same order {v['same_order']}" + ("" if v["same_order"] else
                                                        f" (first difference at k = {v['first_diff_k']}, "
                                                        f"{v['common_at_175']} common sensors at 175)")
                for b, v in x.items()) + ".  D is nt log det(I + s Gamma_red[V, V]), the same function up to the "
                "factor nt for both windows.")
        L.append("* Brute force: tests/test_vel_only.py (dense fp64, synthetic operators): velocity-only greedy "
                 "orders, values, QoI errors and solutions; Eulerian = Lagrangian.")
        L.append("* All numbers: `validation/validation.json`.")
    with open(f"{D}/README.md.tmp", "w") as fh:
        fh.write("\n".join(L) + "\n")
    os.replace(f"{D}/README.md.tmp", f"{D}/README.md")
    print(f"{D}: {len(rows)} rows, {len(designs)} designs, README.md")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("check-spec")
    p.add_argument("--out", required=True)
    p.add_argument("--setup", required=True)
    for nm in ("check", "collect"):
        p = sub.add_parser(nm)
        p.add_argument("--dir", required=True)
        p.add_argument("--alpha", required=True)
        if nm == "check":
            p.add_argument("--round1", required=True)
    a = ap.parse_args()
    {"check-spec": cmd_check_spec, "check": cmd_check, "collect": cmd_collect}[a.cmd](a)


if __name__ == "__main__":
    main()
