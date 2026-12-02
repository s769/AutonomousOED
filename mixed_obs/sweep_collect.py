#!/usr/bin/env python
"""Tables, plot-ready JSON and summary of the four sweep studies (sweep_specs.py / eval_sets.py).

    python sweep_collect.py --dir O/sweeps

Reads DIR/runs/<study>/results_g*.jsonl (eval_sets.py), DIR/runs/param_errors_*.json (param_error.py),
DIR/runs/continue/<tag>/*.json (run_study.py) and the reference tables O/inversions/{results,
all600_results,uq_results}.csv and O/vel_noise/inversions.csv; writes DIR/{window_sweep,error_vs_k,
random_designs,sensor_loss}.csv, DIR/sweeps_plot.json and DIR/summary.md.
"""
import argparse
import csv
import glob
import json
import math
import os
import sys

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import aoed_paths  # noqa: E402  (data locations; AOED_DATA_ROOT redirects them)

O = aoed_paths.OUT
VALS = ["doptimal", "aqoi", "qoi", "qvar", "qerr_noisy", "qerr_clean"]
SPLIT = ["qvar_fc", "qvar_win", "qerr_fc_noisy", "qerr_fc_clean", "qerr_win_noisy", "qerr_win_clean"]
MINT = ["m_int_noisy", "m_int_clean"]
LOWER_BETTER = {"qvar", "qerr_noisy", "qerr_clean", "m_int_noisy", "m_int_clean", "qvar_fc", "qerr_fc_noisy",
                "qerr_fc_clean"}


def read_jsonl(paths):
    """Rows of eval_sets.py result files; a design evaluated twice (restarted jobs) keeps its first row."""
    out = {}
    for p in sorted(paths):
        for line in open(p):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:  # a line cut by a killed job
                continue
            out.setdefault(r["name"], r)
    return out


def read_perr(dirpath):
    """{(design name, prefix): {m_int_noisy, m_int_clean}} from every param_errors_*.json."""
    out = {}
    for p in sorted(glob.glob(f"{dirpath}/runs/param_errors_*.json")):
        try:
            errs = json.load(open(p))["errors"]
        except (ValueError, KeyError):
            continue
        for key, v in errs.items():
            setup, group, branch, kp = key.split("/")
            out[(branch, int(kp))] = {"m_int_noisy": v["m_int_rel_err_noisy"], "m_int_clean": v["m_int_rel_err_clean"]}
            out[(f"{setup}/{group}/{branch}", int(kp))] = out[(branch, int(kp))]
    return out


def pct_z(x, sample, lower_better):
    """Percentile of x within the sample (share of the sample that x is better than, in %) and z-score."""
    a = np.asarray([v for v in sample if v is not None and math.isfinite(v)], dtype=float)
    if not len(a) or x is None or not math.isfinite(x):
        return None, None
    better = (a > x).mean() if lower_better else (a < x).mean()
    ties = (a == x).mean()
    sd = a.std(ddof=1) if len(a) > 1 else float("nan")
    return 100.0 * (better + 0.5 * ties), (x - a.mean()) / sd if sd > 0 else float("nan")


def write_csv(path, rows, cols):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: fmt(r.get(c)) for c in cols})


def fmt(v):
    if isinstance(v, float):
        return "" if not math.isfinite(v) else f"{v:.10g}"
    return "" if v is None else v


def ref_tables():
    def rd(p):
        return {r["name"]: r for r in csv.DictReader(open(p))} if os.path.exists(p) else {}

    inv = rd(O + "/inversions/results.csv")
    inv.update(rd(O + "/inversions/all600_results.csv"))
    uq = rd(O + "/inversions/uq_results.csv")
    vn = {}
    p = O + "/vel_noise/inversions.csv"
    if os.path.exists(p):
        for r in csv.DictReader(open(p)):
            if r["subdir"] == "a0.0154":
                vn[r["name"]] = r
    return inv, uq, vn


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------------------------
def window_rows(res, perr, inv, uq, vn):
    rows = []
    for name, r in res.items():
        m = r["meta"]
        rec = r["records"][-1]
        row = {"pressure": m["pressure"], "T": m["T"], "mode": m["mode"], "network": m["network"],
               "n_sensors": r["n_channels"], "vel_noise_ratio": r.get("vel_noise_ratio") if m["mode"] == "PV" else "",
               **{k: rec.get(k) for k in VALS + SPLIT}, **perr.get((name, r["n_channels"]), {})}
        # references (existing AutInv inversions) for the cases that exist
        net, T, p, mode = m["network"], m["T"], m["pressure"], m["mode"]
        ref = None
        if mode == "P" and T in (256, 420):
            nm = {"adhoc175": f"uniform175_{p}_nt{T}", "all600": f"all600_{p}_nt{T}"}.get(net)
            if net.startswith(("aqoi", "doptimal")) and net.endswith(str(T)):
                nm = f"{net[:-3]}_{p}_nt{T}"
            ref = inv.get(nm)
            if nm in uq:
                row["ref_qvar"] = f(uq[nm].get("qoi_tr_post_over_prior"))
            row["ref_name"] = nm if ref else ""
        if mode == "PV" and T == 420:
            nm = {"adhoc175": f"uniform175_{p}_nt420_VP", "aqoi420": f"aqoi-vnr1_{p}_nt420_VP"}.get(net)
            ref = vn.get(nm)
            row["ref_name"] = f"vel_noise a0.0154 {nm}" if ref else ""
        if ref:
            row["ref_qerr_noisy"] = f(ref["qoi_rel_err_noisy"])
            row["ref_qerr_clean"] = f(ref["qoi_rel_err_clean"])
            row["ref_m_int_noisy"] = f(ref["m_int_rel_err_noisy"])
            row["ref_m_int_clean"] = f(ref["m_int_rel_err_clean"])
        rows.append(row)
    rows.sort(key=lambda r: (r["pressure"], r["mode"], r["network"], r["T"]))
    return rows


WCOLS = (["pressure", "T", "mode", "network", "n_sensors", "vel_noise_ratio"] + VALS + SPLIT + MINT
         + ["ref_name", "ref_qerr_noisy", "ref_qerr_clean", "ref_m_int_noisy", "ref_m_int_clean", "ref_qvar"])


def k_rows(res, perr, inv, cont, vn=None):
    rows = []
    for name, r in res.items():
        m = r["meta"]
        pv = m["tag"].endswith("_VP")
        for rec in r["records"]:
            kc = rec["k_channels"]
            k = kc // 2 if pv else kc
            row = {"tag": m["tag"], "objective": m["objective"], "k": k, "source": "design",
                   "vel_noise_ratio": r.get("vel_noise_ratio") if pv else "",
                   **{c: rec.get(c) for c in VALS}, **perr.get((name, kc), {})}
            if k == 175:
                ref = inv.get(f"{m['objective']}_{m['tag']}")
                if pv:  # results.csv velocity cases are the legacy alpha = 1 runs: vel_noise/ at alpha = 0.0154
                    short = {"aqoi": "aqoi-vnr1", "aoptimal": "aopt-vnr1"}.get(m["objective"])
                    ref = (vn or {}).get(f"{short}_{m['tag']}") if short else None
                    row["ref_name"] = f"vel_noise a0.0154 {short}_{m['tag']}" if ref else ""
                else:
                    row["ref_name"] = m["objective"] + "_" + m["tag"] if ref else ""
                if ref:
                    row["ref_qerr_noisy"], row["ref_qerr_clean"] = f(ref["qoi_rel_err_noisy"]), f(ref["qoi_rel_err_clean"])
                    row["ref_m_int_noisy"], row["ref_m_int_clean"] = f(ref["m_int_rel_err_noisy"]), f(ref["m_int_rel_err_clean"])
            rows.append(row)
    for tag, obj, steps, pe, check in cont:
        for s in steps:
            row = {"tag": tag, "objective": obj, "k": s["k"], "source": "greedy continuation (block_greedy, fp64)",
                   **{c: s.get(c) for c in VALS}, **pe.get(s["k"], {})}
            if s["k"] > 175:
                rows.append(row)
    rows.sort(key=lambda r: (r["tag"], r["objective"], r["k"]))
    return rows


KCOLS = ["tag", "objective", "k", "source", "vel_noise_ratio"] + VALS + MINT + [
    "ref_name", "ref_qerr_noisy", "ref_qerr_clean", "ref_m_int_noisy", "ref_m_int_clean"]


def read_continuation(dirpath, perr):
    out = []
    for p in sorted(glob.glob(f"{dirpath}/runs/continue/*/C_*__g_*.json")):
        js = json.load(open(p))
        obj = js["branch"]["objective"]
        tag = js["setup"]
        pe = {}
        for kp in js["prefixes"]:
            v = perr.get((f"{tag}/C_{obj}/g_{obj}", int(kp))) or perr.get((f"{tag}/C_{obj}/forced", int(kp)))
            if v:
                pe[int(kp)] = v
        check = None
        vp = f"{dirpath}/runs/continue/{tag}/V_{obj}__g_{obj}.json"
        if os.path.exists(vp):
            check = [s["channel"] for s in json.load(open(vp))["steps"]]
        out.append((tag, obj, js["steps"], pe, check))
    return out


def random_rows(res, perr):
    rows = []
    for name, r in res.items():
        m = r["meta"]
        rec = r["records"][-1]
        rows.append({"tag": m["tag"], "subset": m["subset"], "vel_noise_ratio": r.get("vel_noise_ratio") if
                     m["tag"].endswith("_VP") else "", **{c: rec.get(c) for c in VALS},
                     **perr.get((name, r["n_channels"]), {})})
    rows.sort(key=lambda r: (r["tag"], r["subset"]))
    return rows


def loss_rows(res):
    rows = []
    base = {}
    for name, r in res.items():
        m = r["meta"]
        if m["kind"] == "none":
            base[(m["tag"], m["base"])] = r["records"][-1]
    for name, r in res.items():
        m = r["meta"]
        b = base.get((m["tag"], m["base"]), {})
        recs = r["records"]
        rs = m["r"] if isinstance(m["r"], list) else [m["r"]]
        if m["kind"] == "top" and isinstance(m["r"], list):  # reverse-order sequence: records at 175 - r
            pairs = [(175 - rec["k_channels"], rec) for rec in recs]
        else:
            pairs = [(rs[0], recs[-1])]
        for rr, rec in pairs:
            row = {"tag": m["tag"], "base": m["base"], "kind": m["kind"], "r": rr, "draw": m.get("draw", ""),
                   **{c: rec.get(c) for c in VALS}}
            for c in ("qvar", "doptimal", "qerr_noisy", "qerr_clean"):
                if c in b and rec.get(c) is not None:
                    row[f"d_{c}"] = rec[c] - b[c]
            rows.append(row)
    rows.sort(key=lambda r: (r["tag"], r["base"], r["kind"], r["r"], str(r["draw"])))
    return rows


LCOLS = ["tag", "base", "kind", "r", "draw"] + VALS + ["d_qvar", "d_doptimal", "d_qerr_noisy", "d_qerr_clean"]


# ---------------------------------------------------------------------------------------------
def placement(rnd, krows, wrows, lres):
    """Where the greedy designs (k = 175) and the ad hoc 175 set fall in each random distribution."""
    out = []
    metrics = VALS + MINT
    for tag in sorted({r["tag"] for r in rnd}):
        R = [r for r in rnd if r["tag"] == tag]
        cands = {f"{r['objective']}": r for r in krows if r["tag"] == tag and r["k"] == 175 and r["source"] == "design"}
        p, rest = tag.split("_", 1)
        nt = int(rest.split("_")[0][2:])
        mode = "PV" if tag.endswith("_VP") else "P"
        ad = [w for w in wrows if w["pressure"] == p and w["T"] == nt and w["mode"] == mode and w["network"] == "adhoc175"]
        if ad:
            cands["adhoc175"] = ad[0]
        for dname, d in cands.items():
            row = {"tag": tag, "design": dname, "n_random": len(R)}
            for mtr in metrics:
                x = d.get(mtr)
                pc, z = pct_z(f(x), [f(r.get(mtr)) for r in R], mtr in LOWER_BETTER)
                row[mtr] = f(x)
                row[f"{mtr}_pct"], row[f"{mtr}_z"] = pc, z
                row[f"{mtr}_n"] = sum(1 for r in R if f(r.get(mtr)) is not None)
            out.append(row)
    return out


def table(rows, cols, head=None):
    head = head or cols
    s = "| " + " | ".join(head) + " |\n|" + "---|" * len(cols) + "\n"
    for r in rows:
        s += "| " + " | ".join(fmtc(r.get(c)) for c in cols) + " |\n"
    return s


def fmtc(v):
    if v is None or v == "":
        return ""
    if isinstance(v, float):
        if not math.isfinite(v):
            return ""
        return f"{v:.4g}" if abs(v) < 1e4 else f"{v:.6g}"
    return str(v)


def pivot(rows, rkey, ckey, val, rorder=None, corder=None):
    cols = corder or sorted({r[ckey] for r in rows})
    rk = rorder or sorted({r[rkey] for r in rows})
    out = []
    for a in rk:
        row = {rkey: a}
        for r in rows:
            if r[rkey] == a and r[ckey] in cols:
                row[str(r[ckey])] = f(r.get(val))
        if len(row) > 1:
            out.append(row)
    return out, [rkey] + [str(c) for c in cols]


def dist(vals):
    a = np.asarray([v for v in vals if v is not None and math.isfinite(v)])
    if not len(a):
        return {}
    q = np.percentile(a, [5, 50, 95])
    return {"n": len(a), "mean": a.mean(), "sd": a.std(ddof=1) if len(a) > 1 else float("nan"), "min": a.min(),
            "p5": q[0], "median": q[1], "p95": q[2], "max": a.max()}


def summary_tables(W, K, R, P, L):
    s = "# Sweep tables (generated by sweep_collect.py)\n\n"
    s += "## 1. Observation window\n"
    nets = ["adhoc175", "aqoi420", "doptimal420", "aqoi256", "doptimal256", "all600"]
    for p in ("eul", "lag"):
        for mode in ("P", "PV"):
            rows = [r for r in W if r["pressure"] == p and r["mode"] == mode]
            if not rows:
                continue
            for val, what in (("qvar", "remaining QoI variance fraction qvar"), ("qvar_fc", "qvar of the forecast part (u >= T)"),
                              ("qerr_noisy", "QoI error, noisy"), ("qerr_fc_noisy", "QoI error after the window (u >= T), noisy"),
                              ("qerr_clean", "QoI error, noise-free"), ("m_int_noisy", "time-integrated parameter error, noisy"),
                              ("m_int_clean", "time-integrated parameter error, noise-free")):
                t, cols = pivot(rows, "network", "T", val, rorder=nets)
                if t:
                    s += f"\n### {p}, {mode}: {what}\n\n" + table(t, cols) + "\n"
    v = [r for r in W if r.get("ref_name")]
    if v:
        s += "\n### Validation against existing inversions (T = 256 / 420)\n\n"
        s += table(v, ["pressure", "mode", "network", "T", "ref_name", "qerr_noisy", "ref_qerr_noisy", "qerr_clean",
                       "ref_qerr_clean", "m_int_noisy", "ref_m_int_noisy", "m_int_clean", "ref_m_int_clean", "qvar", "ref_qvar"])
    s += "\n## 2. Error versus number of sensors\n"
    ks = [1, 2, 5, 10, 25, 50, 75, 100, 125, 150, 175, 200, 225, 250, 275, 300]
    for tag in sorted({r["tag"] for r in K}):
        rows = [r for r in K if r["tag"] == tag]
        for val in ("qvar", "qerr_noisy", "qerr_clean", "m_int_noisy", "m_int_clean"):
            t, cols = pivot([r for r in rows if r["k"] in ks], "objective", "k", val, corder=ks)
            t = [x for x in t if len(x) > 1]
            cols = [c for c in cols if any(c in x for x in t) or c == "objective"]
            if t:
                s += f"\n### {tag}: {val}\n\n" + table(t, cols) + "\n"
    v = [r for r in K if r.get("ref_qerr_noisy") is not None]
    if v:
        s += "\n### Validation at k = 175 (results.csv; velocity: vel_noise/inversions.csv at alpha = 0.0154)\n\n" + table(
            v, ["tag", "objective", "ref_name", "qerr_noisy", "ref_qerr_noisy", "qerr_clean", "ref_qerr_clean", "m_int_noisy",
                "ref_m_int_noisy", "m_int_clean", "ref_m_int_clean"])
    s += "\n## 3. Random 175-sensor designs\n"
    for tag in sorted({r["tag"] for r in R}):
        rows = [r for r in R if r["tag"] == tag]
        dd = [{"metric": m, **dist([f(r.get(m)) for r in rows])} for m in VALS + MINT]
        s += f"\n### {tag}: distribution over the random subsets\n\n" + table(
            dd, ["metric", "n", "mean", "sd", "min", "p5", "median", "p95", "max"])
        pp = [r for r in P if r["tag"] == tag]
        if pp:
            cols = ["design"] + sum([[m, f"{m}_pct", f"{m}_z"] for m in ("qvar", "doptimal", "qoi", "qerr_noisy",
                                                                       "qerr_clean", "m_int_noisy")], [])
            s += f"\n{tag}: placement (pct = % of random designs it beats; z = (x - mean) / sd)\n\n" + table(pp, cols)
    s += "\n## 4. Sensor loss\n"
    for tag in sorted({r["tag"] for r in L}):
        rows = [r for r in L if r["tag"] == tag]
        out = []
        for b in ("adhoc175", "aqoi", "doptimal"):
            for kind in ("random", "top", "vfail_random", "vfail_top"):
                for r_ in (5, 10, 20, 40):
                    sel = [r for r in rows if r["base"] == b and r["kind"] == kind and r["r"] == r_]
                    if not sel:
                        continue
                    row = {"base": b, "kind": kind, "r": r_, "n": len(sel)}
                    for c in ("d_qvar", "d_doptimal", "d_qerr_noisy", "d_qerr_clean"):
                        a = [x[c] for x in sel if x.get(c) is not None]
                        if a:
                            row[c] = float(np.mean(a))
                            row[c + "_sd"] = float(np.std(a, ddof=1)) if len(a) > 1 else None
                    out.append(row)
        if out:
            s += f"\n### {tag}: change against the intact base (mean, sd over draws)\n\n" + table(
                out, ["base", "kind", "r", "n", "d_qvar", "d_qvar_sd", "d_doptimal", "d_qerr_noisy", "d_qerr_noisy_sd",
                      "d_qerr_clean", "d_qerr_clean_sd"])
        base = [r for r in rows if r["kind"] == "none"]
    return s


def validation_lines(W, K, cont):
    out = []
    for name, rows in (("window (T = 256 / 420)", W), ("error vs k (k = 175)", K)):
        q = [abs(f(r[c]) - f(r["ref_" + c])) for r in rows if r.get("ref_qerr_noisy") is not None
             for c in ("qerr_noisy", "qerr_clean") if f(r.get(c)) is not None]
        m = [abs(f(r[c]) / f(r["ref_" + c]) - 1) for r in rows if r.get("ref_m_int_noisy") is not None
             for c in ("m_int_noisy", "m_int_clean") if f(r.get(c)) is not None]
        v = [abs(f(r["qvar"]) - f(r["ref_qvar"])) for r in rows if f(r.get("ref_qvar")) is not None]
        refs = sorted({r.get("ref_name") for r in rows if r.get("ref_name")})
        out.append(f"* {name}: {len(refs)} reference cases; QoI error max abs. diff "
                   f"{max(q) if q else float('nan'):.1e} (references carry 7 digits), m_int max rel. diff "
                   f"{max(m) if m else float('nan'):.1e} ({len(m)} values), qvar vs uq_results.csv max abs. diff "
                   f"{max(v) if v else float('nan'):.1e} ({len(v)} values).")
    for tag, obj, steps, pe, check in cont:
        if check is not None:
            d = np.loadtxt(f"{O}/designs/{obj}_{tag}.txt", ndmin=2)[: len(check), 0].astype(int).tolist()
            out.append(f"* continuation {obj}_{tag}: from-scratch greedy (fp64) first {len(check)} picks "
                       f"{'identical to' if d == check else 'DIFFER from'} the design file.")
    return out


def findings(W, K, R, P, L):
    """Number-only statements derived from the tables (no interpretation)."""
    out = []

    def w(p, m, n, T, c):
        for r in W:
            if r["pressure"] == p and r["mode"] == m and r["network"] == n and r["T"] == T:
                return f(r.get(c))

    for p in ("eul", "lag"):
        for m in ("P", "PV"):
            a = [w(p, m, "adhoc175", T, "qvar") for T in (30, 120, 256, 420)]
            b = [w(p, m, "aqoi420", T, "qvar") for T in (30, 120, 256, 420)]
            if None not in a + b:
                out.append(f"* window, {p} {m}: qvar at T = 30 / 120 / 256 / 420 s: ad hoc 175 "
                           + " / ".join(f"{x:.4g}" for x in a) + "; aqoi (420 s) " + " / ".join(f"{x:.4g}" for x in b) + ".")
            fc = [w(p, m, "aqoi420", T, "qvar_fc") for T in (60, 120, 256, 360)]
            if None not in fc:
                out.append(f"  forecast part (u >= T) qvar of aqoi (420 s) at T = 60 / 120 / 256 / 360 s: "
                           + " / ".join(f"{x:.4g}" for x in fc) + ".")
    for tag in sorted({r["tag"] for r in K}):
        for o in ("aqoi", "doptimal"):
            rows = [r for r in K if r["tag"] == tag and r["objective"] == o and r["source"] == "design"]
            q175 = [f(r["qvar"]) for r in rows if r["k"] == 175]
            if not q175:
                continue
            q175 = q175[0]
            k11 = min(r["k"] for r in rows if f(r["qvar"]) <= 1.1 * q175)
            k15 = min(r["k"] for r in rows if f(r["qvar"]) <= 1.5 * q175)
            cont = {r["k"]: f(r["qvar"]) for r in K if r["tag"] == tag and r["objective"] == o and r["source"] != "design"}
            extra = f"; k = 300: {cont[300]:.4g}" if 300 in cont else ""
            out.append(f"* error vs k, {tag} {o}: qvar(175) = {q175:.4g}; within 10 % of it from k = {k11}, within 50 % "
                       f"from k = {k15}{extra}.")
    for r in P:
        out.append(f"* random, {r['tag']} {r['design']}: qvar {fmtc(r.get('qvar'))} (beats {fmtc(r.get('qvar_pct'))} % of "
                   f"{r.get('qvar_n')} random, z {fmtc(r.get('qvar_z'))}); D {fmtc(r.get('doptimal'))} ({fmtc(r.get('doptimal_pct'))} %); "
                   f"QoI error noisy {fmtc(r.get('qerr_noisy'))} ({fmtc(r.get('qerr_noisy_pct'))} %, z {fmtc(r.get('qerr_noisy_z'))}); "
                   f"m_int noisy {fmtc(r.get('m_int_noisy'))} ({fmtc(r.get('m_int_noisy_pct'))} % of {r.get('m_int_noisy_n')}).")
    return out


def write_summary(D, W, K, R, P, L, cont):
    s = "# Sweep studies: summary (generated by sweep_collect.py)\n\n"
    s += ("Prior scale 1e4; 1 % noise; velocity channels at noise ratio alpha = 0.0154. `qvar` = remaining fraction "
          "of the prior QoI variance (expected; smaller is better). Realised errors (QoI relative error, time-integrated "
          "parameter error `m_int`) come from ONE true event and ONE noise realisation: single samples. Definitions, "
          "files, seeds and what was scaled down: README.md; every table: summary_tables.md.\n\n")
    s += "## Validation\n\n" + "\n".join(validation_lines(W, K, cont)) + "\n\n"
    s += "## Key numbers\n\n" + "\n".join(findings(W, K, R, P, L)) + "\n\n"
    s += "## Counts\n\n" + f"window rows {len(W)}, error-vs-k rows {len(K)}, random designs {len(R)}, loss rows {len(L)}.\n\n"
    s += summary_tables(W, K, R, P, L).split("\n", 2)[2]
    open(f"{D}/summary.md", "w").write(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=O + "/sweeps")
    a = ap.parse_args()
    D = a.dir
    inv, uq, vn = ref_tables()
    perr = read_perr(D)
    res = {st: read_jsonl(glob.glob(f"{D}/runs/{st}/results_g*.jsonl")) for st in ("window", "k", "random", "loss")}
    cont = read_continuation(D, perr)
    W = window_rows(res["window"], perr, inv, uq, vn)
    K = k_rows(res["k"], perr, inv, cont, vn)
    R = random_rows(res["random"], perr)
    L = loss_rows(res["loss"])
    write_csv(f"{D}/window_sweep.csv", W, WCOLS)
    write_csv(f"{D}/error_vs_k.csv", K, KCOLS)
    write_csv(f"{D}/random_designs.csv", R, ["tag", "subset", "vel_noise_ratio"] + VALS + MINT)
    write_csv(f"{D}/sensor_loss.csv", L, LCOLS)
    P = placement(R, K, W, res["loss"])
    pcols = ["tag", "design", "n_random"] + sum([[m, f"{m}_pct", f"{m}_z", f"{m}_n"] for m in VALS + MINT], [])
    write_csv(f"{D}/random_placement.csv", P, pcols)
    json.dump({"window": W, "error_vs_k": K, "random": R, "random_placement": P, "sensor_loss": L,
               "continuation_check": [{"tag": t, "objective": o, "first_picks_from_scratch": c} for t, o, _, _, c in cont],
               "notes": {"qvar": "remaining QoI variance fraction tr(Gpost)/tr(Gq)",
                         "fc": "QoI times u >= T (forecast part); win: u < T",
                         "m_int": "time-integrated parameter error (cumulative trapezoid, l2 over steps x nodes)"}},
              open(f"{D}/sweeps_plot.json", "w"), default=float)
    open(f"{D}/summary_tables.md", "w").write(summary_tables(W, K, R, P, L))
    write_summary(D, W, K, R, P, L, cont)
    counts = {k: len(v) for k, v in res.items()}
    print("rows:", {"window": len(W), "error_vs_k": len(K), "random": len(R), "loss": len(L), "placement": len(P)},
          "designs:", counts, "param errors:", len(perr) // 2)


if __name__ == "__main__":
    main()
