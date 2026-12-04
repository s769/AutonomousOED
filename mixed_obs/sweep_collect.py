#!/usr/bin/env python
"""Tables, plot-ready JSON and summary of the four sweep studies (sweep_specs.py / eval_sets.py).

    python sweep_collect.py --dir O/sweeps [--alpha A]
    python sweep_collect.py --dir RESULTS/sweeps2_a<A> --base-dir RESULTS/sweeps_a<A>   (round 2: fp64 additions)

Reads DIR/runs/<study>/results_g*.jsonl (eval_sets.py), DIR/runs/param_errors_*.json (param_error.py),
DIR/runs/continue/<tag>/*.json (run_study.py) and the reference inversions; writes DIR/{window_sweep,
error_vs_k,random_designs,sensor_loss,random_placement}.csv, DIR/sweeps_plot.json and DIR/summary.md.

References: O/inversions/{results,all600_results,uq_results}.csv and O/vel_noise/inversions.csv (Perlmutter).
Where those were not transferred (Frontier), the ref_* columns of the Perlmutter collected tables
O/sweeps/{window_sweep,error_vs_k}.csv (copied from them by this script on Perlmutter) are used instead; the
velocity references (vel_noise, alpha = 0.0154) only at alpha = 0.0154.  Without either the summary says so.

--base-dir: the round-1 directory, read only: its runs are merged with those of DIR (the fp64 re-selections
of sweep_specs.py --fp64-manifest, design meta "precision": "fp64").  Every table with greedy designs gets the
columns precision (fp32-selected: stored design; fp64: re-selection; not selected: ad hoc 175 / all 600),
k_storage and first_diff_k (from the manifest, fp64 rows), and DIR/README.md is written.
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import sys

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import aoed_paths  # noqa: E402  (data locations; AOED_DATA_ROOT redirects them)

O = aoed_paths.OUT
VALS = ["doptimal", "aqoi", "qoi", "qvar", "qerr_noisy", "qerr_clean"]
SPLIT = ["qvar_fc", "qvar_win", "qerr_fc_noisy", "qerr_fc_clean", "qerr_win_noisy", "qerr_win_clean"]
MINT = ["m_int_noisy", "m_int_clean"]
PREC = ["precision", "k_storage", "first_diff_k"]
STDA_NOTE = ("`aoptimal` (random_designs.csv, random_placement.csv) = the standard-A objective value of "
             "lagrangian/cross_eval_gpu.py at k = 175: tr(K^-1 M), K the design's data-space matrix and M = G G^* "
             "(M_<tag>_2d.h5; p+v designs: the paired form of select_velocity.py, _compute_value), the reduction "
             "term of the A-criterion: LARGER is better (more parameter variance removed); its _pct column is the % of "
             "random designs with a smaller value.  Random designs: <round-1 dir>/stdA_random/ (STAGE=stdA of "
             "frontier/02_sweeps.sbatch); greedy, ad hoc and fp64 designs: the round-1 cross-evaluation "
             "xeval_a<alpha>/ (fp64 designs only where the cross-evaluated file is the one used here). Computed by "
             "select_velocity.py's evaluator (fp64 arithmetic on the fp32-stored factor), not by eval_sets.py.")
FP32, FP64, NOSEL = "fp32-selected", "fp64", "not selected"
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


def ref_tables(alpha=0.0154):
    """(inv, uq, vn, note): reference inversions by name (results.csv / all600_results.csv; uq_results.csv;
    vel_noise/inversions.csv at alpha = 0.0154, used only when ``alpha`` is 0.0154) and a line saying where
    they came from."""
    def rd(p):
        return {r["name"]: r for r in csv.DictReader(open(p))} if os.path.exists(p) else {}

    use_vn = alpha is not None and abs(float(alpha) - 0.0154) < 1e-12
    vnote = "" if use_vn else (f"; no velocity reference at alpha = {alpha:g} (the vel_noise inversions are at "
                               f"alpha = 0.0154)" if alpha is not None else "; alpha unknown: no velocity reference")
    if os.path.exists(O + "/inversions/results.csv"):
        inv = rd(O + "/inversions/results.csv")
        inv.update(rd(O + "/inversions/all600_results.csv"))
        uq = rd(O + "/inversions/uq_results.csv")
        vn = {}
        p = O + "/vel_noise/inversions.csv"
        if os.path.exists(p) and use_vn:
            for r in csv.DictReader(open(p)):
                if r["subdir"] == "a0.0154":
                    vn[r["name"]] = r
        return inv, uq, vn, f"references: {O}/inversions/*.csv, {O}/vel_noise/inversions.csv{vnote}"
    # the inversion tables are not on this machine: the ref_* columns of the Perlmutter collected tables
    inv, uq, vn, src = {}, {}, {}, []
    for t in ("window_sweep", "error_vs_k"):
        p = f"{O}/sweeps/{t}.csv"
        if not os.path.exists(p):
            continue
        src.append(p)
        for r in csv.DictReader(open(p)):
            nm = r.get("ref_name") or ""
            if not nm or f(r.get("ref_qerr_noisy")) is None:
                continue
            ref = {"qoi_rel_err_noisy": r["ref_qerr_noisy"], "qoi_rel_err_clean": r["ref_qerr_clean"],
                   "m_int_rel_err_noisy": r.get("ref_m_int_noisy"), "m_int_rel_err_clean": r.get("ref_m_int_clean")}
            if nm.startswith("vel_noise a0.0154 "):
                if use_vn:
                    vn[nm[len("vel_noise a0.0154 "):]] = ref
            else:
                inv[nm] = ref
                if f(r.get("ref_qvar")) is not None:
                    uq[nm] = {"qoi_tr_post_over_prior": r["ref_qvar"]}
    if not src:
        return inv, uq, vn, (f"no reference available: neither {O}/inversions/*.csv nor the Perlmutter tables "
                             f"{O}/sweeps/{{window_sweep,error_vs_k}}.csv exist here")
    return inv, uq, vn, ("references: the Perlmutter inversions (inversions/*.csv, vel_noise/inversions.csv), "
                         "which were not transferred, as copied into the ref_* columns of " + " and ".join(src)
                         + " (10 significant digits)" + vnote)


def precision_of(m, stored=FP32):
    """(precision, k_storage, first_diff_k, m_storage, selected_alpha) of a design from its meta."""
    out = {"selected_alpha": m["selected_alpha"]} if m.get("selected_alpha") is not None else {}
    if m.get("precision") == FP64:
        return {"precision": FP64, "k_storage": m.get("k_storage"), "first_diff_k": m.get("first_diff_k"),
                "m_storage": m.get("m_storage"), **out}
    return {"precision": stored, **out}


def is_fp64(r):
    return r.get("precision") == FP64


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
               **{k: rec.get(k) for k in VALS + SPLIT}, **perr.get((name, r["n_channels"]), {}),
               **precision_of(m, NOSEL if m["network"] in ("adhoc175", "all600") else FP32)}
        # references (existing AutInv inversions) for the cases that exist (stored designs only)
        net, T, p, mode = m["network"], m["T"], m["pressure"], m["mode"]
        ref = None
        if is_fp64(row):
            pass
        elif mode == "P" and T in (256, 420):
            nm = {"adhoc175": f"uniform175_{p}_nt{T}", "all600": f"all600_{p}_nt{T}"}.get(net)
            if net.startswith(("aqoi", "doptimal")) and net.endswith(str(T)):
                nm = f"{net[:-3]}_{p}_nt{T}"
            ref = inv.get(nm)
            if nm in uq:
                row["ref_qvar"] = f(uq[nm].get("qoi_tr_post_over_prior"))
            row["ref_name"] = nm if ref else ""
        elif mode == "PV" and T == 420:
            nm = {"adhoc175": f"uniform175_{p}_nt420_VP", "aqoi420": f"aqoi-vnr1_{p}_nt420_VP"}.get(net)
            ref = vn.get(nm)
            row["ref_name"] = f"vel_noise a0.0154 {nm}" if ref else ""
        if ref:
            row["ref_qerr_noisy"] = f(ref["qoi_rel_err_noisy"])
            row["ref_qerr_clean"] = f(ref["qoi_rel_err_clean"])
            row["ref_m_int_noisy"] = f(ref["m_int_rel_err_noisy"])
            row["ref_m_int_clean"] = f(ref["m_int_rel_err_clean"])
        rows.append(row)
    rows.sort(key=lambda r: (r["pressure"], r["mode"], r["network"], r["T"], r["precision"]))
    return rows


WCOLS = (["pressure", "T", "mode", "network", "n_sensors", "vel_noise_ratio"] + VALS + SPLIT + MINT
         + ["ref_name", "ref_qerr_noisy", "ref_qerr_clean", "ref_m_int_noisy", "ref_m_int_clean", "ref_qvar"] + PREC)


def k_rows(res, perr, inv, cont, vn=None):
    rows = []
    for name, r in res.items():
        m = r["meta"]
        pv = m["tag"].endswith("_VP")
        for rec in r["records"]:
            kc = rec["k_channels"]
            k = kc // 2 if pv else kc
            row = {"tag": m["tag"], "objective": m["objective"], "k": k,
                   "source": f"alias of {r['alias_of']} (identical order, not recomputed)" if r.get("alias_of") else "design",
                   "vel_noise_ratio": r.get("vel_noise_ratio") if pv else "",
                   **{c: rec.get(c) for c in VALS}, **perr.get((name, kc), {}), **precision_of(m)}
            if k == 175 and not is_fp64(row):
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
                   **{c: s.get(c) for c in VALS}, **pe.get(s["k"], {}), "precision": FP32}
            if s["k"] > 175:
                rows.append(row)
    rows.sort(key=lambda r: (r["tag"], r["objective"], r["k"], r["precision"], str(r.get("selected_alpha", ""))))
    return rows


KCOLS = ["tag", "objective", "k", "source", "vel_noise_ratio"] + VALS + MINT + [
    "ref_name", "ref_qerr_noisy", "ref_qerr_clean", "ref_m_int_noisy", "ref_m_int_clean"] + PREC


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


def read_stda(dirs, alpha):
    """Standard A (cross_eval_gpu.py objective aoptimal, k = 175) of the random designs, {(tag, subset): value},
    and {tag: source file}: <dir>/stdA_random/xeval_<tag>_aoptimal.json (frontier/02_sweeps.sbatch STAGE=stdA;
    designs r_<subset>); pressure-only tags also from the alpha = 0.0154 sibling directory (computed once)."""
    out, src = {}, {}
    for d in dirs:
        if not d:
            continue
        cands = [(d, True)] + [(re.sub(r"_a[0-9.]+$", "_a0.0154", os.path.normpath(d)), False)]
        for dd, vp_ok in cands:
            for p in sorted(glob.glob(f"{dd}/stdA_random/xeval_*_aoptimal.json")):
                js = json.load(open(p))
                tag = js["tag"]
                if tag in src or (tag.endswith("_VP") and not vp_ok):
                    continue
                src[tag] = p
                for nm, v in js["values"].items():
                    if nm.startswith("r_") and v.get("175") is not None:
                        out[(tag, int(nm[2:]))] = float(v["175"])
    return out, src


def read_xeval_a(dirs, alpha):
    """Round-1 cross-evaluation standard A at k = 175, {(tag, design name): value}: <results>/xeval_a<alpha>/
    xeval_<tag>_aoptimal.json, pressure-only tags from xeval_a0.0154."""
    out = {}
    roots = {os.path.dirname(os.path.normpath(d)) for d in dirs if d}
    for root in roots:
        for a in ([f"{alpha:g}"] if alpha is not None else []) + ["0.0154"]:
            for p in sorted(glob.glob(f"{root}/xeval_a{a}/xeval_*_aoptimal.json")):
                js = json.load(open(p))
                if js["tag"].endswith("_VP") and a != (f"{alpha:g}" if alpha is not None else None):
                    continue
                for nm, v in js["values"].items():
                    if isinstance(v, dict) and v.get("175") is not None:
                        out.setdefault((js["tag"], nm), float(v["175"]))
    return out


def random_rows(res, perr, stda=None):
    rows = []
    for name, r in res.items():
        m = r["meta"]
        rec = r["records"][-1]
        rows.append({"tag": m["tag"], "subset": m["subset"], "vel_noise_ratio": r.get("vel_noise_ratio") if
                     m["tag"].endswith("_VP") else "", **{c: rec.get(c) for c in VALS},
                     **perr.get((name, r["n_channels"]), {}), "aoptimal": (stda or {}).get((m["tag"], m["subset"]))})
    rows.sort(key=lambda r: (r["tag"], r["subset"]))
    return rows


def loss_rows(res):
    rows = []
    base = {}
    for name, r in res.items():
        m = r["meta"]
        if m["kind"] == "none":
            base[(m["tag"], m["base"], m.get("precision"))] = r["records"][-1]
    for name, r in res.items():
        m = r["meta"]
        b = base.get((m["tag"], m["base"], m.get("precision")), {})
        recs = r["records"]
        rs = m["r"] if isinstance(m["r"], list) else [m["r"]]
        if m["kind"] == "top" and isinstance(m["r"], list):  # reverse-order sequence: records at 175 - r
            pairs = [(175 - rec["k_channels"], rec) for rec in recs]
        else:
            pairs = [(rs[0], recs[-1])]
        for rr, rec in pairs:
            row = {"tag": m["tag"], "base": m["base"], "kind": m["kind"], "r": rr, "draw": m.get("draw", ""),
                   "vel_noise_ratio": r.get("vel_noise_ratio") if m["tag"].endswith("_VP") else "",
                   **{c: rec.get(c) for c in VALS}, **precision_of(m, NOSEL if m["base"] == "adhoc175" else FP32)}
            for c in ("qvar", "doptimal", "qerr_noisy", "qerr_clean"):
                if c in b and rec.get(c) is not None:
                    row[f"d_{c}"] = rec[c] - b[c]
            rows.append(row)
    rows.sort(key=lambda r: (r["tag"], r["base"], r["kind"], r["r"], str(r["draw"]), r["precision"]))
    return rows


LCOLS = (["tag", "base", "kind", "r", "draw"] + VALS + ["d_qvar", "d_doptimal", "d_qerr_noisy", "d_qerr_clean"]
         + ["vel_noise_ratio"] + PREC)


# ---------------------------------------------------------------------------------------------
def placement(rnd, krows, wrows, lres, xa=None, f64_xeval=()):
    """Where the greedy designs (k = 175) and the ad hoc 175 set fall in each random distribution.  xa: standard A
    at k = 175 of the designs from the round-1 cross-evaluation (read_xeval_a); f64_xeval: names of fp64 designs
    whose cross-evaluated file is the one used here."""
    xa = xa or {}
    out = []
    metrics = VALS + MINT
    for tag in sorted({r["tag"] for r in rnd}):
        R = [r for r in rnd if r["tag"] == tag]
        cands = {(r["objective"], r["precision"]): r for r in krows
                 if r["tag"] == tag and r["k"] == 175 and r["source"] == "design"}
        p, rest = tag.split("_", 1)
        nt = int(rest.split("_")[0][2:])
        mode = "PV" if tag.endswith("_VP") else "P"
        ad = [w for w in wrows if w["pressure"] == p and w["T"] == nt and w["mode"] == mode and w["network"] == "adhoc175"]
        if ad:
            cands[("adhoc175", NOSEL)] = ad[0]
        for (dname, _), d in cands.items():
            row = {"tag": tag, "design": dname, "n_random": len(R), **{c: d.get(c) for c in PREC}}
            for mtr in metrics:
                x = d.get(mtr)
                pc, z = pct_z(f(x), [f(r.get(mtr)) for r in R], mtr in LOWER_BETTER)
                row[mtr] = f(x)
                row[f"{mtr}_pct"], row[f"{mtr}_z"] = pc, z
                row[f"{mtr}_n"] = sum(1 for r in R if f(r.get(mtr)) is not None)
            nm = {NOSEL: "uniform175", FP64: f"f64_{dname}_{tag}"}.get(row["precision"], f"{dname}_{tag}")
            x = xa.get((tag, nm)) if row["precision"] != FP64 or nm in f64_xeval else None
            pc, z = pct_z(x, [f(r.get("aoptimal")) for r in R], False)
            row["aoptimal"], row["aoptimal_pct"], row["aoptimal_z"] = x, pc, z
            row["aoptimal_n"] = sum(1 for r in R if f(r.get("aoptimal")) is not None)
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


def labelled(rows, key):
    """Copies for the text tables: fp64 re-selections named f64_<name> in column ``key``."""
    return [{**r, key: f"f64_{r[key]}"} if is_fp64(r) else r for r in rows]


def ordered(present, known):
    """``known`` names first (each followed by its f64_ version), then the other names present."""
    out = []
    for n in known:
        out += [x for x in (n, f"f64_{n}") if x in present and x not in out]
    return out + sorted(x for x in present if x not in out)


def summary_tables(W, K, R, P, L):
    W, K, P, L = labelled(W, "network"), labelled(K, "objective"), labelled(P, "design"), labelled(L, "base")
    s = "# Sweep tables (generated by sweep_collect.py)\n\n"
    s += "## 1. Observation window\n"
    nets = ordered({r["network"] for r in W}, ["adhoc175", "aqoi420", "doptimal420", "aqoi256", "doptimal256",
                                               "qoi420", "aoptimal420", "qoi256", "aoptimal256", "all600"])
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
        dd = [{"metric": m, **dist([f(r.get(m)) for r in rows])} for m in VALS + MINT + ["aoptimal"]]
        dd = [x for x in dd if len(x) > 1]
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
        for b in ordered({r["base"] for r in rows}, ["adhoc175", "aqoi", "doptimal", "qoi", "aoptimal"]):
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
    return s


def validation_lines(W, K, cont, refnote=""):
    out = [f"* {refnote}."] if refnote else []
    for name, rows in (("window (T = 256 / 420)", W), ("error vs k (k = 175)", K)):
        q = [abs(f(r[c]) - f(r["ref_" + c])) for r in rows if r.get("ref_qerr_noisy") is not None
             for c in ("qerr_noisy", "qerr_clean") if f(r.get(c)) is not None]
        m = [abs(f(r[c]) / f(r["ref_" + c]) - 1) for r in rows if f(r.get("ref_m_int_noisy")) is not None
             for c in ("m_int_noisy", "m_int_clean") if f(r.get(c)) is not None and f(r.get("ref_" + c))]
        v = [abs(f(r["qvar"]) - f(r["ref_qvar"])) for r in rows if f(r.get("ref_qvar")) is not None]
        refs = sorted({r.get("ref_name") for r in rows if r.get("ref_name")})
        if not refs:
            out.append(f"* {name}: no reference available for these designs.")
            continue
        line = (f"* {name}: {len(refs)} reference cases; QoI error max abs. diff {max(q):.1e} (references carry "
                f"7 digits)" if q else f"* {name}: {len(refs)} reference cases; no QoI error to compare")
        line += f", m_int max rel. diff {max(m):.1e} ({len(m)} values)" if m else ", m_int: no values to compare"
        if v:
            line += f", qvar vs uq_results.csv max abs. diff {max(v):.1e} ({len(v)} values)"
        out.append(line + ".")
    for tag, obj, steps, pe, check in cont:
        if check is not None:
            d = np.loadtxt(f"{O}/designs/{obj}_{tag}.txt", ndmin=2)[: len(check), 0].astype(int).tolist()
            out.append(f"* continuation {obj}_{tag}: from-scratch greedy (fp64) first {len(check)} picks "
                       f"{'identical to' if d == check else 'DIFFER from'} the design file.")
    return out


def findings(W, K, R, P, L):
    """Number-only statements derived from the tables (no interpretation)."""
    W, K, P = labelled(W, "network"), labelled(K, "objective"), labelled(P, "design")
    out = []

    def w(p, m, n, T, c):
        for r in W:
            if r["pressure"] == p and r["mode"] == m and r["network"] == n and r["T"] == T:
                return f(r.get(c))

    for p in ("eul", "lag"):
        for m in ("P", "PV"):
            for net, lab in (("aqoi420", "aqoi (420 s)"), ("f64_aqoi420", "fp64 re-selected aqoi (420 s)")):
                a = [w(p, m, "adhoc175", T, "qvar") for T in (30, 120, 256, 420)]
                b = [w(p, m, net, T, "qvar") for T in (30, 120, 256, 420)]
                if None not in a + b:
                    out.append(f"* window, {p} {m}: qvar at T = 30 / 120 / 256 / 420 s: ad hoc 175 "
                               + " / ".join(f"{x:.4g}" for x in a) + f"; {lab} " + " / ".join(f"{x:.4g}" for x in b) + ".")
                fc = [w(p, m, net, T, "qvar_fc") for T in (60, 120, 256, 360)]
                if None not in fc:
                    out.append(f"  forecast part (u >= T) qvar of {lab} at T = 60 / 120 / 256 / 360 s: "
                               + " / ".join(f"{x:.4g}" for x in fc) + ".")
    for tag in sorted({r["tag"] for r in K}):
        present = {r["objective"] for r in K if r["tag"] == tag}
        for o in [x for x in ordered(present, ["aqoi", "doptimal"]) if x in ("aqoi", "doptimal") or x.startswith("f64_")]:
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


def write_summary(D, W, K, R, P, L, cont, alpha=None, refnote=""):
    s = "# Sweep studies: summary (generated by sweep_collect.py)\n\n"
    al = f"alpha = {alpha:g}" if alpha is not None else "alpha unknown (pass --alpha)"
    rd = "README.md" if os.path.exists(f"{D}/README.md") else f"README.md of {O}/sweeps (Perlmutter)"
    s += (f"Prior scale 1e4; 1 % noise; velocity channels at noise ratio {al}. `qvar` = remaining fraction "
          "of the prior QoI variance (expected; smaller is better). Realised errors (QoI relative error, time-integrated "
          "parameter error `m_int`) come from ONE true event and ONE noise realisation: single samples. Definitions, "
          f"files, seeds and what was scaled down: {rd}; every table: summary_tables.md.\n\n")
    if any(f(r.get("aoptimal")) is not None for r in R):
        s += STDA_NOTE + "\n\n"
    if any(is_fp64(r) for r in W + K + L):
        s += ("Designs named `f64_<name>` are the fp64 re-selections of the stored designs (column `precision` = fp64 "
              "in the csv tables), added next to the stored (fp32-selected) ones.\n\n")
    s += "## Validation\n\n" + "\n".join(validation_lines(W, K, cont, refnote)) + "\n\n"
    s += "## Key numbers\n\n" + "\n".join(findings(W, K, R, P, L)) + "\n\n"
    s += "## Counts\n\n" + f"window rows {len(W)}, error-vs-k rows {len(K)}, random designs {len(R)}, loss rows {len(L)}.\n\n"
    s += summary_tables(W, K, R, P, L).split("\n", 2)[2]
    open(f"{D}/summary.md", "w").write(s)


def infer_alpha(D, res):
    m = re.search(r"_a([0-9.]+)$", os.path.basename(os.path.normpath(D)))
    if m:
        return float(m.group(1))
    v = {r.get("vel_noise_ratio") for st in res.values() for r in st.values() if "_VP" in r["name"] or "_PV_" in r["name"]}
    return float(v.pop()) if len(v) == 1 else None


def spec_names(D):
    """Design names in DIR/specs/*.json (fp64 additions) plus DIR/specs/seeded_names.txt."""
    names = set()
    for p in glob.glob(f"{D}/specs/*.json"):
        js = json.load(open(p))
        if isinstance(js, dict) and "designs" in js:
            names.update(d["name"] for d in js["designs"] if "seq" in d)  # spec files only, not the design book
    p = f"{D}/specs/seeded_names.txt"
    if os.path.exists(p):
        names.update(x.strip() for x in open(p) if x.strip())
    return names


def write_readme(D, B, res, W, K, L, P, alpha, refnote):
    """DIR/README.md of a round-2 directory: what was added, counts, what was not run."""
    book = f"{D}/specs/fp64_designs.json"
    bk = json.load(open(book)) if os.path.exists(book) else {"used": [], "skipped": []}
    names = {n for st in res.values() for n in st}
    new = {n for st in res.values() for n, r in st.items() if r.get("meta", {}).get("precision") == FP64}
    want = spec_names(D)
    missing = sorted(want - names)
    y = sorted(glob.glob(f"{D}/runs/*/y/*.json"))
    s = f"# Sweeps with the fp64 re-selections added (alpha = {alpha:g})\n\n" if alpha is not None else "# Sweeps\n\n"
    s += (f"Generated by mixed_obs/sweep_collect.py --dir {D} --base-dir {B}.\n\n"
          f"The tables here hold every row of the round-1 sweeps ({B}, read only, not modified) and, ADDED to them, "
          "the fp64 re-selections of the stored designs (selected with fp32 storage) wherever a stored design is a "
          "sweep design: as window network, error-vs-k design, sensor-loss base and in the comparison with the "
          "random designs. Column `precision`: `fp32-selected` (stored greedy design, round 1), `fp64` "
          "(re-selection, round 2), `not selected` (ad hoc 175, all 600). Columns `k_storage`, `first_diff_k`: "
          "from the manifest (fp64 rows). In summary.md the re-selections are named `f64_<network / objective / "
          "base>`.\n\n")
    s += f"Manifest: `{bk.get('manifest')}`.\n\n## Re-selections added ({len(bk['used'])})\n\n"
    s += "| design | stored | setup | velocity | alpha (selection) | first_diff_k | k_storage | window | error vs k | loss |\n"
    s += "|---|---|---|---|---|---|---|---|---|---|\n"
    for e in bk["used"]:
        nd = e.get("n_designs", {})
        s += (f"| {e['name']} | {e['stored']} | {e['setup']} | {e['velocity']} | {fmtc(e['alpha'])} | "
              f"{fmtc(e['first_diff_k'])} | {fmtc(e['k_storage'])} | {nd.get('window', '')} | {nd.get('error_vs_k', '')} | "
              f"{nd.get('loss', '')} |\n")
    if bk.get("velocity_only"):
        s += ("\nPressure-only additions do not depend on alpha: evaluated once in the alpha = 0.0154 directory and "
              "seeded here (results_g*_a0.0154.jsonl, param_errors_a0.0154_pressure_only.json; "
              "frontier/tools/seed_results.py); the eval counts above are those of that directory.\n")
    if bk["skipped"]:
        s += f"\nManifest entries not used ({len(bk['skipped'])}):\n\n" + "".join(
            f"* {e['name']}: {e['reason']}\n" for e in bk["skipped"])
    s += "\n## Counts\n\n| table | round-1 rows | fp64 rows |\n|---|---|---|\n"
    for t, rows in (("window_sweep.csv", W), ("error_vs_k.csv", K), ("sensor_loss.csv", L), ("random_placement.csv", P)):
        s += f"| {t} | {sum(not is_fp64(r) for r in rows)} | {sum(is_fp64(r) for r in rows)} |\n"
    ks = (1, 2, 5, 10, 25, 50, 75, 100, 125, 150, 175)  # sweep_specs.KS: the solved prefixes
    solved = [r for r in W if is_fp64(r)] + [r for r in K if is_fp64(r) and r["k"] in ks]
    nm = sum(1 for r in solved if f(r.get("m_int_noisy")) is not None)
    ns = len(solved)
    s += (f"\nfp64 design evaluations found: {len(new)} (eval_sets.py, fp64 engine); y files here: {len(y)}; "
          f"fp64 window / error-vs-k rows with m_int: {nm} of {ns} solved prefixes.\n")
    s += (f"\nMissing evaluations (in the specs, no result yet): {len(missing)}"
          + (": " + ", ".join(missing[:20]) + (" ..." if len(missing) > 20 else "") if missing else "") + ".\n")
    na = sum(1 for r in P if f(r.get("aoptimal")) is not None)
    s += (f"\n## Standard A\n\n{STDA_NOTE}\nrandom_placement.csv rows with a standard-A value: {na} of {len(P)}.\n")
    s += ("\n## Not run for the re-selections\n\n"
          "* random designs: unchanged (the same 200 subsets per setup, round-1 rows); only the comparison "
          "(random_placement.csv) gains the fp64 designs;\n"
          "* ad hoc 175, all 600, leave-one-out and the ad hoc top-r removals: unchanged (not greedy designs);\n"
          "* sensor-loss draws: the round-1 draws (index/loss_draws.txt: positions in the base's sensors sorted by id) "
          "applied to the fp64 base's own sorted sensor list, so where the sets differ, other sensors are removed; "
          "top-r: the first r sensors of the fp64 greedy order; sensor-loss rows have no y files (as round 1);\n"
          "* the greedy continuation beyond k = 175 (runs/continue), the standard A of the random designs (stdA) and "
          "the paired-noise runs: not run for the fp64 designs;\n"
          f"* {refnote}; the fp64 designs have no reference inversions.\n")
    open(f"{D}/README.md", "w").write(s)


DKCOLS = [c for c in KCOLS if c not in PREC] + ["precision", "k_storage", "m_storage", "selected_alpha"]


def collect_disp(D, alpha):
    """sweeps_disp_a<alpha>: error_vs_k.csv of the displacement designs (round-1 columns + precision, k_storage,
    m_storage, selected_alpha), aliases of fp64 re-selections with the stored order filled from their stored
    design, and README.md."""
    res = read_jsonl(glob.glob(f"{D}/runs/k/results_g*.jsonl"))
    perr = read_perr(D)
    book = json.load(open(f"{D}/specs/disp_designs.json"))
    for x in book["aliases"]:
        src = res.get(f"k_{x['alias_of']}")
        if src is None:
            continue
        res[f"k_{x['name']}"] = {**src, "name": f"k_{x['name']}", "meta": x["meta"], "alias_of": f"k_{x['alias_of']}"}
        for (n, kc), v in list(perr.items()):
            if n == f"k_{x['alias_of']}":
                perr[(f"k_{x['name']}", kc)] = v
    K = k_rows(res, perr, {}, [], {})
    write_csv(f"{D}/error_vs_k.csv", K, DKCOLS)
    want = spec_names(D) | {f"k_{x['name']}" for x in book["aliases"]}
    missing = sorted(want - set(res))
    ks = (1, 2, 5, 10, 25, 50, 75, 100, 125, 150, 175)
    solved = [r for r in K if r["k"] in ks]
    nm = sum(1 for r in solved if f(r.get("m_int_noisy")) is not None)
    s = f"# Error versus k of the displacement-goal designs (alpha = {alpha:g})\n\n" if alpha is not None else "# Error versus k\n\n"
    s += (f"Generated by mixed_obs/sweep_collect.py --dir {D} --disp. Specs: mixed_obs/sweep_specs.py --disp "
          f"(frontier/17_sweeps_disp.sbatch). Every adisp_* / ahist_* design (pressure only and p+v) in "
          f"{', '.join(book['dirs'])}, and the adisp / ahist fp64 re-selections of the manifest "
          f"{book.get('manifest')} that are not superseded, evaluated with eval_sets.py (fp64) in its own setup: "
          "every k recorded, y = K^-1 d solved at k = " + ", ".join(map(str, ks)) + " (p+v: per sensor), then the "
          f"time-integrated parameter errors (param_error.py). Velocity channels at noise ratio alpha = "
          f"{alpha:g}; p+v designs selected at either alpha are evaluated under both (column `selected_alpha`: the "
          "alpha the design was selected for; blank for pressure-only designs). Pressure-only rows do not depend on "
          "alpha: computed in the alpha = 0.0154 directory and seeded into the other.\n\n"
          "Columns: those of the round-1 sweeps error_vs_k.csv, then `precision` (fp32-selected: stored or round-1 "
          "Frontier selection with fp32 storage; fp64: re-selection), `k_storage`, `m_storage` (manifest, fp64 rows), "
          "`selected_alpha`. `source` = `alias of k_<stored> ...` for an fp64 re-selection whose order equals the "
          "stored design's: its rows are the stored design's, not recomputed. No reference inversions exist for "
          "these designs (ref_* columns blank).\n\n")
    s += "| design | file | objective | tag | selected alpha | precision | evaluated |\n|---|---|---|---|---|---|---|\n"
    for x in book["designs"]:
        s += (f"| {x['name']} | {x['file']} | {x['objective']} | {x['tag']} | {fmtc(x['selected_alpha'])} | "
              f"{'fp64' if x.get('stored') else 'fp32-selected'} | {'yes' if 'k_' + x['name'] in res else 'no'} |\n")
    for x in book["aliases"]:
        s += (f"| {x['name']} | {x['file']} | {x['objective']} | {x['tag']} | {fmtc(x['selected_alpha'])} | fp64 | "
              f"alias of {x['alias_of']} |\n")
    if book["skipped"]:
        s += "\nManifest entries not used:\n\n" + "".join(f"* {x['name']}: {x['reason']}\n" for x in book["skipped"])
    if book.get("invalid_files"):
        s += "\nFiles that are not 175 distinct sensor ids (not used): " + ", ".join(book["invalid_files"]) + "\n"
    s += (f"\nRows: {len(K)}; designs with results (aliases included): {len(res)}; m_int at {nm} of {len(solved)} solved prefixes. Missing evaluations: {len(missing)}"
          + (": " + ", ".join(missing[:20]) if missing else "") + ".\n")
    open(f"{D}/README.md", "w").write(s)
    print("error_vs_k rows", len(K), "missing", len(missing), "param errors", len(perr) // 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=O + "/sweeps")
    ap.add_argument("--base-dir", default=None,
                    help="round-1 sweeps directory (read only) whose runs are merged with those of --dir")
    ap.add_argument("--alpha", type=float, default=None,
                    help="velocity noise ratio of the directory (default: from the name ..._a<alpha>)")
    ap.add_argument("--disp", action="store_true", help="displacement designs (sweep_specs.py --disp): error_vs_k only")
    a = ap.parse_args()
    D, B = a.dir, a.base_dir
    if a.disp:
        return collect_disp(D, a.alpha if a.alpha is not None else infer_alpha(D, {}))
    dirs = [B, D] if B else [D]
    res = {st: read_jsonl(sum([glob.glob(f"{d}/runs/{st}/results_g*.jsonl") for d in dirs], []))
           for st in ("window", "k", "random", "loss")}
    alpha = a.alpha if a.alpha is not None else infer_alpha(D, res)
    inv, uq, vn, refnote = ref_tables(alpha)
    perr = {}
    for d in dirs:
        perr.update(read_perr(d))
    cont = read_continuation(B or D, perr)
    W = window_rows(res["window"], perr, inv, uq, vn)
    K = k_rows(res["k"], perr, inv, cont, vn)
    stda, stda_src = read_stda([B, D], alpha)
    R = random_rows(res["random"], perr, stda)
    L = loss_rows(res["loss"])
    write_csv(f"{D}/window_sweep.csv", W, WCOLS)
    write_csv(f"{D}/error_vs_k.csv", K, KCOLS)
    write_csv(f"{D}/random_designs.csv", R, ["tag", "subset", "vel_noise_ratio"] + VALS + MINT + ["aoptimal"])
    write_csv(f"{D}/sensor_loss.csv", L, LCOLS)
    book = f"{D}/specs/fp64_designs.json"
    f64x = {e["name"] for e in (json.load(open(book))["used"] if os.path.exists(book) else [])
            if os.path.normpath(os.path.dirname(e["file"])).endswith("fp64_reselect/compare")}
    P = placement(R, K, W, res["loss"], read_xeval_a([B, D], alpha), f64x)
    pcols = (["tag", "design", "n_random"] + sum([[m, f"{m}_pct", f"{m}_z", f"{m}_n"] for m in VALS + MINT], []) + PREC
             + ["aoptimal", "aoptimal_pct", "aoptimal_z", "aoptimal_n"])
    write_csv(f"{D}/random_placement.csv", P, pcols)
    json.dump({"window": W, "error_vs_k": K, "random": R, "random_placement": P, "sensor_loss": L,
               "continuation_check": [{"tag": t, "objective": o, "first_picks_from_scratch": c} for t, o, _, _, c in cont],
               "alpha": alpha, "references": refnote,
               "notes": {"qvar": "remaining QoI variance fraction tr(Gpost)/tr(Gq)",
                         "fc": "QoI times u >= T (forecast part); win: u < T",
                         "m_int": "time-integrated parameter error (cumulative trapezoid, l2 over steps x nodes)",
                         "precision": "fp32-selected: stored design; fp64: re-selection; not selected: ad hoc / all 600"}},
              open(f"{D}/sweeps_plot.json", "w"), default=float)
    open(f"{D}/summary_tables.md", "w").write(summary_tables(W, K, R, P, L))
    if B:
        write_readme(D, B, res, W, K, L, P, alpha, refnote)
    write_summary(D, W, K, R, P, L, cont, alpha, refnote)
    counts = {k: len(v) for k, v in res.items()}
    print("rows:", {"window": len(W), "error_vs_k": len(K), "random": len(R), "loss": len(L), "placement": len(P)},
          "designs:", counts, "param errors:", len(perr) // 2, "|", refnote)


if __name__ == "__main__":
    main()
