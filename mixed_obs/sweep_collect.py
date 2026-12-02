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

import numpy as np

O = "/pscratch/sd/s/skw/CDS_SHARED/mw-mesh-420s/files/lagr_oed"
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


def k_rows(res, perr, inv, cont):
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
                if ref and not pv:  # results.csv velocity cases are the legacy alpha = 1 runs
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
    "ref_qerr_noisy", "ref_qerr_clean", "ref_m_int_noisy", "ref_m_int_clean"]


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
    K = k_rows(res["k"], perr, inv, cont)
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
    counts = {k: len(v) for k, v in res.items()}
    print("rows:", {"window": len(W), "error_vs_k": len(K), "random": len(R), "loss": len(L), "placement": len(P)},
          "designs:", counts, "param errors:", len(perr) // 2)


if __name__ == "__main__":
    main()
