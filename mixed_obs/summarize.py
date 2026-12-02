#!/usr/bin/env python
"""Compact tables from mixed_obs_results.csv (collect.py): sweeps over n_v (A) / n_p (B) per setup,
base and subset rule, and the smallest subset size whose error is within a tolerance of the full base.

    python summarize.py RESULTS.csv --out summary.md [--metric qoi_rel_err_clean]
"""
import argparse
import csv
from collections import defaultdict

GRID = [0, 1, 2, 5, 10, 20, 40, 80, 175, 300, 600]


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tol", type=float, default=0.05, help="relative tolerance for 'enough'")
    ap.add_argument("--base", default=None, help="only this base (e.g. full600)")
    ap.add_argument("--mode", default=None, help="only this mode (A or B)")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.csv)))
    metrics = [("qoi_rel_err_clean", "QoI rel. error, noise-free"), ("qoi_rel_err_noisy", "QoI rel. error, 1% noise"),
               ("m_int_rel_err_clean", "time-integrated parameter error, noise-free"),
               ("m_int_rel_err_noisy", "time-integrated parameter error, 1% noise"), ("qvar", "qvar (expected)")]
    # (setup, mode, base, branch) -> {n: row}
    sweeps = defaultdict(dict)
    ends = defaultdict(dict)  # full-600 endpoints: velocity only (B0) and everything (B_full600_all)
    for r in rows:
        g = r["group"]
        if g == "B0":
            ends[r["setup"]][("B", 0)] = r
            continue
        if g == "B_full600_all":
            ends[r["setup"]][("B", 600)] = ends[r["setup"]][("A", 600)] = r
            continue
        mode, base = g.split("_", 1)
        n = int(r["n_v"]) if mode == "A" else int(r["n_p"])
        if (a.base and base != a.base) or (a.mode and mode != a.mode):
            continue
        sweeps[(r["setup"], mode, base, r["branch"])][n] = r
    for k, sw in sweeps.items():
        if k[2] == "full600":
            for (mode, n), r in ends[k[0]].items():
                if mode == k[1]:
                    sw.setdefault(n, r)
    out = []
    for key, title in metrics:
        out.append(f"\n## {title} (`{key}`)\n")
        for setup in sorted({k[0] for k in sweeps}):
            for mode in ("A", "B"):
                ks = sorted(k for k in sweeps if k[0] == setup and k[1] == mode)
                if not ks:
                    continue
                hdr = "n_v" if mode == "A" else "n_p"
                out.append(f"\n### {setup}, {'pressure everywhere, velocity at n_v base sensors' if mode == 'A' else 'velocity everywhere, pressure at n_p base sensors'}\n")
                ns = sorted({n for k in ks for n in sweeps[k]} & set(GRID))
                out.append(f"| base | rule | " + " | ".join(f"{hdr}={n}" for n in ns) + " | enough |")
                out.append("|---|---|" + "---|" * (len(ns) + 1))
                for k in ks:
                    sw = sweeps[k]
                    vals = {n: fnum(sw[n][key]) for n in sw}
                    nmax = max(vals)
                    ref = vals.get(nmax)
                    enough = ""
                    if ref is not None and nmax in (175, 600):  # full base reached
                        ok = [n for n in sorted(vals) if vals[n] is not None and vals[n] <= ref * (1 + a.tol)]
                        enough = str(ok[0]) if ok else ""
                    cells = [("" if vals.get(n) is None else f"{vals[n]:.4f}") for n in ns]
                    out.append(f"| {k[2]} | {k[3]} | " + " | ".join(cells) + f" | {enough} |")
    open(a.out, "w").write("\n".join(out) + "\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
