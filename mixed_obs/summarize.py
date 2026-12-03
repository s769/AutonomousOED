#!/usr/bin/env python
"""Compact tables from mixed_obs_results.csv (collect.py): sweeps over n_v (A) / n_p (B) per setup,
base and subset rule, and the smallest subset size whose error is within a tolerance of the full base.

    python summarize.py RESULTS.csv --out summary.md [--metric qoi_rel_err_clean]

With a `precision` column (collect.py --manifest) the tables get a precision column and a last section puts
every fp64 re-selected base next to its stored (fp32-selected) counterpart.  Without it the output is unchanged.
"""
import argparse
import csv
import os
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
            ends[r["setup"]][("V", 600)] = r  # velocity at all 600, no pressure: end point of the V_ sweeps
            continue
        if g == "B_full600_all":
            ends[r["setup"]][("B", 600)] = ends[r["setup"]][("A", 600)] = r
            continue
        mode, base = g.split("_", 1)
        n = int(r["n_v"]) if mode in ("A", "V") else int(r["n_p"])
        if (a.base and base != a.base) or (a.mode and mode != a.mode):
            continue
        sweeps[(r["setup"], mode, base, r["branch"])][n] = r
    for k, sw in sweeps.items():
        if k[2] == "full600":
            for (mode, n), r in ends[k[0]].items():
                if mode == k[1]:
                    sw.setdefault(n, r)
    prec = "precision" in (rows[0] if rows else {})
    pinfo = {}  # base -> (precision, counterpart)
    if prec:
        for r in rows:
            if r["group"] not in ("B0", "B_full600_all"):
                pinfo[r["group"].split("_", 1)[1]] = (r["precision"], r["counterpart"])

    def table(out, key, ks, ns, hdr, with_prec):
        out.append(f"| base | {'precision | ' if with_prec else ''}rule | " + " | ".join(f"{hdr}={n}" for n in ns)
                   + " | enough |")
        out.append("|---|---|" + ("---|" if with_prec else "") + "---|" * (len(ns) + 1))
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
            pc = f"{pinfo.get(k[2], ('n/a', ''))[0]} | " if with_prec else ""
            out.append(f"| {k[2]} | {pc}{k[3]} | " + " | ".join(cells) + f" | {enough} |")

    out = []
    for key, title in metrics:
        out.append(f"\n## {title} (`{key}`)\n")
        for setup in sorted({k[0] for k in sweeps}):
            for mode in ("A", "B", "V"):
                ks = sorted(k for k in sweeps if k[0] == setup and k[1] == mode)
                if not ks:
                    continue
                hdr = "n_p" if mode == "B" else "n_v"
                title = {"A": "pressure everywhere, velocity at n_v base sensors",
                         "B": "velocity everywhere, pressure at n_p base sensors",
                         "V": "velocity only (no pressure), velocity at n_v sensors"}[mode]
                out.append(f"\n### {setup}, {title}\n")
                ns = sorted({n for k in ks for n in sweeps[k]} & set(GRID))
                table(out, key, ks, ns, hdr, prec)
    fp64 = sorted(b for b, (p, _) in pinfo.items() if p == "fp64")
    if fp64:
        out.append("\n# fp64 re-selected bases next to their stored (fp32-selected) counterparts\n")
        for key, title in metrics:
            out.append(f"\n## {title} (`{key}`)\n")
            for setup in sorted({k[0] for k in sweeps}):
                for mode in ("A", "B"):
                    hdr = "n_v" if mode == "A" else "n_p"
                    for b in fp64:
                        c = pinfo[b][1]
                        ks = sorted(k for k in sweeps if k[0] == setup and k[1] == mode and k[2] == c)
                        ks2 = sorted(k for k in sweeps if k[0] == setup and k[1] == mode and k[2] == b)
                        if not ks2:
                            continue
                        order = [x for br in sorted({k[3] for k in ks + ks2}) for x in
                                 [k for k in ks if k[3] == br] + [k for k in ks2 if k[3] == br]]
                        ns = sorted({n for k in order for n in sweeps[k]} & set(GRID))
                        out.append(f"\n### {setup}, mode {mode}: {b} / {c}\n")
                        table(out, key, order, ns, hdr, True)
    with open(a.out + ".tmp", "w") as fh:
        fh.write("\n".join(out) + "\n")
    os.replace(a.out + ".tmp", a.out)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
