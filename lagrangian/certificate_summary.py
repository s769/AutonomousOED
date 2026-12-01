#!/usr/bin/env python
"""Collect the certificate runs into one table.

Reads <cert-dir>/runs/<design>.json (certify_designs.py), <cert-dir>/oracle/oracle_<tag>.json
(certify_oracle.py) and the cross-evaluated objective values (matrix32_compare.json, for uniform175),
and writes <cert-dir>/certificates.csv with, per design: f(S) and every bound on the optimum of
(objective, setup), the best rigorous one, the certified ratio f(S) / best bound, the ratio of the uniform
baseline, and the heuristic submodular-style number for the non-submodular objectives.

Bounds on OPT_k(objective, setup) are pooled over all runs of that pair (a bound on the optimum does not
depend on which design it was computed from).  Rigorous: D submodular bound (doptimal), Frank-Wolfe bounds
(all), prior saturation (aqoi), QoI oracle (qoi: submodular on g_D; aqoi: Frank-Wolfe on g_A), data
processing (qoi <= D bound of the setup).  Heuristic: f(S) + top-k marginals for qoi / aqoi / aoptimal.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import certificates as cert  # noqa: E402

OBJS = ["doptimal", "qoi", "aqoi", "aoptimal"]
TAGS = [f"{p}_nt{nt}{v}" for p in ("eul", "lag") for nt in (420, 256) for v in ("", "_VP")]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cert-dir", required=True)
    ap.add_argument("--compare", required=True, help="matrix32_compare.json (xeval[tag][objective][design][k])")
    ap.add_argument("--budget", type=int, default=175)
    ap.add_argument("--viol-rtol", type=float, default=1e-4,
                    help="relative increase of a gain counted as a diminishing-returns violation (fp32 noise ~1e-6)")
    args = ap.parse_args()
    xeval = json.load(open(args.compare))["xeval"]
    kk = str(args.budget)
    runs, oracle = {}, {}
    for o in OBJS:
        for t in TAGS:
            p = f"{args.cert_dir}/runs/{o}_{t}.json"
            if os.path.exists(p):
                runs[(o, t)] = json.load(open(p))
    for t in TAGS:
        p = f"{args.cert_dir}/oracle/oracle_{t}.json"
        if os.path.exists(p):
            oracle[t] = json.load(open(p))

    def best_marg(o, t):
        r = runs.get((o, t))
        return r["U_marg_best"] if r else None

    out = []
    for t in TAGS:
        for o in OBJS:
            r = runs.get((o, t))
            f = xeval.get(t, {}).get(o, {}).get(f"{o}_{t}", {}).get(kk)
            if r is not None:
                f = r["f_final"]
            bounds = {}
            if r is not None:
                fw = [c["FW_unsel"] for c in r["checkpoints"]]
                fw_full = [c["FW_full"] for c in r["checkpoints"] if c.get("FW_full") is not None]
                bounds["FW_unsel"] = min(fw)
                if fw_full:
                    bounds["FW_full"] = min(fw_full)
                if o == "doptimal":
                    bounds["submodular"] = r["U_marg_best"]
            orc = oracle.get(t, {})
            if o == "aqoi":
                if "trace_Gq_over_s" in orc:
                    bounds["prior_saturation"] = orc["trace_Gq_over_s"]
                if "goalA_fw" in orc:
                    bounds["oracle_FW"] = orc["goalA_fw"]["best_bound"]
            if o == "qoi":
                if "goalD_greedy" in orc:
                    bounds["oracle_submodular"] = orc["goalD_greedy"]["U_best"]
                if "goalD_fw" in orc:
                    bounds["oracle_FW"] = orc["goalD_fw"]["best_bound"]
                ud = best_marg("doptimal", t)
                if ud is not None:
                    bounds["data_processing_D"] = ud
            viol = None
            npz = f"{args.cert_dir}/runs/{o}_{t}.npz"
            if os.path.exists(npz):
                viol = cert.submodularity_violations(np.load(npz)["gains"], rtol=args.viol_rtol)
            heur = r["U_marg_best"] if (r is not None and o != "doptimal") else None
            best_name, best = (min(bounds.items(), key=lambda kv: kv[1]) if bounds else (None, None))
            fu = xeval.get(t, {}).get(o, {}).get("uniform175", {}).get(kk)
            row = dict(design=f"{o}_{t}", objective=o, tag=t, f_S=f,
                       U_submodular_D=bounds.get("submodular"), FW_unsel=bounds.get("FW_unsel"),
                       FW_full=bounds.get("FW_full"), prior_saturation=bounds.get("prior_saturation"),
                       oracle_submodular=bounds.get("oracle_submodular"), oracle_FW=bounds.get("oracle_FW"),
                       data_processing_D=bounds.get("data_processing_D"),
                       best_rigorous_bound=best, best_bound_kind=best_name,
                       certified_ratio=(f / best) if (f is not None and best) else None,
                       f_uniform175=fu, uniform_ratio=(fu / best) if (fu is not None and best) else None,
                       heuristic_U_marg=heur,
                       heuristic_ratio=(f / heur) if (heur and f is not None) else None,
                       flag="rigorous" if best is not None else "none",
                       marg_bound_status="rigorous (submodular)" if o == "doptimal" else "heuristic (not submodular)",
                       submodularity_violations=(f"{viol['violations']}/{viol['pairs']}" if viol else None),
                       max_violation_ratio=(viol["max_ratio"] if viol else None))
            out.append(row)
    path = f"{args.cert_dir}/certificates.csv"
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    print(f"wrote {path}")
    for row in out:
        cr = row["certified_ratio"]
        ur = row["uniform_ratio"]
        print(f"{row['design']:24s} f={row['f_S'] if row['f_S'] is None else format(row['f_S'], '.6g'):>12} "
              f"best={row['best_rigorous_bound'] and format(row['best_rigorous_bound'], '.6g')} "
              f"({row['best_bound_kind']}) ratio={cr and format(cr, '.4f')} uniform={ur and format(ur, '.4f')} "
              f"heur={row['heuristic_ratio'] and format(row['heuristic_ratio'], '.4f')}")


if __name__ == "__main__":
    main()
