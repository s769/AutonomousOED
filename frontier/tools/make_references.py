#!/usr/bin/env python
"""Collect the reference values that frontier/00_validate.sbatch must reproduce (run on Perlmutter).

    python frontier/tools/make_references.py --out /pscratch/sd/s/srvenkat/frontier_transfer/validation_reference.json

The values are unpublished results: the JSON goes to the transfer directory (and from there to Frontier),
never into this repository.  Sources (all under lagr_oed/, transferred in phase 1):

  eval_sets (fp64 block-pivoted Cholesky on the flat AutInv operators):
    sweeps/error_vs_k.csv            k = 175 rows of aqoi_lag_nt256 and qoi_eul_nt420 (pressure only, any alpha)
                                     and aqoi_eul_nt256_VP (velocity at every sensor, alpha = 0.0154)
    mixed_obs/mixed_obs_results.csv  eul_nt256/A_aqoi_eul_nt256_VP/first/k350 = the same VP design at alpha = 1
  cross_eval_gpu (select_velocity.GreedyState on the 2-D files, fp32 storage / fp64 arithmetic):
    xeval/xeval_<tag>_<obj>.json            alpha = 1 (designs/)
    alpha0154/xeval/xeval_<tag>_<obj>.json  alpha = 0.0154 (alpha0154/designs/, the designs selected at 0.0154)
"""
import argparse
import csv
import json
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import aoed_paths  # noqa: E402

KEYS = ("doptimal", "aqoi", "qoi", "qerr_noisy", "qerr_clean")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--lagr-oed", default=aoed_paths.OUT)
    a = ap.parse_args()
    O = a.lagr_oed
    ref = {"note": "Perlmutter reference values for frontier/00_validate.sbatch (unpublished; keep out of the repo)",
           "source_root": O, "eval_sets": [], "xeval": [],
           "tolerance": {"eval_sets_expected_rel": 1e-7, "eval_sets_qerr_abs": 1e-7, "xeval_rel": 1e-5}}
    rows = list(csv.DictReader(open(f"{O}/sweeps/error_vs_k.csv")))

    def evk(tag, obj):
        r = [x for x in rows if x["tag"] == tag and x["objective"] == obj and x["k"] == "175" and x["source"] == "design"]
        assert len(r) == 1, (tag, obj, len(r))
        return {k: float(r[0][k]) for k in KEYS}

    for tag, obj, alphas in (("lag_nt256", "aqoi", (1.0, 0.0154)), ("eul_nt420", "qoi", (1.0, 0.0154)),
                             ("eul_nt256_VP", "aqoi", (0.0154,))):
        for al in alphas:
            ref["eval_sets"].append({"design": f"{obj}_{tag}", "designs_dir": "designs", "tag": tag, "alpha": al, "k": 175,
                                     "values": evk(tag, obj), "source": "sweeps/error_vs_k.csv"})
    mo = [r for r in csv.DictReader(open(f"{O}/mixed_obs/mixed_obs_results.csv"))
          if r["config"] == "eul_nt256/A_aqoi_eul_nt256_VP/first/k350"]
    assert len(mo) == 1
    m = mo[0]
    ref["eval_sets"].append({"design": "aqoi_eul_nt256_VP", "designs_dir": "designs", "tag": "eul_nt256_VP", "alpha": 1.0,
                             "k": 175, "source": "mixed_obs/mixed_obs_results.csv eul_nt256/A_aqoi_eul_nt256_VP/first/k350",
                             "values": {"doptimal": float(m["D_logdetK"]), "aqoi": float(m["f_aqoi"]),
                                        "qoi": float(m["goalD"]), "qerr_noisy": float(m["qoi_rel_err_noisy"]),
                                        "qerr_clean": float(m["qoi_rel_err_clean"])}})
    for sub, designs_dir, al, tag, name in (("xeval", "designs", 1.0, "lag_nt256", "aqoi_lag_nt256"),
                                            ("xeval", "designs", 1.0, "eul_nt256_VP", "aqoi_eul_nt256_VP"),
                                            ("alpha0154/xeval", "alpha0154/designs", 0.0154, "eul_nt256_VP",
                                             "aqoi_eul_nt256_VP")):
        vals = {}
        for obj in ("doptimal", "aqoi"):
            js = json.load(open(f"{O}/{sub}/xeval_{tag}_{obj}.json"))
            if tag.endswith("_VP"):
                assert float(js.get("vel_noise_ratio", 1.0)) == al, (sub, tag, obj)
            vals[obj] = float(js["values"][name]["175"])
        ref["xeval"].append({"design": name, "designs_dir": designs_dir, "tag": tag, "alpha": al, "k": 175,
                             "values": vals, "source": f"{sub}/xeval_{tag}_<obj>.json"})
    json.dump(ref, open(a.out, "w"), indent=1)
    print(json.dumps(ref, indent=1))


if __name__ == "__main__":
    main()
