"""lagrangian/certificate_summary.py on a synthetic certificate directory (CPU, no torch needed).

Pins how the published certified ratio is formed: the best rigorous bound is the minimum over every
rigorous source found for (objective, setup) -- pooled D bounds from runs_extra/ and udescent*/, the
spread Frank-Wolfe bound, the oracle bounds, prior / full-600 saturation, data processing for goal D --
and the heuristic f(S) + top-k marginals of the non-submodular objectives is never used as a bound, even
when it is the smallest number.  Also the relaxation lower bound (max of relax_lower, spread f(w), f(S))
and the CSV schema (one row per objective x setup).
"""
import csv
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = "eul_nt420"


def dump(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f)


@pytest.fixture()
def table(tmp_path):
    c = str(tmp_path / "cert")
    dump(f"{c}/runs/doptimal_{T}.json", {"f_final": 10.0, "U_marg_best": 14.0,
                                         "checkpoints": [{"FW_unsel": 15.0, "FW_full": 16.0},
                                                         {"FW_unsel": 14.5, "FW_full": None}]})
    dump(f"{c}/runs/qoi_{T}.json", {"f_final": 3.0, "U_marg_best": 3.1, "checkpoints": [{"FW_unsel": 6.0}]})
    dump(f"{c}/runs/aqoi_{T}.json", {"f_final": 2.0, "U_marg_best": 2.05, "checkpoints": [{"FW_unsel": 9.0}]})
    dump(f"{c}/runs_extra/doptimal_{T}.json", {"U_marg_best": 13.5})
    dump(f"{c}/runs_extra/doptimal_{T}__other.json", {"U_marg_best": 13.8})
    dump(f"{c}/udescent_a/udescent_doptimal_{T}.json", {"U_best": 13.2})
    dump(f"{c}/oracle/oracle_{T}.json", {"trace_Gq_over_s": 4.0, "goalA_fw": {"best_bound": 5.0},
                                         "goalD_greedy": {"U_best": 7.0}, "goalD_fw": {"best_bound": 6.5},
                                         "s_lmax_Cii": 0.5})
    dump(f"{c}/full600/spread_{T}.json", {"qoi": {"f_w": 2.5, "FW_bound": 5.5}, "aqoi": {"f_w": 2.2, "FW_bound": 3.5}})
    dump(f"{c}/relax_lower/relax_lower_qoi_{T}.m200.json", {"f_w": 2.7})
    with open(f"{c}/full600_values.csv", "w") as f:
        f.write("objective,tag,f_V\ndoptimal,all600_eul_nt420,13.0\n")
    cmp_ = str(tmp_path / "compare.json")
    dump(cmp_, {"xeval": {T: {"doptimal": {"uniform175": {"175": 8.0}}, "aoptimal": {f"aoptimal_{T}": {"175": 1.5}}}}})
    subprocess.run([sys.executable, f"{ROOT}/lagrangian/certificate_summary.py", "--cert-dir", c, "--compare", cmp_],
                   check=True, capture_output=True)
    return {r["design"]: r for r in csv.DictReader(open(f"{c}/certificates.csv"))}


def num(x):
    return None if x == "" else float(x)


def test_schema_and_rows(table):
    assert len(table) == 32  # 4 objectives x 8 setups
    r = table[f"doptimal_{T}"]
    for key in ("design", "objective", "tag", "f_S", "best_rigorous_bound", "best_bound_kind", "certified_ratio",
                "f_uniform175", "uniform_ratio", "heuristic_U_marg", "heuristic_ratio", "relaxed_opt_lower_bound",
                "relaxation_status", "flag", "submodularity_violations"):
        assert key in r


def test_doptimal_pools_every_d_bound(table):
    r = table[f"doptimal_{T}"]
    assert num(r["U_submodular_D"]) == 13.2  # min over the run, runs_extra/* and udescent*/
    assert num(r["U_submodular_D_greedy_stride5"]) == 14.0
    assert num(r["FW_unsel"]) == 14.5 and num(r["FW_full"]) == 16.0
    assert r["best_bound_kind"] == "saturation_f600" and num(r["best_rigorous_bound"]) == 13.0
    assert num(r["certified_ratio"]) == pytest.approx(10 / 13)
    assert num(r["uniform_ratio"]) == pytest.approx(8 / 13)
    assert r["heuristic_U_marg"] == "" and r["flag"] == "rigorous"


def test_goal_objectives_never_use_the_heuristic(table):
    q = table[f"qoi_{T}"]
    assert num(q["heuristic_U_marg"]) == 3.1  # reported ...
    assert num(q["best_rigorous_bound"]) == 5.5 and q["best_bound_kind"] == "FW_spread"  # ... but not a bound
    assert num(q["data_processing_D"]) == 13.2 and num(q["oracle_submodular"]) == 7.0
    assert num(q["relaxed_opt_lower_bound"]) == 3.0  # max(relax_lower 2.7, spread f(w) 2.5, f(S) 3.0)
    assert num(q["submod_ratio_gamma_lb"]) == pytest.approx(1 / (0.5 * 1.5))
    a = table[f"aqoi_{T}"]
    assert num(a["best_rigorous_bound"]) == 3.5 and a["best_bound_kind"] == "FW_spread"
    assert num(a["prior_saturation"]) == 4.0 and num(a["oracle_FW"]) == 5.0
    assert num(a["certified_ratio"]) == pytest.approx(2 / 3.5)


def test_missing_runs_give_no_bound(table):
    a = table[f"aoptimal_{T}"]
    assert num(a["f_S"]) == 1.5  # from the cross-evaluation
    assert a["best_rigorous_bound"] == "" and a["flag"] == "none" and a["certified_ratio"] == ""
    assert table["doptimal_lag_nt256_VP"]["f_S"] == ""
