"""mixed_obs/collect.py and mixed_obs/summarize.py on a synthetic runs tree (CPU, no data files).

Pins the conventions the tables depend on: channel c < 600 is pressure at candidate c, c >= 600 velocity at
candidate c - 600; n_p / n_v count the first k picks; the empty prefix (k = 0) gets no row; B0 (velocity at
all 600) counts 600 velocity channels; param-error keys are <setup>/<group>/<branch>/<k> with the group's
forced prefix under <setup>/<group>/forced/<k> (param_error.load_configs); summarize joins the full-600
endpoints (B0 at n_p = 0) onto the full600 sweeps and reports the smallest n within tolerance.
"""
import csv
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MO = os.path.join(ROOT, "mixed_obs")
N = 600


def step(k, ch, qn):
    return {"k": k, "channel": ch, "doptimal": 1.0 * k, "aqoi": 0.1 * k, "qoi": 0.2 * k, "qvar": 1 - 0.01 * k,
            "qerr_noisy": qn, "qerr_clean": qn / 2}


def write_runs(root):
    d = root / "runs" / "lag_nt420"
    d.mkdir(parents=True)
    a = {"setup": "lag_nt420", "group": "A_adhoc175", "branch": {"name": "gV_aqoi", "objective": "aqoi"},
         "n_forced": 2, "nt": 420, "pressure": "lag",
         "steps": [step(1, 0, .9), step(2, 1, .8), step(3, N + 5, .5), step(4, N + 7, .4)], "prefixes": [2, 3, 4]}
    b = {"setup": "lag_nt420", "group": "B_full600", "branch": {"name": "gP_doptimal", "objective": "doptimal"},
         "n_forced": 0, "nt": 420, "pressure": "lag",
         "steps": [step(1, 3, .30), step(2, 9, .21)], "prefixes": [0, 1, 2]}
    b0 = {"setup": "lag_nt420", "group": "B0", "branch": {"name": "all600V"}, "n_forced": 0, "nt": 420,
          "pressure": "none", "steps": [dict(step(N, None, .6), channel=None)], "prefixes": [N]}
    for name, js in (("A_adhoc175__gV_aqoi", a), ("B_full600__gP_doptimal", b), ("B0__all600V", b0)):
        (d / f"{name}.json").write_text(json.dumps(js))
    errs = {"lag_nt420/A_adhoc175/forced/2": {"m_int_rel_err_noisy": 0.7, "m_int_rel_err_clean": 0.6},
            "lag_nt420/A_adhoc175/gV_aqoi/3": {"m_int_rel_err_noisy": 0.5, "m_int_rel_err_clean": 0.4},
            "lag_nt420/B_full600/gP_doptimal/2": {"m_int_rel_err_noisy": 0.2, "m_int_rel_err_clean": 0.1}}
    (root / "errors.json").write_text(json.dumps({"meta": {}, "errors": errs}))


def test_collect_and_summarize(tmp_path):
    write_runs(tmp_path)
    out = tmp_path / "out"
    subprocess.run([sys.executable, f"{MO}/collect.py", "--runs", str(tmp_path / "runs"), "--errors",
                    str(tmp_path / "errors.json"), "--out", str(out)], check=True, capture_output=True)
    rows = {r["config"]: r for r in csv.DictReader(open(out / "mixed_obs_results.csv"))}
    assert sorted(rows) == sorted(["lag_nt420/A_adhoc175/gV_aqoi/k2", "lag_nt420/A_adhoc175/gV_aqoi/k3",
                                   "lag_nt420/A_adhoc175/gV_aqoi/k4", "lag_nt420/B_full600/gP_doptimal/k1",
                                   "lag_nt420/B_full600/gP_doptimal/k2", "lag_nt420/B0/all600V/k600"])
    np_nv = {c: (int(r["n_p"]), int(r["n_v"])) for c, r in rows.items()}
    assert np_nv["lag_nt420/A_adhoc175/gV_aqoi/k2"] == (2, 0)
    assert np_nv["lag_nt420/A_adhoc175/gV_aqoi/k4"] == (2, 2)
    assert np_nv["lag_nt420/B0/all600V/k600"] == (0, N)
    assert np_nv["lag_nt420/B_full600/gP_doptimal/k2"] == (2, 0)
    # error lookup: forced prefix shared, own key otherwise, missing -> empty
    assert rows["lag_nt420/A_adhoc175/gV_aqoi/k2"]["m_int_rel_err_noisy"] == "0.7"
    assert rows["lag_nt420/A_adhoc175/gV_aqoi/k3"]["m_int_rel_err_clean"] == "0.4"
    assert rows["lag_nt420/A_adhoc175/gV_aqoi/k4"]["m_int_rel_err_clean"] == ""
    assert rows["lag_nt420/A_adhoc175/gV_aqoi/k3"]["qoi_rel_err_noisy"] == "0.5"  # step k = 3, not index 3
    assert {r["mode"] for r in rows.values()} == {"A", "B", "B0"}  # B0 = velocity-only endpoint
    # design file: kind p|v and the candidate index in 0..599, in selection order
    lines = (out / "designs" / "lag_nt420__A_adhoc175__gV_aqoi.txt").read_text().splitlines()[1:]
    assert [ln.split()[:3] for ln in lines] == [["p", "0", "1"], ["p", "1", "2"], ["v", "5", "3"], ["v", "7", "4"]]
    assert len((out / "designs" / "lag_nt420__B0__all600V.txt").read_text().splitlines()) == 1  # header only
    cv = json.load(open(out / "curves_lag_nt420.json"))
    assert cv["A_adhoc175/gV_aqoi"]["n_forced"] == 2 and cv["A_adhoc175/gV_aqoi"]["steps"][-1]["n_v"] == 2

    md = tmp_path / "summary.md"
    subprocess.run([sys.executable, f"{MO}/summarize.py", str(out / "mixed_obs_results.csv"), "--out", str(md),
                    "--tol", "0.5"], check=True, capture_output=True)
    text = md.read_text()
    sec = text.split("## QoI rel. error, noise-free")[1].split("\n## ")[0]
    b_rows = [ln for ln in sec.splitlines() if ln.startswith("| full600 |")]
    assert len(b_rows) == 1
    hdr = [ln for ln in sec.splitlines() if ln.startswith("| base | rule | n_p=")][0]
    assert "n_p=0 |" in hdr  # B0 endpoint joined at n_p = 0
    cells = [c.strip() for c in b_rows[0].strip("|").split("|")]
    # n_p = 0 (B0, qerr_clean .3), 1 (.15), 2 (.105); no full-base endpoint (n = 600) -> 'enough' empty
    assert cells[2:5] == ["0.3000", "0.1500", "0.1050"] and cells[-1] == ""
