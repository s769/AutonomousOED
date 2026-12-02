"""lagrangian/compare_designs.py on synthetic designs (CPU; lagr_common paths pointed at tmp files).

Pins: designs are compared on their first k rows in file (greedy) order, not sorted; the first column
of a two-column design file is the sensor id; baselines come from the uniform*.txt glob (uniform175 is
the owner's ad hoc 175-sensor set) and are not mistaken for configs; per-knob pairs differ in exactly that
knob; efficiency = value / value of the setup's own design.
"""
import json
import os
import runpy
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "lagrangian"))
import lagr_common as lc  # noqa: E402


@pytest.fixture()
def result(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    coords = tmp_path / "coords.csv"
    lon, lat = np.meshgrid(np.linspace(-127, -123, 12), np.linspace(40, 49, 50))
    np.savetxt(coords, np.column_stack([lon.ravel(), lat.ravel(), np.zeros(600)]), delimiter=",",
               header="lon,lat,z", comments="")
    dd = tmp_path / "designs"
    dd.mkdir()
    a = [5, 7, 9, 11, 13, 15]
    b = [7, 5, 9, 11, 200, 300]  # same first 4 as a (other order), differs beyond
    np.savetxt(dd / "doptimal_eul_nt420.txt", np.column_stack([a, np.arange(6)]), fmt="%d")  # two columns
    np.savetxt(dd / "doptimal_lag_nt420.txt", b, fmt="%d")  # differs from the first in pressure only
    np.savetxt(dd / "qoi_eul_nt420.txt", rng.choice(600, 6, replace=False), fmt="%d")  # goal differs
    np.savetxt(dd / "uniform175.txt", np.column_stack([[1, 2, 3, 4], [9, 9, 9, 9]]), fmt="%d")
    xd = tmp_path / "xeval"
    xd.mkdir()
    (xd / "xeval_eul_nt420_doptimal.json").write_text(json.dumps(
        {"tag": "eul_nt420", "objective": "doptimal",
         "values": {"doptimal_eul_nt420": {"4": 10.0}, "doptimal_lag_nt420": {"4": 8.0}, "uniform175": {"4": 5.0}}}))
    out = tmp_path / "cmp.json"
    monkeypatch.setattr(lc, "COORDS600", str(coords))
    monkeypatch.setattr(sys, "argv", ["compare_designs.py", "--designs-dir", str(dd), "--sizes", "4", "6",
                                      "--xeval-dir", str(xd), "--out", str(out)])
    runpy.run_path(os.path.join(ROOT, "lagrangian", "compare_designs.py"), run_name="__main__")
    return json.load(open(out))


def test_compare_designs(result):
    names = [c["name"] for c in result["configs"]]
    assert len(names) == 32 and "uniform175" not in names
    cfg = {c["name"]: c for c in result["configs"]}
    assert cfg["doptimal_eul_nt420"]["sensors"] == [5, 7, 9, 11, 13, 15]  # first column, file order
    assert result["baselines"] == {"uniform175": [1, 2, 3, 4]}
    i, j = names.index("doptimal_eul_nt420"), names.index("doptimal_lag_nt420")
    assert result["pairs"]["4"]["jaccard"][i][j] == 1.0 and result["pairs"]["4"]["dist_km"][i][j] == 0.0
    assert result["pairs"]["6"]["jaccard"][i][j] == pytest.approx(4 / 8)
    p = result["knobs"]["4"]["pressure"]
    assert p["n_pairs"] == 1 and {p["pairs"][0]["a"], p["pairs"][0]["b"]} == {"doptimal_eul_nt420", "doptimal_lag_nt420"}
    g = result["knobs"]["4"]["goal"]  # qoi = D, goal-oriented: one knob away from doptimal_eul only
    assert g["n_pairs"] == 1 and {g["pairs"][0]["a"], g["pairs"][0]["b"]} == {"doptimal_eul_nt420", "qoi_eul_nt420"}
    assert set(result["knobs"]["4"]) == {"goal", "pressure"}
    eff = result["efficiency"]["eul_nt420"]["doptimal"]
    assert eff["doptimal_eul_nt420"]["4"] == 1.0 and eff["doptimal_lag_nt420"]["4"] == 0.8
    assert eff["uniform175"]["4"] == 0.5
