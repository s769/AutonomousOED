"""compare_alpha.py: set metrics and the end-to-end JSON on a tiny synthetic layout."""
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lagrangian"))
import compare_alpha as ca  # noqa: E402


def test_set_metrics():
    dist = np.abs(np.subtract.outer(np.arange(10.0), np.arange(10.0)))
    m = ca.set_metrics([0, 1, 2, 3], [0, 1, 5, 9], 4, dist)
    assert m["moved"] == 2 and abs(m["jaccard"] - 2 / 6) < 1e-12
    # a -> b nearest: 0,0,1,2 (mean 0.75); b -> a: 0,0,2,6 (mean 2); symmetric mean 1.375
    assert abs(m["dist_km"] - 1.375) < 1e-12
    assert ca.set_metrics([0, 1], [0, 1, 2], 3) is None
    assert ca.set_metrics([3, 1, 2], [1, 2, 3], 3)["moved"] == 0


def test_end_to_end(tmp_path):
    new, old, xn, xo = (tmp_path / d for d in ("new", "old", "xn", "xo"))
    for d in (new, old, xn, xo):
        d.mkdir()
    np.savetxt(new / "aqoi_lag_nt420_VP.txt", np.arange(175), fmt="%d")
    np.savetxt(old / "aqoi_lag_nt420_VP.txt", np.arange(5, 180), fmt="%d")
    vals = {"aqoi_lag_nt420_VP": {"175": 2.0}, "a1_aqoi_lag_nt420_VP": {"175": 1.6}, "aqoi_lag_nt420": {"175": 1.0},
            "uniform175": {"175": 0.5}}
    json.dump({"tag": "lag_nt420_VP", "objective": "aqoi", "values": vals}, open(xn / "xeval_lag_nt420_VP_aqoi.json", "w"))
    json.dump({"tag": "lag_nt420_VP", "objective": "aqoi", "values": {"aqoi_lag_nt420_VP": {"175": 1.7}}},
              open(xo / "xeval_lag_nt420_VP_aqoi.json", "w"))
    out = ca.main(["--new-dir", str(new), "--old-dir", str(old), "--xeval-new", str(xn), "--xeval-old", str(xo),
                   "--coords", str(tmp_path / "none.csv"), "--out", str(tmp_path / "o.json")])
    assert out["sets"]["aqoi_lag_nt420_VP"]["175"]["moved"] == 5
    row = out["expected"]["aqoi_lag_nt420_VP"]["aqoi"]
    assert abs(row["gain_vs_ref"]["175"] - 0.25) < 1e-12
    assert row["ref_at_old_alpha"]["175"] == 1.7 and row["uniform175"]["175"] == 0.5
    s = [r for r in out["summary"] if r["design"] == "aqoi_lag_nt420_VP"][0]
    assert s["moved_175"] == 5 and abs(s["own_gain_175"] - 0.25) < 1e-12
