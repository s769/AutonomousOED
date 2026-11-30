"""Unit tests for the config resolution in oed_run.py (no GPU, no data files needed)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import oed_run as R


def plan(tmp_path, existing=(), **cfg):
    order = tmp_path / "order.txt"
    order.write_text(" ".join(str(i) for i in range(100, 120)))
    cfg.setdefault("velocity", {})
    cfg["velocity"].setdefault("order_file", str(order))
    cfg.setdefault("paths", {})["out"] = str(tmp_path)
    return R.resolve(cfg, exists=lambda p: os.path.basename(p) in existing)


@pytest.mark.parametrize("crit,goal,obj", [("D", False, "doptimal"), ("D", True, "qoi"), ("A", True, "aqoi")])
def test_objective_mapping(tmp_path, crit, goal, obj):
    p = plan(tmp_path, criterion=crit, goal_oriented=goal)
    assert p["objective"] == obj and f"--objective {obj}" in " ".join(p["commands"]["select"])


def test_native_eulerian_uses_rebuilt_k(tmp_path):
    p = plan(tmp_path, criterion="D", goal_oriented=True, pressure="eulerian")
    assert p["native_eulerian_inputs"] and p["commands"]["build"] is None
    assert p["K"].endswith("K_prior_4_2d_rebuilt.h5")
    sel = p["commands"]["select"]
    assert sel[sel.index("--h5_store_B") + 1].endswith("GFqs_prior_4_2d.h5")
    assert "--eulerian" in p["commands"]["evaluate"]


def test_corrupted_k_is_rejected(tmp_path):
    with pytest.raises(R.ConfigError):
        plan(tmp_path, paths={"k_eulerian_2d": "/x/K_prior_4_2d.h5"})


def test_lagrangian_forward_prediction_build(tmp_path):
    p = plan(tmp_path, criterion="D", goal_oriented=True, pressure="lagrangian", obs_window_steps=256)
    assert p["tag"] == "lag_nt256" and p["forward_prediction"]
    b = p["commands"]["build"]
    assert b[b.index("--nt-obs") + 1] == "256" and "--eulerian" not in b and "--vel-set" not in b
    assert p["design"].endswith("designs/qoi_lag_nt256.txt")
    assert p["A_inv"].endswith("Kq_inv_prior4_1e4_2d.h5")


def test_existing_inputs_skip_build(tmp_path):
    kw = dict(criterion="D", goal_oriented=True, pressure="lagrangian", obs_window_steps=256)
    p = plan(tmp_path, existing=("K_lag_nt256_2d.h5", "B_lag_nt256.h5"), **kw)
    assert p["commands"]["build"] is None
    p = plan(tmp_path, existing=("K_lag_nt256_2d.h5",), **kw)
    assert "--skip-k" in p["commands"]["build"] and "--skip-b" not in p["commands"]["build"]
    # standard D-optimal needs only K
    p = plan(tmp_path, existing=("K_lag_nt256_2d.h5",), pressure="lagrangian", obs_window_steps=256)
    assert p["commands"]["build"] is None
    p = plan(tmp_path, pressure="lagrangian", obs_window_steps=256)
    assert "--skip-b" in p["commands"]["build"] and "--skip-k" not in p["commands"]["build"]


def test_paired_velocity(tmp_path):
    p = plan(tmp_path, criterion="D", goal_oriented=True, pressure="eulerian", velocity={"paired": True}, budget=80)
    assert p["tag"] == "eul_nt420_VP" and not p["native_eulerian_inputs"] and p["block_rows"] == 840
    assert p["K"].endswith("K_eul_nt420_VP_2d.h5") and p["B"].endswith("B_eul_nt420_VP.h5")
    b = p["commands"]["build"]
    assert "--paired" in b and "--eulerian" in b and "--vel-set" not in b
    assert "--paired" in p["commands"]["evaluate"]
    assert p["design"].endswith("designs/qoi_eul_nt420_VP.txt")
    # the factor is 4x a pressure-only one: 80 paired sensors at 420 s need 80 GB GPUs
    assert p["constraint"] == "gpu&hbm80g"
    assert plan(tmp_path, criterion="D", goal_oriented=True, velocity={"paired": True}, obs_window_steps=256,
                budget=80)["constraint"] == "gpu"
    with pytest.raises(R.ConfigError):
        plan(tmp_path, velocity={"paired": True, "channels": 2})


def test_standard_a_builds_w(tmp_path):
    p = plan(tmp_path, criterion="A", goal_oriented=False)  # native Eulerian K, only W is built
    assert p["objective"] == "aoptimal" and p["W"].endswith("W_eul_nt420.h5")
    b = p["commands"]["build"]
    assert "--w" in b and "--skip-k" in b and "--skip-b" in b and "--eulerian" in b
    sel = p["commands"]["select"]
    assert sel[sel.index("--h5_store_G") + 1] == p["W"]
    p = plan(tmp_path, existing=("W_lag_nt256_VP.h5", "K_lag_nt256_VP_2d.h5"), criterion="A", goal_oriented=False,
             pressure="lagrangian", obs_window_steps=256, velocity={"paired": True})
    assert p["commands"]["build"] is None
    p = plan(tmp_path, criterion="A", goal_oriented=False, standard_a={"n_control": 64, "tau_stride": 8})
    assert p["W"].endswith("W_eul_nt420_c64s8.h5")
    with pytest.raises(R.ConfigError):  # W is not Schur-conditioned on a fixed velocity set
        plan(tmp_path, criterion="A", goal_oriented=False, pressure="lagrangian", velocity={"channels": 3})


def test_velocity_conditioning(tmp_path):
    p = plan(tmp_path, criterion="D", goal_oriented=True, pressure="lagrangian", obs_window_steps=256,
             velocity={"channels": 3, "condition_selection": True})
    assert p["velocity_channels"] == [100, 101, 102] and p["tag"] == "lag_nt256_V3"
    assert p["A_inv"].endswith("Ainv_lag_nt256_V3.h5")
    b = p["commands"]["build"]
    assert b[b.index("--vel-set") + 1:b.index("--vel-set") + 4] == ["100", "101", "102"]
    ev = p["commands"]["evaluate"]
    assert ev[ev.index("--vel-set") + 1:ev.index("--vel-set") + 4] == ["100", "101", "102"]


def test_velocity_only_at_evaluation(tmp_path):
    p = plan(tmp_path, pressure="lagrangian", velocity={"channels": 2, "condition_selection": False})
    assert p["tag"] == "lag_nt420" and not p["selection_conditioned_on_velocity"]
    assert "--vel-set" not in p["commands"]["build"] and "--vel-set" in p["commands"]["evaluate"]
    assert p["name"] == "doptimal_lag_nt420_evalV2"


def test_explicit_velocity_list_gets_stable_tag(tmp_path):
    a = plan(tmp_path, pressure="lagrangian", velocity={"channels": [5, 9]})
    b = plan(tmp_path, pressure="lagrangian", velocity={"channels": [5, 9]})
    c = plan(tmp_path, pressure="lagrangian", velocity={"channels": [9, 5]})
    assert a["tag"] == b["tag"] != c["tag"] and a["tag"].startswith("lag_nt420_Vx")


def test_errors(tmp_path):
    with pytest.raises(R.ConfigError):
        plan(tmp_path, criterion="E")
    with pytest.raises(R.ConfigError):
        plan(tmp_path, criterion="D", goal_oriented=True, r_sq=1e3)  # stock A_inv is for 1e4
    with pytest.raises(R.ConfigError):
        plan(tmp_path, velocity={"channels": 99})
    with pytest.raises(R.ConfigError):
        R.resolve({"not_a_key": 1})


def test_memory_estimate_picks_80gb_nodes(tmp_path):
    assert plan(tmp_path, criterion="D", goal_oriented=True, pressure="lagrangian")["constraint"] == "gpu&hbm80g"
    assert plan(tmp_path, criterion="D", goal_oriented=True, pressure="lagrangian", obs_window_steps=256)["constraint"] == "gpu"
    assert plan(tmp_path, criterion="D", goal_oriented=False, pressure="lagrangian")["constraint"] == "gpu"


def test_sbatch_scripts(tmp_path):
    p = plan(tmp_path, criterion="D", goal_oriented=True, pressure="lagrangian", obs_window_steps=256)
    s = R.sbatch_script(p, "select")
    assert "#SBATCH -A m5080_g" in s and "select_wrapper.sh select_sensors.py" in s and "--restart_from" in s
    assert "#SBATCH -C cpu" in R.sbatch_script(p, "build")
    assert "eval_design.py" in R.sbatch_script(p, "evaluate")
