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


def test_paired_velocity_schur_is_default(tmp_path):
    """Paired velocity runs select_velocity.py on the pressure-only files (no *_VP inputs)."""
    p = plan(tmp_path, criterion="D", goal_oriented=True, pressure="lagrangian", obs_window_steps=256,
             velocity={"paired": True}, budget=100)
    assert p["tag"] == "lag_nt256_VP" and p["input_tag"] == "lag_nt256" and p["paired_method"] == "schur"
    assert p["K"].endswith("K_lag_nt256_2d.h5") and p["B"].endswith("B_lag_nt256.h5") and p["block_rows"] == 256
    assert p["design"].endswith("designs/qoi_lag_nt256_VP.txt")
    b = p["commands"]["build"]
    assert b[b.index("--tag") + 1] == "lag_nt256" and "--paired" not in b
    sel = p["commands"]["select"]
    assert sel[0] == "select_velocity.py" == p["selector"] and sel[sel.index("--velocity") + 1] == "paired"
    assert "--lagrangian" in sel and "--h5_store_A_inv" not in sel
    assert sel[sel.index("--h5_store_B") + 1].endswith("B_lag_nt256.h5")
    assert sel[sel.index("--gamma_q") + 1].endswith("Kq_prior_4.h5")
    assert "--paired" in p["commands"]["evaluate"]
    # Eulerian full window: the rebuilt K and the stock B directly, nothing to build
    p = plan(tmp_path, criterion="D", goal_oriented=False, pressure="eulerian", velocity={"paired": True})
    assert p["tag"] == "eul_nt420_VP" and p["native_eulerian_inputs"] and p["commands"]["build"] is None
    assert p["K"].endswith("K_prior_4_2d_rebuilt.h5") and p["design"].endswith("designs/doptimal_eul_nt420_VP.txt")
    sel = p["commands"]["select"]
    assert sel[0] == "select_velocity.py" and "--lagrangian" not in sel and "--h5_store_B" not in sel
    p = plan(tmp_path, criterion="A", goal_oriented=True, pressure="eulerian", velocity={"paired": True}, budget=100)
    sel = p["commands"]["select"]
    assert sel[sel.index("--h5_store_B") + 1].endswith("GFqs_prior_4_2d.h5") and "--gamma_q" not in sel
    # one packed (k nt)^2 array for Kt and Lt: 175 paired sensors at 420 s fit a 40 GB GPU (measured
    # 27 GB for D, 32 GB goal-oriented); 250 do not
    assert p["constraint"] == "gpu" and "--kt_host" not in sel
    q = plan(tmp_path, criterion="D", goal_oriented=True, velocity={"paired": True}, budget=175)
    assert q["constraint"] == "gpu" and 30 < q["gpu_peak_gb_estimate"] < 38
    assert plan(tmp_path, criterion="D", goal_oriented=True, velocity={"paired": True}, budget=250)["constraint"] \
        == "gpu&hbm80g"
    q = plan(tmp_path, criterion="D", goal_oriented=False, velocity={"paired": True, "kt_host": True})
    assert "--kt_host" in q["commands"]["select"] and q["kt_host"]
    with pytest.raises(R.ConfigError):
        plan(tmp_path, velocity={"paired": True, "kt_host": "maybe"})
    with pytest.raises(R.ConfigError):
        plan(tmp_path, velocity={"paired": True, "channels": 2})
    with pytest.raises(R.ConfigError):
        plan(tmp_path, velocity={"paired": True, "paired_method": "woodbury"})


def test_paired_velocity_blocks_reference(tmp_path):
    """velocity.paired_method: blocks keeps the naive 2*nt-row candidate blocks with select_sensors.py."""
    v = {"paired": True, "paired_method": "blocks"}
    p = plan(tmp_path, criterion="D", goal_oriented=True, pressure="eulerian", velocity=dict(v), budget=80)
    assert p["tag"] == "eul_nt420_VP" and not p["native_eulerian_inputs"] and p["block_rows"] == 840
    assert p["K"].endswith("K_eul_nt420_VP_2d.h5") and p["B"].endswith("B_eul_nt420_VP.h5")
    b = p["commands"]["build"]
    assert "--paired" in b and "--eulerian" in b and "--vel-set" not in b
    assert p["commands"]["select"][0] == "select_sensors.py" and "--h5_store_A_inv" in p["commands"]["select"]
    assert "--paired" in p["commands"]["evaluate"]
    assert p["design"].endswith("designs/qoi_eul_nt420_VP.txt")
    # the factor is 4x a pressure-only one: 80 paired sensors at 420 s need 80 GB GPUs
    assert p["constraint"] == "gpu&hbm80g"
    assert plan(tmp_path, criterion="D", goal_oriented=True, velocity=dict(v), obs_window_steps=256,
                budget=80)["constraint"] == "gpu"
    with pytest.raises(R.ConfigError):  # no paired M file
        plan(tmp_path, criterion="A", goal_oriented=False, velocity=dict(v))


def test_standard_a_is_exact(tmp_path):
    """criterion A, goal_oriented false: select_velocity.py --objective aoptimal on M = G G^* (no W file)."""
    p = plan(tmp_path, existing=("M_eul_nt420_2d.h5",), criterion="A", goal_oriented=False)
    assert p["objective"] == "aoptimal" and p["M"].endswith("M_eul_nt420_2d.h5")  # the primary M file
    assert p["commands"]["build"] is None and p["commands"]["build_m"] is None and not p["notes"]
    sel = p["commands"]["select"]
    assert sel[0] == "select_velocity.py" and sel[sel.index("--velocity") + 1] == "none"
    assert sel[sel.index("--h5_store_M") + 1] == p["M"] and "--h5_store_G" not in sel
    # standard A keeps single-precision storage (fp64 arithmetic inside select_velocity.py); pressure
    # only it is one packed array: 175 x 420 fits a 40 GB GPU
    assert sel[sel.index("--precision") + 1] == "single" == p["precision"]
    assert p["constraint"] == "gpu" and not p["kt_host"]
    q = plan(tmp_path, criterion="A", goal_oriented=False, precision_standard_a="double")
    assert q["commands"]["select"][q["commands"]["select"].index("--precision") + 1] == "double"
    assert q["constraint"] == "gpu&hbm80g"
    # paired standard A has a second array for Mt: Kt moves to host memory when that keeps 40 GB GPUs
    pv = dict(existing=("M_eul_nt420_2d.h5",), criterion="A", goal_oriented=False, velocity={"paired": True})
    q = plan(tmp_path, budget=100, **pv)
    assert q["constraint"] == "gpu" and not q["kt_host"] and "--kt_host" not in q["commands"]["select"]
    q = plan(tmp_path, budget=175, **pv)
    assert q["constraint"] == "gpu" and q["kt_host"] and "--kt_host" in q["commands"]["select"]
    q = plan(tmp_path, budget=175, **{**pv, "velocity": {"paired": True, "kt_host": False}})
    assert q["constraint"] == "gpu&hbm80g" and 45 < q["gpu_peak_gb_estimate"] < 60
    assert "--no-w" in p["commands"]["evaluate"] and "--n-control" not in p["commands"]["evaluate"]
    # the primary file is built by build_gram.py, not by the driver
    p = plan(tmp_path, criterion="A", goal_oriented=False)
    assert p["commands"]["build_m"] is None and "build_gram.py" in p["notes"][0]
    # other windows / Lagrangian pressure are derived from it
    p = plan(tmp_path, existing=("K_lag_nt256_2d.h5", "M_eul_nt420_2d.h5"), criterion="A", goal_oriented=False,
             pressure="lagrangian", obs_window_steps=256, velocity={"paired": True})
    assert p["M"].endswith("M_lag_nt256_2d.h5") and p["commands"]["build"] is None
    bm = p["commands"]["build_m"]
    assert bm[1] == "build_m_inputs.py" and "--lagrangian" in bm and bm[bm.index("--nt-obs") + 1] == "256"
    assert bm[bm.index("--out") + 1] == p["M"] and bm[bm.index("--src") + 1].endswith("M_eul_nt420_2d.h5")
    sel = p["commands"]["select"]
    assert sel[sel.index("--velocity") + 1] == "paired" and "--lagrangian" in sel
    assert p["design"].endswith("designs/aoptimal_lag_nt256_VP.txt")
    assert "build_m_inputs.py" in R.stage_body(p, "build")
    p = plan(tmp_path, existing=("K_lag_nt256_2d.h5", "M_lag_nt256_2d.h5"), criterion="A", goal_oriented=False,
             pressure="lagrangian", obs_window_steps=256)
    assert p["commands"]["build_m"] is None and R.stage_body(p, "build") is None
    assert "--lagrangian" not in p["commands"]["select"]  # only the velocity cross terms need it
    p = plan(tmp_path, criterion="A", goal_oriented=False, paths={"m": "/x/M_custom.h5"})
    assert p["M"] == "/x/M_custom.h5"
    with pytest.raises(R.ConfigError):  # M is not Schur-conditioned on a fixed velocity set
        plan(tmp_path, criterion="A", goal_oriented=False, pressure="lagrangian", velocity={"channels": 3})
    with pytest.raises(R.ConfigError):  # the control-point quadrature keys are gone
        plan(tmp_path, criterion="A", goal_oriented=False, standard_a={"n_control": 64, "tau_stride": 8})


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
    p = plan(tmp_path, criterion="D", goal_oriented=True, pressure="lagrangian", obs_window_steps=256,
             velocity={"paired": True})
    s = R.sbatch_script(p, "select")
    assert "select_wrapper.sh select_velocity.py" in s and "--velocity paired" in s and "--restart_from" in s


def test_velocity_noise_ratio(tmp_path):
    base = dict(criterion="A", goal_oriented=True, pressure="lagrangian")
    p1 = plan(tmp_path, velocity={"paired": True}, **base)
    assert p1["velocity_noise_ratio"] == 1.0 and "--vel_noise_ratio" not in p1["commands"]["select"]
    assert p1["design"].endswith("/designs/aqoi_lag_nt420_VP.txt")
    p = plan(tmp_path, velocity={"paired": True, "noise_ratio": 0.0154}, paths={"designs": "/x/d"}, **base)
    sel, ev = p["commands"]["select"], p["commands"]["evaluate"]
    assert sel[sel.index("--vel_noise_ratio") + 1] == "0.0154"
    assert ev[ev.index("--vel-noise-ratio") + 1] == "0.0154"
    assert p["design"] == "/x/d/aqoi_lag_nt420_VP_vnr0.0154.txt" and p["velocity_noise_ratio"] == 0.0154
    assert p["K"] == p1["K"] and p["B"] == p1["B"]  # same pressure-only inputs
    for bad in ({"paired": True, "noise_ratio": 0}, {"paired": True, "noise_ratio": "x"},
                {"paired": False, "noise_ratio": 2.0}, {"paired": True, "paired_method": "blocks", "noise_ratio": 2.0}):
        with pytest.raises(R.ConfigError):
            plan(tmp_path, velocity=bad, **base)
