"""The committed configs (configs/*.yaml, configs/matrix32/*.yaml) against oed_run.resolve and the naming
convention the downstream tools parse (AutonomousInversion run_design_inversion.sh, cross_eval_gpu.py,
certify_designs.py): design file <objective>_<eul|lag>_nt<nt>[_V<k>][_VP][_vnr<alpha>].txt.
Also: configs/make_matrix32.py regenerates the committed matrix32/ files byte for byte.
Needs PyYAML (module load python); skipped otherwise.
"""
import glob
import os
import re
import shutil
import subprocess
import sys

import pytest

yaml = pytest.importorskip("yaml")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import oed_run as R  # noqa: E402

CONFIGS = sorted(glob.glob(f"{ROOT}/configs/*.yaml") + glob.glob(f"{ROOT}/configs/matrix32/*.yaml"))
NAME = re.compile(r"(doptimal|qoi|aqoi|aoptimal)_(eul|lag)_nt(\d+)(_V\d+)?(_VP)?(_vnr[0-9.e+-]+)?")
OBJ = {("D", False): "doptimal", ("D", True): "qoi", ("A", True): "aqoi", ("A", False): "aoptimal"}


def resolved(path, tmp_path):
    cfg = R.load_config(path)
    order = tmp_path / "order.txt"
    order.write_text(" ".join(str(i) for i in range(100, 160)))
    cfg.setdefault("velocity", {}).setdefault("order_file", str(order))
    cfg.setdefault("paths", {})["out"] = str(tmp_path)
    return cfg, R.resolve(cfg, exists=lambda p: True)


def test_there_are_32_matrix_configs():
    assert len(glob.glob(f"{ROOT}/configs/matrix32/*.yaml")) == 32


@pytest.mark.parametrize("path", CONFIGS, ids=[os.path.relpath(p, ROOT) for p in CONFIGS])
def test_config_resolves_to_a_parseable_design_name(path, tmp_path):
    cfg, p = resolved(path, tmp_path)
    stem = os.path.basename(p["design"])[:-len(".txt")]
    m = NAME.fullmatch(stem)
    assert m, stem
    crit = str(cfg["criterion"]).upper()
    assert m.group(1) == p["objective"] == OBJ[(crit, bool(cfg.get("goal_oriented", False)))]
    assert m.group(2) == ("eul" if cfg["pressure"] == "eulerian" else "lag")
    assert int(m.group(3)) == p["nt_obs"] == int(cfg.get("obs_window_steps") or 420)
    assert bool(m.group(5)) == bool(cfg.get("velocity", {}).get("paired", False))
    if "matrix32" in path:  # the knob study: exactly the AutInv runner's <objective>_<eul|lag>_nt<420|256>[_VP]
        assert re.fullmatch(r"[a-z]+_(eul|lag)_nt(420|256)(_VP)?", stem), stem
        assert p["budget"] == 175 and float(cfg["r_sq"]) == 1.0e4
        knobs = os.path.basename(path)[:-5].split("_")  # e.g. D_goal_lag_nt256_VP
        assert knobs[0] == crit and (knobs[1] == "goal") == bool(cfg["goal_oriented"])
        assert knobs[2] == m.group(2) and knobs[3] == f"nt{m.group(3)}" and (knobs[4] == "VP") == bool(m.group(5))


def test_make_matrix32_reproduces_committed_files(tmp_path):
    shutil.copy(f"{ROOT}/configs/make_matrix32.py", tmp_path)
    (tmp_path / "matrix32").mkdir()
    subprocess.run([sys.executable, str(tmp_path / "make_matrix32.py")], check=True, capture_output=True)
    made = sorted(os.listdir(tmp_path / "matrix32"))
    assert made == sorted(os.listdir(f"{ROOT}/configs/matrix32"))
    for f in made:
        assert (tmp_path / "matrix32" / f).read_text() == open(f"{ROOT}/configs/matrix32/{f}").read(), f
