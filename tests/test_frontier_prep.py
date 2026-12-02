"""Frontier preparation: data-location overrides (aoed_paths.py) keep the Perlmutter defaults, the ROCm
device resolution, and the sweep-spec extensions (more bases, leave-one-out ranking of the ad hoc set)."""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "mixed_obs"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aoed_paths  # noqa: E402
import cuda_device  # noqa: E402
import sweep_specs as ss  # noqa: E402
from test_sweeps import designs_dir  # noqa: E402,F401  (fixture)

PM = "/pscratch/sd/s/skw/CDS_SHARED/mw-mesh-420s/files"


def test_paths_default_is_perlmutter():
    p = aoed_paths.resolve({})
    assert p == {"files": PM, "out": PM + "/lagr_oed", "cfs": "/global/cfs/cdirs/m5080/cascadia/mw-mesh-420s/files",
                 "mesh": "/global/homes/s/srvenkat/mesh_generation"}


def test_paths_data_root_and_overrides(tmp_path):
    r = "/lustre/orion/geo165/proj-shared/cascadia_oed"
    p = aoed_paths.resolve({"AOED_DATA_ROOT": r + "/"})
    assert p == {"files": r + "/files", "out": r + "/files/lagr_oed", "cfs": r + "/files", "mesh": r + "/mesh_generation"}
    p = aoed_paths.resolve({"AOED_DATA_ROOT": r, "AOED_OUT": "/x/out", "AOED_MESH": "/m"})
    assert p["out"] == "/x/out" and p["mesh"] == "/m" and p["files"] == r + "/files"
    p = aoed_paths.resolve({"AOED_FILES": "/f"})
    assert p["files"] == "/f" and p["out"] == "/f/lagr_oed" and p["cfs"] == "/f"
    cfg = tmp_path / "paths.json"
    cfg.write_text(json.dumps({"data_root": "/j", "mesh": "/jm"}))
    p = aoed_paths.resolve({"AOED_PATHS_FILE": str(cfg)})
    assert p["files"] == "/j/files" and p["mesh"] == "/jm"
    p = aoed_paths.resolve({"AOED_PATHS_FILE": str(cfg), "AOED_DATA_ROOT": "/e"})
    assert p["files"] == "/e/files" and p["mesh"] == "/jm"


def test_modules_use_the_resolved_paths():
    """With no override set (as in this test run) the module constants equal the Perlmutter paths."""
    if any(k.startswith("AOED_") and k not in ("AOED_IO_THREADS", "AOED_MAX_GAP") for k in os.environ):
        return  # a site override is active: nothing to compare against
    sys.path.insert(0, os.path.join(ROOT, "lagrangian"))
    import lagr_common as lc
    import select_velocity as sv
    import channel_ops as co

    assert lc.FILES == sv.FILES == co.FILES == PM
    assert lc.OUT == sv.OUT == co.OUT == PM + "/lagr_oed"
    assert lc.IDX600 == "/global/homes/s/srvenkat/mesh_generation/casc_600_sensors_param_idx.txt"
    assert co.MAIN == PM + "/acoustic-elastic-coupled-mw"


def test_rocm_single_visible_device(monkeypatch):
    for k in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "SLURM_STEP_GPUS", "SLURM_JOB_GPUS"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "5")
    monkeypatch.setenv("SLURM_STEP_GPUS", "0,1,2,3,4,5,6,7")
    assert cuda_device._candidate_device_ids(local_rank=5, device_count=1) == [0]
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "GPU-abc,GPU-def")  # UUIDs: fall back to the local rank
    assert cuda_device._candidate_device_ids(local_rank=1, device_count=2)[0] == 1
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES")
    monkeypatch.delenv("SLURM_STEP_GPUS")
    assert cuda_device._candidate_device_ids(local_rank=3, device_count=8)[0] == 3


def test_extended_specs_and_loo_ranking(designs_dir):  # noqa: F811
    draws = ss.loss_draws()
    ld = {d["name"]: d for d in ss.loss_designs("lag_nt256", designs_dir, draws, objs=("aqoi", "doptimal", "qoi"))}
    assert "l_lag_nt256_qoi_top" in ld and "l_lag_nt256_adhoc175_top" not in ld
    w = ss.window_designs("eul", designs_dir, ("aqoi", "doptimal", "qoi", "aoptimal"))
    assert len(w) == len(ss.WINDOWS) * 10 * 2
    S = ss.order("uniform175", designs_dir)
    loo = ss.loo_designs("lag_nt256_VP", designs_dir)
    assert len(loo) == 175 and all(len(d["seq"]) == 174 for d in loo)
    assert loo[0]["meta"]["removed"] == min(S) and min(S) not in loo[0]["seq"] and loo[0]["vcond"] == sorted(loo[0]["seq"])
    rng = np.random.default_rng(3)
    vals = rng.random(175)
    rows = [{"name": d["name"], "meta": d["meta"], "records": [{"aqoi": float(v)}]} for d, v in zip(loo, vals)]
    rank = ss.loo_ranking(rows, "lag_nt256_VP")
    assert rank[0] == loo[int(np.argmin(vals))]["meta"]["removed"] and sorted(rank) == sorted(S)
    ldr = {d["name"]: d for d in ss.loss_designs("lag_nt256_VP", designs_dir, draws, adhoc_rank=rank)}
    assert ldr["l_lag_nt256_VP_adhoc175_top_r5"]["seq"] == rank[5:]
    assert ldr["l_lag_nt256_VP_adhoc175_vfailtop_r10"]["vcond"] == sorted(rank[10:])
    # the random draws of the ad hoc base are unchanged by the ranking
    assert ldr["l_lag_nt256_VP_adhoc175_rand_r5_02"]["seq"] == \
        {d["name"]: d for d in ss.loss_designs("lag_nt256_VP", designs_dir, draws)}["l_lag_nt256_VP_adhoc175_rand_r5_02"]["seq"]
