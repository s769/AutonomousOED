#!/usr/bin/env python
"""fp64 objective of given sensor orders at every prefix size (round 2, fp64 re-selection).

    srun -n R python frontier/tools/fp64_eval_orders.py --jobs JOBS.json --out-dir DIR

JOBS.json: a list of {"name", "objective", "velocity" ("none"|"paired"), "alpha", "lagrangian", "K", "B", "M",
"design" (file, sensor ids in column 1), "ks" ([k, ...])}.  Tasks take the jobs round-robin (SLURM_PROCID /
SLURM_NTASKS), one GPU each, and write DIR/<name>.json = {job, values: {k: f}} after every k (restartable: values
already there are not recomputed).

The evaluator is the retained state of select_velocity.py (GreedyState on an H5Problem without candidates, as in
lagrangian/cross_eval_gpu.py): the sensors are appended in order and the objective is read off at each k, here with
fp64 storage (torch.float64) on the files given, i.e. the same arithmetic as select_velocity.py --precision double.
Inputs other than the K / B / M files: Kq_prior_4.h5, a_tensor, gamma_red, aq_tensor, a2_tensor, gamma2_red (all
fp64), from the default locations of select_velocity.py.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import select_velocity as sv  # noqa: E402

S_PRIOR = 1e4


def dump_atomic(obj, path):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def evaluate(job, dev, out, log):
    import h5py

    obj, paired = job["objective"], job["velocity"] == "paired"
    goal, stda = obj in ("qoi", "aqoi"), obj in sv.STDA_WEIGHT
    S = [int(x) for x in np.loadtxt(job["design"], usecols=0, ndmin=1, comments="#")]
    res = json.load(open(out)) if os.path.exists(out) else {"job": job, "values": {}}
    todo = [k for k in sorted(set(int(k) for k in job["ks"])) if k <= len(S) and str(k) not in res["values"]]
    if not todo:
        return
    prob = sv.H5Problem(job["K"], S_PRIOR, 0, 0, dev, torch.float64, b_path=job.get("B"), m_path=job.get("M"),
                        need_b=goal, need_m=stda)
    state = None
    try:
        if stda:
            sv.check_m_weight(prob.dm.attrs, obj, job["M"], sv.PARAM_STEPS)
        if obj == "qoi":
            with h5py.File(sv.FILES + "/Kq_prior_4.h5", "r") as h:
                g = h["mat"][:]
            prob.Gq = torch.as_tensor(g.reshape(prob.nqt, prob.nqt), dtype=torch.float64, device=dev)
        if paired:
            vel = dict(a=sv._load_npz(sv.FILES + "/a_tensor_600_sensors.npz", "a_tensor"),
                       gamma=sv._load_npz(sv.OUT + "/gamma_red_600_sensors.npz", "gamma"),
                       lagrangian=bool(job["lagrangian"]), rho_g=sv.RHO_G, noise_ratio=float(job["alpha"]))
            if goal:
                vel["aq"] = sv._load_npz(sv.OUT + "/aq_tensor_600_sensors.npz", "aq_tensor")
            if stda:
                vel["a2"] = sv._load_npz(sv.OUT + "/a2_tensor_600_sensors.npz", "a2_tensor")
                vel["gamma2"] = sv._load_npz(sv.OUT + "/gamma2_red_600_sensors.npz", "gamma2")
            prob.set_velocity_tensors(**vel)
        state = sv.GreedyState(prob, obj, "paired" if paired else "none", torch.float64, capacity=max(todo),
                               kt_host=stda and paired, param_steps=sv.PARAM_STEPS)
        prob.Gq = None
        pos, t0 = 0, time.time()
        for k in todo:
            for c in S[pos:k]:
                state.append(c, refresh=False)
            pos = k
            state.refresh()
            res["values"][str(k)] = float(state.value)
            dump_atomic(res, out)
        log(f"{job['name']}: {len(todo)} values (k {todo[0]}..{todo[-1]}) in {time.time() - t0:.0f}s, "
            f"f({todo[-1]}) = {res['values'][str(todo[-1])]:.10e}")
    finally:
        state = None
        prob.close()
        if dev.type == "cuda":
            torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    rank, ntasks = int(os.environ.get("SLURM_PROCID", 0)), int(os.environ.get("SLURM_NTASKS", 1))
    torch.set_grad_enabled(False)
    if a.device:
        dev = torch.device(a.device)
    elif torch.cuda.is_available():
        dev = torch.device(f"cuda:{int(os.environ.get('SLURM_LOCALID', 0)) % torch.cuda.device_count()}")
    else:
        dev = torch.device("cpu")
    t00 = time.time()

    def log(*x):
        print(f"[r{rank} {time.time() - t00:7.1f}s]", *x, flush=True)

    os.makedirs(a.out_dir, exist_ok=True)
    jobs = json.load(open(a.jobs))
    for i, job in enumerate(jobs):
        if i % ntasks != rank:
            continue
        try:
            evaluate(job, dev, f"{a.out_dir}/{job['name']}.json", log)
        except torch.OutOfMemoryError:
            log(f"{job['name']}: out of GPU memory")
            torch.cuda.empty_cache()
    log("done")


if __name__ == "__main__":
    main()
