#!/usr/bin/env python
"""Config-driven entry point for Cascadia OED runs (one branch, one driver).

A single YAML/JSON config says what experiment to run:

    criterion:        D | A                      (D-optimal or A-optimal)
    goal_oriented:    true | false               (QoI-targeted, or standard parameter-space)
    pressure:         eulerian | lagrangian      (pressure observation type)
    obs_window_steps: null | N                   (N < 420: observe N steps, predict the full
                                                  420-step QoI window = forward prediction)
    velocity:
      paired:              true | false          (true: every sensor carries a velocity channel as
                                                  well as its pressure channel, in selection and in
                                                  evaluation; candidates become 2*nt-row blocks)
      channels:            0 | N | [positions]   (a FIXED set of velocity channels at sensor sites;
                                                  N = first N of order_file; positions index the
                                                  175-sensor list)
      condition_selection: true | false          (true: greedy pressure selection on the Schur
                                                  complement given the channels; false: channels
                                                  are only added when the design is evaluated)
    standard_a:       {n_control, tau_stride}    (criterion A, goal_oriented false: tr(Gamma_post)
                                                  by quadrature over n_control area-uniform control
                                                  nodes and every tau_stride-th parameter time)
    budget, r_sq, precision, slurm, paths        (see DEFAULTS)

The driver resolves the config into three stages and either prints the plan, writes/submits
Slurm scripts, or runs the commands in the current allocation:

    build     lagrangian/build_oed_inputs.py   K / B / A_inv / W files (skipped when they exist, and
                                               for the native Eulerian full-window case, which
                                               uses K_prior_4_2d_rebuilt.h5 directly)
    select    select_sensors.py                greedy selection (auto-resumes from its checkpoint)
    evaluate  lagrangian/eval_design.py        independent fp64 evaluation (+ uniform-175 baseline)

Usage:
    python oed_run.py configs/lag_goalD_nt256_V20.yaml                 # print the plan
    python oed_run.py CONFIG --emit                                    # also write sbatch scripts
    python oed_run.py CONFIG --submit [--stages build,select,evaluate] # submit, chained afterok
    python oed_run.py CONFIG --run select                              # run one stage right here
    python oed_run.py CONFIG --set budget=20 --set velocity.channels=10
"""
import argparse
import copy
import hashlib
import json
import os
import shlex
import subprocess
import sys

REPO = os.path.dirname(os.path.abspath(__file__))
FILES = "/pscratch/sd/s/skw/CDS_SHARED/mw-mesh-420s/files"
NT_FULL = 420
STAGES = ("build", "select", "evaluate")
OBJECTIVE = {("D", False): "doptimal", ("D", True): "qoi", ("A", True): "aqoi", ("A", False): "aoptimal"}

DEFAULTS = {
    "name": None,
    "criterion": "D",
    "goal_oriented": False,
    "pressure": "eulerian",
    "obs_window_steps": None,
    "velocity": {"paired": False, "channels": 0, "order_file": None, "condition_selection": True},
    "standard_a": {"n_control": 128, "tau_stride": 4},
    "budget": 175,
    "r_sq": 1.0e4,
    "precision": "single",
    "evaluate": {"uniform_baseline": True},
    "paths": {
        "files": FILES,
        "out": FILES + "/lagr_oed",
        # Correct Eulerian K for OED. K_prior_4_2d.h5 is corrupted and must not be used.
        "k_eulerian_2d": FILES + "/K_prior_4_2d_rebuilt.h5",
        "b_eulerian_2d": FILES + "/GFqs_prior_4_2d.h5",
        "a_inv": FILES + "/Kq_inv_prior4_1e4_2d.h5",  # (1e4 Gamma_q)^{-1}: valid for r_sq = 1e4 only
        "g": None,  # standard A-optimal W/G file; default <out>/W_<tag>.h5 built by the driver
        "conda_prefix": "/global/common/software/m4767/srvenkat/conda/envs/h5torch-mpi-cu13",
    },
    "slurm": {
        "account_gpu": "m5080_g", "account_cpu": "m5080",
        "qos": "premium", "constraint": None, "nodes": 8, "time": "02:00:00",
        # build / evaluate are CPU-only; cpu_constraint "gpu" runs them on a GPU node's CPUs
        # (64 cores, 256 GB) when the CPU allocation is short.
        "cpu_qos": "regular", "cpu_time": "01:30:00", "cpu_constraint": "cpu",
    },
}


class ConfigError(ValueError):
    pass


def load_config(path):
    with open(path) as f:
        text = f.read()
    if path.endswith((".yaml", ".yml")):
        import yaml
        return yaml.safe_load(text) or {}
    return json.loads(text)


def merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if k not in out:
            raise ConfigError(f"unknown config key: {k}")
        out[k] = merge(out[k], v) if isinstance(out[k], dict) and isinstance(v, dict) else v
    return out


def apply_overrides(cfg, sets):
    for item in sets or []:
        key, _, val = item.partition("=")
        try:
            val = json.loads(val)
        except json.JSONDecodeError:
            pass
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = val
    return cfg


def resolve(user_cfg, exists=os.path.exists):
    """Turn a config into a concrete plan (objective, files, commands). Pure apart from `exists`."""
    cfg = merge(DEFAULTS, user_cfg)
    P, S = cfg["paths"], cfg["slurm"]
    crit = str(cfg["criterion"]).upper()
    if crit not in ("A", "D"):
        raise ConfigError("criterion must be A or D")
    if cfg["pressure"] not in ("eulerian", "lagrangian"):
        raise ConfigError("pressure must be eulerian or lagrangian")
    if cfg["precision"] not in ("single", "double"):
        raise ConfigError("precision must be single or double")
    goal = bool(cfg["goal_oriented"])
    objective = OBJECTIVE[(crit, goal)]
    eul = cfg["pressure"] == "eulerian"
    nt = int(cfg["obs_window_steps"] or NT_FULL)
    if not 0 < nt <= NT_FULL:
        raise ConfigError(f"obs_window_steps must be in 1..{NT_FULL}")
    out = P["out"]

    # --- velocity channels ---------------------------------------------------------------
    vc = cfg["velocity"]
    order_file = vc["order_file"] or out + "/vel_set_goalA20.txt"
    ch = vc["channels"] or 0
    if isinstance(ch, int):
        if ch:
            order = [int(x) for x in open(order_file).read().split()]
            if ch > len(order):
                raise ConfigError(f"velocity.channels={ch} but {order_file} has only {len(order)} entries")
            vel, vtag = order[:ch], f"V{ch}"
        else:
            vel, vtag = [], ""
    else:
        vel = [int(x) for x in ch]
        if len(set(vel)) != len(vel):
            raise ConfigError("velocity.channels has duplicates")
        vtag = "Vx" + hashlib.sha1(" ".join(map(str, vel)).encode()).hexdigest()[:6]
    conditioned = bool(vel) and bool(vc["condition_selection"])
    paired = bool(vc["paired"])
    if paired and vel:
        raise ConfigError("velocity.paired and velocity.channels are mutually exclusive")
    block = nt * (2 if paired else 1)  # rows per candidate

    # --- input files ---------------------------------------------------------------------
    tag = f"{'eul' if eul else 'lag'}_nt{nt}" + (f"_{vtag}" if conditioned else "") + ("_VP" if paired else "")
    native = eul and nt == NT_FULL and not conditioned and not paired
    if native:
        K, B, Ainv = P["k_eulerian_2d"], P["b_eulerian_2d"], P["a_inv"]
    else:
        K, B = f"{out}/K_{tag}_2d.h5", f"{out}/B_{tag}.h5"
        Ainv = f"{out}/Ainv_{tag}.h5" if conditioned else P["a_inv"]
    sa = cfg["standard_a"]
    wtag = "" if (int(sa["n_control"]), int(sa["tau_stride"])) == (128, 4) else f"_c{int(sa['n_control'])}s{int(sa['tau_stride'])}"
    W = P["g"] or f"{out}/W_{tag}{wtag}.h5"
    if "K_prior_4_2d.h5" in os.path.basename(K):
        raise ConfigError("K_prior_4_2d.h5 is corrupted; use K_prior_4_2d_rebuilt.h5")
    if objective == "qoi" and not conditioned and float(cfg["r_sq"]) != 1.0e4:
        raise ConfigError("the stock A_inv file is (1e4 Gamma_q)^{-1}; goal-oriented D needs r_sq = 1e4 "
                          "(or a velocity-conditioned build, which writes its own A_inv)")
    if objective == "aoptimal" and conditioned:
        raise ConfigError("standard A-optimal with selection conditioned on a fixed velocity set is not "
                          "implemented; use velocity.paired or condition_selection: false")

    # K is always needed; B only by the goal-oriented objectives; W only by standard A.
    need_b = objective in ("qoi", "aqoi")
    have_k = native or exists(K)
    have_b = (not need_b) or native or (exists(B) and (not conditioned or exists(Ainv)))
    have_w = objective != "aoptimal" or bool(P["g"]) or exists(W)
    build = None
    if not (have_k and have_b and have_w):
        build = ["python", "build_oed_inputs.py", "--tag", tag, "--out-dir", out,
                 "--r-sq", repr(float(cfg["r_sq"])), "--dtype", "float32"]
        build += ["--eulerian"] if eul else []
        build += ["--nt-obs", str(nt)] if nt != NT_FULL else []
        build += (["--vel-set"] + [str(v) for v in vel]) if conditioned else []
        build += ["--paired"] if paired else []
        build += ["--skip-k"] if have_k else []
        build += ["--skip-b"] if have_b else []
        if not have_w:
            build += ["--w", "--n-control", str(int(sa["n_control"])), "--tau-stride", str(int(sa["tau_stride"]))]

    # --- selection -----------------------------------------------------------------------
    name = cfg["name"] or f"{objective}_{tag}" + (f"_eval{vtag}" if vel and not conditioned else "")
    design = f"{out}/designs/{objective}_{tag}.txt"
    select = ["select_sensors.py", K, str(int(cfg["budget"])), "--r_sq", repr(float(cfg["r_sq"])),
              "--precision", cfg["precision"], "--objective", objective,
              "--checkpoint_file", design, "--verbose"]
    if objective == "qoi":
        select += ["--h5_store_A_inv", Ainv, "--h5_store_B", B]
    elif objective == "aqoi":
        select += ["--h5_store_B", B]
    elif objective == "aoptimal":
        select += ["--h5_store_G", W]

    # GPU memory: retained Cholesky factor (budget*block)^2; row-factor objectives (goal-oriented
    # and A) peak near 5 GB + 2.5x the factor.
    factor_gb = (int(cfg["budget"]) * block) ** 2 * (4 if cfg["precision"] == "single" else 8) / 1e9
    peak_gb = 5 + 2.5 * factor_gb if objective != "doptimal" else 1 + 1.05 * factor_gb
    constraint = S["constraint"] or ("gpu&hbm80g" if peak_gb > 36 else "gpu")

    # --- evaluation ----------------------------------------------------------------------
    ev = ["python", "eval_design.py", "--scale", repr(float(cfg["r_sq"])), "--workers", "32",
          "--design", f"{name}={design}", "--out", f"{out}/eval_{name}.json"]
    ev += ["--eulerian"] if eul else []
    ev += ["--nt-obs", str(nt)] if nt != NT_FULL else []
    ev += (["--vel-set"] + [str(v) for v in vel]) if vel else []
    ev += ["--paired"] if paired else []
    ev += ["--n-control", str(int(sa["n_control"])), "--tau-stride", str(int(sa["tau_stride"]))]
    ev += ["--design", "uniform175=uniform175"] if cfg["evaluate"]["uniform_baseline"] else []

    return {
        "name": name, "tag": tag, "objective": objective, "criterion": crit, "goal_oriented": goal,
        "pressure": cfg["pressure"], "nt_obs": nt, "forward_prediction": nt < NT_FULL,
        "velocity_paired": paired, "velocity_channels": vel, "selection_conditioned_on_velocity": conditioned,
        "native_eulerian_inputs": native, "K": K, "B": B, "A_inv": Ainv, "W": W if objective == "aoptimal" else None,
        "block_rows": block, "budget": int(cfg["budget"]), "design": design,
        "eval_json": f"{out}/eval_{name}.json", "out": out,
        "gpu_factor_gb": round(factor_gb, 1), "gpu_peak_gb_estimate": round(peak_gb, 1),
        "constraint": constraint, "commands": {"build": build, "select": select, "evaluate": ev},
        "slurm": S, "conda_prefix": P["conda_prefix"],
    }


def q(cmd):
    return " ".join(shlex.quote(c) for c in cmd)


CPU_ENV = """module load python
export OMP_NUM_THREADS=120 OPENBLAS_NUM_THREADS=120 PYTHONUNBUFFERED=1 HDF5_USE_FILE_LOCKING=FALSE
cd {repo}/lagrangian
"""
GPU_ENV = """set +u
[ -f /etc/profile.d/modules.sh ] && . /etc/profile.d/modules.sh
module load PrgEnv-gnu cray-hdf5-parallel >/dev/null 2>&1 || true
set -u
export CONDA_PREFIX={conda}
export PATH=$CONDA_PREFIX/bin:$PATH PYTHONNOUSERSITE=1 HDF5_USE_FILE_LOCKING=FALSE PYTHONUNBUFFERED=1 PYTHONPATH={repo}
unset PYTHONUSERBASE || true
cd {repo}
mkdir -p {designs}
extra=()
[ -s {ckpt} ] && extra+=(--restart_from {ckpt})
NN=${{SLURM_NNODES:-{nodes}}}
"""


def design_rows(path):
    try:
        with open(path) as f:
            return sum(1 for line in f if line.strip())
    except OSError:
        return 0


def stage_body(plan, stage):
    """Shell lines that run one stage inside an allocation (None if the stage has nothing to do)."""
    cmd = plan["commands"][stage]
    if cmd is None:
        return None
    if stage == "select" and design_rows(plan["design"]) >= plan["budget"]:
        return None  # the checkpoint already holds a design of the requested size
    if stage == "select":
        env = GPU_ENV.format(conda=plan["conda_prefix"], repo=REPO, ckpt=shlex.quote(plan["design"]),
                             designs=shlex.quote(os.path.dirname(plan["design"])), nodes=plan["slurm"]["nodes"])
        return env + ("srun -u -N $NN --ntasks-per-node=4 -c 32 --gpus-per-task=1 --gpu-bind=none --export=ALL "
                      f"{REPO}/demo/select_wrapper.sh {q(cmd)} \"${{extra[@]}}\"\n")
    return CPU_ENV.format(repo=REPO) + f"srun -n 1 -c 128 --cpu-bind=none {q(cmd)} </dev/null\n"


def sbatch_script(plan, stage):
    body = stage_body(plan, stage)
    if body is None:
        return None
    S, log = plan["slurm"], f"{plan['out']}/logs/oed_{plan['name']}_{stage}_%j.out"
    if stage == "select":
        head = [f"-J {plan['name']}", f"-A {S['account_gpu']}", f"-q {S['qos']}", f"-C {plan['constraint']}",
                f"-N {S['nodes']}", "--ntasks-per-node=4", "-c 32", "--gpus-per-task=1", "--gpu-bind=none",
                f"-t {S['time']}", f"-o {log}"]
    else:
        head = [f"-J {stage}_{plan['name']}", f"-A {S['account_cpu']}", f"-q {S['cpu_qos']}",
                f"-C {S['cpu_constraint']}", "-N 1", f"-t {S['cpu_time']}", f"-o {log}"]
        head += ["--gpus=0"] if "gpu" in S["cpu_constraint"] else []
    return "#!/bin/bash\n" + "".join(f"#SBATCH {h}\n" for h in head) + "set -euo pipefail\n" + body


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config entry (dotted key)")
    ap.add_argument("--stages", default=",".join(STAGES))
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--emit", action="store_true", help="write sbatch scripts to <out>/jobs")
    g.add_argument("--submit", action="store_true", help="write and submit sbatch scripts (chained afterok)")
    g.add_argument("--run", metavar="STAGE", help="run one stage in the current shell/allocation")
    args = ap.parse_args(argv)
    plan = resolve(apply_overrides(load_config(args.config), args.set))
    stages = [s for s in args.stages.split(",") if s]
    if any(s not in STAGES for s in stages):
        ap.error(f"--stages must be drawn from {STAGES}")
    print(json.dumps({k: v for k, v in plan.items() if k not in ("slurm", "conda_prefix")}, indent=1))
    if args.run:
        body = stage_body(plan, args.run)
        if body is None:
            print(f"# stage {args.run}: nothing to do")
            return 0
        return subprocess.call(["bash", "-c", "set -euo pipefail\n" + body])
    if not (args.emit or args.submit):
        return 0
    os.makedirs(plan["out"] + "/jobs", exist_ok=True)
    os.makedirs(plan["out"] + "/logs", exist_ok=True)
    prev = None
    for stage in stages:
        text = sbatch_script(plan, stage)
        if text is None:
            print(f"# stage {stage}: outputs exist, nothing to do")
            continue
        path = f"{plan['out']}/jobs/oed_{plan['name']}_{stage}.sbatch"
        with open(path, "w") as f:
            f.write(text)
        print(f"# wrote {path}")
        if args.submit:
            # -A on the command line: an exported SBATCH_ACCOUNT would otherwise override the script.
            acct = plan["slurm"]["account_gpu" if stage == "select" else "account_cpu"]
            cmd = ["sbatch", "--parsable", "-A", acct] + ([f"--dependency=afterok:{prev}"] if prev else []) + [path]
            prev = subprocess.check_output(cmd, text=True).strip().split(";")[0]
            print(f"# submitted {stage}: job {prev}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ConfigError as e:
        sys.exit(f"config error: {e}")
