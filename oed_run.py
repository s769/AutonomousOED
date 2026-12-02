#!/usr/bin/env python
"""Config-driven entry point for Cascadia OED runs (one branch, one driver).

A single YAML/JSON config says what experiment to run:

    criterion:        D | A                      (D-optimal or A-optimal)
    goal_oriented:    true | false               (QoI-targeted, or standard parameter-space)
    target:           parameter | displacement | history
                                                 (criterion A, goal_oriented false only: the
                                                  parameter-space quantity whose posterior trace is
                                                  minimised -- the space-time parameter (aoptimal),
                                                  the final seafloor displacement D^* m (adisp) or the
                                                  displacement history C m (ahist); M files
                                                  M_<tag>, M_disp_<tag>, M_hist_<tag>;
                                                  lagrangian/DISP_GOAL.md)
    pressure:         eulerian | lagrangian      (pressure observation type)
    obs_window_steps: null | N                   (N < 420: observe N steps, predict the full
                                                  420-step QoI window = forward prediction)
    velocity:
      paired:              true | false          (true: every sensor carries a velocity channel as
                                                  well as its pressure channel, in selection and in
                                                  evaluation)
      paired_method:       schur | blocks        (schur, default: select_velocity.py on the
                                                  pressure-only files, pressure-sized factors;
                                                  blocks: 2*nt-row candidate blocks in *_VP files
                                                  with select_sensors.py -- 4x the memory, kept as
                                                  a validation reference)
      kt_host:             auto | true | false   (paired schur runs: keep Kt in host memory; auto
                                                  turns it on for standard A when that makes the
                                                  run fit a smaller GPU class)
      channels:            0 | N | [positions]   (a FIXED set of velocity channels at sensor sites;
                                                  N = first N of order_file; positions index the
                                                  175-sensor list)
      condition_selection: true | false          (true: greedy pressure selection on the Schur
                                                  complement given the channels; false: channels
                                                  are only added when the design is evaluated)
      noise_ratio:         1.0 | alpha           (paired schur runs: velocity noise variance over
                                                  pressure noise variance in solver units, noise
                                                  covariance blockdiag(I, alpha I); != 1 appends
                                                  _vnr<alpha> to the design name)
    budget, r_sq, precision, slurm, paths        (see DEFAULTS)

Standard A-optimality (criterion A, goal_oriented false) is exact: tr(K^-1 M) with M = G G^* read
from <paths.out>/M_<tag>_2d.h5 (lagrangian/build_gram.py writes the primary M_eul_nt420_2d.h5,
build_m_inputs.py derives the other windows / Lagrangian pressure).  The earlier control-point
quadrature (W files) is not converged in the number of control nodes and is no longer used.

The driver resolves the config into three stages and either prints the plan, writes/submits
Slurm scripts, or runs the commands in the current allocation:

    build     lagrangian/build_oed_inputs.py   K / B / A_inv files (skipped when they exist, and
                                               for the native Eulerian full-window case, which
                                               uses K_prior_4_2d_rebuilt.h5 directly);
              lagrangian/build_m_inputs.py     M for standard A (from M_eul_nt420_2d.h5)
    select    select_sensors.py                greedy selection (auto-resumes from its checkpoint);
              select_velocity.py               paired velocity (schur) and standard A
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
sys.path.append(REPO)
import aoed_paths  # noqa: E402  (data locations; AOED_DATA_ROOT redirects them)

FILES = aoed_paths.FILES
NT_FULL = 420
STAGES = ("build", "select", "evaluate")
OBJECTIVE = {("D", False): "doptimal", ("D", True): "qoi", ("A", True): "aqoi", ("A", False): "aoptimal"}
# parameter-space A objectives by target, and the prefix of their M file (M = G W G^*)
TARGET_OBJECTIVE = {"parameter": "aoptimal", "displacement": "adisp", "history": "ahist"}
M_PREFIX = {"aoptimal": "M", "adisp": "M_disp", "ahist": "M_hist"}

DEFAULTS = {
    "name": None,
    "criterion": "D",
    "goal_oriented": False,
    "target": "parameter",
    "pressure": "eulerian",
    "obs_window_steps": None,
    "velocity": {"paired": False, "paired_method": "schur", "kt_host": "auto", "channels": 0, "order_file": None,
                 "condition_selection": True, "noise_ratio": 1.0},
    "budget": 175,
    "r_sq": 1.0e4,
    "precision": "single",
    # Standard A (tr K^-1 M): single-precision storage with fp64 arithmetic in the per-candidate solves
    # (select_velocity.py --stda_arith double, its default) reproduces the double-precision gains to
    # 1e-5 at 100 sensors, 420 s, Eulerian and Lagrangian, with and without velocity; "double" stores
    # everything in fp64 (2x the GPU memory).
    "precision_standard_a": "single",
    "evaluate": {"uniform_baseline": True},
    "paths": {
        "files": FILES,
        "out": aoed_paths.OUT,
        # Correct Eulerian K for OED. K_prior_4_2d.h5 is corrupted and must not be used.
        "k_eulerian_2d": FILES + "/K_prior_4_2d_rebuilt.h5",
        "b_eulerian_2d": FILES + "/GFqs_prior_4_2d.h5",
        "a_inv": FILES + "/Kq_inv_prior4_1e4_2d.h5",  # (1e4 Gamma_q)^{-1}: valid for r_sq = 1e4 only
        "m": None,  # standard A-optimal M = G G^* file; default <out>/M_<tag>_2d.h5
        "designs": None,  # design (checkpoint) directory; default <out>/designs
        "gamma_q": FILES + "/Kq_prior_4.h5",  # Gamma_q (flat), used by select_velocity.py for goal-oriented D
        "conda_prefix": os.environ.get("AOED_CONDA_PREFIX",
                                       "/global/common/software/m4767/srvenkat/conda/envs/h5torch-mpi-cu13"),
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
    if cfg["precision"] not in ("single", "double") or cfg["precision_standard_a"] not in ("single", "double"):
        raise ConfigError("precision must be single or double")
    goal = bool(cfg["goal_oriented"])
    objective = OBJECTIVE[(crit, goal)]
    if cfg["target"] not in TARGET_OBJECTIVE:
        raise ConfigError(f"target must be one of {sorted(TARGET_OBJECTIVE)}")
    if cfg["target"] != "parameter":
        if objective != "aoptimal":
            raise ConfigError("target displacement / history needs criterion A with goal_oriented false")
        objective = TARGET_OBJECTIVE[cfg["target"]]
    stda = objective in M_PREFIX  # tr(K^-1 M) objectives, select_velocity.py with an M file
    precision = cfg["precision_standard_a"] if stda else cfg["precision"]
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
    if vc["paired_method"] not in ("schur", "blocks"):
        raise ConfigError("velocity.paired_method must be schur or blocks")
    blocks = paired and vc["paired_method"] == "blocks"  # naive 2*nt-row candidate blocks (*_VP files)
    block = nt * (2 if blocks else 1)  # rows per candidate in the files and in the retained factor
    # select_velocity.py: paired velocity on the pressure-only files, and exact standard A
    use_sv = (paired and not blocks) or stda
    try:
        noise_ratio = float(vc["noise_ratio"])
    except (TypeError, ValueError):
        raise ConfigError("velocity.noise_ratio must be a positive number") from None
    if not noise_ratio > 0.0:
        raise ConfigError("velocity.noise_ratio must be a positive number")
    if noise_ratio != 1.0 and not (paired and not blocks):
        raise ConfigError("velocity.noise_ratio != 1 is implemented for velocity.paired with paired_method: schur only")
    if stda and blocks:
        raise ConfigError("standard A-optimal with paired velocity needs velocity.paired_method: schur "
                          "(there is no paired M file)")

    # --- input files ---------------------------------------------------------------------
    # tag names the design; in_tag the input files (the same, except that the schur method reads the
    # pressure-only files for a paired design)
    in_tag = f"{'eul' if eul else 'lag'}_nt{nt}" + (f"_{vtag}" if conditioned else "") + ("_VP" if blocks else "")
    tag = in_tag + ("_VP" if paired and not blocks else "") + (f"_vnr{noise_ratio:g}" if noise_ratio != 1.0 else "")
    native = eul and nt == NT_FULL and not conditioned and not blocks
    if native:
        K, B, Ainv = P["k_eulerian_2d"], P["b_eulerian_2d"], P["a_inv"]
    else:
        K, B = f"{out}/K_{in_tag}_2d.h5", f"{out}/B_{in_tag}.h5"
        Ainv = f"{out}/Ainv_{in_tag}.h5" if conditioned else P["a_inv"]
    M = P["m"] or f"{out}/{M_PREFIX.get(objective, 'M')}_{in_tag}_2d.h5"
    if "K_prior_4_2d.h5" in os.path.basename(K):
        raise ConfigError("K_prior_4_2d.h5 is corrupted; use K_prior_4_2d_rebuilt.h5")
    if objective == "qoi" and not conditioned and not use_sv and float(cfg["r_sq"]) != 1.0e4:
        raise ConfigError("the stock A_inv file is (1e4 Gamma_q)^{-1}; goal-oriented D needs r_sq = 1e4 "
                          "(or a velocity-conditioned build, which writes its own A_inv)")
    if stda and conditioned:
        raise ConfigError("standard A-optimal with selection conditioned on a fixed velocity set is not "
                          "implemented; use velocity.paired or condition_selection: false")

    # K is always needed; B only by the goal-oriented objectives; M only by standard A.
    need_b = objective in ("qoi", "aqoi")
    have_k = native or exists(K)
    have_b = (not need_b) or native or (exists(B) and (not conditioned or exists(Ainv)))
    build = None
    if not (have_k and have_b):
        build = ["python", "build_oed_inputs.py", "--tag", in_tag, "--out-dir", out,
                 "--r-sq", repr(float(cfg["r_sq"])), "--dtype", "float32"]
        build += ["--eulerian"] if eul else []
        build += ["--nt-obs", str(nt)] if nt != NT_FULL else []
        build += (["--vel-set"] + [str(v) for v in vel]) if conditioned else []
        build += ["--paired"] if blocks else []
        build += ["--skip-k"] if have_k else []
        build += ["--skip-b"] if have_b else []
    # M = G G^*: the primary Eulerian 420-step file comes from lagrangian/build_gram.py (a multi-GPU
    # job of its own); every other window / pressure type is derived from it on one CPU node.
    build_m, notes = None, []
    if stda and not exists(M):
        m_primary = f"{out}/M_eul_nt{NT_FULL}_2d.h5"
        if objective != "aoptimal":
            notes.append(f"{M} is missing: build it with lagrangian/build_m_weighted.py (create, then run on "
                         f"several nodes) from {m_primary}")
        elif P["m"] or M == m_primary:
            notes.append(f"{M} is missing: build it with lagrangian/build_gram.py before the select stage")
        else:
            build_m = ["python", "build_m_inputs.py", "--src", m_primary, "--out", M, "--nt-obs", str(nt)]
            build_m += [] if eul else ["--lagrangian"]
            if not exists(m_primary):
                notes.append(f"{m_primary} is missing: build it with lagrangian/build_gram.py first")

    # --- selection -----------------------------------------------------------------------
    name = cfg["name"] or f"{objective}_{tag}" + (f"_eval{vtag}" if vel and not conditioned else "")
    design = f"{P['designs'] or out + '/designs'}/{objective}_{tag}.txt"
    select = ["select_velocity.py" if use_sv else "select_sensors.py", K, str(int(cfg["budget"])),
              "--r_sq", repr(float(cfg["r_sq"])), "--precision", precision, "--objective", objective,
              "--checkpoint_file", design, "--verbose"]
    if use_sv:
        select += ["--velocity", "paired" if paired else "none"]
        select += ["--lagrangian"] if (paired and not eul) else []
        select += ["--vel_noise_ratio", repr(noise_ratio)] if noise_ratio != 1.0 else []
        if objective == "qoi":
            select += ["--h5_store_B", B, "--gamma_q", P["gamma_q"]]
        elif objective == "aqoi":
            select += ["--h5_store_B", B]
        elif stda:
            select += ["--h5_store_M", M]
    elif objective == "qoi":
        select += ["--h5_store_A_inv", Ainv, "--h5_store_B", B]
    elif objective == "aqoi":
        select += ["--h5_store_B", B]

    # GPU memory per rank (GB, decimal).
    #   select_sensors.py: one factor; the row-factor objectives peak near 5 GB + 2.5x the factor.
    #   select_velocity.py: one packed (n, n+1) array for Lt and Kt (n = budget*block), a second one for
    #   Mt in standard A with paired velocity (not with kt_host: Kt is then in host memory), Bt and E0
    #   (n x 8820) for the goal objectives, and scratch that grows with n.  Measured on 40 GB A100s
    #   (16 ranks, fp32): 175 x 420: D 27.2, goal D 32.0, pressure-only standard A 25.1; 152 x 420
    #   paired standard A 40.2; 175 x 256: D 11.3, goal D 14.9, standard A 9.9 / 20.6 (none / paired).
    bytes_ = 4 if precision == "single" else 8
    n_rows = int(cfg["budget"]) * block
    factor_gb = n_rows ** 2 * bytes_ / 1e9
    kt_host = vc["kt_host"]
    if kt_host not in ("auto", True, False):
        raise ConfigError("velocity.kt_host must be auto, true or false")
    if use_sv:
        scratch_gb = (1.0 + 6.5e-5 * n_rows) * bytes_ / 4
        rows_gb = n_rows * 8820 * bytes_ / 1e9
        fits = lambda gb: "gpu" if gb <= 38 else "gpu&hbm80g"  # a 40 GB A100 holds 42.9 GB (decimal)
        if stda and paired:
            two, one = 2 * factor_gb + scratch_gb + 2.5, factor_gb + scratch_gb + 2.5
            if kt_host == "auto":  # host Kt only when it buys a smaller GPU class (or is needed to fit)
                kt_host = fits(one) != fits(two) or two > 76
            peak_gb = one if kt_host else two
        else:
            kt_host = bool(kt_host is True and paired)
            peak_gb = factor_gb + scratch_gb + ((2 * rows_gb + 1.5) if need_b else 0.0)
        select += ["--kt_host"] if kt_host else []
        constraint = S["constraint"] or fits(peak_gb)
    else:
        kt_host = False
        peak_gb = 5 + 2.5 * factor_gb if objective != "doptimal" else 1 + 1.05 * factor_gb
        constraint = S["constraint"] or ("gpu&hbm80g" if peak_gb > 36 else "gpu")

    # --- evaluation ----------------------------------------------------------------------
    ev = ["python", "eval_design.py", "--scale", repr(float(cfg["r_sq"])), "--workers", "32",
          "--design", f"{name}={design}", "--out", f"{out}/eval_{name}.json"]
    ev += ["--eulerian"] if eul else []
    ev += ["--nt-obs", str(nt)] if nt != NT_FULL else []
    ev += (["--vel-set"] + [str(v) for v in vel]) if vel else []
    ev += ["--paired"] if paired else []
    ev += ["--vel-noise-ratio", repr(noise_ratio)] if noise_ratio != 1.0 else []
    ev += ["--no-w"]  # the control-point standard-A metrics are not converged; not reported
    ev += ["--design", "uniform175=uniform175"] if cfg["evaluate"]["uniform_baseline"] else []

    return {
        "name": name, "tag": tag, "objective": objective, "criterion": crit, "goal_oriented": goal,
        "pressure": cfg["pressure"], "nt_obs": nt, "forward_prediction": nt < NT_FULL,
        "velocity_paired": paired, "paired_method": vc["paired_method"] if paired else None,
        "velocity_noise_ratio": noise_ratio if paired else None,
        "velocity_channels": vel, "selection_conditioned_on_velocity": conditioned,
        "native_eulerian_inputs": native, "input_tag": in_tag, "K": K, "B": B, "A_inv": Ainv,
        "M": M if stda else None, "selector": select[0],
        "block_rows": block, "budget": int(cfg["budget"]), "precision": precision, "kt_host": kt_host,
        "design": design,
        "eval_json": f"{out}/eval_{name}.json", "out": out,
        "gpu_factor_gb": round(factor_gb, 1), "gpu_peak_gb_estimate": round(peak_gb, 1),
        "constraint": constraint, "notes": notes,
        "commands": {"build": build, "build_m": build_m, "select": select, "evaluate": ev},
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
    if stage == "build":  # K / B / A_inv, then M for standard A (each only when missing)
        cmds = [c for c in (cmd, plan["commands"].get("build_m")) if c is not None]
        if not cmds:
            return None
        return CPU_ENV.format(repo=REPO) + "".join(f"srun -n 1 -c 128 --cpu-bind=none {q(c)} </dev/null\n"
                                                   for c in cmds)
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
