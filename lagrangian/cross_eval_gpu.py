#!/usr/bin/env python
"""Cross-evaluate designs: every design under every observation setup and every objective.

Uses the retained-state machinery of select_velocity.py as the evaluator (validated against dense
fp64 brute force and eval_design.py): for a setup (tag = eul|lag _nt<steps> [_VP]) and an objective,
the sensors of a design are appended in greedy order and the objective is read off at the sizes in
--ks.  One process per GPU; launch with srun -n <ngpu> and each task takes the (tag, objective)
combinations with index % ntasks == its rank.

    srun -n 16 --gpus-per-task=1 python cross_eval_gpu.py --out-dir <dir> [--ks 25 50 100 175]

Output: <out-dir>/xeval_<tag>_<objective>.json = {tag, objective, ks, values: {design: {k: value}}}.
With --shard designs the work is dealt out per design instead (use it when few combinations are left);
run the script once more with --merge afterwards.
Derived fractions are added where they have a prior reference: goal A -> qvar = 1 - s f / tr(Gamma_q);
adisp / ahist (final-displacement / displacement-history A, M_disp_<tag> / M_hist_<tag>, DISP_GOAL.md) ->
dvar = 1 - s f / tr(prior), the expected posterior over prior variance of the displacement (history);
prior traces from disp_prior_4_UQ.h5 (Nt diag Gamma~), times (Nt + 1) / 2 for the history.
--vel-noise-ratio alpha evaluates the _VP setups with velocity noise variance alpha times the pressure noise
variance (noise blockdiag(I, alpha I); see select_velocity.Problem.set_velocity_tensors); use a separate
--out-dir per alpha.  --design NAME=PATH adds designs beyond <designs-dir>/<objective>_<tag>.txt.
"""
import argparse, glob, json, os, re, sys, time
import numpy as np
import torch
import h5py

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import select_velocity as sv  # noqa: E402

FILES = sv.FILES
OUT = sv.OUT
TAGS = [f"{p}_nt{nt}{v}" for p in ("eul", "lag") for nt in (420, 256) for v in ("", "_VP")]
OBJS = ["doptimal", "qoi", "aqoi", "aoptimal", "adisp", "ahist"]
M_PREFIX = {"aoptimal": "M", "adisp": "M_disp", "ahist": "M_hist"}
NT_PARAM = 420

ap = argparse.ArgumentParser()
ap.add_argument("--designs-dir", default=OUT + "/designs")
ap.add_argument("--out-dir", default=OUT + "/xeval")
ap.add_argument("--ks", type=int, nargs="*", default=[25, 50, 100, 175])
ap.add_argument("--tags", nargs="*", default=TAGS)
ap.add_argument("--objectives", nargs="*", default=OBJS[:4])
ap.add_argument("--r-sq", type=float, default=1e4)
ap.add_argument("--redo", action="store_true")
ap.add_argument("--shard", choices=("combos", "designs"), default="combos",
                help="combos: a task takes whole (tag, objective) combinations; designs: the (combination, design) "
                     "pairs are dealt round-robin and each task writes xeval_<tag>_<objective>.part<rank>.json")
ap.add_argument("--only", nargs="*", help="evaluate only these designs")
ap.add_argument("--merge", action="store_true", help="fold the .part files into the main files and exit")
ap.add_argument("--vel-noise-ratio", type=float, default=1.0,
                help="velocity / pressure noise variance ratio alpha for the _VP setups (default 1)")
ap.add_argument("--design", action="append", default=[], metavar="NAME=PATH",
                help="extra design file (first column = sensor ids, in selection order)")
ap.add_argument("--e0-double", action="store_true",
                help="goal objectives: solve E0 = Lt^-1 (s Bt) in fp64 arithmetic on the fp32-stored factor (the "
                     "default fp32 solve is less accurate for goal D in the pressure-only setups on ROCm); "
                     "select_velocity AOED_SV_E0_F64")
ap.add_argument("--precision", choices=("single", "double"), default="single",
                help="storage of the retained factor and of Bt (double: twice the GPU memory)")
args = ap.parse_args()
rank = int(os.environ.get("SLURM_PROCID", 0))
ntasks = int(os.environ.get("SLURM_NTASKS", 1))
# one GPU per task: with --gpu-bind=none every task sees all GPUs of its node
ngpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
dev = torch.device(f"cuda:{int(os.environ.get('SLURM_LOCALID', 0)) % ngpu}" if ngpu else "cpu")
torch.set_grad_enabled(False)
os.makedirs(args.out_dir, exist_ok=True)


def dump_atomic(obj, path):
    """Write JSON through a temporary file and a rename: with --shard designs the other tasks read every part
    file (load) while its owner rewrites it after each k, and must never see a truncated one."""
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def parts(tag, obj):
    return sorted(glob.glob(f"{args.out_dir}/xeval_{tag}_{obj}.part*.json"))


def load(tag, obj):
    """Main file plus any part files of a --shard designs run."""
    res = {"tag": tag, "objective": obj, "ks": args.ks, "r_sq": args.r_sq, "values": {}}
    if tag.endswith("_VP"):
        res["vel_noise_ratio"] = args.vel_noise_ratio
    main = f"{args.out_dir}/xeval_{tag}_{obj}.json"
    for f in ([main] if os.path.exists(main) else []) + parts(tag, obj):
        prev = json.load(open(f))
        if tag.endswith("_VP") and float(prev.get("vel_noise_ratio", 1.0)) != args.vel_noise_ratio:
            sys.exit(f"{f} was computed with vel_noise_ratio {prev.get('vel_noise_ratio', 1.0)}, not "
                     f"{args.vel_noise_ratio}: use another --out-dir")
        for name, d in prev["values"].items():
            res["values"].setdefault(name, {}).update(d)
    res["ks"] = sorted({int(k) for d in res["values"].values() for k in d} | set(args.ks))
    return res

s = args.r_sq
t00 = time.time()


def log(*a):
    print(f"[r{rank} {time.time() - t00:7.1f}s]", *a, flush=True)


designs = {}
for o in OBJS:
    for t in TAGS:
        f = f"{args.designs_dir}/{o}_{t}.txt"
        if os.path.exists(f):
            designs[f"{o}_{t}"] = np.loadtxt(f, usecols=0, ndmin=1).astype(int).tolist()
# baselines: uniform*.txt in the designs directory (e.g. uniform175 = the ad hoc, hand-picked
# 175-sensor set subsample_idx_175.csv, not a regular grid); their order carries no
# meaning, so they are evaluated at their full size only
baselines = set()
for f in sorted(glob.glob(f"{args.designs_dir}/uniform*.txt")):
    name = os.path.basename(f)[:-4]
    if name not in designs and name != "PROVENANCE":
        designs[name] = np.loadtxt(f, usecols=0, ndmin=1).astype(int).tolist()
        baselines.add(name)
for item in args.design:
    name, _, path = item.partition("=")
    designs[name] = np.loadtxt(path, usecols=0, ndmin=1).astype(int).tolist()
if args.only:
    designs = {n: S for n, S in designs.items() if n in args.only}
with h5py.File(FILES + "/Kq_prior_4.h5", "r") as h:
    gq = h["mat"][:]
nqt = int(round(np.sqrt(gq.size)))
tr_gq = float(np.trace(gq.reshape(nqt, nqt)))
tr_disp = None
if any(o in ("adisp", "ahist") for o in args.objectives):
    with h5py.File(FILES + "/disp_prior_4_UQ.h5", "r") as h:
        tr_disp = float(h["vec"][:].sum())  # tr(D^* Gamma~ D) = Nt tr(Gamma~_space)
TR_PRIOR = {"adisp": tr_disp, "ahist": None if tr_disp is None else tr_disp * (NT_PARAM + 1) / 2}


def files(tag):
    m = re.fullmatch(r"(eul|lag)_nt(\d+)(_VP)?", tag)
    eul, nt, paired = m.group(1) == "eul", int(m.group(2)), bool(m.group(3))
    base = f"{m.group(1)}_nt{nt}"
    native = eul and nt == 420
    k = FILES + "/K_prior_4_2d_rebuilt.h5" if native else f"{OUT}/K_{base}_2d.h5"
    b = FILES + "/GFqs_prior_4_2d.h5" if native else f"{OUT}/B_{base}.h5"
    return k, b, {o: f"{OUT}/{p}_{base}_2d.h5" for o, p in M_PREFIX.items()}, (not eul), paired


def paired_tag(tag):
    return tag.endswith("_VP")


def finish(res):
    if res["objective"] == "aqoi":
        res["qvar"] = {n: {k: 1.0 - s * v / tr_gq for k, v in d.items()} for n, d in res["values"].items()}
    if res["objective"] in TR_PRIOR and TR_PRIOR[res["objective"]]:
        tp = TR_PRIOR[res["objective"]]
        res["dvar"] = {n: {k: 1.0 - s * v / tp for k, v in d.items()} for n, d in res["values"].items()}
        res["prior_trace"] = tp
    return res


combos = [(t, o) for t in args.tags for o in args.objectives]
if args.merge:
    for tag, obj in combos:
        if parts(tag, obj):
            dump_atomic(finish(load(tag, obj)), f"{args.out_dir}/xeval_{tag}_{obj}.json")
            for f in parts(tag, obj):
                os.remove(f)
            print("merged", tag, obj)
    sys.exit(0)
by_design = args.shard == "designs"
for ci, (tag, obj) in enumerate(combos):
    if not by_design and ci % ntasks != rank:
        continue
    out = f"{args.out_dir}/xeval_{tag}_{obj}" + (f".part{rank}.json" if by_design else ".json")
    res = {"tag": tag, "objective": obj, "ks": args.ks, "r_sq": s, "values": {}}
    if paired_tag(tag):
        res["vel_noise_ratio"] = args.vel_noise_ratio
    known = {}
    if not args.redo:
        prev = load(tag, obj)
        known = prev["values"]
        if not by_design:  # a part file holds only what its task computes itself
            res = prev
    kf, bf, mf, lag, paired = files(tag)
    goal, stda = obj in ("qoi", "aqoi"), obj in sv.STDA_WEIGHT
    mf = mf.get(obj)
    # fp32 storage by default; select_velocity does the sensitive arithmetic in fp64
    dtype = torch.float64 if args.precision == "double" else torch.float32
    vel = None
    if paired:
        vel = dict(a=sv._load_npz(FILES + "/a_tensor_600_sensors.npz", "a_tensor"),
                   gamma=sv._load_npz(OUT + "/gamma_red_600_sensors.npz", "gamma"), lagrangian=lag, rho_g=sv.RHO_G,
                   noise_ratio=args.vel_noise_ratio)
        if goal:
            vel["aq"] = sv._load_npz(OUT + "/aq_tensor_600_sensors.npz", "aq_tensor")
        if stda:
            vel["a2"] = sv._load_npz(OUT + "/a2_tensor_600_sensors.npz", "a2_tensor")
            vel["gamma2"] = sv._load_npz(OUT + "/gamma2_red_600_sensors.npz", "gamma2")

    def make_problem():  # a problem object remembers the sensors registered on it: one per design
        prob = sv.H5Problem(kf, s, 0, 0, dev, dtype, b_path=bf, m_path=mf, need_b=goal, need_m=stda)
        if stda:
            sv.check_m_weight(prob.dm.attrs, obj, mf, NT_PARAM)
        if obj == "qoi":
            prob.Gq = torch.as_tensor(gq.reshape(nqt, nqt), dtype=torch.float64, device=dev)
        if vel is not None:
            prob.set_velocity_tensors(**vel)
        return prob

    log(f"{tag} {obj}: {len(designs)} designs on {dev}")
    for di, (name, S) in enumerate(designs.items()):
        if by_design and (ci * len(designs) + di) % ntasks != rank:
            continue
        done = res["values"].get(name, {})
        todo = [k for k in sorted(args.ks) if k <= len(S) and str(k) not in done and str(k) not in known.get(name, {})]
        if name in baselines:
            todo = [k for k in todo if k == len(S)]
        if not todo:
            continue
        prob = state = None
        try:
            prob = make_problem()
            # exact capacity (growth by doubling would overshoot to 256 sensors); paired standard A keeps
            # Kt in host memory, as the selection does
            state = sv.GreedyState(prob, obj, "paired" if paired else "none", dtype, capacity=max(todo),
                                   kt_host=stda and paired, param_steps=NT_PARAM,
                                   e0_double=True if args.e0_double else None)
            pos = 0
            for k in todo:
                for c in S[pos:k]:
                    state.append(c, refresh=False)
                pos = k
                state.refresh()
                v = float(state.value)
                done[str(k)] = v
                res["values"][name] = done
                dump_atomic(res, out)
            log(f"  {name}: " + " ".join(f"k={k}: {done[str(k)]:.6g}" for k in todo))
        except torch.OutOfMemoryError:
            log(f"  {name}: out of GPU memory after k={pos}")
        finally:
            state = None
            if prob is not None:
                prob.close()
            prob = None
            torch.cuda.empty_cache()
    if res["values"] or not by_design:
        dump_atomic(finish(res), out)
log("done")
