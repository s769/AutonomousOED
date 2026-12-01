#!/usr/bin/env python
"""Cross-evaluate designs: every design under every observation setup and every objective.

Uses the retained-state machinery of select_velocity.py as the evaluator (validated against dense
fp64 brute force and eval_design.py): for a setup (tag = eul|lag _nt<steps> [_VP]) and an objective,
the sensors of a design are appended in greedy order and the objective is read off at the sizes in
--ks.  One process per GPU; launch with srun -n <ngpu> and each task takes the (tag, objective)
combinations with index % ntasks == its rank.

    srun -n 16 --gpus-per-task=1 python cross_eval_gpu.py --out-dir <dir> [--ks 25 50 100 175]

Output: <out-dir>/xeval_<tag>_<objective>.json = {tag, objective, ks, values: {design: {k: value}}}.
Derived fractions are added where they have a prior reference: goal A -> qvar = 1 - s f / tr(Gamma_q).
"""
import argparse, json, os, re, sys, time
import numpy as np
import torch
import h5py

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import select_velocity as sv  # noqa: E402

FILES = "/pscratch/sd/s/skw/CDS_SHARED/mw-mesh-420s/files"
OUT = FILES + "/lagr_oed"
TAGS = [f"{p}_nt{nt}{v}" for p in ("eul", "lag") for nt in (420, 256) for v in ("", "_VP")]
OBJS = ["doptimal", "qoi", "aqoi", "aoptimal"]

ap = argparse.ArgumentParser()
ap.add_argument("--designs-dir", default=OUT + "/designs")
ap.add_argument("--out-dir", default=OUT + "/xeval")
ap.add_argument("--ks", type=int, nargs="*", default=[25, 50, 100, 175])
ap.add_argument("--tags", nargs="*", default=TAGS)
ap.add_argument("--objectives", nargs="*", default=OBJS)
ap.add_argument("--r-sq", type=float, default=1e4)
ap.add_argument("--redo", action="store_true")
args = ap.parse_args()
rank = int(os.environ.get("SLURM_PROCID", 0))
ntasks = int(os.environ.get("SLURM_NTASKS", 1))
# one GPU per task: with --gpu-bind=none every task sees all GPUs of its node
ngpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
dev = torch.device(f"cuda:{int(os.environ.get('SLURM_LOCALID', 0)) % ngpu}" if ngpu else "cpu")
torch.set_grad_enabled(False)
os.makedirs(args.out_dir, exist_ok=True)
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
with h5py.File(FILES + "/Kq_prior_4.h5", "r") as h:
    gq = h["mat"][:]
nqt = int(round(np.sqrt(gq.size)))
tr_gq = float(np.trace(gq.reshape(nqt, nqt)))


def files(tag):
    m = re.fullmatch(r"(eul|lag)_nt(\d+)(_VP)?", tag)
    eul, nt, paired = m.group(1) == "eul", int(m.group(2)), bool(m.group(3))
    base = f"{m.group(1)}_nt{nt}"
    native = eul and nt == 420
    k = FILES + "/K_prior_4_2d_rebuilt.h5" if native else f"{OUT}/K_{base}_2d.h5"
    b = FILES + "/GFqs_prior_4_2d.h5" if native else f"{OUT}/B_{base}.h5"
    return k, b, f"{OUT}/M_{base}_2d.h5", (not eul), paired


combos = [(t, o) for t in args.tags for o in args.objectives]
for ci, (tag, obj) in enumerate(combos):
    if ci % ntasks != rank:
        continue
    out = f"{args.out_dir}/xeval_{tag}_{obj}.json"
    res = {"tag": tag, "objective": obj, "ks": args.ks, "r_sq": s, "values": {}}
    if os.path.exists(out) and not args.redo:
        res = json.load(open(out))
    kf, bf, mf, lag, paired = files(tag)
    goal, stda = obj in ("qoi", "aqoi"), obj == "aoptimal"
    dtype = torch.float64 if stda else torch.float32  # standard A needs double (see select_velocity.py)
    vel = None
    if paired:
        vel = dict(a=sv._load_npz(OUT + "/../a_tensor_600_sensors.npz", "a_tensor"),
                   gamma=sv._load_npz(OUT + "/gamma_red_600_sensors.npz", "gamma"), lagrangian=lag, rho_g=sv.RHO_G)
        if goal:
            vel["aq"] = sv._load_npz(OUT + "/aq_tensor_600_sensors.npz", "aq_tensor")
        if stda:
            vel["a2"] = sv._load_npz(OUT + "/a2_tensor_600_sensors.npz", "a2_tensor")
            vel["gamma2"] = sv._load_npz(OUT + "/gamma2_red_600_sensors.npz", "gamma2")

    def make_problem():  # a problem object remembers the sensors registered on it: one per design
        prob = sv.H5Problem(kf, s, 0, 0, dev, dtype, b_path=bf, m_path=mf, need_b=goal, need_m=stda)
        if obj == "qoi":
            prob.Gq = torch.as_tensor(gq.reshape(nqt, nqt), dtype=torch.float64, device=dev)
        if vel is not None:
            prob.set_velocity_tensors(**vel)
        return prob

    log(f"{tag} {obj}: {len(designs)} designs on {dev}")
    for name, S in designs.items():
        done = res["values"].get(name, {})
        todo = [k for k in sorted(args.ks) if k <= len(S) and str(k) not in done]
        if not todo:
            continue
        prob = state = None
        try:
            prob = make_problem()
            state = sv.GreedyState(prob, obj, "paired" if paired else "none", dtype)
            pos = 0
            for k in todo:
                for c in S[pos:k]:
                    state.append(c, refresh=False)
                pos = k
                state.refresh()
                v = float(state.value)
                done[str(k)] = v
                res["values"][name] = done
                json.dump(res, open(out, "w"))
            log(f"  {name}: " + " ".join(f"k={k}: {done[str(k)]:.6g}" for k in todo))
        except torch.OutOfMemoryError:
            log(f"  {name}: out of GPU memory after k={pos}")
        finally:
            state = None
            if prob is not None:
                prob.close()
            prob = None
            torch.cuda.empty_cache()
    if obj == "aqoi":
        res["qvar"] = {n: {k: 1.0 - s * v / tr_gq for k, v in d.items()} for n, d in res["values"].items()}
    json.dump(res, open(out, "w"))
log("done")
