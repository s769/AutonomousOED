#!/usr/bin/env python
"""Evaluate many fixed designs (channel sequences) with block_greedy.BlockGreedy.

    srun -n R select_wrapper.sh mixed_obs/eval_sets.py --spec designs.json --out DIR [--group-size g]

The ranks are split into groups of ``g`` (one design at a time per group, its columns distributed
over the group's GPUs); designs are dealt to the groups by a longest-first assignment on the
estimated cost (len(seq) nt)^2.  designs.json:

    {"setup": "<eul|lag>_nt<T>", "s": 1e4,
     "designs": [{"name": str, "group": str, "setup": optional override,
                  "seq": [channel ids in order]     (pressure at i = i, velocity at j = 600 + j),
                  "vcond": null | [velocity sensors eliminated exactly first (velocity_cond.py)],
                  "record": "all" | "last" | [prefix lengths in channels],
                  "solve": [prefix lengths]          (data-space solutions y = K^-1 d -> npz for param_error.py),
                  "keep_q": bool                     (save the QoI MAP and posterior QoI variances of the last prefix),
                  "meta": {...}}, ...]}

Every recorded prefix gets the expected values (log det K, goal A f_aqoi, goal D, qvar), the realised
QoI errors (noisy, clean) and their split at the end of the observation window T = nt: QoI times
u < T ("win") and u >= T ("fc", the forecast part; QoI index = q * 420 + u):

    qerr_fc = |q_true[u >= T] - q[u >= T]| / |q_true[u >= T]|,
    qvar_fc = sum_{u >= T} diag(Gamma_post) / sum_{u >= T} diag(Gamma_q)   (prior Gamma_q unconditioned).

Output: DIR/results_g<group>.jsonl (one line per design; finished designs are skipped on restart),
DIR/y/<name>.json + .npz (param_error.py branch format) for designs with "solve", and
DIR/q/<name>.npz (q_map (nqt, 2), post_var (nqt,), prior_var (nqt,)) for "keep_q".

Data columns: "noisy", "clean" (the standard files, or --p-noisy / --v-noisy); with --noise-draws an ensemble of
noise realisations noisy_000 .. noisy_<n-1>, clean (and with --orig the two-column noisy data as "orig"), sharing
one factorization per design; every per-column quantity (qerr_<col>, y columns) follows that order.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import block_greedy as bg  # noqa: E402

N = 600
NTQ = 420


def window_split(nt, nq, ntq=NTQ):
    """Boolean mask over the QoI vector (q-major, u fastest): True for u >= nt (forecast part)."""
    u = np.tile(np.arange(ntq), nq)
    return u >= nt


def split_metrics(q_true, q_map, post_var, prior_var, mask, names=("noisy", "clean")):
    """Realised and expected QoI quantities restricted to ``mask`` (fc) and its complement (win)."""
    out = {}
    for part, m in (("fc", mask), ("win", ~mask)):
        if not m.any():
            continue
        qt = q_true[m]
        for e, nm in enumerate(names):
            out[f"qerr_{part}_{nm}"] = float(np.linalg.norm(qt - q_map[m, e]) / np.linalg.norm(qt))
        out[f"qvar_{part}"] = float(post_var[m].sum() / prior_var[m].sum())
    return out


def assign(costs, ngroups):
    """Longest-processing-time assignment: list of design indices per group (deterministic)."""
    load = [0.0] * ngroups
    out = [[] for _ in range(ngroups)]
    for i in sorted(range(len(costs)), key=lambda i: (-costs[i], i)):
        g = min(range(ngroups), key=lambda j: (load[j], j))
        out[g].append(i)
        load[g] += costs[i]
    return out


def prefix_list(rec, L):
    if rec == "all":
        return list(range(1, L + 1))
    if rec == "last" or rec is None:
        return [L]
    return sorted(set(int(k) for k in rec if 0 < int(k) <= L))


def evaluate(ops, design, comm=None, device="cpu", nt=None, base=None, log=None):
    """Run one design; returns (result dict, solutions {kp: y}, extra {kp: (channels, y_v)}, q dict)."""
    import velocity_cond as vcm

    base = base or ops
    seq = [int(c) for c in design["seq"]]
    L = len(seq)
    if design.get("vcond"):
        ops = vcm.VelocityConditioned(base, [int(v) for v in design["vcond"]])
    nt = nt or ops.nt
    st = bg.BlockGreedy(ops, sorted(set(seq)), kmax=L, comm=comm, device=device)
    rec_at = set(prefix_list(design.get("record", "last"), L))
    solve_at = prefix_list(design.get("solve", []), L) if design.get("solve") else []
    mask = window_split(nt, base.aq.shape[0], base.aq.shape[2]) if st.need_q else None
    prior_var = np.diag(np.asarray(base.Gq)).copy() if st.need_q else None
    qt = np.asarray(ops.q_true, dtype=np.float64) if st.need_q else None
    Ploc = [c for c in st.cols if c < N]
    pf = getattr(base, "prefetch", None)
    recs = []
    t0 = time.time()
    for j, c in enumerate(seq):
        if pf is not None and Ploc and j + 1 < L and seq[j + 1] < N:
            pf(seq[j + 1], Ploc)
        st.append(c)
        k = j + 1
        if k in rec_at:
            r = st.record()
            r["k_channels"] = k
            if st.need_q:
                q = st.q_acc.cpu().numpy()
                pv = torch.diagonal(st.Gpost).cpu().numpy() * 1.0
                r.update(split_metrics(qt, q, pv, prior_var, mask, ops.rhs_names))
            recs.append(r)
    res = {"seconds": time.time() - t0, "max_diag_mismatch": st.max_diag_mismatch, "records": recs}
    ys, extra = {}, {}
    if solve_at:
        t1 = time.time()
        ys = st.solve_prefixes(solve_at)
        chk = {}
        for kp, y in ys.items():
            q = st.q_from_y(y, kp).cpu().numpy()
            chk[str(kp)] = [float(np.linalg.norm(qt - q[:, e]) / np.linalg.norm(qt)) for e in range(q.shape[1])]
            if hasattr(ops, "y_velocity"):
                extra[kp] = ops.y_velocity(st.picks[:kp], y)
        res["qerr_from_y"] = chk
        res["seconds_solve"] = time.time() - t1
    qd = None
    if design.get("keep_q") and st.need_q:
        qd = dict(q_map=st.q_acc.cpu().numpy(), post_var=torch.diagonal(st.Gpost).cpu().numpy() * 1.0,
                  prior_var=prior_var)
    del st
    return res, ys, extra, qd


def write_y(out, setup, nt, pressure, design, ys, extra, vel_noise_ratio=1.0, rhs_names=None):
    """param_error.py branch format: <name>.json (setup, group, branch, nt, n_forced[, rhs_names]) + .npz.
    rhs_names (the data columns of y) is written only when it is not the default ("noisy", "clean")."""
    os.makedirs(f"{out}/y", exist_ok=True)
    stem = f"{out}/y/{design['name']}"
    arrs = {f"y_{kp}": y for kp, y in ys.items()}
    for kp, (ch, yv) in extra.items():
        arrs[f"extra_channels_{kp}"] = np.array(ch, dtype=np.int64)
        arrs[f"y_extra_{kp}"] = yv
    np.savez(stem + ".npz", picks=np.array(design["seq"], dtype=np.int64),
             prefixes=np.array(sorted(ys), dtype=np.int64), **arrs)
    js = {"setup": setup, "group": design.get("group", "eval"), "branch": {"name": design["name"]}, "nt": nt,
          "pressure": pressure, "n_forced": 0, "vel_noise_ratio": vel_noise_ratio}
    if rhs_names is not None and list(rhs_names) != ["noisy", "clean"]:
        js["rhs_names"] = list(rhs_names)
    json.dump(js, open(stem + ".json.tmp", "w"))
    os.replace(stem + ".json.tmp", stem + ".json")


def done_names(out):
    names = set()
    for f in glob.glob(f"{out}/results_g*.jsonl"):
        for line in open(f):
            line = line.strip()
            if line:
                try:
                    names.add(json.loads(line)["name"])
                except (ValueError, KeyError):
                    pass
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True, nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--group-size", type=int, default=1)
    ap.add_argument("--s", type=float, default=None)
    ap.add_argument("--vel-noise-ratio", type=float, default=1.0,
                    help="velocity / pressure noise variance ratio alpha (whitened velocity rows; default 1)")
    ap.add_argument("--shard", default=None, help="i/n: only the designs at positions = i mod n of the sorted "
                    "names (independent jobs on the same output directory)")
    ap.add_argument("--tag", default=None, help="suffix of this job's results file (results_g<group><tag>.jsonl; "
                    "default _<SLURM_JOB_ID>, so concurrent jobs never append to the same file)")
    ap.add_argument("--p-noisy", default=None,
                    help="noisy pressure data file instead of the standard one; {p} is replaced by eul / lag")
    ap.add_argument("--v-noisy", default=None,
                    help="noisy velocity data file instead of the one matching alpha; {p} is replaced by eul / lag")
    ap.add_argument("--noise-draws", default=None,
                    help="directory of noise draws (frontier/tools/make_noise_draws.py): data columns noisy_000 .. "
                         "noisy_<n-1> (clean data + draw i, the same draw for Eulerian and Lagrangian pressure), clean")
    ap.add_argument("--n-draws", type=int, default=None, help="with --noise-draws: the first n draws (default all)")
    ap.add_argument("--orig", action="store_true",
                    help="with --noise-draws: add the noisy files of the two-column mode (standard files or "
                         "--p-noisy / --v-noisy) as a last column 'orig'")
    ap.add_argument("--no_mpi", action="store_true")
    args = ap.parse_args()
    noise = None
    if args.noise_draws:
        noise = dict(dir=os.path.abspath(args.noise_draws), n=args.n_draws, orig=args.orig)
    elif args.n_draws is not None or args.orig:
        ap.error("--n-draws / --orig need --noise-draws")
    if args.no_mpi:
        world = bg.SerialComm()
    else:
        from mpi4py import MPI

        world = MPI.COMM_WORLD
    wr, ws = world.Get_rank(), world.Get_size()
    g = max(1, min(args.group_size, ws))
    assert ws % g == 0, "world size must be a multiple of the group size"
    gid = wr // g
    comm = world.Split(gid, wr) if ws > 1 else bg.SerialComm()
    lr = comm.Get_rank()
    dev = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    torch.set_grad_enabled(False)
    t00 = time.time()

    def log(*a):
        if lr == 0:
            print(f"[g{gid} {time.time() - t00:8.1f}s]", *a, flush=True)

    import channel_ops as co

    designs = []
    s_default = None
    for sp in args.spec:
        js = json.load(open(sp))
        s_default = js.get("s", s_default)
        for d in js["designs"]:
            d = dict(d)
            d.setdefault("setup", js.get("setup"))
            designs.append(d)
    s = args.s or s_default or 1e4
    assert len({d["name"] for d in designs}) == len(designs), "design names must be unique"
    os.makedirs(args.out, exist_ok=True)
    done = done_names(args.out)
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        keep = set(sorted(d["name"] for d in designs)[i::n])
        designs = [d for d in designs if d["name"] in keep]
    todo = [d for d in designs if d["name"] not in done]

    def cost(d):
        nt = int(d["setup"].split("_nt")[1])
        return float(len(d["seq"]) * nt) ** 2

    mine = [todo[i] for i in assign([cost(d) for d in todo], ws // g)[gid]]
    mine.sort(key=lambda d: (d["setup"], -cost(d)))  # one operator load per setup
    log(f"{len(designs)} designs, {len(done)} done, {len(todo)} to do; {ws // g} groups of {g}; this group {len(mine)}")
    tag = args.tag if args.tag is not None else (f"_{os.environ['SLURM_JOB_ID']}" if "SLURM_JOB_ID" in os.environ else "")
    res_path = f"{args.out}/results_g{gid}{tag}.jsonl"
    base, cur = None, None
    nfail = 0
    for i, d in enumerate(mine):
        # finished meanwhile by another job on the same output directory: skip (the group's ranks agree)
        skip = d["name"] in done_names(args.out) if lr == 0 else None
        if comm.Get_size() > 1:
            skip = comm.bcast(skip, root=0)
        if skip:
            continue
        if d["setup"] != cur:
            base = None
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            pressure, ntag = d["setup"].split("_")
            base = co.CascadiaOps(pressure, int(ntag[2:]), s=s, device=dev, vel_noise_ratio=args.vel_noise_ratio,
                                   p_noisy=(args.p_noisy.format(p=pressure) if args.p_noisy else None),
                                   vel_noisy=(args.v_noisy.format(p=pressure) if args.v_noisy else None),
                                   noise=noise)
            cur = d["setup"]
            log(f"setup {cur} loaded")
        pressure, ntag = cur.split("_")
        nt = int(ntag[2:])
        try:
            res, ys, extra, qd = evaluate(base, d, comm=comm, device=dev, nt=nt, base=base)
        except torch.OutOfMemoryError as e:
            nfail += 1
            log(f"  {d['name']}: out of GPU memory ({e})")
            torch.cuda.empty_cache()
            continue
        if lr == 0:
            row = {"name": d["name"], "group": d.get("group"), "setup": cur, "nt": nt, "pressure": pressure, "s": s,
                   "vel_noise_ratio": args.vel_noise_ratio,
                   **({"data": base.files["data"]} if (args.p_noisy or args.v_noisy or noise) else {}),
                   **({"rhs_names": base.rhs_names} if noise else {}),
                   "n_channels": len(d["seq"]), "vcond": len(d.get("vcond") or []), "meta": d.get("meta", {}), **res}
            if ys:
                write_y(args.out, cur, nt, pressure, d, ys, extra, args.vel_noise_ratio, base.rhs_names)
            if qd is not None:
                os.makedirs(f"{args.out}/q", exist_ok=True)
                np.savez(f"{args.out}/q/{d['name']}.npz", **qd)
            with open(res_path, "a") as f:
                f.write(json.dumps(row) + "\n")
            last = res["records"][-1] if res["records"] else {}
            n0 = base.rhs_names[0]
            log(f"  [{i + 1}/{len(mine)}] {d['name']}: {len(d['seq'])} ch, {res['seconds']:.1f}s, "
                f"D={last.get('doptimal', float('nan')):.6g} qvar={last.get('qvar', float('nan')):.5f} "
                f"qerr={last.get('qerr_' + n0, float('nan')):.4f}/{last.get('qerr_clean', float('nan')):.4f}")
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    log(f"group done ({nfail} failed)")
    world.Barrier()
    if wr == 0:
        print(f"[{time.time() - t00:8.1f}s] all done", flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        if "--no_mpi" not in sys.argv:
            from mpi4py import MPI

            MPI.COMM_WORLD.Abort(1)
        raise
