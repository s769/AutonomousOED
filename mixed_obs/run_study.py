#!/usr/bin/env python
"""Run groups of mixed pressure / velocity selections for one Cascadia setup (block_greedy.py).

    srun -n R select_wrapper.sh mixed_obs/run_study.py --setup lag_nt420 --spec spec.json --out DIR

spec.json: {"groups": [group, ...]}; a group is

    {"name": str, "columns": [channel ids] | {"p": [...] | "all", "v": [...] | "all"},
     "forced": [channel ids] | {"from": "<group>/<branch>", "take": n, "kind": "v" | "p" | null},
     "branches": [branch, ...], "prefixes": [0, 1, 2, 5, ...]}

and a branch either {"name", "objective", "candidates": [...] | "p" | "v" | "all" | "pv_sites", "budget"}
(greedy) or {"name", "forced": [channel ids]} (evaluate a given order; truncated to "budget" if given).
Channel ids: pressure at candidate i = i, velocity at candidate j = 600 + j.  The group's forced
sequence is appended once, the state is kept in host memory and every branch starts from it.

Output per branch: DIR/<group>__<branch>.json (per-step values, realised QoI errors, picks) and
.npz (data-space solutions y = K^-1 d of the prefixes "prefixes" counted after the group's forced
sequence; arrays y_<k>, picks).  Finished branches are skipped on restart.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import block_greedy as bg  # noqa: E402
import channel_ops as co  # noqa: E402
import velocity_cond as vcm  # noqa: E402

N = 600


def resolve_cols(spec):
    if isinstance(spec, list):
        return [int(c) for c in spec]
    out = []
    p, v = spec.get("p", []), spec.get("v", [])
    out += list(range(N)) if p == "all" else [int(c) for c in p]
    out += [N + j for j in range(N)] if v == "all" else [int(c) for c in v]
    return sorted(set(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setup", required=True, help="<eul|lag>_nt<nt>")
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--s", type=float, default=1e4)
    ap.add_argument("--groups", default=None, help="comma list: run only these groups")
    ap.add_argument("--branches", default=None, help="comma list: run only these branches of the groups (several "
                    "jobs can then share one group; each rebuilds the forced phase)")
    ap.add_argument("--vel-noise-ratio", type=float, default=1.0,
                    help="velocity / pressure noise variance ratio alpha (whitened velocity rows; default 1)")
    ap.add_argument("--p-noisy", default=None,
                    help="noisy pressure data file instead of the standard one; {p} is replaced by eul / lag")
    ap.add_argument("--v-noisy", default=None,
                    help="noisy velocity data file instead of the one matching alpha; {p} is replaced by eul / lag")
    ap.add_argument("--no_mpi", action="store_true")
    args = ap.parse_args()
    if args.no_mpi:
        comm = bg.SerialComm()
    else:
        from mpi4py import MPI

        comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    dev = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    torch.set_grad_enabled(False)
    t00 = time.time()

    def log(*a):
        if rank == 0:
            print(f"[{time.time() - t00:8.1f}s]", *a, flush=True)

    pressure, ntag = args.setup.split("_")
    nt = int(ntag[2:])
    spec = json.load(open(args.spec))
    os.makedirs(args.out, exist_ok=True)
    base_ops = co.CascadiaOps(pressure, nt, s=args.s, device=dev, vel_noise_ratio=args.vel_noise_ratio,
                             p_noisy=(args.p_noisy.format(p=pressure) if args.p_noisy else None),
                             vel_noisy=(args.v_noisy.format(p=pressure) if args.v_noisy else None))
    ops = base_ops
    log(f"setup {args.setup}: ops loaded on {size} ranks, nqt={ops.nqt}, K={ops.k_path}")
    only = set(args.groups.split(",")) if args.groups else None
    only_br = set(args.branches.split(",")) if args.branches else None

    def bfile(g, b):
        return f"{args.out}/{g}__{b}"

    def done_on_disk(g, b):
        # rank 0 decides for all ranks: another job sharing the group (--branches) may write the file between
        # the checks of two ranks, and ranks that disagree would desynchronise the collective greedy calls
        return comm.bcast(os.path.exists(bfile(g, b) + ".json") if rank == 0 else None, root=0)

    for grp in spec["groups"]:
        gname = grp["name"]
        if only and gname not in only:
            continue
        branches = [b for b in grp["branches"] if (only_br is None or b["name"] in only_br)
                    and not done_on_disk(gname, b["name"])]
        if not branches:
            log(f"group {gname}: all branches done")
            continue
        cols = resolve_cols(grp["columns"])
        forced = grp.get("forced", [])
        if isinstance(forced, dict):
            src = json.load(open(bfile(*forced["from"].split("/")) + ".json"))
            seq = [r["channel"] for r in src["steps"] if r.get("phase") == "branch"]
            if forced.get("kind") == "v":
                seq = [c for c in seq if c >= N]
            elif forced.get("kind") == "p":
                seq = [c for c in seq if c < N]
            forced = seq[: int(forced["take"])]
            cols = sorted(set(cols) | set(forced))
        forced = [int(c) for c in forced]
        assert set(forced) <= set(cols)
        kmax = len(forced) + max(int(b.get("budget", len(b.get("forced", [])))) for b in branches)
        log(f"group {gname}: {len(cols)} columns, {len(forced)} forced, kmax {kmax}, branches "
            f"{[b['name'] for b in branches]}")
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        vcond = grp.get("velocity_conditioned")
        if vcond:
            Vc = list(range(N)) if vcond == "all" else [int(v) for v in vcond]
            ops = vcm.VelocityConditioned(base_ops, Vc)
            log(f"  pressure operators conditioned on velocity at {len(Vc)} sensors: D0={ops.val0['doptimal']:.6f} "
                f"aqoi0={ops.val0['aqoi']:.6g} qoi0={ops.val0['qoi']:.6f}")
        else:
            ops = base_ops
        st = bg.BlockGreedy(ops, cols, kmax, comm=comm, device=dev)
        t0 = time.time()
        frec = bg.run_sequence(st, forced=forced,
                               on_step=lambda r: log(f"  forced k={r['k']} c={r['channel']} D={r['doptimal']:.6f} "
                                                     f"qerr={r.get('qerr_noisy', 0):.4f} {r['sec']:.2f}s")
                               if r["k"] % 25 == 0 or r["k"] == len(forced) else None)
        for r in frec:
            r["phase"] = "forced"
        log(f"  forced phase {time.time() - t0:.0f}s, max diag mismatch {st.max_diag_mismatch:.2e}")
        snap = st.snapshot() if len(branches) > 1 else None
        prefixes = grp.get("prefixes", [0, 1, 2, 5, 10, 20, 40, 80, 175])
        dirty = False
        for br in branches:
            if done_on_disk(gname, br["name"]):  # finished meanwhile by another job
                log(f"  branch {br['name']}: done by another job")
                continue
            if dirty and snap is not None:
                st.restore(snap)
            dirty = True
            t0 = time.time()
            if "forced" in br:
                seq = [int(c) for c in br["forced"] if int(c) not in set(forced)]
                if "budget" in br:
                    seq = seq[: int(br["budget"])]
                recs = bg.run_sequence(st, forced=seq)
            else:
                cand = br["candidates"]
                if cand == "p":
                    cand = [c for c in cols if c < N]
                elif cand == "v":
                    cand = [c for c in cols if c >= N]
                elif cand == "all":
                    cand = cols
                elif cand == "pv_sites":  # velocity at the forced pressure sites
                    cand = [N + c for c in forced if c < N]
                cand = [int(c) for c in cand if int(c) not in set(forced)]
                recs = bg.run_sequence(st, objective=br["objective"], candidates=cand, budget=int(br["budget"]),
                                       on_step=lambda r: log(f"  {br['name']} k={r['k']} c={r['channel']} "
                                                             f"g={r['gain']:.5g} D={r['doptimal']:.4f} "
                                                             f"qvar={r.get('qvar', 0):.5f} qerr={r.get('qerr_noisy', 0):.4f} "
                                                             f"{r['sec']:.2f}s")
                                       if r["k"] % 10 == 0 else None)
            for r in recs:
                r["phase"] = "branch"
            nb = len(recs)
            pre = sorted(set(len(forced) + p for p in prefixes if p <= nb))
            t1 = time.time()
            ys = st.solve_prefixes(pre)
            chk = {}
            for kp, y in ys.items():
                q = st.q_from_y(y, kp)
                qi = (frec + recs)[kp - 1]
                qt = torch.as_tensor(ops.q_true, dtype=torch.float64, device=dev)
                e = [float(torch.linalg.norm(qt - q[:, j]) / torch.linalg.norm(qt)) for j in range(q.shape[1])]
                chk[str(kp)] = {"qerr_from_y": e, "qerr_incremental": [qi["qerr_noisy"], qi["qerr_clean"]]}
            if rank == 0:
                out = {"setup": args.setup, "group": gname, "branch": br, "n_forced": len(forced), "s": args.s,
                       "vel_noise_ratio": args.vel_noise_ratio,
                       "nt": nt, "pressure": pressure, "base": grp.get("base"),
                       "velocity_conditioned": bool(vcond), "val0": getattr(ops, "val0", None), "steps": frec + recs, "prefixes": pre,
                       "check_q_from_y": chk, "max_diag_mismatch": st.max_diag_mismatch,
                       "seconds": time.time() - t0, "solve_seconds": time.time() - t1, "files": getattr(ops, "files", None) or base_ops.files}
                extra = {}
                if hasattr(ops, "y_velocity"):  # velocity rows eliminated analytically: their solution too
                    for kp, y in ys.items():
                        ch, yv = ops.y_velocity(st.picks[:kp], y)
                        extra[f"extra_channels_{kp}"] = np.array(ch, dtype=np.int64)
                        extra[f"y_extra_{kp}"] = yv
                np.savez(bfile(gname, br["name"]) + ".npz", picks=np.array(st.picks, dtype=np.int64),
                         prefixes=np.array(pre, dtype=np.int64), **{f"y_{kp}": y for kp, y in ys.items()}, **extra)
                tmp = bfile(gname, br["name"]) + ".json.tmp"
                json.dump(out, open(tmp, "w"), indent=0)
                os.replace(tmp, bfile(gname, br["name"]) + ".json")
            worst = max((abs(v["qerr_from_y"][j] - v["qerr_incremental"][j]) for v in chk.values() for j in range(2)),
                        default=0.0)
            log(f"  branch {br['name']} done: {nb} picks, {time.time() - t0:.0f}s, final {recs[-1] if recs else None}, "
                f"|qerr(y) - qerr(incr)| <= {worst:.2e}")
        del st, snap
    log("all done")


if __name__ == "__main__":
    try:
        main()
    except BaseException:  # one failing rank must not leave the others waiting in a collective
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        if "--no_mpi" not in sys.argv:
            from mpi4py import MPI

            MPI.COMM_WORLD.Abort(1)
        raise
