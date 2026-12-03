#!/usr/bin/env python
"""Parameter-space MAP errors of many designs in one pass over the adjoint tree.

For a design with pressure channels P and velocity channels V (window nt) and the data-space solution
y = K^-1 d (block_greedy.solve_prefixes), the MAP is m = s Gamma G^* y:

    m(x, l) = s [ sum_i sum_{t >= l} g_i[x, t - l] y_p,i(t)          (pressure, Eulerian kernel)
                  - rho g [Lagrangian] sum_i gamma_i(x) sum_{t >= l} y_p,i(t)
                  + sum_c gamma_c(x) y_v,c(l) ]                       (velocity, l < nt)

with g_i the prior-smoothed adjoint lag series of sensor i (tree p2o_prior_4_reindex, node-major,
vec[x * 420 + lag]) and gamma_c = Gamma R^* e_c (gamma_rstar_600_sensors.h5).  The Lagrangian
kernel differs from the Eulerian one by -rho g at the sensor node for every lag
(AutonomousInversion make_lagrangian_p2o_dir.py), i.e. by -rho g gamma_i after the prior.

Errors (as AutonomousInversion time_integrated_error.py, against m_true_reindex.h5):
    m_int_rel_err = |J (m - m_true)| / |J m_true|,   J = cumulative trapezoid in time (initial 0),
    m_rel_err     = |m - m_true| / |m_true|          (space-time, all steps x nodes)

The mesh-node range is split over ranks; every rank reads its node slab of all 600 tree vectors once
and evaluates all designs (complex64 FFT correlation along the lag, batched GEMM per frequency).

    srun -n R select_wrapper.sh mixed_obs/param_error.py --out errors.json BRANCH.json [...]

Right-hand sides: every column of y is one vector (the branch json may name them in "rhs_names"; default
"noisy", "clean"); results m_int_rel_err_<col> and m_rel_err_<col> per design.  The solutions are kept in a
compact form (only the channels of each design) and the dense (vectors, 600, 420) inputs are built per GEMM
batch on the device, so host memory grows with the channels of the designs, not with 600 x 420 per vector
(frontier/tools/perr_chunks.py --max-vectors bounds a pass).
"""
import argparse
import glob
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import channel_ops as co  # noqa: E402

N, NT = 600, 420
TREE = co.FILES + "/p2o_prior_4_reindex"
TREE_CFS = co.CFS + "/p2o_prior_4_reindex"


def tree_file(i, nm):
    import h5py

    for root in (TREE, TREE_CFS):
        p = f"{root}/binary/adj/vec_{i:06d}.h5"
        try:
            with h5py.File(p, "r") as h:
                d = h["vec"]
                off = d.id.get_offset()
                ok = d.shape == (nm * NT,) and d.dtype == np.float64 and d.chunks is None and off is not None
            if ok and os.path.getsize(p) >= off + 8 * nm * NT:
                return p, int(off)
        except (OSError, KeyError):
            pass
    raise FileNotFoundError(f"tree vector {i}")


DEFAULT_RHS = ["noisy", "clean"]


def rhs_names_of(js):
    """Column names of the solutions of a branch file: js["rhs_names"] (eval_sets.py --noise-draws), else the
    default pair of the two-column runs (the number of columns is checked when the solutions are read)."""
    return list(js.get("rhs_names", DEFAULT_RHS))


def load_configs(paths, only_prefixes=None, names_only=False, transform=None):
    """Every prefix of every branch file -> dict(name, lag, nt, P channels, V channels, y, rhs).
    names_only: dict(name, path, nrhs) without reading the solutions (frontier/tools/perr_chunks.py).
    transform: applied to every config as it is read (main: compact form, so that the dense y is not held)."""
    cfgs, seen = [], set()
    for p in paths:
        js = json.load(open(p))
        z = np.load(p[:-5] + ".npz")
        picks = z["picks"]
        nt = int(js["nt"])
        rhs = rhs_names_of(js)
        for kp in z["prefixes"]:
            kp = int(kp)
            if kp == 0 or f"y_{kp}" not in z.files:  # empty design (no data): nothing to evaluate
                continue
            rel = kp - int(js["n_forced"])
            if only_prefixes is not None and rel not in only_prefixes:
                continue
            name = f"{js['setup']}/{js['group']}/{js['branch']['name']}/{kp}"
            if rel == 0 and int(js["n_forced"]) > 0:  # the group's forced prefix: same for every branch
                name = f"{js['setup']}/{js['group']}/forced/{kp}"
                if name in seen:
                    continue
            seen.add(name)
            if names_only:
                cfgs.append(dict(name=name, path=p, nrhs=len(rhs)))
                continue
            y = z[f"y_{kp}"].reshape(kp, nt, -1)
            ch = picks[:kp]
            if f"extra_channels_{kp}" in z.files:  # velocity rows eliminated analytically
                ex = z[f"extra_channels_{kp}"]
                y = np.concatenate([y, z[f"y_extra_{kp}"].reshape(len(ex), nt, -1)])
                ch = np.concatenate([ch, ex])
            assert y.shape[2] == len(rhs), (p, y.shape, len(rhs))
            c = dict(name=name, setup=js["setup"], lag=js["pressure"] == "lag", nt=nt, channels=ch, y=y,
                     vw=float(js.get("vel_noise_ratio", 1.0)) ** -0.5, rhs=rhs)
            cfgs.append(transform(c) if transform else c)
    return cfgs


def compact(c):
    """Config -> compact inputs (the dense y is dropped):
      xp (r, |P|, nt) float32   pressure solution of the pressure channels P,
      yp (r, |P|, nt) fp64      -rho g sum_{t >= l} y(t) for Lagrangian pressure (else None),
      yv (r, |V|, nt) fp64      alpha^-1/2 y of the velocity channels (sensors V - 600) (else None).
    Exactly the values build_inputs writes into the dense arrays."""
    ch = np.asarray(c["channels"], dtype=np.int64)
    y = c.pop("y")
    nt = c["nt"]
    pm = ch < N
    yP = np.ascontiguousarray(y[pm].transpose(2, 0, 1))  # (r, |P|, nt)
    c["P"], c["V"] = ch[pm], ch[~pm] - N
    assert len(set(c["P"].tolist())) == len(c["P"]) and len(set(c["V"].tolist())) == len(c["V"])
    c["nrhs"] = y.shape[2]
    c["xp"] = yP.astype(np.float32)
    c["yp"] = np.ascontiguousarray(-(co.RHO_G * np.cumsum(yP[:, :, ::-1], axis=-1)[:, :, ::-1])) \
        if (c["lag"] and pm.any()) else None
    c["yv"] = np.ascontiguousarray(c.get("vw", 1.0) * y[~pm].transpose(2, 0, 1)) if (~pm).any() else None
    assert nt <= NT
    return c


def vector_offsets(cfgs):
    """First vector index of every config (vectors = all columns of all configs, config-major)."""
    return np.concatenate([[0], np.cumsum([c["nrhs"] if "nrhs" in c else c["y"].shape[2] for c in cfgs])]).astype(np.int64)


def _pieces(cfgs, offs, b0, b1):
    """(config, its column range e0:e1, batch rows r0:r1) of the vectors b0:b1."""
    a = max(0, int(np.searchsorted(offs, b0, side="right")) - 1)
    while a < len(cfgs) and offs[a] < b1:
        e0, e1 = max(b0, offs[a]) - offs[a], min(b1, offs[a + 1]) - offs[a]
        if e1 > e0:
            yield cfgs[a], int(e0), int(e1), int(offs[a] + e0 - b0), int(offs[a] + e1 - b0)
        a += 1


def batch_inputs(cfgs, offs, b0, b1, dev, what="xp"):
    """Dense inputs of the vectors b0:b1 on ``dev`` from compact configs: what = "xp" -> (b, 600, 420) float32;
    "y" -> ((b, 600, 420) fp64, any nonzero).  Same values as build_inputs()[b0:b1]."""
    b = b1 - b0
    if what == "xp":
        out = torch.zeros((b, N, NT), dtype=torch.float32, device=dev)
        for c, e0, e1, r0, r1 in _pieces(cfgs, offs, b0, b1):
            if len(c["P"]):
                out[r0:r1, torch.as_tensor(c["P"], device=dev), : c["nt"]] = torch.from_numpy(c["xp"][e0:e1]).to(dev)
        return out
    out = torch.zeros((b, N, NT), dtype=torch.float64, device=dev)
    nz = False
    for c, e0, e1, r0, r1 in _pieces(cfgs, offs, b0, b1):
        nt = c["nt"]
        if c["yp"] is not None:
            out[r0:r1, torch.as_tensor(c["P"], device=dev), :nt] = torch.from_numpy(c["yp"][e0:e1]).to(dev)
            nz = True
        if c["yv"] is not None:
            iv = torch.as_tensor(c["V"], device=dev)
            out[r0:r1, iv, :nt] = out[r0:r1, iv, :nt] + torch.from_numpy(c["yv"][e0:e1]).to(dev)
            nz = True
    return out, nz


def build_inputs(cfgs, nrhs=None):
    """Xp (Bt, 600, 420), Y (Bt, 600, 420): pressure solution and the gamma-column coefficients (dense, host;
    every column of every config's y is one vector; nrhs, if given, must equal the number of columns)."""
    cc = [compact(dict(c)) for c in cfgs]
    if nrhs is not None:
        assert all(c["nrhs"] == nrhs for c in cc), "nrhs differs from the solutions' columns"
    offs = vector_offsets(cc)
    Xp = batch_inputs(cc, offs, 0, int(offs[-1]), "cpu", "xp").numpy()
    Y = batch_inputs(cc, offs, 0, int(offs[-1]), "cpu", "y")[0].numpy()
    return Xp, Y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("branches", nargs="+", help="branch .json files of run_study.py (globs allowed)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--s", type=float, default=1e4)
    ap.add_argument("--chunk", type=int, default=2048, help="mesh nodes per slab")
    ap.add_argument("--batch", type=int, default=512, help="design vectors per GEMM batch")
    ap.add_argument("--max-nodes", type=int, default=None, help="testing: only the first nodes")
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--dump", default=None, help="testing: save m of this design (first column, rank 0, first slab) to <out>.dump.npy")
    ap.add_argument("--no_mpi", action="store_true")
    args = ap.parse_args()
    if args.no_mpi:
        import block_greedy as bg

        comm = bg.SerialComm()
        SUM = None
    else:
        from mpi4py import MPI

        comm, SUM = MPI.COMM_WORLD, MPI.SUM
    rank, size = comm.Get_rank(), comm.Get_size()
    dev = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    torch.set_grad_enabled(False)
    t00 = time.time()

    def log(*a):
        if rank == 0:
            print(f"[{time.time() - t00:8.1f}s]", *a, flush=True)

    paths = sorted(set(sum([glob.glob(p) for p in args.branches], [])))
    cfgs = load_configs(paths, transform=compact)
    names = [c["name"] for c in cfgs]
    offs = vector_offsets(cfgs)
    Bt = int(offs[-1])
    nbytes = sum(sum(c[k].nbytes for k in ("xp", "yp", "yv") if c[k] is not None) for c in cfgs)
    log(f"{len(cfgs)} designs ({Bt} vectors) from {len(paths)} branch files; compact inputs {nbytes / 1e9:.2f} GB per rank")
    import h5py

    with h5py.File(co.MAIN + "/m_true_reindex.h5", "r") as h:
        mt_d = h["vec"]
        nm = int(mt_d.attrs["n_param"])
        assert int(mt_d.attrs["param_steps"]) == NT
        mt_off = mt_d.id.get_offset()
    mt_path = co.MAIN + "/m_true_reindex.h5"
    nm_use = nm if args.max_nodes is None else min(nm, args.max_nodes)
    bounds = np.linspace(0, nm_use, size + 1).astype(np.int64)
    x0, x1 = int(bounds[rank]), int(bounds[rank + 1])
    files = [tree_file(i, nm) for i in range(N)]
    fds = [os.open(p, os.O_RDONLY) for p, _ in files]
    n_cfs = sum(1 for p, _ in files if p.startswith(co.CFS))
    log(f"tree: {N - n_cfs} vectors on scratch, {n_cfs} on CFS; n_param {nm}, using {nm_use}")
    mtfd = os.open(mt_path, os.O_RDONLY)
    hg = h5py.File(co.OUT + "/gamma_rstar_600_sensors.h5", "r")
    gam_d = hg["mat"]
    assert gam_d.shape == (nm, N)
    pool = ThreadPoolExecutor(args.threads)
    nf = 1024
    s = args.s

    def read_slab(xa, xb):
        G = np.empty((N, xb - xa, NT), dtype=np.float64)

        def one(i):
            G[i] = co._pread(fds[i], 8 * (xb - xa) * NT, files[i][1] + 8 * xa * NT).reshape(xb - xa, NT)

        list(pool.map(one, range(N)))
        mt = co._pread(mtfd, 8 * (xb - xa) * NT, mt_off + 8 * xa * NT).reshape(xb - xa, NT)
        gam = gam_d[xa:xb, :]
        return G, mt, gam

    def cumtrapz(v):  # along the last axis, initial 0
        mid = 0.5 * (v[..., 1:] + v[..., :-1])
        return torch.cat([torch.zeros_like(v[..., :1]), torch.cumsum(mid, dim=-1)], dim=-1)

    err_int = torch.zeros(Bt, dtype=torch.float64, device=dev)
    err_st = torch.zeros(Bt, dtype=torch.float64, device=dev)
    nrm = torch.zeros(2, dtype=torch.float64, device=dev)  # |J m_true|^2, |m_true|^2
    slabs = [(a, min(a + args.chunk, x1)) for a in range(x0, x1, args.chunk)]
    fut = pool.submit(read_slab, *slabs[0]) if slabs else None
    t_io = t_gpu = 0.0
    for si, (xa, xb) in enumerate(slabs):
        t1 = time.time()
        G, mt, gam = fut.result()
        t_io += time.time() - t1
        if si + 1 < len(slabs):
            fut = pool.submit(read_slab, *slabs[si + 1])
        t2 = time.time()
        c = xb - xa
        Gh = torch.fft.rfft(torch.from_numpy(G).to(dev, torch.float32), n=nf, dim=-1)  # (N, c, F)
        Gh = Gh.permute(2, 0, 1).conj().contiguous()  # (F, N, c)
        del G
        mtt = torch.from_numpy(mt).to(dev)
        Jmt = cumtrapz(mtt)
        nrm[0] += (Jmt * Jmt).sum()
        nrm[1] += (mtt * mtt).sum()
        gt = torch.from_numpy(np.ascontiguousarray(gam)).to(dev)  # (c, N) fp64
        for b0 in range(0, Bt, args.batch):
            b1 = min(Bt, b0 + args.batch)
            xp = batch_inputs(cfgs, offs, b0, b1, dev, "xp")
            Xh = torch.fft.rfft(xp, n=nf, dim=-1).permute(2, 0, 1).contiguous()  # (F, b, N)
            Mh = torch.bmm(Xh, Gh)  # (F, b, c): sum_i conj(Ghat_i) Xhat_i  -> correlation
            del Xh
            m = torch.fft.irfft(Mh.permute(1, 2, 0), n=nf, dim=-1)[..., :NT].to(torch.float64)  # (b, c, NT)
            del Mh
            y, ynz = batch_inputs(cfgs, offs, b0, b1, dev, "y")  # (b, N, NT)
            if ynz:  # all zero (Eulerian pressure only): adding the zero product changes no value
                m += torch.einsum("xi,bil->bxl", gt, y)
            m *= s
            if args.dump and si == 0 and rank == 0 and args.dump in names:
                bd = int(offs[names.index(args.dump)])
                if b0 <= bd < b1:
                    np.save(args.out + ".dump.npy", m[bd - b0].cpu().numpy())
            m -= mtt[None]
            err_st[b0:b1] += (m * m).sum((1, 2))
            Jm = cumtrapz(m)
            err_int[b0:b1] += (Jm * Jm).sum((1, 2))
            del m, Jm, y
        t_gpu += time.time() - t2
        if rank == 0 and (si % 5 == 0 or si == len(slabs) - 1):
            import resource

            log(f"rank0 slab {si + 1}/{len(slabs)} io-wait {t_io:.0f}s gpu {t_gpu:.0f}s "
                f"(host peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.1f} GB)")
    out = np.concatenate([err_int.cpu().numpy(), err_st.cpu().numpy(), nrm.cpu().numpy()])
    tot = np.empty_like(out)
    if size > 1:
        comm.Allreduce(out, tot, op=SUM)
    else:
        tot[:] = out
    if rank == 0:
        ei, es, n2 = tot[:Bt], tot[Bt : 2 * Bt], tot[2 * Bt :]
        res = {}
        for a, (nme, c) in enumerate(zip(names, cfgs)):
            o = int(offs[a])
            r = {f"m_int_rel_err_{col}": float(np.sqrt(ei[o + e] / n2[0])) for e, col in enumerate(c["rhs"])}
            r.update({f"m_rel_err_{col}": float(np.sqrt(es[o + e] / n2[1])) for e, col in enumerate(c["rhs"])})
            res[nme] = r
        meta = {"n_nodes_used": nm_use, "n_param": nm, "s": s, "branch_files": paths, "seconds": time.time() - t00,
                "tree": TREE, "note": "time-integrated = cumulative trapezoid in time, l2 over all steps x nodes"}
        with open(args.out + ".tmp", "w") as fh:  # the collectors read every param_errors*.json: never a partial file
            json.dump({"meta": meta, "errors": res}, fh, indent=1)
        os.replace(args.out + ".tmp", args.out)
        log(f"wrote {args.out}")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        if "--no_mpi" not in sys.argv:
            from mpi4py import MPI

            MPI.COMM_WORLD.Abort(1)
        raise
