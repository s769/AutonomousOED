#!/usr/bin/env python
"""Time-weighted parameter-space matrices G W G^* for the displacement A objectives (adisp, ahist).

Math: lagrangian/DISP_GOAL.md.  For two pressure rows (i, t), (j, t') with prior-smoothed adjoint lag
vectors g_i(l) (Lagrangian: g_i(l) - rho g Gamma e_{x_i}) and the raw lag Gram R_ij[a, b] = <g_i(a), g_j(b)>,

    M      [t, t'] = sum_{tau <= min(t, t')} R[t - tau, t' - tau]       (build_gram.py: G G^*, W = I)
    M^disp [t, t'] = sum_{a <= t, b <= t'} R[a, b] = <c_i(t), c_j(t')>,  c_i(t) = sum_{l <= t} g_i(l)
           (= G D D^* G^*, D^* m = sum_tau m(., tau): the final displacement, W = 1 1^T)
    M^hist [t, t'] = sum_{t'' < Np} <c_i(t) - c_i(t - t'' - 1), c_j(t') - c_j(t' - t'' - 1)>     (c(<0) = 0)
           (= G C^* C G^*, (C m)(t'') = sum_{tau <= t''} m(., tau): the displacement history, W = C^T C)

Both follow from M itself without the raw Gram (no differencing, no cancellation):
    M^disp[t, t'] = sum_{b <= t'} M[t, b] + sum_{a < t} M[a, t']                     (disp_from_m)
      (the rectangle [0, t] x [0, t'] of R is the union of the diagonals that end on its last row or
       last column, and M at the end point of a diagonal is the sum of R along it)
    M^hist[t, t'] = Np Q[t, t'] - sum_{b < t'} Q[t, b] - sum_{a < t} Q[a, t']
                    + sum_{d = 1}^{min(t, t')} Q[t - d, t' - d],          Q = M^disp     (hist_from_disp)
Both only use entries at indices <= (t, t'), so the 256-step window is the leading block of the 420-step
matrix (Np stays the 420 parameter steps), and the Lagrangian files come from the Lagrangian M
(M_eul - build_m_inputs.lagrangian_correction with a2, gamma2), exactly as for standard A.

One pass over the fp64 primary M_eul_nt420_2d.h5 (pread of its pre-allocated chunks) writes every
requested (kind, pressure, window) file as fp32 (default; --dtype float64 for fp64 copies) 2-D chunked HDF5
with pre-allocated chunks (build_gram.create_output, pwrite), attribute time_weight = ones | hist.  The
chunk offsets of the primary are read from <src>.chunk_offsets.npy, or (--src-offsets FILE, created from the
primary's chunk index when missing) from another location when the source directory is read-only.  Row strips are dealt out over SLURM tasks;
a marker per strip makes the run restartable.

    python build_m_weighted.py create [--kinds disp hist] [--dtype float64]  (once, before the run)
    srun -n P python build_m_weighted.py run --work DIR [--kinds disp hist]
    python build_m_weighted.py verify --work DIR                            (all strips done, attrs)
"""
import argparse, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import h5py

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lagr_common as lc  # noqa: E402

NS, NT = 600, 420
KIND_WEIGHT = {"disp": "ones", "hist": "hist"}
DTYPE_CODE = {"float32": "f4", "float64": "f8"}  # output storage (build_gram.create_output codes)
t00 = time.time()


def log(*a):
    print(f"[{time.time() - t00:8.1f}s]", *a, flush=True)


# --------------------------------------------------------------------------------------------
# the transforms (pure numpy on the last two axes = row time t, column time t' of each block)
# --------------------------------------------------------------------------------------------
def disp_from_m(M):
    """M^disp from the (diagonal-cumsum) M blocks: Q[t, t'] = sum_{b <= t'} M[t, b] + sum_{a < t} M[a, t']."""
    return np.cumsum(M, axis=-1) + (np.cumsum(M, axis=-2) - M)


def disp_from_raw(R):
    """M^disp from the raw lag Gram: the 2-D cumulative sum (reference / tree recomputation)."""
    return np.cumsum(np.cumsum(R, axis=-2), axis=-1)


def hist_from_disp(Q, np_steps):
    """M^hist from M^disp, Np = np_steps parameter steps (>= the window)."""
    assert np_steps >= max(Q.shape[-2:])
    H = float(np_steps) * Q - (np.cumsum(Q, axis=-1) - Q) - (np.cumsum(Q, axis=-2) - Q)
    H[..., 1:, 1:] += diag_cumsum_np(Q)[..., :-1, :-1]  # sum_{d >= 1} Q[t - d, t' - d]
    return H


def diag_cumsum_np(R):
    """M from the raw lag Gram (reference): M[t, t'] = sum_{tau <= min} R[t - tau, t' - tau]."""
    out = R.copy()
    for t in range(1, R.shape[-2]):
        out[..., t, 1:] += out[..., t - 1, :-1]
    return out


# --------------------------------------------------------------------------------------------
def out_path(out_dir, kind, pressure, nt):
    return f"{out_dir}/M_{kind}_{pressure}_nt{nt}_2d.h5"


def outputs(args):
    return [(k, p, nt) for k in args.kinds for p in args.pressures for nt in args.windows]


def open_retry(path, tries=30):
    """h5py.File(path, "r"), retried: a file just created on another node can briefly show a short size on Lustre."""
    for n in range(tries):
        try:
            return h5py.File(path, "r")
        except OSError:
            if n == tries - 1:
                raise
            time.sleep(2)


def cmd_create(args):
    import build_gram as bg
    if getattr(args, "src_offsets", None):  # once here, not in every task of the run
        src_offsets(args.src, args.src_offsets)
    for kind, p, nt in outputs(args):
        path = out_path(args.out_dir, kind, p, nt)
        attrs = dict(time_weight=KIND_WEIGHT[kind], lagrangian=int(p == "lag"), param_steps=NT, source=args.src,
                     builder="build_m_weighted.py", kind=kind)
        bg.create_output(path, NS, nt, attrs=attrs, stripe=args.stripe, dtype=DTYPE_CODE[args.dtype])
        os.system(f"chgrp m5080 {path} {path}.chunk_offsets.npy 2>/dev/null; chmod g+rw {path} {path}.chunk_offsets.npy")


def read_strip(fd, offs, i, nt, pool):
    """Row strip i of the primary, (NS, nt, nt) [j, t, t'], from its pre-allocated (nt, nt) chunks."""
    strip = np.empty((NS, nt, nt))

    def one(j):
        b = strip[j]
        mv = memoryview(b).cast("B")
        got = 0
        while got < mv.nbytes:
            n = os.preadv(fd, [mv[got:]], int(offs[i, j]) + got)
            if n <= 0:
                raise IOError(f"short read strip {i} block {j}")
            got += n

    list(pool.map(one, range(NS)))
    return strip  # [j, t, t']


def write_strip(fd, offs, i, X, nt, pool, dtype=np.float32):
    """X: (NS, NT, NT) [j, t, t'] (fp64); writes the leading (nt, nt) of every block in dtype (default fp32)."""
    blocks = np.ascontiguousarray(X[:, :nt, :nt], dtype=dtype)
    futs = [pool.submit(os.pwrite, fd, blocks[j].data, int(offs[i, j])) for j in range(NS)]
    for f in futs:
        assert f.result() == nt * nt * blocks.itemsize


def src_offsets(src, path=None):
    """(NS, NS) byte offsets of the (NT, NT) chunks of the primary: <src>.chunk_offsets.npy (build_gram), or
    ``path``, written from the chunk index of the primary when it does not exist yet (read-only source tree)."""
    path = path or src + ".chunk_offsets.npy"
    if os.path.exists(path):
        return np.load(path)
    offs = -np.ones((NS, NS), dtype=np.int64)
    with h5py.File(src, "r") as h:
        def cb(info):
            r, c = info.chunk_offset
            assert info.size == NT * NT * 8 and info.filter_mask == 0
            offs[r // NT, c // NT] = info.byte_offset

        h["M_matrix"].id.chunk_iter(cb)
    assert (offs >= 0).all()
    tmp = f"{path}.tmp{os.getpid()}.npy"
    np.save(tmp, offs)
    os.replace(tmp, path)
    return offs


def cmd_run(args):
    import build_m_inputs as bmi
    rank = int(os.environ.get("SLURM_PROCID", 0))
    world = int(os.environ.get("SLURM_NTASKS", 1))
    os.makedirs(args.work, exist_ok=True)
    with h5py.File(args.src, "r") as h:
        d = h["M_matrix"]
        assert d.shape == (NS * NT, NS * NT) and d.dtype == np.float64 and d.chunks == (NT, NT), (d.shape, d.dtype, d.chunks)
        assert str(d.attrs.get("time_weight", "identity")) == "identity"
    offs_src = src_offsets(args.src, args.src_offsets)
    out_dt = np.dtype(args.dtype)
    fd_src = os.open(args.src, os.O_RDONLY)
    outs = {}
    for kind, p, nt in outputs(args):
        path = out_path(args.out_dir, kind, p, nt)
        with open_retry(path) as h:  # the blocks are written in --dtype: the file must have that dtype
            assert h["M_matrix"].dtype == out_dt and h["M_matrix"].chunks == (nt, nt), (path, h["M_matrix"].dtype)
        outs[(kind, p, nt)] = (os.open(path, os.O_WRONLY), np.load(path + ".chunk_offsets.npy"))
    rg = lc.rho_g()
    if "lag" in args.pressures:
        a2 = np.load(args.a2)["a2_tensor"]
        g2 = np.load(args.gamma2)["gamma2"]
        assert a2.shape == (NS, NS, NT) and g2.shape == (NS, NS)
    pool = ThreadPoolExecutor(args.threads)
    todo = [i for i in range(NS) if not os.path.exists(f"{args.work}/strip_{i:03d}.done")]
    mine = todo[rank::world]
    log(f"rank {rank}/{world} on {os.uname().nodename}: {len(todo)} strips left, mine {len(mine)}")
    for n, i in enumerate(mine):
        t0 = time.time()
        ME = read_strip(fd_src, offs_src, i, NT, pool)  # [j, t, t'] fp64
        tr = time.time() - t0
        info = dict(strip=i, host=os.uname().nodename, job=os.environ.get("SLURM_JOB_ID"))
        for p in args.pressures:
            X = ME if p == "eul" else ME - bmi.lagrangian_correction(a2, g2, i, NT, rg).transpose(1, 0, 2)
            Q = disp_from_m(X)
            res = {"disp": Q}
            if "hist" in args.kinds:
                res["hist"] = hist_from_disp(Q, NT)
            for kind in args.kinds:
                Y = res[kind]
                assert np.isfinite(Y).all(), (i, p, kind)
                info[f"max_{kind}_{p}"] = float(np.abs(Y).max())
                for nt in args.windows:
                    fd, offs = outs[(kind, p, nt)]
                    write_strip(fd, offs, i, Y, nt, pool, out_dt)
            del X, Q, res
        for fd, _ in outs.values():
            os.fsync(fd)
        info.update(read_s=round(tr, 2), total_s=round(time.time() - t0, 2))
        json.dump(info, open(f"{args.work}/strip_{i:03d}.done", "w"))
        if n % 5 == 0 or n == len(mine) - 1:
            log(f"strip {i} ({n + 1}/{len(mine)}): {json.dumps(info)}")
    for fd, _ in outs.values():
        os.close(fd)
    os.close(fd_src)
    log("rank finished")


def cmd_verify(args):
    missing = [i for i in range(NS) if not os.path.exists(f"{args.work}/strip_{i:03d}.done")]
    print(f"strips done: {NS - len(missing)}/{NS}" + (f", missing {missing[:20]}" if missing else ""))
    bad = 0
    for kind, p, nt in outputs(args):
        path = out_path(args.out_dir, kind, p, nt)
        with h5py.File(path, "r") as h:
            d = h["M_matrix"]
            if d.dtype != np.dtype(args.dtype) or d.chunks != (nt, nt):
                print(f"{path}: dtype {d.dtype}, chunks {d.chunks}; expected {args.dtype}, ({nt}, {nt})")
                bad += 1
            print(path, d.shape, d.dtype, d.chunks, {k: (v.decode() if isinstance(v, bytes) else v) for k, v in d.attrs.items()},
                  f"{os.path.getsize(path) / 1e9:.1f} GB")
    return 0 if not (missing or bad) else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("create", "run", "verify"))
    ap.add_argument("--src", default=lc.OUT + "/M_eul_nt420_2d.h5")
    ap.add_argument("--out-dir", default=lc.OUT)
    ap.add_argument("--kinds", nargs="+", default=["disp"], choices=("disp", "hist"))
    ap.add_argument("--pressures", nargs="+", default=["eul", "lag"], choices=("eul", "lag"))
    ap.add_argument("--windows", type=int, nargs="+", default=[420, 256])
    ap.add_argument("--a2", default=lc.OUT + "/a2_tensor_600_sensors.npz")
    ap.add_argument("--gamma2", default=lc.OUT + "/gamma2_red_600_sensors.npz")
    ap.add_argument("--work", default=None)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--stripe", type=int, default=32)
    ap.add_argument("--dtype", choices=tuple(DTYPE_CODE), default="float32", help="storage of the output files")
    ap.add_argument("--src-offsets", default=None,
                    help="chunk offsets of --src (default <src>.chunk_offsets.npy; created here if missing)")
    args = ap.parse_args()
    if args.cmd != "create" and not args.work:
        ap.error("--work is required")
    sys.exit({"create": cmd_create, "run": cmd_run, "verify": cmd_verify}[args.cmd](args) or 0)


if __name__ == "__main__":
    main()
