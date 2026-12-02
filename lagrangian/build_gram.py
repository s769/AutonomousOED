#!/usr/bin/env python
"""Exact parameter-space matrix M = G G^* (and K-type products F G^*) from trees of adjoint vectors.

Each tree holds one HDF5 file per sensor (dataset ``vec``, n_param blocks of param_steps doubles,
node-major: vec[n*nt:(n+1)*nt] is the lag series at mesh node n).  For sensors i, j

    Gram_ij[a, b] = <a_i(a), b_j(b)>                       (Euclidean dot over mesh nodes)
    M[(i,t),(j,t')] = sum_{tau=0}^{min(t,t')} Gram_ij[t-tau, t'-tau]

(diagonal cumulative sum of the lag Gram; the convention was verified by reproducing blocks of
K_prior_4_2d_rebuilt.h5 = F G^* with a = p2o_reindex, b = p2o_prior_4_reindex: see ``validate``).

Computation: the 600 sensors are split into blocks of ``--block`` sensors; a task (one GPU) owns a
tile (I, J), I <= J, keeps the (|I| nt) x (|J| nt) Gram tile on the GPU and streams the mesh-node
dimension in slabs of ``--chunk`` nodes, so every file of I and J is read exactly once per tile
(plain pread at the dataset offset, many files concurrently, double-buffered pinned host memory).
The finished tile is cumsummed on the GPU and written with pwrite straight into the pre-allocated
chunks of the final 2-D HDF5 file (``create`` allocates every (nt, nt) chunk up front and records the
byte offsets), block (i, j) for i <= j and its transpose at (j, i).  Tiles are independent; a done
marker per tile makes the run restartable (re-run the same command).

Diagonal tiles optionally also accumulate the velocity cross tensors
    a2[i, j, lag]   = <g_i(lag), rstar_j>      (rstar = gamma_rstar_600_sensors.h5)
    achk[i, j, lag] = <g_i(lag), e_{x_j}>      (same GEMM path with unit vectors; must equal a_tensor)

Sub-commands: validate | create | run | assemble-velocity | check
"""
import argparse, os, sys, time, json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import h5py
import lagr_common as lc

NS = 600
t00 = time.time()


def log(*a):
    print(f"[{time.time() - t00:8.1f}s]", *a, flush=True)


# --------------------------------------------------------------------------------------------
# input trees (scratch, falling back to the CFS mirror for missing / incomplete files)
# --------------------------------------------------------------------------------------------
class Tree:
    def __init__(self, root, fallback="auto"):
        self.root = root.rstrip("/")
        if fallback == "auto":
            fallback = self.root.replace(lc.FILES, lc.CFS) if self.root.startswith(lc.FILES) else None
        self.roots = [self.root] + ([fallback] if fallback and fallback != self.root else [])
        for r in self.roots:
            if os.path.exists(r + "/binary/meta_adj"):
                m = open(r + "/binary/meta_adj").read().split()
                break
        else:
            raise FileNotFoundError(self.root + "/binary/meta_adj")
        self.nvec, self.n_param, self.nt = int(m[0]), int(m[1]), int(m[2])
        self.prefix, self.ext = m[3], m[4]
        self._cache = {}

    def open(self, k):
        """(fd, byte offset of the vec data, path) for vector k."""
        if k in self._cache:
            return self._cache[k]
        nbytes = self.n_param * self.nt * 8
        for r in self.roots:
            p = f"{r}/binary/{self.prefix}{k:06d}{self.ext}"
            try:
                with h5py.File(p, "r") as h:
                    d = h["vec"]
                    ok = d.shape == (self.n_param * self.nt,) and d.dtype == np.float64 and d.chunks is None
                    off = d.id.get_offset()
                if ok and off is not None and os.path.getsize(p) >= off + nbytes:
                    fd = os.open(p, os.O_RDONLY)
                    self._cache[k] = (fd, off, p)
                    return self._cache[k]
            except (OSError, KeyError):
                pass
        raise FileNotFoundError(f"vector {k} not found complete under {self.roots}")

    def close(self):
        for fd, _, _ in self._cache.values():
            os.close(fd)
        self._cache.clear()


def contiguous_offset(path, dset):
    with h5py.File(path, "r") as h:
        d = h[dset]
        assert d.chunks is None and d.dtype == np.float64, (d.chunks, d.dtype)
        return d.id.get_offset(), d.shape


def pread_into(fd, arr, off):
    mv = memoryview(arr).cast("B")
    got = 0
    while got < mv.nbytes:
        n = os.preadv(fd, [mv[got:]], off + got)
        if n <= 0:
            raise IOError(f"short read fd={fd} off={off + got}")
        got += n


# --------------------------------------------------------------------------------------------
# GPU tile engine
# --------------------------------------------------------------------------------------------
def gram_tile(rows, cols, tree_a, tree_b, dev, chunk=2048, threads=24, rstar=None, unit_idx=None, tag=""):
    """Raw lag-Gram tile on the GPU: T[(i,a),(j,b)] = <A_i(a), B_j(b)>, shape (|rows| nt, |cols| nt).
    rstar: optional (fd, offset, ncols) of a contiguous (n_param, ncols) matrix; unit_idx: mesh
    indices of unit vectors.  If given, also returns V = A_rows^T [rstar | E] of shape (|rows| nt, ncols + |unit_idx|).
    """
    import torch
    nt, n_param = tree_a.nt, tree_a.n_param
    assert tree_b.nt == nt and tree_b.n_param == n_param
    same = (tree_a is tree_b) and list(rows) == list(cols)
    bI, bJ = len(rows), len(cols)
    srcA = [tree_a.open(i) for i in rows]
    srcB = srcA if same else [tree_b.open(j) for j in cols]
    pin = lambda shape: torch.empty(shape, dtype=torch.float64, pin_memory=True)
    hA = [pin((bI, chunk, nt)) for _ in range(2)]
    hB = hA if same else [pin((bJ, chunk, nt)) for _ in range(2)]
    gA = torch.empty((bI, chunk, nt), dtype=torch.float64, device=dev)
    gAt = torch.empty((bI * nt * chunk,), dtype=torch.float64, device=dev)
    if not same:
        gB = torch.empty((bJ, chunk, nt), dtype=torch.float64, device=dev)
        gBt = torch.empty((bJ * nt * chunk,), dtype=torch.float64, device=dev)
    T = torch.zeros((bI * nt, bJ * nt), dtype=torch.float64, device=dev)
    nv = 0
    if rstar is not None:
        fdY, offY, ny = rstar
        hY = [pin((chunk, ny)) for _ in range(2)]
        nv = ny + (len(unit_idx) if unit_idx is not None else 0)
        V = torch.zeros((bI * nt, nv), dtype=torch.float64, device=dev)
        uidx = torch.as_tensor(np.asarray(unit_idx, dtype=np.int64), device=dev) if unit_idx is not None else None
    events = [torch.cuda.Event(), torch.cuda.Event()]
    slabs = [(n0, min(n_param, n0 + chunk)) for n0 in range(0, n_param, chunk)]
    pool = ThreadPoolExecutor(threads)
    rowb = nt * 8

    def submit(s, k):
        n0, n1 = slabs[s]
        cs = n1 - n0
        fut = [pool.submit(pread_into, fd, hA[k][a, :cs].numpy(), off + n0 * rowb) for a, (fd, off, _) in enumerate(srcA)]
        if not same:
            fut += [pool.submit(pread_into, fd, hB[k][b, :cs].numpy(), off + n0 * rowb) for b, (fd, off, _) in enumerate(srcB)]
        if rstar is not None:
            fut.append(pool.submit(pread_into, fdY, hY[k][:cs].numpy(), offY + n0 * ny * 8))
        return fut

    t0 = time.time()
    tio = 0.0
    fut = submit(0, 0)
    for s, (n0, n1) in enumerate(slabs):
        k = s % 2
        cs = n1 - n0
        tw = time.time()
        for f in fut:
            f.result()
        tio += time.time() - tw
        if s + 1 < len(slabs):
            events[(s + 1) % 2].synchronize()  # H2D of slab s-1 finished -> its host buffer is free
            fut = submit(s + 1, (s + 1) % 2)
        gA[:, :cs].copy_(hA[k][:, :cs], non_blocking=True)
        if not same:
            gB[:, :cs].copy_(hB[k][:, :cs], non_blocking=True)
        if rstar is not None:
            Y = torch.empty((cs, nv), dtype=torch.float64, device=dev)
            Y[:, :ny].copy_(hY[k][:cs], non_blocking=True)
        events[k].record()
        At = gAt[:bI * nt * cs].view(bI, nt, cs)
        At.copy_(gA[:, :cs].permute(0, 2, 1))
        At = At.view(bI * nt, cs)
        if same:
            Bt = At
        else:
            Bt = gBt[:bJ * nt * cs].view(bJ, nt, cs)
            Bt.copy_(gB[:, :cs].permute(0, 2, 1))
            Bt = Bt.view(bJ * nt, cs)
        T.addmm_(At, Bt.T)
        if rstar is not None:
            if uidx is not None:
                Y[:, ny:].zero_()
                m = (uidx >= n0) & (uidx < n1)
                cols_in = torch.nonzero(m).flatten()
                Y[uidx[cols_in] - n0, ny + cols_in] = 1.0
            V.addmm_(At, Y)
        if s % 100 == 0 or s == len(slabs) - 1:
            torch.cuda.synchronize(dev)
            el = time.time() - t0
            nb = (n1 * rowb) * (bI + (0 if same else bJ))
            log(f"{tag} slab {s + 1}/{len(slabs)}: {el:.0f}s, read {nb / 1e9:.0f} GB ({nb / 1e9 / max(el, 1e-9):.2f} GB/s), waiting on I/O {tio:.0f}s")
    torch.cuda.synchronize(dev)
    pool.shutdown()
    del gA, gAt
    return (T, V) if rstar is not None else (T, None)


def diag_cumsum_(T, bI, bJ, nt):
    """In place: T[(i,t),(j,t')] <- sum_{tau<=min(t,t')} T[(i,t-tau),(j,t'-tau)]."""
    T4 = T.view(bI, nt, bJ, nt)
    for t in range(1, nt):
        T4[:, t, :, 1:] += T4[:, t - 1, :, :-1]
    return T


def diag_cumsum_np(G):
    """numpy reference of diag_cumsum_ for one (nt, nt) block."""
    out = G.copy()
    for t in range(1, G.shape[0]):
        out[t, 1:] += out[t - 1, :-1]
    return out


# --------------------------------------------------------------------------------------------
# output file with pre-allocated chunks
# --------------------------------------------------------------------------------------------
def create_output(path, ns, nt, dset="M_matrix", attrs=None, stripe=32, dtype="f8"):
    """Pre-allocated (nt, nt) chunks, fp64 (dtype "f8", default) or fp32 ("f4"); returns their byte offsets."""
    item = {"f8": 8, "f4": 4}[dtype]
    offs_path = path + ".chunk_offsets.npy"
    if os.path.exists(path) and os.path.exists(offs_path):
        log("exists:", path)
        return np.load(offs_path)
    if os.path.exists(path):
        raise SystemExit(f"{path} exists without its offsets file; refusing to touch it")
    if stripe:
        os.system(f"lfs setstripe -c {stripe} -S 16M {path}")
    n = ns * nt
    with h5py.File(path, "w") as h:
        dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        dcpl.set_chunk((nt, nt))
        dcpl.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY)
        dcpl.set_fill_time(h5py.h5d.FILL_TIME_NEVER)
        space = h5py.h5s.create_simple((n, n))
        dsid = h5py.h5d.create(h.id, dset.encode(), h5py.h5t.IEEE_F64LE if item == 8 else h5py.h5t.IEEE_F32LE, space, dcpl=dcpl)
        d = h[dset]
        d.attrs.update(dict(n_obs=ns, obs_steps=nt, reindex=1, factorized=0, prior_scale=1.0, noise_added=0))
        if attrs:
            d.attrs.update(attrs)
        offs = -np.ones((ns, ns), dtype=np.int64)

        def cb(info):
            r, c = info.chunk_offset
            assert info.size == nt * nt * item and info.filter_mask == 0
            offs[r // nt, c // nt] = info.byte_offset

        dsid.chunk_iter(cb)
    assert (offs >= 0).all()
    np.save(offs_path, offs)
    log(f"created {path}: {ns}x{ns} chunks of ({nt},{nt}), size {os.path.getsize(path) / 1e9:.1f} GB")
    return offs


def write_blocks(fd, offs, T_host_row, i, cols, nt, mirror, pool):
    """T_host_row: (nt, len(cols)*nt) numpy row strip of sensor i (after cumsum)."""
    futs = []
    for b, j in enumerate(cols):
        blk = T_host_row[:, b * nt:(b + 1) * nt]
        if j == i:
            blk = 0.5 * (blk + blk.T)
            futs.append(pool.submit(os.pwrite, fd, np.ascontiguousarray(blk).data, int(offs[i, j])))
            continue
        if mirror and j < i:
            continue  # written from the (j, i) block
        futs.append(pool.submit(os.pwrite, fd, np.ascontiguousarray(blk).data, int(offs[i, j])))
        if mirror:
            futs.append(pool.submit(os.pwrite, fd, np.ascontiguousarray(blk.T).data, int(offs[j, i])))
    for f in futs:
        assert f.result() == nt * nt * 8


# --------------------------------------------------------------------------------------------
def cmd_validate(args):
    """Reproduce K blocks: raw Gram of F rows x G cols on the GPU, test index conventions."""
    import torch
    dev = torch.device("cuda", 0)
    ta, tb = Tree(args.tree_a), Tree(args.tree_b)
    nt = ta.nt
    rows, cols = args.rows, args.cols
    log(f"validate rows {rows} ({[ta.open(i)[2] for i in rows]}) cols {cols} ({[tb.open(j)[2] for j in cols]})")
    T, _ = gram_tile(rows, cols, ta, tb, dev, chunk=args.chunk, threads=args.threads, tag="val")
    G = T.cpu().numpy().reshape(len(rows), nt, len(cols), nt)
    Tc = diag_cumsum_(T.clone(), len(rows), len(cols), nt).cpu().numpy().reshape(len(rows), nt, len(cols), nt)
    res = []
    with h5py.File(args.k_file, "r") as h:
        d = h[args.k_dset]
        for a, i in enumerate(rows):
            for b, j in enumerate(cols):
                K = d[i * nt:(i + 1) * nt, j * nt:(j + 1) * nt]
                g = G[a, :, b, :]
                cands = {
                    "cumsum_fwd(gpu)": Tc[a, :, b, :],
                    "cumsum_fwd": diag_cumsum_np(g),
                    "cumsum_fwd_T": diag_cumsum_np(g.T).T,
                    "time_reversed": diag_cumsum_np(g[::-1, ::-1]),
                    "rev_end": diag_cumsum_np(g[::-1, ::-1])[::-1, ::-1],
                }
                sc = np.abs(K).max()
                r = dict(i=i, j=j, scale=float(sc), **{k: float(np.abs(v - K).max() / sc) for k, v in cands.items()})
                log(json.dumps(r))
                res.append(r)
    # also validate the pre-allocated-chunk pwrite path on a small test file
    if args.test_out:
        sens = sorted(set(rows) | set(cols))
        if sorted(rows) == sorted(cols) == sens:
            loc = {s: k for k, s in enumerate(sens)}
            if os.path.exists(args.test_out):
                os.remove(args.test_out)
                os.remove(args.test_out + ".chunk_offsets.npy")
            offs = create_output(args.test_out, len(sens), nt, stripe=0)
            fd = os.open(args.test_out, os.O_WRONLY)
            pool = ThreadPoolExecutor(8)
            for a, i in enumerate(rows):
                strip = Tc[a].reshape(nt, len(cols) * nt)
                cl = [loc[j] for j in cols]
                write_blocks(fd, offs, strip, loc[i], cl, nt, mirror=False, pool=pool)
            os.fsync(fd)
            os.close(fd)
            with h5py.File(args.test_out, "r") as h, h5py.File(args.k_file, "r") as hk:
                W = h["M_matrix"][:]
                err = 0.0
                for a, i in enumerate(sens):
                    for b, j in enumerate(sens):
                        K = hk[args.k_dset][i * nt:(i + 1) * nt, j * nt:(j + 1) * nt]
                        blkw = W[a * nt:(a + 1) * nt, b * nt:(b + 1) * nt]
                        ref = Tc[rows.index(i), :, cols.index(j), :]
                        if i == j:
                            ref = 0.5 * (ref + ref.T)
                        assert np.array_equal(blkw, ref), (i, j)
                        err = max(err, np.abs(blkw - K).max() / np.abs(K).max())
            log(f"pwrite path: test file blocks identical to the computed blocks; max rel err vs K {err:.3e}")
    if args.json:
        json.dump(res, open(args.json, "w"), indent=1)
    log("worst per convention:", {k: max(r[k] for r in res) for k in res[0] if k not in ("i", "j", "scale")})


def tiles_for(block):
    blocks = [list(range(b0, min(NS, b0 + block))) for b0 in range(0, NS, block)]
    tiles = [(I, J) for I in range(len(blocks)) for J in range(I, len(blocks))]
    tiles.sort(key=lambda t: (t[0] == t[1], t))  # off-diagonal (heavier I/O) first
    return blocks, tiles


def cmd_run(args):
    import torch
    rank = int(os.environ.get("SLURM_PROCID", 0))
    world = int(os.environ.get("SLURM_NTASKS", 1))
    lrank = int(os.environ.get("SLURM_LOCALID", 0))
    ngpu = torch.cuda.device_count()
    dev = torch.device("cuda", lrank % ngpu)
    torch.cuda.set_device(dev)
    tree = Tree(args.tree)
    nt = tree.nt
    wd = args.work
    os.makedirs(wd, exist_ok=True)
    offs = np.load(args.out + ".chunk_offsets.npy")
    blocks, tiles = tiles_for(args.block)
    todo = [t for t in tiles if not os.path.exists(f"{wd}/tile_{t[0]}_{t[1]}.done")]
    mine = todo[rank::world]
    log(f"rank {rank}/{world} on {os.uname().nodename} gpu {dev}: {len(todo)}/{len(tiles)} tiles left, mine {mine}")
    rstar = unit_idx = None
    idx600 = np.loadtxt(lc.IDX600, dtype=np.int64)
    if args.rstar:
        offY, shp = contiguous_offset(args.rstar, "mat")
        assert shp == (tree.n_param, NS), shp
        fdY = os.open(args.rstar, os.O_RDONLY)
        rstar = (fdY, offY, NS)
        unit_idx = idx600
    fd = os.open(args.out, os.O_WRONLY)
    pool = ThreadPoolExecutor(16)
    for (I, J) in mine:
        tt = time.time()
        rows, cols = blocks[I], blocks[J]
        diag = I == J
        T, V = gram_tile(rows, cols, tree, tree, dev, chunk=args.chunk, threads=args.threads,
                         rstar=rstar if diag else None, unit_idx=unit_idx, tag=f"tile({I},{J})")
        tg = time.time() - tt
        info = dict(tile=[I, J], rows=[rows[0], rows[-1]], cols=[cols[0], cols[-1]], host=os.uname().nodename,
                    job=os.environ.get("SLURM_JOB_ID"), gram_s=tg)
        if diag:
            # GEMM-level symmetry of the raw Gram: Gram_ij vs Gram_ji^T
            b = len(rows)
            T4 = T.view(b, nt, b, nt)
            asym = 0.0
            for a in range(b):
                asym = max(asym, float((T4[a] - T4[:, :, a, :].permute(2, 0, 1)).abs().max()))
            info["raw_gram_asym_rel"] = asym / float(torch.linalg.vector_norm(T, float("inf")))
            Vh = V.cpu().numpy().reshape(b, nt, -1)
            np.savez(f"{wd}/vel_{I}.npz", rows=np.asarray(rows), a2=Vh[:, :, :NS].transpose(0, 2, 1),
                     achk=Vh[:, :, NS:].transpose(0, 2, 1))
            del V
        diag_cumsum_(T, len(rows), len(cols), nt)
        torch.cuda.synchronize(dev)
        tw = time.time()
        for a, i in enumerate(rows):
            strip = T[a * nt:(a + 1) * nt].cpu().numpy()
            write_blocks(fd, offs, strip, i, cols, nt, mirror=True, pool=pool)
        os.fsync(fd)
        info.update(write_s=time.time() - tw, total_s=time.time() - tt, max_abs=float(torch.linalg.vector_norm(T, float("inf"))))
        del T
        torch.cuda.empty_cache()
        json.dump(info, open(f"{wd}/tile_{I}_{J}.done", "w"))
        log("tile done", json.dumps(info))
    os.close(fd)
    log("rank finished")


def cmd_assemble_velocity(args):
    blocks, _ = tiles_for(args.block)
    nt = 420
    a2 = np.empty((NS, NS, nt))
    achk = np.empty((NS, NS, nt))
    for I, rows in enumerate(blocks):
        z = np.load(f"{args.work}/vel_{I}.npz")
        assert list(z["rows"]) == rows
        a2[rows] = z["a2"]
        achk[rows] = z["achk"]
    a = np.load(lc.FILES + "/a_tensor_600_sensors.npz")["a_tensor"]
    e = np.abs(achk - a).max() / np.abs(a).max()
    log(f"unit-vector path vs a_tensor_600_sensors: max abs {np.abs(achk - a).max():.3e}, rel {e:.3e}")
    # Gamma at sensor nodes: a2 relation check  sum over lag not available; report scale
    np.savez(args.out, a2_tensor=a2, indices=np.loadtxt(lc.IDX600, dtype=np.int64), param_steps=nt)
    log("wrote", args.out, a2.shape, f"max|a2| {np.abs(a2).max():.3e}")


def cmd_check(args):
    """Symmetry on sample blocks, independent recomputation of a few blocks, PD of a principal sub-matrix."""
    rng = np.random.default_rng(args.seed)
    out = {}
    with h5py.File(args.out, "r") as h:
        d = h["M_matrix"]
        nt = int(d.attrs["obs_steps"])  # derived files may keep only the leading nt steps of each block
        log("attrs", dict(d.attrs), d.shape, d.chunks, d.dtype)
        pairs = [(int(i), int(j)) for i, j in rng.integers(0, NS, size=(args.n_sym, 2))]
        pairs += [(0, 599), (119, 120), (599, 0)]
        sym = 0.0
        for i, j in pairs:
            A = d[i * nt:(i + 1) * nt, j * nt:(j + 1) * nt]
            B = d[j * nt:(j + 1) * nt, i * nt:(i + 1) * nt]
            sc = max(np.abs(A).max(), 1e-300)
            sym = max(sym, np.abs(A - B.T).max() / sc)
            assert np.isfinite(A).all() and sc > 0, (i, j)
        out["symmetry_max_rel"] = float(sym)
        log(f"symmetry over {len(pairs)} block pairs: max rel {sym:.3e}")
        sens = sorted(rng.choice(NS, args.n_pd, replace=False).tolist())
        S = lc.read_2d_blocks(args.out, sens, nt, dset="M_matrix").astype(np.float64)
        w = np.linalg.eigvalsh(0.5 * (S + S.T))
        out.update(pd_sensors=sens, pd_eig_min=float(w[0]), pd_eig_max=float(w[-1]))
        log(f"principal sub-matrix sensors {sens}: eig min {w[0]:.3e} max {w[-1]:.3e} (cond {w[-1] / w[0]:.3e})")
        np.linalg.cholesky(0.5 * (S + S.T))
        log("Cholesky OK")
        if args.recompute:
            import torch
            dev = torch.device("cuda", 0)
            tree = Tree(args.tree)
            err = 0.0
            for i, j in args.recompute:
                T, _ = gram_tile([i], [j], tree, tree, dev, chunk=args.chunk, tag=f"re({i},{j})")
                full = tree.nt
                blk = diag_cumsum_(T, 1, 1, full).cpu().numpy()[:nt, :nt]
                if i == j:
                    blk = 0.5 * (blk + blk.T)
                F = d[i * nt:(i + 1) * nt, j * nt:(j + 1) * nt]
                e = np.abs(blk - F).max() / np.abs(F).max()
                err = max(err, e)
                log(f"independent single-pair recomputation ({i},{j}): rel err {e:.3e}")
            out["recompute_max_rel"] = float(err)
    if args.json:
        json.dump(out, open(args.json, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate")
    v.add_argument("--tree-a", default=lc.FILES + "/p2o_reindex")
    v.add_argument("--tree-b", default=lc.FILES + "/p2o_prior_4_reindex")
    v.add_argument("--rows", type=int, nargs="+", required=True)
    v.add_argument("--cols", type=int, nargs="+", required=True)
    v.add_argument("--k-file", default=lc.FILES + "/K_prior_4_2d_rebuilt.h5")
    v.add_argument("--k-dset", default="K_matrix")
    v.add_argument("--test-out", default=None, help="small test HDF5 to exercise the pwrite path (rows == cols)")
    v.add_argument("--json", default=None)
    c = sub.add_parser("create")
    c.add_argument("--out", required=True)
    c.add_argument("--nt", type=int, default=420)
    r = sub.add_parser("run")
    r.add_argument("--tree", default=lc.FILES + "/p2o_prior_4_reindex")
    r.add_argument("--out", required=True)
    r.add_argument("--work", required=True)
    r.add_argument("--block", type=int, default=120)
    r.add_argument("--rstar", default=None, help="gamma_rstar_600_sensors.h5: also build a2 (+ unit-vector check)")
    va = sub.add_parser("assemble-velocity")
    va.add_argument("--work", required=True)
    va.add_argument("--block", type=int, default=120)
    va.add_argument("--out", default=lc.OUT + "/a2_tensor_600_sensors.npz")
    ck = sub.add_parser("check")
    ck.add_argument("--out", required=True)
    ck.add_argument("--tree", default=lc.FILES + "/p2o_prior_4_reindex")
    ck.add_argument("--n-sym", type=int, default=40)
    ck.add_argument("--n-pd", type=int, default=5)
    ck.add_argument("--seed", type=int, default=0)
    ck.add_argument("--recompute", type=lambda s: tuple(int(x) for x in s.split(",")), nargs="*", default=[])
    ck.add_argument("--json", default=None)
    for p in (v, r, ck):
        p.add_argument("--chunk", type=int, default=2048, help="mesh nodes per streamed slab")
        p.add_argument("--threads", type=int, default=24, help="concurrent pread threads")
    args = ap.parse_args()
    if args.cmd == "create":
        create_output(args.out, NS, args.nt, attrs=dict(source="build_gram.py: G G^* from p2o_prior_4_reindex"))
    else:
        {"validate": cmd_validate, "run": cmd_run, "check": cmd_check,
         "assemble-velocity": cmd_assemble_velocity}[args.cmd](args)


if __name__ == "__main__":
    main()
