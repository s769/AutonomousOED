#!/usr/bin/env python
"""fp64 copies of the 2-D chunked operator files that are stored in fp32 (round 2, fp64 re-selection).

Three of the four 2-D K files (K_lag_nt420_2d.h5, K_eul_nt256_2d.h5, K_lag_nt256_2d.h5) and all M files except
M_eul_nt420_2d.h5 were written in fp32 (build_oed_inputs.py / build_m_inputs.py default --dtype float32).  This
tool writes the same matrices in fp64, from the same fp64 sources and with the same arithmetic as those builders:

  kind K   lag_nt420 / lag_nt256   flat AutInv K_prior_4_lagrangian.h5, leading nt steps of every block
                                   (build_oed_inputs.py, flat source)
           eul_nt256               K_prior_4_2d_rebuilt.h5 (2-D), leading 256 steps (build_oed_inputs.py
                                   --eulerian; the source attribute of the fp32 file names this file)
  kind M   eul_nt256               M_eul_nt420_2d.h5 (fp64), leading 256 steps          (build_m_inputs.py)
           lag_nt420 / lag_nt256   the same plus the Lagrangian correction of build_m_inputs.lagrangian_correction
                                   with (a2_tensor, gamma2)                                (build_m_inputs.py)

    python build_2d_fp64.py create --kind K --tag lag_nt420 --out-dir DIR      allocate DIR/K_lag_nt420_2d.h5
    srun -n R python build_2d_fp64.py run --kind K --tag lag_nt420 --out-dir DIR      fill it (restartable)
    srun -n R python build_2d_fp64.py verify --kind K --tag lag_nt420 --out-dir DIR   check it; writes .VERIFIED

create: the dataset (K_matrix / M_matrix, (N, N), chunks (nt, nt), fp64, no filters) is allocated at creation
(H5D_ALLOC_TIME_EARLY, never filled), so every chunk already has its place in the file and the HDF5 metadata is
final.  run: the row blocks are dealt to the tasks (SLURM_PROCID / SLURM_NTASKS, no MPI); each task computes its
row block and writes the raw chunk bytes with pwrite at the offsets HDF5 reports (H5Dget_chunk_info), then
records the row in DIR/<file>.progress/ (a resubmitted run skips finished rows).  Nothing else touches the file
while tasks write, so concurrent tasks on several nodes are safe.
verify (reads through the ordinary h5py API, independent of the writer):
  * every row block against the fp32 file: float32(fp64) == fp32 entry by entry, and the largest relative
    difference |fp64 - fp32| / |fp64| (must be <= 2^-24, the fp32 rounding level);
  * sampled row blocks (all 600 column blocks each) against the fp64 source recomputed here: bitwise equal; for K
    also against the flat AutInv operator (K_prior_4[_lagrangian].h5) directly: bitwise equal for the Lagrangian
    files; for eul_nt256 (source: the rebuilt 2-D file) both the flat block and its transpose are compared.
  Results: DIR/<file>.verify.json; DIR/<file>.VERIFIED only when every check passes.
"""
import argparse
import glob
import json
import os
import socket
import sys
import time

import h5py
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "lagrangian"))
import aoed_paths  # noqa: E402

NS, NT = 600, 420
N = NS * NT
FILES, OUT = aoed_paths.FILES, aoed_paths.OUT
FP32_ULP = 2.0 ** -24 * (1 + 1e-6)  # unit roundoff of fp32 (round to nearest), plus fp64 slack
t00 = time.time()


def log(*a):
    print(f"[{os.environ.get('SLURM_PROCID', '0')} {time.time() - t00:7.1f}s]", *a, flush=True)


def kflat(name):
    """Flat AutInv operator, from the wide-striped copy when AOED_KFLAT_DIR has one (frontier/env.sh)."""
    d = os.environ.get("AOED_KFLAT_DIR")
    if d and os.path.exists(f"{d}/{name}"):
        return f"{d}/{name}"
    return f"{FILES}/{name}"


def spec(kind, tag):
    """Source and reference of one output file."""
    p, nts = tag.split("_nt")
    nt, lag = int(nts), p == "lag"
    if kind == "K" and (p, nt) == ("eul", NT):
        raise SystemExit("K_prior_4_2d_rebuilt.h5 (Eulerian 420 s) is already fp64")
    if kind == "K":
        if (p, nt) == ("eul", NT):
            raise SystemExit("K_prior_4_2d_rebuilt.h5 (Eulerian 420 s) is already fp64")
        if lag:
            src = dict(path=kflat("K_prior_4_lagrangian.h5"), dset="mat", flat=True, lag_corr=False)
        else:
            src = dict(path=f"{FILES}/K_prior_4_2d_rebuilt.h5", dset="K_matrix", flat=False, lag_corr=False)
        flat = kflat("K_prior_4_lagrangian.h5" if lag else "K_prior_4.h5")
        return dict(kind=kind, tag=tag, nt=nt, lag=lag, src=src, flat=flat, dset="K_matrix",
                    ref=f"{OUT}/K_{tag}_2d.h5", name=f"K_{tag}_2d.h5")
    if kind in ("Mdisp", "Mhist"):  # written by lagrangian/build_m_weighted.py --dtype float64; checked here
        w = kind[1:]
        src = dict(path=f"{OUT}/M_eul_nt420_2d.h5", dset="M_matrix", flat=False, lag_corr=lag, weight=w)
        return dict(kind=kind, tag=tag, nt=nt, lag=lag, src=src, flat=None, dset="M_matrix",
                    ref=f"{OUT}/M_{w}_{tag}_2d.h5", name=f"M_{w}_{tag}_2d.h5")
    if (p, nt) == ("eul", NT):
        raise SystemExit("M_eul_nt420_2d.h5 is already fp64")
    src = dict(path=f"{OUT}/M_eul_nt420_2d.h5", dset="M_matrix", flat=False, lag_corr=lag)
    return dict(kind=kind, tag=tag, nt=nt, lag=lag, src=src, flat=None, dset="M_matrix",
                ref=f"{OUT}/M_{tag}_2d.h5", name=f"M_{tag}_2d.h5")


def open_h5(path, tries=30):
    """h5py.File(path, "r", rdcc_nbytes=0), retried: on Orion a file written by pwrite from other nodes can briefly
    report a short size to a client (HDF5: "truncated file"); it settles within seconds."""
    for n in range(tries):
        try:
            return h5py.File(path, "r", rdcc_nbytes=0)
        except OSError:
            if n == tries - 1:
                raise
            time.sleep(2)


def read_2d_rows(d, r0, r1):
    """d[r0:r1, :] read one chunk at a time (a multi-chunk hyperslab is fetched row by row without a chunk
    cache; see select_velocity.read_chunked)."""
    out = np.empty((r1 - r0, d.shape[1]), dtype=d.dtype)
    cc = d.chunks[1] if d.chunks else d.shape[1]
    for c0 in range(0, d.shape[1], cc):
        out[:, c0 : c0 + cc] = d[r0:r1, c0 : c0 + cc]
    return out


_CORR = {}


def weighted_row(sp, i):
    """Row block i of M_disp / M_hist in fp64, recomputed here as build_m_weighted.py does, but read through h5py
    (not the chunk preads of the builder): strip of M_eul_nt420 -> [Lagrangian correction] -> disp_from_m
    [-> hist_from_disp, Np = 420] -> leading (nt, nt) of every block."""
    import build_m_inputs as bmi
    import build_m_weighted as bmw
    import lagr_common as lc

    src = sp["src"]
    with h5py.File(src["path"], "r", rdcc_nbytes=0) as h:
        X = read_2d_rows(h[src["dset"]], i * NT, (i + 1) * NT).reshape(NT, NS, NT).transpose(1, 0, 2)  # [j, t, t']
    if src["lag_corr"]:
        if not _CORR:
            _CORR.update(a=np.load(f"{OUT}/a2_tensor_600_sensors.npz")["a2_tensor"],
                         g=np.load(f"{OUT}/gamma2_red_600_sensors.npz")["gamma2"], rg=lc.rho_g())
        X = X - bmi.lagrangian_correction(_CORR["a"], _CORR["g"], i, NT, _CORR["rg"]).transpose(1, 0, 2)
    Y = bmw.disp_from_m(X)
    if src["weight"] == "hist":
        Y = bmw.hist_from_disp(Y, NT)
    nt = sp["nt"]
    return np.ascontiguousarray(Y[:, :nt, :nt].transpose(1, 0, 2).reshape(nt, NS * nt), dtype=np.float64)


def source_row(sp, i):
    """Row block i of the output in fp64, (nt, NS * nt), computed as the original builders do."""
    nt, src = sp["nt"], sp["src"]
    if "weight" in src:
        return weighted_row(sp, i)
    with h5py.File(src["path"], "r", rdcc_nbytes=0) as h:
        d = h[src["dset"]]
        if src["flat"]:
            blk = d[(i * NT) * N : (i * NT + nt) * N]                   # build_oed_inputs.work, flat source
        else:
            blk = read_2d_rows(d, i * NT, i * NT + nt)                  # build_oed_inputs / build_m_inputs.work
    blk = blk.reshape(nt, NS, NT)[:, :, :nt]
    if src["lag_corr"]:
        import build_m_inputs as bmi
        import lagr_common as lc

        if not _CORR:
            _CORR.update(a=np.load(f"{OUT}/a2_tensor_600_sensors.npz")["a2_tensor"],
                         g=np.load(f"{OUT}/gamma2_red_600_sensors.npz")["gamma2"], rg=lc.rho_g())
        blk = blk - bmi.lagrangian_correction(_CORR["a"], _CORR["g"], i, nt, _CORR["rg"])
    return np.ascontiguousarray(blk.reshape(nt, NS * nt), dtype=np.float64)


def out_path(sp, out_dir):
    return f"{out_dir}/{sp['name']}"


def cmd_create(sp, out_dir):
    path = out_path(sp, out_dir)
    if os.path.exists(path):
        log(f"{path} exists")
        return
    nt = sp["nt"]
    with h5py.File(sp["ref"], "r") as h:
        attrs = dict(h[sp["dset"]].attrs)
        assert h[sp["dset"]].shape == (NS * nt, NS * nt) and h[sp["dset"]].chunks == (nt, nt), sp["ref"]
    attrs["source"] = sp["src"]["path"]
    attrs["builder"] = "frontier/tools/build_2d_fp64.py (fp64 copy of %s)" % os.path.basename(sp["ref"])
    attrs["storage_dtype"] = "float64"
    os.makedirs(out_dir, exist_ok=True)
    tmp = path + ".tmp"
    with h5py.File(tmp, "w") as f:
        dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        dcpl.set_chunk((nt, nt))
        dcpl.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY)
        dcpl.set_fill_time(h5py.h5d.FILL_TIME_NEVER)
        space = h5py.h5s.create_simple((NS * nt, NS * nt))
        dsid = h5py.h5d.create(f.id, sp["dset"].encode(), h5py.h5t.IEEE_F64LE, space, dcpl=dcpl)
        d = h5py.Dataset(dsid)
        for k, v in attrs.items():
            d.attrs[k] = v
    os.replace(tmp, path)
    log(f"created {path}: ({NS * nt}, {NS * nt}) fp64, chunks ({nt}, {nt}), {os.path.getsize(path) / 1e9:.1f} GB")


def chunk_offsets(path, dset, i, nt):
    with h5py.File(path, "r") as h:
        dsid = h[dset].id
        offs = []
        for j in range(NS):
            info = dsid.get_chunk_info_by_coord((i * nt, j * nt))
            if info.size != nt * nt * 8 or info.filter_mask != 0:
                raise RuntimeError(f"chunk ({i}, {j}): size {info.size}, filter mask {info.filter_mask}")
            offs.append(int(info.byte_offset))
    return offs


def pwrite_all(fd, buf, off):
    mv = memoryview(buf).cast("B")
    while len(mv):
        n = os.pwrite(fd, mv[: 1 << 30], off)
        mv, off = mv[n:], off + n


def cmd_run(sp, out_dir, max_rows=None):
    rank, size = int(os.environ.get("SLURM_PROCID", 0)), int(os.environ.get("SLURM_NTASKS", 1))
    path, nt = out_path(sp, out_dir), sp["nt"]
    prog = path + ".progress"
    os.makedirs(prog, exist_ok=True)
    done = {int(os.path.basename(f)[4:]) for f in glob.glob(f"{prog}/row_*")}
    todo = [i for i in range(NS) if i not in done]
    mine = todo[rank::size][:max_rows]
    log(f"{path}: {len(done)} rows done, {len(todo)} to do, {len(mine)} on this task ({socket.gethostname()})")
    fd = os.open(path, os.O_WRONLY)
    csize = nt * nt * 8
    try:
        for c, i in enumerate(mine):
            t0 = time.time()
            blk = source_row(sp, i)                                     # (nt, NS * nt)
            chunks = np.ascontiguousarray(blk.reshape(nt, NS, nt).transpose(1, 0, 2))  # (NS, nt, nt), chunk order
            offs = chunk_offsets(path, sp["dset"], i, nt)
            if all(offs[j] == offs[0] + j * csize for j in range(NS)):
                pwrite_all(fd, chunks, offs[0])
            else:
                for j in range(NS):
                    pwrite_all(fd, chunks[j], offs[j])
            os.fdatasync(fd)
            open(f"{prog}/row_{i}", "w").close()
            if c % 10 == 0 or c == len(mine) - 1:
                log(f"  row {i} ({c + 1}/{len(mine)}) {time.time() - t0:.1f}s")
    finally:
        os.close(fd)
    left = NS - len(glob.glob(f"{prog}/row_*"))
    log(f"task done; rows left overall: {left}")


def cmp_fp32(a64, a32):
    eq = a64.astype(np.float32) == a32
    diff = np.abs(a64 - a32.astype(np.float64))
    nz = a64 != 0
    rel = np.zeros_like(diff)
    rel[nz] = diff[nz] / np.abs(a64[nz])
    return dict(n=int(a64.size), n_round_equal=int(eq.sum()), max_abs=float(diff.max()),
                max_rel_elem=float(rel.max()), max_rel_scale=float(diff.max() / max(np.abs(a64).max(), 1e-300)),
                zero_mismatch=int(((a64 == 0) != (a32 == 0)).sum()))


def cmd_verify(sp, out_dir, n_sample, seed, rows=None):
    rank, size = int(os.environ.get("SLURM_PROCID", 0)), int(os.environ.get("SLURM_NTASKS", 1))
    path, nt = out_path(sp, out_dir), sp["nt"]
    vdir = path + ".verify"
    os.makedirs(vdir, exist_ok=True)
    prog = path + ".progress"
    nprog = len(glob.glob(f"{prog}/row_*"))
    if "weight" in sp["src"]:  # build_m_weighted.py marks finished strips in its work directory
        nprog = len(glob.glob(f"{out_dir}/work_weighted/strip_*.done"))
    rng = np.random.default_rng(seed)
    sample = sorted(set([0, NS - 1] + rng.choice(NS, min(n_sample, NS), replace=False).tolist()))
    allrows = list(range(NS)) if rows is None else rows
    with open_h5(path) as h64, open_h5(sp["ref"]) as h32:
        d64, d32 = h64[sp["dset"]], h32[sp["dset"]]
        assert d64.dtype == np.float64 and d64.shape == d32.shape and d64.chunks == d32.chunks
        hf = h5py.File(sp["flat"], "r") if sp["flat"] else None
        try:
            for i in allrows[rank::size]:
                f = f"{vdir}/row_{i}.json"
                if os.path.exists(f):
                    continue
                a64 = read_2d_rows(d64, i * nt, (i + 1) * nt)
                r = dict(row=i, fp32=cmp_fp32(a64, read_2d_rows(d32, i * nt, (i + 1) * nt)))
                if i in sample:
                    ref = source_row(sp, i)
                    r["source_bitwise"] = bool(np.array_equal(a64, ref))
                    r["source_max_abs"] = float(np.abs(a64 - ref).max())
                    if hf is not None:
                        fl = hf["mat"][(i * NT) * N : (i * NT + nt) * N].reshape(nt, NS, NT)[:, :, :nt]
                        fl = fl.reshape(nt, NS * nt)
                        r["flat_bitwise"] = bool(np.array_equal(a64, fl))
                        r["flat_max_abs"] = float(np.abs(a64 - fl).max())
                        # transposed blocks: K64[(i,.),(j,.)] against flat[(j,.),(i,.)]^T for a few j
                        tj = sorted(set([i, (i + 1) % NS] + rng.choice(NS, min(6, NS), replace=False).tolist()))
                        tmax = 0.0
                        for j in tj:
                            fj = np.stack([hf["mat"][(j * NT + t) * N + i * NT : (j * NT + t) * N + i * NT + nt]
                                           for t in range(nt)])  # flat block (j, i): rows of sensor j, columns of i
                            tmax = max(tmax, float(np.abs(a64[:, j * nt : (j + 1) * nt] - fj.T).max()))
                        r["flat_transpose_blocks"] = tj
                        r["flat_transpose_max_abs"] = tmax
                    log(f"  row {i}: source bitwise {r['source_bitwise']}, flat {r.get('flat_bitwise')}, "
                        f"fp32 max rel {r['fp32']['max_rel_elem']:.3e}")
                tmp = f"{f}.tmp{os.getpid()}"
                json.dump(r, open(tmp, "w"))
                os.replace(tmp, f)
        finally:
            if hf is not None:
                hf.close()
    res = [json.load(open(f)) for f in sorted(glob.glob(f"{vdir}/row_*.json"))]
    if len(res) < len(allrows):
        log(f"verify: {len(res)}/{len(allrows)} rows checked so far")
        return
    s = [r for r in res if "source_bitwise" in r]
    worst = max(r["fp32"]["max_rel_elem"] for r in res)
    summ = dict(file=path, kind=sp["kind"], tag=sp["tag"], source=sp["src"]["path"], fp32_file=sp["ref"],
                flat=sp["flat"], rows_written=nprog, rows_checked_fp32=len(res),
                fp32_round_equal_all=all(r["fp32"]["n_round_equal"] == r["fp32"]["n"] for r in res),
                fp32_max_rel_elem=worst, fp32_max_rel_scale=max(r["fp32"]["max_rel_scale"] for r in res),
                fp32_zero_mismatch=sum(r["fp32"]["zero_mismatch"] for r in res),
                sampled_rows=[r["row"] for r in s], source_bitwise_all=all(r["source_bitwise"] for r in s),
                flat_bitwise_all=all(r.get("flat_bitwise", True) for r in s) if sp["flat"] else None,
                flat_max_abs=max((r.get("flat_max_abs", 0.0) for r in s), default=None),
                flat_transpose_max_abs=max((r.get("flat_transpose_max_abs", 0.0) for r in s), default=None))
    # flat check: bitwise for the files built from the flat operator; for eul_nt256 (built from the rebuilt 2-D
    # file, the bitwise transpose of the flat K) the row strip or its transpose must agree exactly
    flat_ok = True
    if sp["flat"]:
        flat_ok = summ["flat_bitwise_all"] or summ["flat_transpose_max_abs"] == 0.0
    summ["pass"] = bool(nprog == NS and len(res) == NS and worst <= FP32_ULP and summ["fp32_zero_mismatch"] == 0
                        and summ["source_bitwise_all"] and flat_ok)
    if True:  # whichever task sees every row checked writes the summary (same content from any task)
        tmp = f"{path}.verify.json.tmp{os.getpid()}"
        json.dump(summ, open(tmp, "w"), indent=1)
        os.replace(tmp, path + ".verify.json")
        if summ["pass"]:
            json.dump(summ, open(f"{path}.VERIFIED.tmp{os.getpid()}", "w"), indent=1)
            os.replace(f"{path}.VERIFIED.tmp{os.getpid()}", path + ".VERIFIED")
        print(json.dumps(summ, indent=1), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("create", "run", "verify"))
    ap.add_argument("--kind", choices=("K", "M", "Mdisp", "Mhist"), required=True,
                    help="Mdisp / Mhist: verify only (the files are written by build_m_weighted.py --dtype float64)")
    ap.add_argument("--tag", required=True, choices=("lag_nt420", "eul_nt256", "lag_nt256", "eul_nt420"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-sample", type=int, default=10, help="verify: random row blocks checked against the source")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--rows", type=int, nargs="*", default=None, help="verify only these row blocks (testing)")
    ap.add_argument("--max-rows", type=int, default=None, help="run: at most this many row blocks per task (testing)")
    a = ap.parse_args()
    sp = spec(a.kind, a.tag)
    if a.kind in ("Mdisp", "Mhist") and a.cmd != "verify":
        raise SystemExit("M_disp / M_hist are built by lagrangian/build_m_weighted.py --dtype float64")
    if a.cmd == "create":
        cmd_create(sp, a.out_dir)
    elif a.cmd == "run":
        cmd_run(sp, a.out_dir, a.max_rows)
    else:
        cmd_verify(sp, a.out_dir, a.n_sample, a.seed, a.rows)


if __name__ == "__main__":
    main()
