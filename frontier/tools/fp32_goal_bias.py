#!/usr/bin/env python
"""Where does fp32 arithmetic move the greedy scores of select_sensors.py?  (diagnostic, round 2)

Rebuilds, for one pressure-only design, the retained factor of a prefix S (k sensors, in order) exactly as
select_sensors.py grows it during a selection (Schur border per appended sensor: apply_lower_solve, the Schur
complement, cholesky_ex), then scores candidates c with the select_sensors objective f(S + c) under several
arithmetic variants on the same inputs:

  f32         as selected (--precision single): factor, border, goal solve and accumulation all fp32
              (qoi: qoi_ops.compute_goal_score itself; aqoi: a_opt_ops.compute_a_score; doptimal: 2 sum log diag)
  f32_g64     fp32 factor and border as selected; goal term in fp64 arithmetic on the fp32-stored factor and
              B rows (X = K^-1 (s H) by cholesky_solve in fp64, M = (s H)^T X in fp64)
  f32_s64     fp32 factor; only the goal solve in fp64 (X rounded to fp32, M accumulated in fp32)
  f32_m64     fp32 factor and fp32 goal solve; only the accumulation M = (s H)^T X (aqoi: sum W*X) in fp64
  b64         fp32 storage of K, B and the factor, but the border solve, Schur complement and Cholesky in fp64
              arithmetic (factor rounded to fp32 when stored); goal term in fp64 as in f32_g64
  b64_g32     the b64 factor with the fp32 goal term (as selected)
  rs32        restart path (--restart_from): prefix factor = fp32 Cholesky of the whole K_S, fp32 border, fp32 goal
  f32_g64a    f32_g64, b64 with A_inv kept in fp64 (select_sensors rounds A_inv to the storage dtype)
  b64a
  t32         emulated TF32 GEMMs (an A100 with TF32 matmuls enabled): the Schur GEMM and M = H^T X with operands
              rounded to TF32, fp32 accumulation; triangular solves / Cholesky fp32
  rb32        rebuild rescoring (--rebuild_top_m tie-break, last-resort scan): fp32 Cholesky of the whole K_{S+c}
  f64         everything in fp64 from the file values (--precision double; the reference)

doptimal has no goal term: its variants are f32, b64 and f64 (gain = 2 sum log diag chol(Schur block)).
Gains are f(S + c) - f(S) with f(S) evaluated in the same variant (doptimal: the gain itself).

    python frontier/launch.py frontier/tools/fp32_goal_bias.py --design qoi_eul_nt420 --k 13 --cands 414 106 \
        --out OUT.json [--all] [--variants ...]
--all scores every candidate not in S (ranking) for the variants given by --rank-variants; with SLURM_NTASKS > 1
the candidates are dealt round-robin and each task writes OUT.json.part<rank> (merge with --merge).
select_sensors.py is imported for apply_lower_solve (it imports tqdm: put a stand-in on PYTHONPATH if missing).
"""
import argparse
import glob
import json
import os
import sys
import time

import h5py
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import aoed_paths  # noqa: E402
import qoi_ops  # noqa: E402
import a_opt_ops  # noqa: E402
from select_sensors import apply_lower_solve, _SOLVE_BLOCK  # noqa: E402
from select_velocity import read_chunked, solve_lower_, solve_lower_t_  # noqa: E402

FILES, OUT = aoed_paths.FILES, aoed_paths.OUT
F32, F64 = torch.float32, torch.float64
GOAL_VARIANTS = ("f32", "f32_g64", "f32_s64", "f32_m64", "b64", "b64_g32", "rs32", "rb32", "t32", "f64")
D_VARIANTS = ("f32", "b64", "rs32", "rb32", "t32", "f64")


def inputs(tag):
    """K, B (goal objectives), A_inv files of a pressure-only setup, as oed_run.py passes them."""
    if tag == "eul_nt420":
        return FILES + "/K_prior_4_2d_rebuilt.h5", FILES + "/GFqs_prior_4_2d.h5"
    return f"{OUT}/K_{tag}_2d.h5", f"{OUT}/B_{tag}.h5"


class Data:
    def __init__(self, tag, objective, dev, a_inv_path):
        kf, bf = inputs(tag)
        self.hk = h5py.File(kf, "r", rdcc_nbytes=0)
        self.dk = self.hk["K_matrix" if "K_matrix" in self.hk else list(self.hk)[0]]
        self.nt = int(self.dk.chunks[0])
        self.n = self.dk.shape[0] // self.nt
        self.raw_dtype = self.dk.dtype
        self.dev = dev
        self.db = None
        self.a_inv_np = None
        if objective in ("qoi", "aqoi"):
            self.hb = h5py.File(bf, "r", rdcc_nbytes=0)
            self.db = self.hb["B" if "B" in self.hb else list(self.hb)[0]]
        if objective == "qoi":
            with h5py.File(a_inv_path, "r") as h:
                self.a_inv_np = h["A_inv" if "A_inv" in h else list(h)[0]][:]
        self.files = dict(K=kf, B=bf if self.db is not None else None, A_inv=a_inv_path if objective == "qoi" else None)
        self._cache = {}
        self._brows = {}

    def blk(self, i, j):
        """Raw K block (sensor i rows, sensor j columns) in the file dtype (numpy)."""
        key = (i, j)
        if key not in self._cache:
            nt = self.nt
            self._cache[key] = self.dk[i * nt:(i + 1) * nt, j * nt:(j + 1) * nt]
        return self._cache[key]

    def col(self, rows, j):
        return np.concatenate([self.blk(i, j) for i in rows], 0) if rows else np.zeros((0, self.nt))

    def b_rows(self, sensors):
        """B rows of the sensors (file dtype), one HDF5 chunk at a time (select_velocity.read_chunked), cached."""
        nt = self.nt
        for c in sensors:
            if c not in self._brows:
                self._brows[c] = read_chunked(self.db, c * nt, (c + 1) * nt, 0, self.db.shape[1])
        return np.concatenate([self._brows[c] for c in sensors], 0)

    def drop(self, j):
        for key in [k for k in self._cache if k[1] == j]:
            del self._cache[key]
        self._brows.pop(j, None)


def _t(x, dtype, dev):
    """File values to a device tensor of the storage dtype (the cast of select_sensors' pinned copies)."""
    return torch.from_numpy(np.ascontiguousarray(x)).to(device=dev).to(dtype)


def tf32(x):
    """Round fp32 values to TF32 (10-bit mantissa, round to nearest): the operand rounding of a TF32 GEMM."""
    i = x.contiguous().view(torch.int32)
    return ((i + 0x1000) & ~0x1FFF).view(torch.float32)


def border(D, S, c, L, mode, s):
    """Border of the factor for S + [c] given the factor L of S: (Y^T (nt, k nt), Lcc (nt, nt)), in the storage
    dtype, and whether the Cholesky succeeded.  mode f32 = select_sensors' fp32 ops; b64 = the same ops in fp64
    arithmetic on fp32-rounded K and L; f64 = fp64 file values and factor."""
    dev, k = D.dev, len(S)
    if mode in ("f32", "t32"):
        Kii = _t(D.blk(c, c), F32, dev)
        Kii.mul_(s).diagonal().add_(1.0)
        Y = None
        if k:
            Y = _t(D.col(S, c), F32, dev)
            Y.mul_(s)
            apply_lower_solve(L, Y, torch.empty(_SOLVE_BLOCK * _SOLVE_BLOCK, dtype=F32, device=dev))
            if mode == "t32":  # the Schur GEMM as TF32 would do it (no TF32 in the triangular solves)
                Kii.addmm_(tf32(Y).T, tf32(Y), beta=1.0, alpha=-1.0)
            else:
                Kii.addmm_(Y.T, Y, beta=1.0, alpha=-1.0)
        Lcc, info = torch.linalg.cholesky_ex(Kii)
        return (None if Y is None else Y.T.contiguous()), Lcc, int(info) == 0
    st = F64 if mode == "f64" else F32  # storage of K values
    Kii = _t(D.blk(c, c), st, dev).to(F64)
    Kii.mul_(s).diagonal().add_(1.0)
    Y = None
    if k:
        Y = _t(D.col(S, c), st, dev).to(F64).mul_(s)
        solve_lower_(L, Y, cols=False)  # fp64 arithmetic on the stored factor, panels cast on the fly
        Kii -= Y.T @ Y
    Lcc, info = torch.linalg.cholesky_ex(Kii)
    out = F64 if mode == "f64" else F32
    return (None if Y is None else Y.T.to(out).contiguous()), Lcc.to(out), int(info) == 0


def full32(D, S, s):
    """select_sensors.build_k_submatrix_from_h5 in fp32 + torch.linalg.cholesky (the restart / rebuild path)."""
    nt, dev = D.nt, D.dev
    K = torch.zeros((len(S) * nt, len(S) * nt), dtype=F32, device=dev)
    for a, i in enumerate(S):
        for b, j in enumerate(S):
            if b >= a:
                blk = torch.from_numpy(np.ascontiguousarray(D.blk(i, j))).to(dev, dtype=F32)
                blk.mul_(s)
                K[a * nt:(a + 1) * nt, b * nt:(b + 1) * nt] = blk
                if b > a:
                    K[b * nt:(b + 1) * nt, a * nt:(a + 1) * nt] = blk.T
    K.diagonal().add_(1.0)
    L, info = torch.linalg.cholesky_ex(K)
    return L, int(info) == 0


class Store:
    """Factor workspace for the prefix plus one candidate, allocated once (as select_sensors' L_S_global)."""

    def __init__(self, cap, dtype, dev):
        self.A = torch.zeros((cap, cap), dtype=dtype, device=dev)

    def grow(self, L, YT, Lcc):
        """Write the border (YT, Lcc) below the leading factor L (a view of A, or None) and return the view."""
        k_nt, nt = (0 if L is None else L.shape[0]), Lcc.shape[0]
        if k_nt:
            self.A[k_nt:k_nt + nt, :k_nt] = YT
        self.A[k_nt:k_nt + nt, k_nt:k_nt + nt] = torch.tril(Lcc)
        return self.A[:k_nt + nt, :k_nt + nt]


def goal_value(obj, Lf, H_np, a_inv_np, s, goal, dev):
    """select_sensors' objective of the set whose factor is Lf (rows of B: H_np), goal term in arithmetic
    ``goal``: f32 (as selected), g64, s64 (solve fp64), m64 (accumulation fp64), f64 (all fp64 inputs)."""
    n = Lf.shape[0]
    st = F64 if goal == "f64" else F32
    H = _t(H_np, st, dev)
    if obj == "aqoi":
        if goal in ("f32", "f64", "t32"):  # tr(W^T X) is an elementwise sum: no TF32 there
            return float(a_opt_ops.compute_a_score(Lf, H.clone(), torch.empty_like(H), n))
        if goal == "g64":
            X = H.double()
            solve_lower_t_(Lf, solve_lower_(Lf, X, cols=False))
            return float((H.double() * X).sum())
        if goal == "s64":
            X = torch.cholesky_solve(H.double(), Lf.double()).to(F32)
            return float((H * X).sum())
        X = torch.cholesky_solve(H, Lf)  # m64
        return float((H.double() * X.double()).sum())
    A = torch.from_numpy(a_inv_np).to(device=dev, dtype=F64 if goal == "g64a" else st)
    nq = A.shape[0]
    if goal == "g64a":
        goal = "g64"  # same arithmetic, A_inv not rounded to fp32 first
    if goal in ("f32", "f64"):
        scratch = qoi_ops.make_fp64_slogdet_scratch(A)
        v = qoi_ops.compute_goal_score(Lf, H.clone(), A, torch.eye(nq, device=dev, dtype=st), s,
                                       torch.empty_like(H), torch.empty((nq, nq), dtype=st, device=dev), n,
                                       **scratch)
        return float(v)
    Hs = H * s  # the in-place H *= r_sq of compute_goal_score, fp32
    if goal == "t32":  # fp32 solve, M = H^T X as a TF32 GEMM (operands rounded to TF32, fp32 accumulation)
        X = torch.cholesky_solve(Hs, Lf)
        M = (tf32(Hs).T @ tf32(X)).double()
    elif goal == "g64":  # as select_sensors.goal_score_f64 (AOED_SS_GOAL_F64), value kept in fp64
        M = torch.zeros((nq, nq), dtype=F64, device=dev)
        for j0 in range(0, nq, 1024):
            j1 = min(nq, j0 + 1024)
            X = H[:, j0:j1].double().mul_(s)
            solve_lower_t_(Lf, solve_lower_(Lf, X, cols=False))
            for r0 in range(0, n, _SOLVE_BLOCK):
                r1 = min(n, r0 + _SOLVE_BLOCK)
                M[:, j0:j1].addmm_(H[r0:r1].double().mul_(s).T, X[r0:r1])
            del X
        M = 0.5 * (M + M.T)
    elif goal == "s64":
        X = torch.cholesky_solve(H.double() * s, Lf.double()).to(F32)
        M = (Hs.T @ X).double()
    else:  # m64
        X = torch.cholesky_solve(Hs, Lf)
        M = Hs.double().T @ X.double()
    Mi = torch.eye(nq, dtype=F64, device=dev) - A.double() @ M
    sign, lad = torch.linalg.slogdet(Mi)
    if float(sign) <= 0 or float(lad) > 1e-6:
        return float("-inf")
    return -float(lad)


SPLIT = {  # variant -> (factor / border mode, goal arithmetic)
    "f32": ("f32", "f32"), "f32_g64": ("f32", "g64"), "f32_s64": ("f32", "s64"), "f32_m64": ("f32", "m64"),
    "b64": ("b64", "g64"), "b64_g32": ("b64", "f32"), "f64": ("f64", "f64"),
    # restart path (--restart_from: prefix factor = fp32 Cholesky of the whole K_S, then fp32 borders) and the
    # rebuild tie-break / last-resort rescoring (fp32 Cholesky of the whole K_{S+c}, evaluate_config)
    "rs32": ("rs32", "f32"), "rb32": ("rb32", "f32"),
    # emulated TF32 GEMMs (A100 with TF32 enabled): Schur update and M = H^T X with TF32-rounded operands
    "t32": ("t32", "t32"),
    # as f32_g64 / b64 but with A_inv = (s Gamma_q)^-1 in fp64 (select_sensors rounds it to the storage dtype)
    "f32_g64a": ("f32", "g64a"), "b64a": ("b64", "g64a"),
}


def run(args, dev):
    S_all = np.loadtxt(args.design_file or f"{OUT}/designs/{args.design}.txt", usecols=0, ndmin=1).astype(int).tolist()
    S = S_all[: args.k]
    obj, tag = args.objective, args.tag
    D = Data(tag, obj, dev, args.a_inv)
    s = args.r_sq
    variants = args.variants or (D_VARIANTS if obj == "doptimal" else GOAL_VARIANTS)
    modes = sorted({SPLIT[v][0] for v in variants})
    # prefix factors, grown sensor by sensor as during the selection
    Ls, stores = {}, {}
    for m in modes:
        if m in ("rs32", "rb32"):
            L, ok = full32(D, S, s)
            if not ok:
                raise RuntimeError(f"prefix factor ({m}) not PD")
            if m == "rs32":  # restart: the rebuilt factor in the workspace, then fp32 borders below it
                stores[m] = Store((len(S) + 1) * D.nt, F32, dev)
                n0 = L.shape[0]
                stores[m].A[:n0, :n0] = L
                L = stores[m].A[:n0, :n0]
            Ls[m] = L
            continue
        stores[m] = Store((len(S) + 1) * D.nt, F64 if m == "f64" else F32, dev)
        L = None
        for j, c in enumerate(S):
            YT, Lcc, ok = border(D, S[:j], c, L, m, s)
            if not ok:
                raise RuntimeError(f"prefix factor ({m}) not PD at sensor {c} (step {j + 1})")
            L = stores[m].grow(L, YT, Lcc)
            del YT, Lcc
        Ls[m] = L
    H_S = D.b_rows(S) if obj != "doptimal" else None
    base = {}
    if obj != "doptimal":
        for v in variants:
            m, g = SPLIT[v]
            base[v] = goal_value(obj, Ls[m], H_S, D.a_inv_np, s, g, dev)
    rank, ntasks = int(os.environ.get("SLURM_PROCID", 0)), int(os.environ.get("SLURM_NTASKS", 1))
    cands = [c for c in range(D.n) if c not in S] if args.all else args.cands
    if args.all and ntasks > 1:
        cands = cands[rank::ntasks]
    res = {"design": args.design, "tag": tag, "objective": obj, "k": args.k, "prefix": S, "files": D.files,
           "r_sq": s, "variants": list(variants), "base": base, "scores": {}, "gains": {}, "pd": {},
           "torch": torch.__version__, "hip": getattr(torch.version, "hip", None),
           "cuda": torch.version.cuda, "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
           "float32_matmul_precision": torch.get_float32_matmul_precision(),
           "nvidia_tf32_override": os.environ.get("NVIDIA_TF32_OVERRIDE"), "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"}
    t0 = time.time()
    for c in cands:
        sc, gn, pd = {}, {}, {}
        H = D.b_rows(S + [c]) if obj != "doptimal" else None
        for m in modes:
            if m == "rb32":
                Lt, ok = full32(D, S + [c], s)
                pd[m] = ok
                n0 = len(S) * D.nt
                Lcc, YT = Lt[n0:, n0:], Lt[n0:, :n0]
            else:
                YT, Lcc, ok = border(D, S, c, Ls[m], "f32" if m == "rs32" else m, s)
            pd[m] = ok
            for v in variants:
                if SPLIT[v][0] != m:
                    continue
                if obj == "doptimal":
                    gn[v] = sc[v] = float(2.0 * torch.log(Lcc.diagonal().to(F64)).sum()) if ok else float("-inf")
                    if m in ("f32", "rs32", "t32"):  # exactly the select_sensors expression (fp32 sum of fp32 logs)
                        gn[v] = sc[v] = float(2 * torch.sum(torch.log(torch.diag(Lcc)))) if ok else float("-inf")
                    if m == "rb32":  # full log det of K_{S+c} minus that of K_S, both fp32 factorisations
                        full = float(2 * torch.sum(torch.log(torch.diag(Lt)))) if ok else float("-inf")
                        gn[v] = sc[v] = full - float(2 * torch.sum(torch.log(torch.diag(Ls[m]))))
                    continue
                if m != "rb32":
                    Lt = stores[m].grow(Ls[m], YT, Lcc)  # candidate border below the prefix (overwritten per c)
                sc[v] = goal_value(obj, Lt, H, D.a_inv_np, s, SPLIT[v][1], dev)
                gn[v] = sc[v] - base[v]
                del Lt
        res["scores"][str(c)], res["gains"][str(c)], res["pd"][str(c)] = sc, gn, pd
        D.drop(c)
        if args.verbose:
            print(f"[r{rank} {time.time() - t0:6.1f}s] c={c} " +
                  " ".join(f"{v}={gn[v]:.6f}" for v in variants), flush=True)
    out = args.out if not (args.all and ntasks > 1) else f"{args.out}.part{rank}"
    tmp = f"{out}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(res, f, indent=1)
    os.replace(tmp, out)


def merge(out):
    parts = sorted(glob.glob(out + ".part*"))
    res = None
    for p in parts:
        r = json.load(open(p))
        if res is None:
            res = r
        else:
            for key in ("scores", "gains", "pd"):
                res[key].update(r[key])
    if res is None:
        sys.exit(f"no part files for {out}")
    for v in res["variants"]:  # ranking per variant
        order = sorted(res["gains"], key=lambda c: -res["gains"][c][v])
        res.setdefault("ranking", {})[v] = [(int(c), res["gains"][c][v]) for c in order[:20]]
    tmp = out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f, indent=1)
    os.replace(tmp, out)
    for p in parts:
        os.remove(p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--design", required=True, help="name under lagr_oed/designs (objective_tag)")
    ap.add_argument("--design-file", default=None, help="design file (default lagr_oed/designs/<design>.txt)")
    ap.add_argument("--k", type=int, required=True, help="prefix length (the step scored is k + 1)")
    ap.add_argument("--cands", type=int, nargs="*", default=[])
    ap.add_argument("--all", action="store_true", help="score every candidate not in the prefix")
    ap.add_argument("--variants", nargs="*", default=None)
    ap.add_argument("--r-sq", type=float, default=1e4)
    ap.add_argument("--a-inv", default=FILES + "/Kq_inv_prior4_1e4_2d.h5", help="(1e4 Gamma_q)^-1 (oed_run default)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    if args.merge:
        merge(args.out)
        return
    args.objective, _, args.tag = args.design.partition("_")
    torch.set_grad_enabled(False)
    ngpu = torch.cuda.device_count()
    dev = torch.device(f"cuda:{int(os.environ.get('SLURM_LOCALID', 0)) % ngpu}" if ngpu else "cpu")
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    run(args, dev)


if __name__ == "__main__":
    main()
