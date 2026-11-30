#!/usr/bin/env python
"""Build AutonomousOED inputs (2-D chunked K, B, A_inv) for Lagrangian pressure candidates.

Three independent options, all applied while streaming the AutInv flat K once:
  --nt-obs N       keep only the leading N time steps of every sensor block
                   (observation window shorter than the QoI window; B keeps all QoI columns)
  --vel-set ...    condition on a FIXED set of always-on velocity channels (Schur complement):
                     C^V   = C_pp - U U^T,          U  = sqrt(s) C_pv Lv^{-T}
                     B^V   = B_p  - U Wt,           Wt = sqrt(s) Lv^{-1} B_v
                     A^V   = s (Gamma_q - Wt^T Wt), Lv Lv^T = I + s C_vv(V)
                   so that select_sensors (K = I + r_sq C, H = r_sq B) run on these files with
                   r_sq = s performs greedy pressure selection given the velocity data, with
                   exactly the memory footprint of a pressure-only run.
  --eulerian       use the Eulerian K / a_tensor instead of the Lagrangian ones

  --paired         every candidate carries a velocity channel as well as its pressure channel.
                   The sensor block becomes [pressure (nt rows); velocity (nt rows)], so the files have
                   block size 2*nt and select_sensors runs on them unchanged (it takes the block size
                   from the K chunk shape).  C_pv is Toeplitz in the a_tensor, C_vv = Gamma_red x I.
                   Validation reference only: the default route is select_velocity.py on the
                   pressure-only files (same objective, pressure-sized factors; VELOCITY_SCHUR.md).
  --w              APPROXIMATION, not used by oed_run.py: W for a control-point quadrature of G G^*
                   (see build_control_tensors.py), f_A ~ tr[K_S^-1 W_S W_S^T].  The quadrature is not
                   converged in the number of control nodes (the ranking of two designs flipped
                   between 128 and 256 nodes), so it must not be used for selection.  Standard
                   A-optimality uses the exact M = G G^* (build_gram.py / build_m_inputs.py) with
                   select_velocity.py --objective aoptimal.

Velocity channels are given as positions in the 175-sensor list (subsample_idx_175.csv).
The baked-in r_sq is stored as attr ``r_sq_baked`` on velocity-conditioned files.
"""
import argparse, time, os
import multiprocessing as mp
import numpy as np
import h5py
import scipy.linalg as sla
import lagr_common as lc

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True, help="output tag, files are written to <out-dir>/<kind>_<tag>.h5")
ap.add_argument("--out-dir", default=lc.OUT)
ap.add_argument("--k-flat", default=lc.FILES + "/K_prior_4_lagrangian.h5", help="AutInv flat K source (Lagrangian)")
ap.add_argument("--k-2d", default=None, help="2-D K_matrix source instead of --k-flat; --eulerian defaults to the\n                rebuilt Eulerian K (K_prior_4_2d_rebuilt.h5; K_prior_4_2d.h5 is corrupted)")
ap.add_argument("--eulerian", action="store_true")
ap.add_argument("--nt-obs", type=int, default=None)
ap.add_argument("--vel-set", type=int, nargs="*", default=[])
ap.add_argument("--r-sq", type=float, default=1e4)
ap.add_argument("--workers", type=int, default=24)
ap.add_argument("--dtype", default="float32")
ap.add_argument("--skip-k", action="store_true")
ap.add_argument("--skip-b", action="store_true")
ap.add_argument("--paired", action="store_true", help="velocity channel at every candidate (block size 2*nt)")
ap.add_argument("--w", action="store_true",
                help="write W_<tag>.h5: control-point APPROXIMATION of G G^* (not converged; not for selection)")
ap.add_argument("--n-control", type=int, default=128, help="control nodes used for W (first n of control_idx)")
ap.add_argument("--tau-stride", type=int, default=4, help="parameter-time stride of the control quadrature")
args = ap.parse_args()

if args.eulerian and args.k_2d is None:
    args.k_2d = lc.FILES + "/K_prior_4_2d_rebuilt.h5"
K_SRC = args.k_2d or args.k_flat
NT = 420
NS = 600
N = NS * NT
nt = args.nt_obs or NT
s = args.r_sq
t00 = time.time()


def log(*a):
    print(f"[{time.time() - t00:7.1f}s]", *a, flush=True)


if args.paired and args.vel_set:
    raise SystemExit("--paired and --vel-set are mutually exclusive")
bs = nt * (2 if args.paired else 1)  # rows per candidate
gamma = a_x = None
if args.paired:
    gamma = lc.load_gamma_red()
    a_x = np.load(lc.FILES + "/a_tensor_600_sensors.npz")["a_tensor"]
    if not args.eulerian:
        a_x = a_x - lc.rho_g() * gamma[:, :, None]
pos = np.loadtxt(lc.POS175, dtype=int)
aq = np.load(lc.OUT + "/aq_tensor_600_sensors.npz")["aq_tensor"]  # (21, 600, 420)
U = None
Wt = None
if args.vel_set:
    V = np.asarray(args.vel_set)
    a600 = np.load(lc.FILES + "/a_tensor_600_sensors.npz")["a_tensor"][:, pos[V], :]  # (600, |V|, 420) Eulerian
    idx600 = np.loadtxt(lc.IDX600, dtype=np.int64)
    with h5py.File(lc.FILES + "/gamma_rstar_175_sensors.h5", "r") as h:
        gm = h["mat"]
        order = np.argsort(idx600)
        g_rows = np.empty((NS, len(V)))
        for i in order:  # Gamma[idx600_i, idx175_V]
            g_rows[i] = gm[idx600[i], :][V]
    if not args.eulerian:
        a600 = a600 - lc.rho_g() * g_rows[:, :, None]
    gVV = g_rows[pos[V], :]  # Gamma_red[V, V]
    assert np.allclose(gVV, gVV.T, rtol=1e-8, atol=0)
    Lg = np.linalg.cholesky(np.eye(len(V)) + s * gVV)
    Lg_inv = np.linalg.inv(Lg)
    # U blocks are Toeplitz in the mixed tensor a_U[i,c,:] = sqrt(s) sum_j a[i,j,:] Lg^{-T}[j,c]
    a_U = np.sqrt(s) * np.einsum("ijl,cj->icl", a600, Lg_inv)
    U = lc.pv_block_matrix(a_U, np.arange(NS), np.arange(len(V)), nt_obs=nt)  # (NS*nt, |V|*nt)
    Bv = lc.qv_block_matrix(aq[:, pos, :], V, nt_obs=nt)  # (|V|*nt, Nq)
    Wt = np.sqrt(s) * np.einsum("cj,jtq->ctq", Lg_inv, Bv.reshape(len(V), nt, -1)).reshape(len(V) * nt, -1)
    log(f"velocity set {V.tolist()}: U {U.shape}, Wt {Wt.shape}")

os.makedirs(args.out_dir, exist_ok=True)

# ---------------- B and A_inv ----------------
if not args.skip_b:
    log("building B")
    with h5py.File(lc.FILES + "/GFqs_prior_4_2d.h5", "r") as h:
        Bd = h["B"]
        nq_tot = Bd.shape[1]
        B = np.empty((NS * nt, nq_tot))
        for i in range(NS):
            B[i * nt:(i + 1) * nt] = Bd[i * NT:i * NT + nt, :]
    if not args.eulerian:
        B -= lc.lagrangian_b_correction(aq, np.arange(NS), nt_obs=nt)
    if U is not None:
        B -= U @ Wt
    if args.paired:
        Bv = lc.qv_block_matrix(aq, np.arange(NS), nt_obs=nt)
        B = np.concatenate([B.reshape(NS, nt, nq_tot).astype(np.float32), Bv.reshape(NS, nt, nq_tot).astype(np.float32)],
                           axis=1).reshape(NS * bs, nq_tot)
        del Bv
    with h5py.File(f"{args.out_dir}/B_{args.tag}.h5", "w") as h:
        d = h.create_dataset("B", data=B, chunks=(bs, NT))
        d.attrs.update(paired=int(args.paired), n_obs=NS, obs_steps=nt, n_qoi=nq_tot // NT, qoi_steps=NT, lagrangian=int(not args.eulerian), vel_set=np.asarray(args.vel_set, dtype=np.int64))
    log("wrote B", B.shape)
    del B
    if Wt is not None:
        with h5py.File(lc.FILES + "/Kq_prior_4.h5", "r") as h:
            Gq = h["mat"][:].reshape(nq_tot, nq_tot)
        A = s * (Gq - Wt.T @ Wt)
        A = 0.5 * (A + A.T)
        Ainv = np.linalg.inv(A)
        err = np.abs(Ainv @ A - np.eye(nq_tot)).max()
        w = np.linalg.eigvalsh(A)
        log(f"A^V: eig min {w[0]:.3e} max {w[-1]:.3e}; inverse residual {err:.2e}")
        with h5py.File(f"{args.out_dir}/Ainv_{args.tag}.h5", "w") as h:
            d = h.create_dataset("A_inv", data=Ainv, chunks=(NT, NT))
            d.attrs.update(r_sq_baked=s, vel_set=np.asarray(args.vel_set, dtype=np.int64))

# ---------------- W (standard A-optimality) ----------------
if args.w:
    ctl = lc.load_control(args.n_control)
    taus = lc.control_taus(nt, args.tau_stride)
    c_x = ctl["c"] if args.eulerian else ctl["c"] - lc.rho_g() * ctl["gsc"][:, :, None]
    ncols = c_x.shape[1] * taus.size
    log(f"building W: {NS * bs} x {ncols} ({c_x.shape[1]} control nodes x {taus.size} parameter times)")
    with h5py.File(f"{args.out_dir}/W_{args.tag}.h5", "w") as h:
        d = h.create_dataset("G", shape=(NS * bs, ncols), dtype="float32")
        d.attrs.update(n_obs=NS, obs_steps=nt, paired=int(args.paired), lagrangian=int(not args.eulerian),
                       n_control=c_x.shape[1], tau_stride=args.tau_stride,
                       prior_trace=lc.control_prior_trace(ctl["gcc"], args.tau_stride, NT))
        step = 20
        for i0 in range(0, NS, step):
            rows = []
            for i in range(i0, min(NS, i0 + step)):
                rows.append(lc.w_pressure_rows(c_x[i], nt, taus))
                if args.paired:
                    rows.append(lc.w_velocity_rows(ctl["gsc"][i], nt, taus))
            d[i0 * bs:min(NS, i0 + step) * bs] = np.concatenate(rows).astype(np.float32)
    log("wrote W")

# ---------------- K ----------------
if args.skip_k:
    raise SystemExit


def work(i):
    with h5py.File(K_SRC, "r") as h:
        if args.k_2d:
            blk = h["K_matrix"][i * NT:i * NT + nt, :]
        else:
            blk = h["mat"][(i * NT) * N:(i * NT + nt) * N]
    blk = blk.reshape(nt, NS, NT)[:, :, :nt]
    if args.paired:  # numpy indexing only, so it is safe in the forked workers
        blk = lc.paired_row_block(blk.astype(args.dtype, copy=False), a_x, gamma, i, nt)
    blk = blk.reshape(bs, NS * bs)
    # NOTE: no BLAS in the forked workers (OpenBLAS threads hang after fork once the parent
    # has used them); the velocity downdate is applied in the parent.
    return i, blk


with h5py.File(K_SRC, "r") as h:
    dsrc = h["K_matrix"] if args.k_2d else h["mat"]
    at = dict(dsrc.attrs)
    assert dsrc.size == N * N, dsrc.shape
    assert at.get("n_obs", NS) == NS and at.get("obs_steps", NT) == NT and at.get("noise_added", 0) == 0, at
out = f"{args.out_dir}/K_{args.tag}_2d.h5"
UT = None if U is None else np.ascontiguousarray(U.T)
log("writing", out)
with h5py.File(out, "w") as h, mp.get_context("fork").Pool(args.workers) as pool:
    d = h.create_dataset("K_matrix", shape=(NS * bs, NS * bs), dtype=args.dtype, chunks=(bs, bs))
    d.attrs.update(paired=int(args.paired), n_obs=NS, obs_steps=nt, reindex=1, factorized=0, prior_scale=1.0, noise_added=0,
                   source=K_SRC, lagrangian=int(not args.eulerian), vel_set=np.asarray(args.vel_set, dtype=np.int64), r_sq_baked=(s if args.vel_set else 0.0))
    # batches bound the number of finished row blocks waiting in the parent (1.7 GB each when paired)
    for b0 in range(0, NS, args.workers):
        for i, blk in pool.map(work, range(b0, min(NS, b0 + args.workers)), chunksize=1):
            if U is not None:
                blk = blk - U[i * nt:(i + 1) * nt] @ UT
            d[i * bs:(i + 1) * bs, :] = blk.astype(args.dtype, copy=False)
        if (b0 // args.workers) % 4 == 0:
            log(f"  row block {b0}/{NS}")
log("done")
