#!/usr/bin/env python
"""Control-point tensors for standard (parameter-space) A-optimality and paired velocity channels.

Standard A-optimality minimises tr(Gamma_post), the space-time integral of the pointwise
posterior variance of the parameter m(x, tau).  The exact data-space form needs G G^* (N x N).
Here the integral is replaced by a quadrature over `n_c` control nodes x_k drawn with probability
proportional to the lumped mass (i.e. uniformly in area), which needs only

  c[i, k, lag]  = (Gamma F^* e_{i,.})(x_k, lag) = cov(pressure_i(t'+lag), m(x_k, t'))   (lag >= 0)
  Gamma_red     = Gamma restricted to the 600 sensor nodes and the control nodes

`c` is the prior-smoothed adjoint tree sampled at the control nodes (the same construction as the
a_tensor, which is `c` sampled at the sensor nodes); Gamma_red comes from
AutonomousInversion/src/util/prior_solve_unit_indices.py run on `<out>/control_all_idx.txt`.

Stages
  points   choose the control nodes               -> control_idx.txt, control_all_idx.txt
  ctensor  sample the 600-sensor prior tree       -> c_tensor_600_sensors.npz  (and check vs a_tensor)
  pack     combine with the reduced prior         -> control_600_sensors.npz
"""
import argparse, os, time
import multiprocessing as mp
import numpy as np
import h5py
import lagr_common as lc

ap = argparse.ArgumentParser()
ap.add_argument("stage", choices=["points", "ctensor", "pack"])
ap.add_argument("--out-dir", default=lc.OUT)
ap.add_argument("--n-control", type=int, default=512)
ap.add_argument("--seed", type=int, default=2026)
ap.add_argument("--mass", default=lc.FILES + "/../prior_4/files/mass/binary/csr.h5")
ap.add_argument("--tree", nargs="+", default=[lc.FILES + "/p2o_prior_4_reindex", lc.CFS + "/p2o_prior_4_reindex"],
                help="prior-smoothed 600-sensor adjoint tree(s); each file is taken from the first tree that has it complete")
ap.add_argument("--red-prior", default=None, help="output of prior_solve_unit_indices.py --output on control_all_idx.txt")
ap.add_argument("--workers", type=int, default=16)
args = ap.parse_args()
O = args.out_dir
t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)


idx600 = np.loadtxt(lc.IDX600, dtype=np.int64)

if args.stage == "points":
    with h5py.File(args.mass, "r") as h:
        indptr = h["indptr"][()]
        data = h["data"][()]
    lumped = np.add.reduceat(data, indptr[:-1])
    n = lumped.size
    assert lumped.min() > 0
    p = lumped.copy()
    p[idx600] = 0.0  # keep control nodes distinct from sensor nodes
    p /= p.sum()
    rng = np.random.default_rng(args.seed)
    ctrl = np.sort(rng.choice(n, size=args.n_control, replace=False, p=p))
    np.savetxt(f"{O}/control_idx.txt", ctrl, fmt="%d")
    np.savetxt(f"{O}/control_all_idx.txt", np.concatenate([idx600, ctrl]), fmt="%d")
    log(f"n_param {n}, total area {lumped.sum():.6e}, {args.n_control} control nodes -> {O}/control_idx.txt")
    raise SystemExit

ctrl = np.loadtxt(f"{O}/control_idx.txt", dtype=np.int64)
nodes = np.concatenate([idx600, ctrl])
order = np.argsort(nodes)

if args.stage == "ctensor":
    metas = []
    for tr in args.tree:
        m = open(f"{tr}/binary/meta_adj").read().split()
        metas.append((tr, int(m[0]), int(m[1]), int(m[2]), m[3], m[4]))
    _, nvec, n_param, nt, prefix, ext = metas[0]
    assert nvec == 600, nvec
    full = 8 * n_param * nt

    def pick(i):
        for tr, *_ in metas:
            f = f"{tr}/binary/{prefix}{i:06d}{ext}"
            if os.path.exists(f) and os.path.getsize(f) >= full:
                return f
        raise FileNotFoundError(f"vec {i}")

    def work(i):
        out = np.empty((len(nodes), nt))
        with h5py.File(pick(i), "r") as h:
            d = h["vec"]
            for o in order:  # ascending file offset
                j = nodes[o]
                out[o] = d[j * nt:(j + 1) * nt]
        return i, out

    c = np.empty((600, len(nodes), nt))
    with mp.get_context("fork").Pool(args.workers) as pool:
        for n_done, (i, out) in enumerate(pool.imap_unordered(work, range(600))):
            c[i] = out
            if n_done % 50 == 0:
                log(f"  {n_done}/600 vectors")
    a_ref = np.load(lc.FILES + "/a_tensor_600_sensors.npz")["a_tensor"]
    err = np.abs(c[:, :600, :] - a_ref).max() / np.abs(a_ref).max()
    log(f"sensor-node samples vs a_tensor_600_sensors: max rel diff {err:.3e}")
    assert err < 1e-12, err
    np.savez(f"{O}/c_tensor_600_sensors.npz", c_tensor=c[:, 600:, :], control_idx=ctrl, param_steps=nt, n_param=n_param)
    log("wrote", f"{O}/c_tensor_600_sensors.npz", c[:, 600:, :].shape)
    raise SystemExit

# pack
with h5py.File(args.red_prior, "r") as h:
    G = h["mat"][()]
    assert np.array_equal(h["indices"][()], nodes)
asym = np.abs(G - G.T).max() / np.abs(G).max()
G = 0.5 * (G + G.T)
w = np.linalg.eigvalsh(G)
log(f"reduced prior {G.shape}: asymmetry {asym:.2e}, eig min {w[0]:.3e} max {w[-1]:.3e}")
# cross-check against the 175-sensor Gamma R^* file (rows = mesh nodes, columns = 175 sensors)
pos = np.loadtxt(lc.POS175, dtype=int)
with h5py.File(lc.FILES + "/gamma_rstar_175_sensors.h5", "r") as h:
    gm = h["mat"]
    ref = np.stack([gm[idx600[i], :] for i in np.sort(pos)[:8]])
got = G[np.sort(pos)[:8]][:, pos]
log(f"vs gamma_rstar_175_sensors (8 rows): max rel diff {np.abs(got - ref).max() / np.abs(ref).max():.3e}")
c = np.load(f"{O}/c_tensor_600_sensors.npz")["c_tensor"]
np.savez(f"{O}/control_600_sensors.npz", c_tensor=c, control_idx=ctrl,
         gamma_ss=G[:600, :600], gamma_sc=G[:600, 600:], gamma_cc_diag=np.diag(G)[600:].copy(), gamma_cc=G[600:, 600:])
np.savez(f"{O}/gamma_red_600_sensors.npz", gamma=G[:600, :600], indices=idx600)
log("wrote", f"{O}/control_600_sensors.npz", f"{O}/gamma_red_600_sensors.npz")
