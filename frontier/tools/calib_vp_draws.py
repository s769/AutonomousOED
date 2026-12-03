#!/usr/bin/env python3
"""Prior-draw calibration of a pressure + velocity (_VP) design (check 1, Frontier port; CPU, fp64).

Same method as the Perlmutter script ``files/lagr_oed/verification/check1_calibration/scripts/calib_vp_draws.py``
(read-only input; see its README).  Truths are drawn from the assumed model, data simulated with noise, the QoI
posterior computed for the design with two inversion weights, and the 95 % bands scored:

  Cov[d_clean (pressure; velocity); q] = s gamma^2 [[C_aug, B_aug], [B_aug^T, Kq]]
  C_aug  rows: k pressure channels (design order, nt steps each), then k velocity channels at the same sensors
  B_aug  pressure rows of the setup's B file, velocity rows aq[q, j, t'' - t]
  draws  d = gamma U^T w1 + gamma e  (U^T U = s C_aug + 1e-8 I),  q = gamma (X^T w1 + L22 w2),
         X = U^-T s B_aug,  L22 L22^T = s Kq - X^T X;  e: pressure N(0, 1), velocity N(0, ratio),
         ratio = sigma_v^2 / sigma_p^2 of the data files (0.0154): the draws carry velocity noise at that ratio
  invert K(alpha) = blockdiag(I, alpha I) + s C_aug,  q_map = s B^T K^-1 d,  Gamma_q = s Kq - s^2 B^T K^-1 B
         for alpha = 1 (legacy; deliberately mis-weighted for these draws) and alpha = ratio (data-consistent)
  score  95 % coverage of the QoI bands (+-1.96 sqrt(diag Gamma_q gamma^2)), residual energy / tr(post), rel. error;
         the same for the real truth (the existing noisy data of the design's sensors)
Random numbers: numpy default_rng(seed) on the CPU, in the order W1 (N x n), W2 (8820 x n), E (N x n), exactly as
the Perlmutter script (seed 11 there for every case), so a case with the same matrices gives the same draws.

Differences from the Perlmutter script (plumbing only): C_aug is assembled from the flat fp64 AutInv pressure K
(``K_prior_4[_lagrangian].h5``, leading nt steps of every block; ``$AOED_KFLAT_DIR`` copies if set) and the
paired-velocity blocks of ``lagrangian/lagr_common.py`` (as ``eval_design.py --paired``) instead of reading an
inversion directory's ``K_aug.h5`` (not on Orion); the inversion-directory checks (stored ``QoI_UQ_1e4.h5`` bracket,
``compute_map_mp`` q_map) are replaced by the round-1 cross-evaluation qvar of the same design when available;
LAPACK through ``lapack64.py`` (numpy's OpenBLAS; no scipy on Frontier); the three right-hand-side sets of each
alpha are solved in one call; the work is split into restartable stages (draws, one per alpha) under
``<out>/work/<case>/``; per-draw coverage / relative error are stored as well.

Usage (one case; the batch script frontier/10_calibration_vp.sbatch loops over the case table):
  python frontier/tools/calib_vp_draws.py run --case aqoi_eul_nt256_VP --out $AOED_RESULTS/calibration_vp
  python frontier/tools/calib_vp_draws.py list [--group main]     # case table
  python frontier/tools/calib_vp_draws.py readme --out DIR        # README.md from out/*.json
"""
import argparse
import functools
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "lagrangian"))
import lapack64 as lp  # noqa: E402
import lagr_common as lc  # noqa: E402

S_PRIOR = 1e4
NQ, NTQ, NT_FILE, NS = 21, 420, 420, 600
SEED = 11          # Perlmutter convention: default_rng(11) for every vp_draws case
N_DRAWS = 200
JITTER = 1e-8      # added to s C_aug for the draw factor (Perlmutter)
JITTERS = (1e-8, 1e-6, 1e-4)   # fallbacks if chol(s C_aug + 1e-8 I) fails by roundoff (420 s)
PERLMUTTER_RATIO = 1.1918558437255233e-13 / 7.738665858571982e-12   # hard-coded in the Perlmutter script

OBJS_MAIN = ("aqoi", "qoi")
OBJS_EXTRA = ("doptimal", "aoptimal")
SETUPS = [(p, t) for t in (256, 420) for p in ("eul", "lag")]


# ------------------------------------------------------------------------------------------- case table
def case_table():
    """All planned cases: dict name -> (group, design file, setup, selection alpha label)."""
    O = lc.OUT
    cases = {}
    for p, t in SETUPS:
        tag = f"{p}_nt{t}_VP"
        cases[f"uniform175_{tag}"] = dict(group="repro", design=f"{O}/designs/uniform175.txt", pressure=p, nt=t,
                                          selection="ad hoc 175 (no selection)", xeval_key="uniform175")
    for grp, objs in (("main", OBJS_MAIN), ("extra", OBJS_EXTRA)):
        for obj in objs:
            for p, t in SETUPS:
                tag = f"{p}_nt{t}_VP"
                cases[f"{obj}_{tag}"] = dict(group=grp, design=f"{O}/designs/{obj}_{tag}.txt", pressure=p, nt=t,
                                             selection="greedy, alpha = 1", xeval_key=f"{obj}_{tag}")
                cases[f"a0154_{obj}_{tag}"] = dict(group=grp, design=f"{O}/alpha0154/designs/{obj}_{tag}.txt",
                                                   pressure=p, nt=t, selection="greedy, alpha = 0.0154",
                                                   xeval_key=f"a0154_{obj}_{tag}")
    return cases


# ------------------------------------------------------------------------------------------- inputs
def setup_paths(pressure, nt):
    kdir = os.environ.get("AOED_KFLAT_DIR") or lc.FILES
    main = lc.FILES + "/acoustic-elastic-coupled-mw"
    if pressure == "eul":
        K, pn = kdir + "/K_prior_4.h5", main + "/Fm_true_600_sensors_noisy.h5"
    else:
        K, pn = kdir + "/K_prior_4_lagrangian.h5", main + "/Fm_true_lagrangian_600_sensors_noisy.h5"
    # B: the file the Perlmutter script used
    B = lc.FILES + "/GFqs_prior_4_2d.h5" if (pressure, nt) == ("eul", 420) else f"{lc.OUT}/B_{pressure}_nt{nt}.h5"
    return dict(K=K, B=B, p_noisy=pn, v_noisy=main + "/aug_obs_vec_noisy.h5",
                p_noisy_eul=main + "/Fm_true_600_sensors_noisy.h5",
                q_true=lc.CFS + "/acoustic-elastic-coupled-mw/F_qm_true.h5", Kq=lc.FILES + "/Kq_prior_4.h5",
                aq=lc.OUT + "/aq_tensor_600_sensors.npz", a=lc.FILES + "/a_tensor_600_sensors.npz",
                gamma=lc.OUT + "/gamma_red_600_sensors.npz")


def read_design(path):
    S = np.loadtxt(path, usecols=0, ndmin=1).astype(np.int64)
    assert S.size == np.unique(S).size, f"{path}: repeated sensors"
    return S


def pv_tensors(a_full, gamma, S, pressure):
    """a_pv[i, j, lag] = cov(p_{S_i}(t'+lag), v_{S_j}(t')) (Lagrangian: minus rho g Gamma_red), g_vv = Gamma_red[S, S]."""
    a_pv = a_full[np.ix_(S, S)]
    if pressure == "lag":
        a_pv = a_pv - lc.rho_g() * gamma[np.ix_(S, S)][:, :, None]
    return a_pv, gamma[np.ix_(S, S)]


def fill_caug(A, Cp, a_pv, g_vv, nt):
    """Noise-free C_aug (prior scale 1) into the C-ordered N x N buffer A: [[Cp, Cpv], [Cpv^T, g_vv (x) I_nt]],
    Cpv[(i,t),(j,t')] = a_pv[i, j, t - t'] for t >= t' (lagr_common.pv_block_matrix, one column block at a time)."""
    k = g_vv.shape[0]
    Np = k * nt
    assert A.shape == (2 * Np, 2 * Np) and Cp.shape == (Np, Np)
    for a in range(k):  # row blocks: keeps temporaries small
        A[a * nt:(a + 1) * nt, :Np] = Cp[a * nt:(a + 1) * nt]
    for c in range(k):
        blk = lc.toeplitz_lower(a_pv[:, c, :nt], nt, nt).reshape(Np, nt)   # (k nt, nt) = Cpv[:, c-block]
        A[:Np, Np + c * nt:Np + (c + 1) * nt] = blk
        A[Np + c * nt:Np + (c + 1) * nt, :Np] = blk.T
    eye = np.eye(nt)
    for c in range(k):   # velocity-velocity: Gamma_red[S_c, S_j] delta_{t t'}
        A[Np + c * nt:Np + (c + 1) * nt, Np:] = (g_vv[c][None, :, None] * eye[:, None, :]).reshape(nt, Np)


def build_b(Bp, aq_S, nt):
    """B_aug: pressure rows Bp (k nt x 8820) then velocity rows aq[q, j, t'' - t]."""
    Np = Bp.shape[0]
    B = np.empty((2 * Np, Bp.shape[1]))
    B[:Np] = Bp
    B[Np:] = lc.qv_block_matrix(aq_S, np.arange(aq_S.shape[1]), nt_obs=nt)
    return B


def add_diag(A, vals):
    A.reshape(-1)[:: A.shape[0] + 1] += vals


def _fast_scale(A, s):
    n = A.shape[0]
    step = max(1, (1 << 27) // n)
    for r in range(0, n, step):
        A[r:r + step] *= s


# ------------------------------------------------------------------------------------------- the two stages
def draw_stage(A, fill, B, Kq, s, g2, ratio, Np, nd, seed, log=print, jitters=None):
    """Joint draws of (noisy data, QoI). A: N x N C-ordered work buffer; fill(A) writes C_aug.
    The draw factor is chol(s C_aug + jitter I) with the Perlmutter jitter 1e-8 first; C_aug (noise-free) is
    numerically singular at 420 s, where that factorisation can fail by roundoff: then the next larger jitter of
    `jitters` is used (recorded; noise variance is 1 for pressure and 0.0154 for velocity in these units)."""
    jitters = JITTERS if jitters is None else jitters
    N = A.shape[0]
    failures = []
    for jit in jitters:
        fill(A)
        _fast_scale(A, s)
        add_diag(A, jit)
        info = lp.potrf(A.T, lower=False)          # A.T is the F-ordered view; U in its upper triangle
        if info == 0:
            break
        # LAPACK leaves the non-positive updated pivot on the diagonal of the failing row
        j = info - 1
        failures.append(dict(jitter=jit, info=int(info), pivot=float(A[j, j])))
        log(f"draw factor FAILED with jitter {jit:g}: leading minor {info} (row {j}, "
            f"{'pressure' if j < Np else 'velocity'} block), updated pivot {A[j, j]:.3e}")
    else:
        raise RuntimeError(f"draw factor failed for every jitter {jitters}: {failures}")
    log(f"draw factor done (jitter {jit:g})")
    X = np.asfortranarray(s * B)
    info = lp.trtrs(A.T, X, lower=False, trans=1)    # X = U^-T s B
    assert info == 0, info
    S22 = s * Kq - X.T @ X
    S22 = 0.5 * (S22 + S22.T)
    ev, U = np.linalg.eigh(S22)
    # Eigenvector signs are LAPACK-dependent (the Perlmutter run used scipy's eigh on another BLAS), and they
    # change the realisation of the conditional QoI part L22 W2 (not its law).  Fix them (largest-|entry|
    # component positive) so that this realisation no longer depends on the eigensolver.
    piv = np.abs(U).argmax(0)
    U *= np.where(U[piv, np.arange(U.shape[1])] < 0, -1.0, 1.0)[None, :]
    L22 = U * np.sqrt(np.clip(ev, 0, None))
    rng = np.random.default_rng(seed)
    g = np.sqrt(g2)
    W1 = rng.standard_normal((N, nd))
    W2 = rng.standard_normal((Kq.shape[0], nd))
    E = rng.standard_normal((N, nd))
    E[Np:] *= np.sqrt(ratio)
    UW = np.asfortranarray(W1)
    lp.trmm_left(A.T, UW, lower=False, trans=1)        # U^T W1
    Dn = g * np.ascontiguousarray(UW) + g * E
    Qt = g * (X.T @ W1 + L22 @ W2)
    log("drew")
    return dict(Dn=Dn, Qt=Qt, cond_min_eig=float(ev[0]), cond_max_eig=float(ev[-1]), jitter=float(jit),
                jitter_failures=failures)


def alpha_stage(A, fill, B, Kq, s, g2, alpha, Np, Dn, Qt, d_obs, q_true, log=print):
    """Invert the draws and the real data with weight alpha; Perlmutter statistics + per-draw arrays."""
    N = A.shape[0]
    fill(A)
    _fast_scale(A, s)
    add_diag(A, np.r_[np.ones(Np), alpha * np.ones(N - Np)])
    info = lp.potrf(A.T, lower=False)
    assert info == 0, f"alpha {alpha}: potrf info {info}"
    log(f"alpha {alpha}: factor done")
    nq = B.shape[1]
    R = np.empty((N, nq + 1 + Dn.shape[1]), order="F")
    R[:, :nq] = B
    R[:, nq] = d_obs
    R[:, nq + 1:] = Dn
    info = lp.potrs(A.T, R, lower=False)
    assert info == 0, info
    Q = s * Kq - s * s * (B.T @ R[:, :nq])
    Q = 0.5 * (Q + Q.T)
    trKq = np.trace(Kq)
    e = {"alpha": float(alpha), "qvar": float(np.trace(Q) / (s * trKq))}
    qm_real = s * (B.T @ R[:, nq])
    sd = np.sqrt(np.clip(np.diag(Q), 0, None) * g2)
    Qm = s * (B.T @ R[:, nq + 1:])
    del R
    Rr = Qt - Qm
    inside = np.abs(Rr) <= 1.96 * sd[:, None]
    rel = np.linalg.norm(Rr, axis=0) / np.linalg.norm(Qt, axis=0)
    cov_d = inside.mean(0)
    e["draws"] = dict(cov95_mean=float(inside.mean()),
                      cov95_p05_p50_p95=[float(x) for x in np.quantile(cov_d, [0.05, .5, .95])],
                      resid_energy_over_trpost=float((Rr ** 2).sum(0).mean() / (np.trace(Q) * g2)),
                      rms_rel_err=float(np.sqrt((rel ** 2).mean())), sqrt_qvar=float(np.sqrt(e["qvar"])))
    rr = q_true - qm_real
    e["real_truth"] = dict(cov95=float((np.abs(rr) <= 1.96 * sd).mean()),
                           rel_err=float(np.linalg.norm(rr) / np.linalg.norm(q_true)),
                           resid_energy_over_trpost=float(rr @ rr / (np.trace(Q) * g2)))
    e["per_draw"] = dict(cov95=[float(x) for x in cov_d], rel_err=[float(x) for x in rel])
    e["goal_a_value"] = float(trKq * (1 - e["qvar"]) / s)   # tr(B^T K^-1 B) = tr(Gq - Gq_post)/s
    return e


# ------------------------------------------------------------------------------------------- driver
def _dump(obj, path):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def _rss_gb():
    try:
        for line in open("/proc/self/status"):
            if line.startswith("VmHWM"):
                return int(line.split()[1]) / 1e6
    except OSError:
        pass
    return None


def alpha_key(a):
    return f"alpha_{a:.4g}"


def xeval_qvar(key, alpha, tag):
    """Round-1 cross-evaluation qvar of the same design at 175 sensors (xeval_a<alpha>/xeval_<tag>_aqoi.json)."""
    d = os.environ.get("AOED_RESULTS")
    if not d or key is None:
        return None
    lbl = "1" if alpha == 1.0 else "0.0154"
    f = f"{d}/xeval_a{lbl}/xeval_{tag}_aqoi.json"
    try:
        x = json.load(open(f))
    except (OSError, ValueError):
        return None
    v = x.get("qvar", {}).get(key, {}).get("175")
    return None if v is None else dict(qvar=float(v), file=f, vel_noise_ratio=x.get("vel_noise_ratio"))


def run_case(args):
    import h5py
    t0 = time.time()

    def log(*a):
        print(f"[{time.time() - t0:8.1f}s]", *a, flush=True)

    table = case_table()
    if args.case in table:
        spec = dict(table[args.case])
    else:
        assert args.design and args.setup, f"unknown case {args.case}: give --design and --setup"
        spec = dict(group="custom", design=args.design, selection=args.selection or "unknown", xeval_key=None)
    if args.design:
        spec["design"] = args.design
    if args.setup:
        p, t = args.setup.split("_nt")
        spec.update(pressure=p, nt=int(t))
    pressure, nt = spec["pressure"], spec["nt"]
    out_dir = os.path.join(args.out, "out")
    work = os.path.join(args.out, "work", args.case)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(work, exist_ok=True)
    final = os.path.join(out_dir, f"vp_draws_{args.case}.json")
    if os.path.exists(final) and not args.force:
        log(f"{final} exists: skip")
        return 0
    P = setup_paths(pressure, nt)
    with h5py.File(P["p_noisy"]) as h:
        g2 = float(h["vec"].attrs["noise_cov"])
    with h5py.File(P["v_noisy"]) as h:
        gv2 = float(h["vec"].attrs["noise_cov"])
    with h5py.File(P["p_noisy_eul"]) as h:
        g2_eul = float(h["vec"].attrs["noise_cov"])
    ratio = gv2 / g2_eul          # as the Perlmutter script: velocity / Eulerian pressure noise variance
    assert abs(ratio - PERLMUTTER_RATIO) < 1e-15, (ratio, PERLMUTTER_RATIO)
    alphas = [1.0, ratio] if args.alphas == "both" else [1.0 if a == "1" else ratio for a in args.alphas.split(",")]
    S = read_design(spec["design"])
    if args.k_first:
        assert args.case not in table, "--k-first needs a custom case name (smoke tests)"
        S = S[:args.k_first]
    k = S.size
    Np = k * nt
    N = 2 * Np
    nd, seed = args.n_draws, args.seed
    draws_f = os.path.join(work, "draws.npz")
    alpha_f = {a: os.path.join(work, f"{alpha_key(a)}.json") for a in alphas}
    todo_draws = not os.path.exists(draws_f)
    todo_alpha = [a for a in alphas if not os.path.exists(alpha_f[a])]
    meta = dict(case=args.case, N=N, gamma2=g2, velocity_noise_ratio_in_data=ratio,
                design_file=spec["design"], design_selection=spec["selection"], k=int(k), pressure=pressure,
                nt_obs=nt, prior_scale=S_PRIOR, seed=seed, rng="numpy.random.default_rng(seed).standard_normal, "
                "order W1 (N x n), W2 (8820 x n), E (N x n), generated on the CPU",
                n_draws=nd, draw_jitter_tried=[float(x) for x in args.jitters.split(',')] if args.jitters else list(JITTERS),
                eigvec_sign_convention="largest-|entry| component of each eigenvector of s Kq - X^T X positive "
                "(fixes the realisation of the conditional QoI part; the Perlmutter run used LAPACK's signs)", K_file=P["K"], B_file=P["B"],
                real_data=dict(pressure=P["p_noisy"], velocity=P["v_noisy"]),
                note_alpha=("draws carry velocity noise at sigma_v^2 / sigma_p^2 = velocity_noise_ratio_in_data "
                            "(1 % relative noise on pressure and velocity separately); the alpha = 1 inversion "
                            "is therefore deliberately mis-weighted (legacy weight), alpha = 0.0154 is "
                            "data-consistent"),
                code="frontier/tools/calib_vp_draws.py (port of check1_calibration/scripts/calib_vp_draws.py)",
                lapack=lp.library(), blas_numpy="numpy's OpenBLAS (GEMMs, eigh)")
    log(f"case {args.case}: k={k} nt={nt} N={N} design={spec['design']} stages: draws={todo_draws} "
        f"alphas={todo_alpha} BLAS threads={lp.get_threads()} lib={lp.library()}")
    timing = {}
    if todo_draws or todo_alpha:
        tt = time.time()
        a_full = np.load(P["a"])["a_tensor"]
        gamma = np.load(P["gamma"])["gamma"]
        a_pv, g_vv = pv_tensors(a_full, gamma, S, pressure)
        del a_full
        aq = np.load(P["aq"])["aq_tensor"]
        with h5py.File(P["B"]) as h:
            nb = int(h["B"].attrs.get("obs_steps", NT_FILE))
            Bp = np.empty((Np, NQ * NTQ))
            for j, i in enumerate(S):
                Bp[j * nt:(j + 1) * nt] = h["B"][i * nb:i * nb + nt]
        B = build_b(Bp, aq[:, S, :], nt)
        del Bp
        with h5py.File(P["Kq"]) as h:
            Kq = h["mat"][:].reshape(NQ * NTQ, -1)
        Kq = 0.5 * (Kq + Kq.T)
        q_true = lc.read_vec(P["q_true"])
        rows = (S[:, None] * NT_FILE + np.arange(nt)[None, :]).reshape(-1)
        d_obs = np.concatenate([lc.read_vec(P["p_noisy"])[rows], lc.read_vec(P["v_noisy"])[rows]])
        with h5py.File(P["K"]) as h:
            at = h["mat"].attrs
            assert float(at["prior_scale"]) == 1.0 and int(at["noise_added"]) == 0
        log(f"reading pressure C ({k} strips, {args.workers} workers) from {P['K']}")
        Cp = np.empty((Np, Np))
        reader = functools.partial(lc.read_k_strip, cols=S, nt=nt, path=P["K"], two_d=False)
        lc.pool_k_rows(Cp, S, nt, args.workers, reader, log=lambda a: log(f"  C rows {a}/{k}"))
        timing["inputs_s"] = time.time() - tt
        log("inputs read")
        fill = functools.partial(fill_caug, Cp=Cp, a_pv=a_pv, g_vv=g_vv, nt=nt)
        A = np.empty((N, N))
        if todo_draws:
            tt = time.time()
            jits = tuple(float(x) for x in args.jitters.split(",")) if args.jitters else JITTERS
            dr = draw_stage(A, fill, B, Kq, S_PRIOR, g2, ratio, Np, nd, seed, log=log, jitters=jits)
            timing["draws_s"] = time.time() - tt
            tmp = f"{draws_f}.tmp{os.getpid()}.npz"
            np.savez(tmp, Dn=dr["Dn"], Qt=dr["Qt"], cond=np.array([dr["cond_min_eig"], dr["cond_max_eig"]]),
                     jitter=dr["jitter"], jitter_failures=json.dumps(dr["jitter_failures"]),
                     seed=seed, nd=nd, rss_gb=_rss_gb(), seconds=timing["draws_s"])
            os.replace(tmp, draws_f)
            log(f"draws saved ({timing['draws_s']:.0f} s, peak RSS {_rss_gb():.1f} GB)")
        z = np.load(draws_f)
        Dn, Qt = z["Dn"], z["Qt"]
        assert Dn.shape == (N, nd) and int(z["seed"]) == seed
        for a in todo_alpha:
            tt = time.time()
            e = alpha_stage(A, fill, B, Kq, S_PRIOR, g2, a, Np, Dn, Qt, d_obs, q_true, log=log)
            e["seconds"] = time.time() - tt
            e["peak_rss_gb"] = _rss_gb()
            e["qvar_round1_xeval"] = xeval_qvar(spec.get("xeval_key"), a, f"{pressure}_nt{nt}_VP")
            _dump(e, alpha_f[a])
            log(f"alpha {a:.4g}: {json.dumps({kk: v for kk, v in e.items() if kk != 'per_draw'})}")
        del A
    need = [1.0, ratio]
    if not all(os.path.exists(os.path.join(work, f"{alpha_key(a)}.json")) for a in need):
        log(f"stages done for alphas {[f'{a:.4g}' for a in alphas]}; final json needs both alphas: not written")
        return 0
    alphas = need
    z = np.load(draws_f)
    res = dict(meta)
    res["cond_cov_q_given_dclean"] = dict(min_eig=float(z["cond"][0]), max_eig=float(z["cond"][1]))
    res["draw_stage"] = dict(seconds=float(z["seconds"]), peak_rss_gb=float(z["rss_gb"]))
    if "jitter" in z:
        res["draw_jitter"] = float(z["jitter"])
        res["draw_jitter_failures"] = json.loads(str(z["jitter_failures"]))
    for a in alphas:
        res[alpha_key(a)] = json.load(open(alpha_f[a]))
    res["host"] = os.uname().nodename
    _dump(res, final)
    log(f"wrote {final}")
    return 0


# ------------------------------------------------------------------------------------------- README
def write_readme(out):
    import glob
    table = case_table()
    rows, done = [], set()
    for f in sorted(glob.glob(f"{out}/out/vp_draws_*.json")):
        r = json.load(open(f))
        done.add(r["case"])
        for key in sorted(k for k in r if k.startswith("alpha_")):
            e = r[key]
            d = e["draws"]
            x = e.get("qvar_round1_xeval") or {}
            rows.append(f"| {r['case']} | `{os.path.relpath(r['design_file'], lc.OUT)}` | {r['design_selection']} | "
                        f"{e['alpha']:.6g} | {r['n_draws']} | {r['seed']} | {e['qvar']:.6g} | "
                        f"{x.get('qvar', float('nan')):.6g} | {d['cov95_mean']:.4f} "
                        f"({d['cov95_p05_p50_p95'][0]:.3f}-{d['cov95_p05_p50_p95'][2]:.3f}) | "
                        f"{d['resid_energy_over_trpost']:.3f} | {d['rms_rel_err']:.4f} vs {d['sqrt_qvar']:.4f} | "
                        f"{e['real_truth']['cov95']:.3f} / {e['real_truth']['rel_err']:.4f} / "
                        f"{e['real_truth']['resid_energy_over_trpost']:.3f} | {r.get('draw_jitter', 1e-8):g} | {e.get('seconds', 0):.0f} |")
    missing = [c for c in table if c not in done]
    txt = f"""# Prior-draw calibration of the pressure + velocity designs (Frontier, round 2)

Written by `frontier/tools/calib_vp_draws.py readme` on {time.strftime('%Y-%m-%d %H:%M %Z')}.

## What was run
Method unchanged from the Perlmutter check 1 (`files/lagr_oed/verification/check1_calibration/`, script
`scripts/calib_vp_draws.py`): truths drawn jointly with the noise-free data from the assumed prior
(prior 4, white in time, s = 1e4), noise added, the QoI posterior of the design computed with inversion weight
alpha = 1 and alpha = sigma_v^2 / sigma_p^2 = 0.0154, the 95 % bands scored on every draw.

* Sample size: n_draws per case (column), the same draws for both alphas of a case.
* Seeds: numpy `default_rng(seed)` on the CPU (column; 11 for every case, the Perlmutter convention), drawn in the
  order W1 (N x n), W2 (8820 x n), E (N x n). Same seed and same matrices give the same draws.
* Noise of the draws: pressure gamma^2 (the case's noisy pressure file), velocity 0.0154 gamma^2 (1 % relative noise
  on pressure and velocity separately, as in the data files). **The alpha = 1 inversion is therefore deliberately
  mis-weighted** (legacy weight); alpha = 0.0154 is the data-consistent weight.
* Design files: column 2 (relative to `files/lagr_oed/`); `designs/` = greedy at alpha = 1, `alpha0154/designs/` =
  greedy re-selection at alpha = 0.0154; every design is inverted with both alphas.
* Differences from the Perlmutter script, none changing the law of the draws: (i) the eigenvectors of
  s Kq - X^T X get a fixed sign (largest-|entry| component positive) instead of the eigensolver's, so the
  conditional QoI part of a draw no longer depends on the LAPACK build (the Perlmutter realisation cannot be
  reproduced draw by draw for that reason; deterministic quantities - qvar, real-truth numbers - agree to
  ~1e-13); (ii) the draw factor chol(s C_aug + jitter I) uses the Perlmutter jitter 1e-8 when it succeeds and
  the next of 1e-6, 1e-4 when it fails by roundoff (C_aug is numerically singular at 420 s): column "draw
  jitter" (noise variance in these units: 1 pressure, 0.0154 velocity).
* Matrices: flat fp64 pressure K (`K_prior_4[_lagrangian].h5`, leading nt steps), paired velocity blocks as
  `lagrangian/eval_design.py --paired`, B from the setup's B file (as Perlmutter), fp64 LAPACK on one CPU node per
  case (numpy's OpenBLAS at 256 s, MKL at 420 s where that OpenBLAS's dpotrf fails; field `lapack` of each json).
* Check against round 1: `qvar` here vs the round-1 cross-evaluation (`xeval_a<alpha>/xeval_*_aqoi.json`, qvar at
  175; those runs used alpha = 0.0154 exactly, not 0.015401, and are fp32 GPU runs).
* Per case: `out/vp_draws_<case>.json` (Perlmutter format plus `alpha`, design file, seed, per-draw coverage and
  relative error, timings, peak memory); logs in `logs/`; restart files in `work/<case>/`.

## Results ({len(done)} cases)

| case | design file | selection | alpha | draws | seed | qvar | qvar round-1 xeval | draws cov95 mean (5-95 %) | draws resid energy / tr post | draws rms rel err vs sqrt(qvar) | REAL truth cov95 / rel err / resid energy / tr post | draw jitter | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
""" + "\n".join(rows) + f"""

## Not run
{', '.join(missing) if missing else 'nothing: every case of the table was run.'}

Not available on Orion, hence not repeated: the Perlmutter inversion-directory checks (stored `uq/QoI_UQ_1e4.h5`
bracket, `compute_map_mp` q_map on the real data); replaced by the round-1 qvar column above.
"""
    tmp = f"{out}/README.md.tmp"
    with open(tmp, "w") as f:
        f.write(txt)
    os.replace(tmp, f"{out}/README.md")
    print(f"wrote {out}/README.md ({len(done)} cases, {len(missing)} not run)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--case", required=True)
    r.add_argument("--out", required=True, help="results directory (calibration_vp)")
    r.add_argument("--design", help="override / custom design file")
    r.add_argument("--setup", help="override / custom setup, e.g. eul_nt256")
    r.add_argument("--selection", help="label for a custom design")
    r.add_argument("--n-draws", type=int, default=N_DRAWS)
    r.add_argument("--seed", type=int, default=SEED)
    r.add_argument("--alphas", default="both", help="both | 1 | data | 1,data")
    r.add_argument("--workers", type=int, default=16)
    r.add_argument("--force", action="store_true")
    r.add_argument("--jitters", default=None,
                   help="comma list of draw-factor jitters tried in order (default 1e-8,1e-6,1e-4; 1e-8 = Perlmutter)")
    r.add_argument("--k-first", type=int, default=None, help="smoke tests only: first k sensors of the design")
    li = sub.add_parser("list")
    li.add_argument("--group", nargs="*", default=None)
    li.add_argument("--nt", type=int, default=None)
    rd = sub.add_parser("readme")
    rd.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "run":
        return run_case(args)
    if args.cmd == "list":
        for name, c in case_table().items():
            if (args.group is None or c["group"] in args.group) and (args.nt is None or c["nt"] == args.nt):
                print(name, c["group"], c["nt"], c["design"])
        return 0
    write_readme(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
