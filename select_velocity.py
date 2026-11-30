#!/usr/bin/env python
"""Greedy sensor selection with a velocity channel at every selected sensor, and exact standard
A-optimality, with the memory footprint of a pressure-only run.

Math: lagrangian/VELOCITY_SCHUR.md.  Summary of what is kept and what a candidate costs:

  retained set S (k sensors, nt steps each), s = r_sq, stored matrices are noise-free covariances

    Lam   (k, k)        Cholesky factor of A_S = I + s Gamma_SS            (velocity block, fp64)
    u     (n, k, nt)    conditioned pressure/velocity lag vectors of every candidate   (fp64)
    wq    (k, nq, ntq)  conditioned QoI/velocity lag vectors                           (fp64)
    Kt    (k nt)^2      I + s C^S_SS : pressure Hessian given the velocity data of S
    Lt    (k nt)^2      Cholesky factor of Kt (refactored once per greedy step)
    Bt,E0 (k nt, nqt)   B^S_S and E0 = Lt^-1 (s Bt)                      (goal objectives)
    Mt,Q  (k nt)^2      M^S_SS and Q = Lt^-1 Mt Lt^-T                    (standard A)

  A candidate c adds the 2 nt rows [p_c ; v~_c] (pressure, and its velocity whitened against the
  velocity data of S).  With the right-hand sides R = [s C^S_{S,c}, sqrt(s) T(u_c[S])] and
  F = Lt^-1 R (one triangular solve with 2 nt right-hand sides):

    Kc = K0 - F^T F              (2nt x 2nt)   residual Hessian of the new rows given the data of S
    Hc = H0 - F^T E0             (2nt x nqt)   residual cross-covariance with the QoI
    Rc = M0 - F^T N - N^T F + F^T Q F,  N = Lt^-1 [M^S_{S,c}, T(y_c[S])]

    D          gain = 2 nt log lam_cc + log det Kc
    goal D     gain = -log det(I - Jc Gq_post(S)^-1 Jc^T / s),   Jc = chol(Kc)^-1 Hc
    goal A     gain = |Jc|_F^2 / s^2
    standard A gain = tr(Kc^-1 Rc)

  Nothing of size (2 k nt)^2 is formed and no solve with nqt right-hand sides is done per
  candidate.  --velocity none is the same code with nt-row blocks [p_c] and reproduces the
  objectives of select_sensors.py (doptimal, qoi, aqoi).

The scoring core (GreedyState + a Problem) runs on CPU tensors without MPI or HDF5; the tests in
tests/test_select_velocity.py compare it with dense fp64 brute force.
"""
import os

if not os.environ.get("PYTORCH_CUDA_ALLOC_CONF") and not os.environ.get("PYTORCH_ALLOC_CONF"):
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "garbage_collection_threshold:0.5,expandable_segments:True"

import argparse
import json
import math
import sys
import time

import numpy as np
import torch
import torch.nn.functional as TF

# Same constants as lagrangian/lagr_common.py (kept in sync by a unit test).
FILES = "/pscratch/sd/s/skw/CDS_SHARED/mw-mesh-420s/files"
OUT = FILES + "/lagr_oed"
RHO_G = 1025.0 * 9.80665e-6

OBJECTIVES = ("doptimal", "qoi", "aqoi", "aoptimal")
LABEL = {"doptimal": "D-optimal", "qoi": "goal-oriented D", "aqoi": "goal-oriented A", "aoptimal": "standard A"}
NEG_INF = float("-inf")


# ------------------------------------------------------------------------------------------------
# Structured blocks
# ------------------------------------------------------------------------------------------------
def toeplitz(x, nr, nc):
    """T[..., t, tau] = x[..., t - tau] for 0 <= t - tau < len, else 0.   x: (..., len)."""
    n = x.shape[-1]
    lag = torch.arange(nr, device=x.device)[:, None] - torch.arange(nc, device=x.device)[None, :]
    ok = (lag >= 0) & (lag < n)
    return x[..., lag.clamp(0, n - 1)] * ok.to(x.dtype)


def diag_cumsum(x):
    """P[..., t, t'] = sum_{j=0}^{min(t,t')} x[..., t-j, t'-j]: cumulative sum along diagonals.

    With x = X^T Y (X, Y: m lag vectors as rows) this is sum_m T(X_m) T(Y_m)^T, the block
    P(x, y) of VELOCITY_SCHUR.md.  The matrix is padded to width W = C + R and re-read with row
    length W + 1, which puts every diagonal into its own column; one cumsum along rows does it.
    """
    *batch, r, c = x.shape
    if r == 0 or c == 0 or x.numel() == 0:
        return x.clone()
    w = c + r
    z = TF.pad(x, (0, r)).reshape(*batch, r * w)
    z = TF.pad(z, (0, r)).view(*batch, r, w + 1)
    z.cumsum_(dim=-2)
    return z.view(*batch, r * (w + 1))[..., : r * w].view(*batch, r, w)[..., :c]


def lower_solve(L, B):
    """L^-1 B for lower-triangular L (handles the empty factor)."""
    if L.shape[0] == 0:
        return B.clone()
    return torch.linalg.solve_triangular(L, B, upper=False)


def cholesky_fp64_arith(K, nb=2048, cb=4096):
    """Lower Cholesky factor of a single-precision SPD matrix, computed in double precision
    arithmetic and stored in single precision.  Returns (L, log det K).

    K = I + s C has eigenvalues from 1 (the noise floor) to ~1e5 here, so the backward error of a
    single-precision factorisation (measured 3e-7 |K| for cuSOLVER spotrf) is not small against the
    noise floor: E0 = L^-1 (s B) came out wrong by 2e-3 and the goal-A value by 5e-4 at 14 sensors.
    With double-precision accumulation of the block columns (left-looking; products of the stored
    single-precision columns are exact in double) only the rounding of the stored entries is left:
    3e-8 |K| backward, E0 to 2e-5, goal-A value to 3e-6 -- the same as a full double-precision
    factorisation of the stored K, without its 2 n^2 extra words, at ~2.5x the time of spotrf.
    Only the lower triangle of K is read."""
    n = K.shape[0]
    L = torch.empty_like(K)
    f64 = torch.float64
    logdet = 0.0
    for j0 in range(0, n, nb):
        j1 = min(n, j0 + nb)
        col = K[j0:, j0:j1].to(f64)
        for c0 in range(0, j0, cb):
            c1 = min(j0, c0 + cb)
            col.addmm_(L[j0:, c0:c1].to(f64), L[j0:j1, c0:c1].to(f64).T, alpha=-1.0)
        Ljj = torch.linalg.cholesky(col[: j1 - j0])
        logdet += float(2.0 * torch.log(Ljj.diagonal()).sum())
        L[:j0, j0:j1] = 0
        L[j0:j1, j0:j1] = Ljj
        if j1 < n:
            L[j1:, j0:j1] = torch.linalg.solve_triangular(Ljj, col[j1 - j0 :].T, upper=False).T
    return L, logdet


def _two_sided_solve_(L, A, block=4096):
    """A <- L^-1 A L^-T in place, in column / row panels (bounds the temporaries)."""
    n = A.shape[0]
    for j0 in range(0, n, block):
        j1 = min(n, j0 + block)
        A[:, j0:j1] = torch.linalg.solve_triangular(L, A[:, j0:j1], upper=False)
    for i0 in range(0, n, block):
        i1 = min(n, i0 + block)
        A[i0:i1, :] = torch.linalg.solve_triangular(L, A[i0:i1, :].T, upper=False).T
    return A


def _gram64(E, block=4096):
    """E^T E accumulated in fp64 from row panels of E (any dtype)."""
    nq = E.shape[1]
    G = torch.zeros((nq, nq), dtype=torch.float64, device=E.device)
    for r0 in range(0, E.shape[0], block):
        e = E[r0 : r0 + block].to(torch.float64)
        G.addmm_(e.T, e)
    return G


def _logdet_spd(A):
    """log det of a symmetric matrix that should be SPD; -inf if it is not (fp64 in, float out)."""
    A = 0.5 * (A + A.T)
    L, info = torch.linalg.cholesky_ex(A)
    if int(info) == 0:
        return float(2.0 * torch.log(L.diagonal()).sum())
    sign, lad = torch.linalg.slogdet(A)
    return float(lad) if float(sign) > 0 and math.isfinite(float(lad)) else NEG_INF


# ------------------------------------------------------------------------------------------------
# Problem data
# ------------------------------------------------------------------------------------------------
class Problem:
    """Raw (unconditioned) operators of the candidate set.

    Attributes: n, nt, s, device; for goal objectives nqt (and Gq, fp64 (nqt, nqt), for ``qoi``);
    for paired velocity a (n, n, nt), gamma (n, n) and, as needed, aq (nq, n, ntq),
    a2 (n, n, nt), gamma2 (n, n) -- all fp64 on ``device``; a / a2 already hold the Lagrangian
    correction when the pressure is Lagrangian.
    Raw blocks (storage dtype, on ``device``), for the sensors registered so far (``sel``):
      k_cross(c) (k, nt, nt) = C[(sel_j, .), (c, .)],  k_diag(c) (nt, nt),  b_rows(c) (nt, nqt),
      m_cross(c), m_diag(c) likewise for M.
    """

    n = nt = 0
    s = 1.0
    nqt = 0
    a = gamma = aq = a2 = gamma2 = Gq = None

    def __init__(self):
        self.sel = []

    def register(self, c):
        self.sel.append(int(c))

    def set_velocity_tensors(self, a=None, gamma=None, aq=None, a2=None, gamma2=None, lagrangian=False,
                             rho_g=RHO_G):
        """Truncate the lag tensors to the observation window, apply the Lagrangian correction
        (a - rho g Gamma_red, a2 - rho g Gamma2: the same for every lag) and move them to the device."""
        f64 = dict(dtype=torch.float64, device=self.device)
        if gamma is not None:
            self.gamma = torch.as_tensor(np.asarray(gamma), **f64)
        if gamma2 is not None:
            self.gamma2 = torch.as_tensor(np.asarray(gamma2), **f64)
        if a is not None:
            self.a = torch.as_tensor(np.ascontiguousarray(np.asarray(a)[:, :, : self.nt]), **f64)
            if lagrangian:
                self.a -= rho_g * self.gamma[:, :, None]
        if a2 is not None:
            self.a2 = torch.as_tensor(np.ascontiguousarray(np.asarray(a2)[:, :, : self.nt]), **f64)
            if lagrangian:
                self.a2 -= rho_g * self.gamma2[:, :, None]
        if aq is not None:
            self.aq = torch.as_tensor(np.asarray(aq), **f64)


class DenseProblem(Problem):
    """Everything in memory (tests, small problems).  C, M: (n nt, n nt); B: (n nt, nqt)."""

    def __init__(self, C, nt, s, B=None, Gq=None, M=None, device="cpu", **vel):
        super().__init__()
        self.device = torch.device(device)
        self.nt, self.s = int(nt), float(s)
        self.n = C.shape[0] // self.nt
        t = lambda x: None if x is None else torch.as_tensor(np.asarray(x), device=self.device)
        self.C, self.B, self.M = t(C), t(B), t(M)
        if B is not None:
            self.nqt = self.B.shape[1]
        if Gq is not None:
            self.Gq = torch.as_tensor(np.asarray(Gq), dtype=torch.float64, device=self.device)
        self.set_velocity_tensors(**vel)

    def _cross(self, X, c):
        nt = self.nt
        X4 = X.view(self.n, nt, self.n, nt)
        return X4[torch.as_tensor(self.sel, dtype=torch.long, device=self.device), :, c, :]

    def _diag(self, X, c):
        nt = self.nt
        return X[c * nt : (c + 1) * nt, c * nt : (c + 1) * nt]

    def k_cross(self, c):
        return self._cross(self.C, c)

    def k_diag(self, c):
        return self._diag(self.C, c)

    def m_cross(self, c):
        return self._cross(self.M, c)

    def m_diag(self, c):
        return self._diag(self.M, c)

    def b_rows(self, c):
        return self.B[c * self.nt : (c + 1) * self.nt]


def read_chunked(d, r0, r1, c0, c1, dtype=None):
    """d[r0:r1, c0:c1] read one HDF5 chunk at a time.

    With the chunk cache off, a hyperslab that spans several chunks side by side is fetched row by
    row (one small read per row and chunk; measured 6-9 s for a 420 x 38-chunk row block of the
    rebuilt Eulerian K against 5 ms per whole chunk), so every chunk is read on its own instead."""
    out = np.empty((r1 - r0, c1 - c0), dtype=d.dtype if dtype is None else dtype)
    if d.chunks is None:
        out[...] = d[r0:r1, c0:c1]
        return out
    cr, cc = d.chunks
    for a in range(r0 // cr * cr, r1, cr):
        ra, rb = max(a, r0), min(a + cr, r1)
        for b in range(c0 // cc * cc, c1, cc):
            ca, cb = max(b, c0), min(b + cc, c1)
            out[ra - r0 : rb - r0, ca - c0 : cb - c0] = d[ra:rb, ca:cb]
    return out


class H5Problem(Problem):
    """Operators in the 2-D chunked HDF5 layout of select_sensors.py (K_matrix / M_matrix (N, N) with
    chunks (nt, nt); B (N, nqt)), read through a per-rank host cache: for its own candidates
    [lo, hi) a rank keeps the diagonal blocks, the B rows and, for every registered sensor j, the
    raw blocks C[(j, .), (c, .)] -- one hyperslab read per selected sensor instead of re-reading the
    strips of all candidates every step.  Blocks of other candidates (the selected sensor is
    usually not local) are read from the file on demand."""

    def __init__(self, k_path, s, lo, hi, device, store_dtype, b_path=None, m_path=None, need_b=False,
                 need_m=False):
        super().__init__()
        import h5py

        self.device = torch.device(device)
        self.s = float(s)
        self.np_dt = np.float64 if store_dtype == torch.float64 else np.float32
        self.hk = h5py.File(k_path, "r", rdcc_nbytes=0)
        self.dk = self.hk["K_matrix" if "K_matrix" in self.hk else list(self.hk.keys())[0]]
        if self.dk.chunks is None or self.dk.chunks[0] != self.dk.chunks[1]:
            raise ValueError(f"{k_path}: K must be chunked (nt, nt)")
        self.nt = int(self.dk.chunks[0])
        self.n = self.dk.shape[0] // self.nt
        self.k_attrs = dict(self.dk.attrs)
        self.lo, self.hi = int(lo), int(hi)
        nt = self.nt
        self.kd = self._read_diag(self.dk)
        self.kc = []  # per registered sensor: (n_local, nt, nt)
        self.dm = self.db = None
        if need_m:
            self.hm = h5py.File(m_path, "r", rdcc_nbytes=0)
            self.dm = self.hm["M_matrix" if "M_matrix" in self.hm else list(self.hm.keys())[0]]
            if self.dm.shape != self.dk.shape:
                raise ValueError(f"{m_path}: M {self.dm.shape} does not match K {self.dk.shape}")
            self.md = self._read_diag(self.dm)
            self.mc = []
        if need_b:
            self.hb = h5py.File(b_path, "r", rdcc_nbytes=0)
            self.db = self.hb["B" if "B" in self.hb else list(self.hb.keys())[0]]
            if self.db.shape[0] != self.dk.shape[0]:
                raise ValueError(f"{b_path}: B rows {self.db.shape[0]} != K rows {self.dk.shape[0]}")
            self.nqt = int(self.db.shape[1])
            self.b = read_chunked(self.db, self.lo * nt, self.hi * nt, 0, self.nqt) if self.hi > self.lo else None
        self._stage = None

    def _read_diag(self, d):
        nt = self.nt
        out = np.empty((self.hi - self.lo, nt, nt), dtype=self.np_dt)
        for c in range(self.lo, self.hi):
            out[c - self.lo] = d[c * nt : (c + 1) * nt, c * nt : (c + 1) * nt]
        return out

    def _row_block(self, d, j):
        """Raw blocks (sensor j rows, every local candidate's columns): (n_local, nt, nt)."""
        nt = self.nt
        if self.hi <= self.lo:
            return np.empty((0, nt, nt), dtype=self.np_dt)
        blk = read_chunked(d, j * nt, (j + 1) * nt, self.lo * nt, self.hi * nt, self.np_dt)
        return np.ascontiguousarray(blk.reshape(nt, self.hi - self.lo, nt).transpose(1, 0, 2))

    def register(self, c):
        self.kc.append(self._row_block(self.dk, c))
        if self.dm is not None:
            self.mc.append(self._row_block(self.dm, c))
        super().register(c)

    def _to_dev(self, arr):
        out = torch.from_numpy(np.ascontiguousarray(arr))
        return out.to(self.device) if self.device.type != "cpu" else out.clone()

    def _cross(self, d, cache, c):
        nt, k = self.nt, len(self.sel)
        if self._stage is None or self._stage.shape[0] < k:
            self._stage = np.empty((max(k, 2 * (0 if self._stage is None else self._stage.shape[0]), 8), nt, nt),
                                   dtype=self.np_dt)
        st = self._stage[:k]
        if self.lo <= c < self.hi:
            for j in range(k):
                st[j] = cache[j][c - self.lo]
        else:
            for j, sj in enumerate(self.sel):
                st[j] = d[sj * nt : (sj + 1) * nt, c * nt : (c + 1) * nt]
        out = torch.from_numpy(st)  # the staging buffer is reused: never hand out an alias of it
        return out.to(self.device) if self.device.type != "cpu" else out.clone()

    def _diag(self, d, cache, c):
        nt = self.nt
        if self.lo <= c < self.hi:
            return self._to_dev(cache[c - self.lo])
        return self._to_dev(d[c * nt : (c + 1) * nt, c * nt : (c + 1) * nt].astype(self.np_dt, copy=False))

    def k_cross(self, c):
        return self._cross(self.dk, self.kc, c)

    def k_diag(self, c):
        return self._diag(self.dk, self.kd, c)

    def m_cross(self, c):
        return self._cross(self.dm, self.mc, c)

    def m_diag(self, c):
        return self._diag(self.dm, self.md, c)

    def b_rows(self, c):
        nt = self.nt
        if self.lo <= c < self.hi:
            return self._to_dev(self.b[(c - self.lo) * nt : (c - self.lo + 1) * nt])
        return self._to_dev(read_chunked(self.db, c * nt, (c + 1) * nt, 0, self.nqt))

    def host_cache_gb(self):
        tot = self.kd.nbytes + sum(x.nbytes for x in self.kc)
        if self.dm is not None:
            tot += self.md.nbytes + sum(x.nbytes for x in self.mc)
        if self.db is not None and self.b is not None:
            tot += self.b.nbytes
        return tot / 1e9

    def close(self):
        for name in ("hk", "hm", "hb"):
            h = getattr(self, name, None)
            if h is not None:
                h.close()


# ------------------------------------------------------------------------------------------------
# Retained state and candidate scoring
# ------------------------------------------------------------------------------------------------
class GreedyState:
    """Retained operators for the selected set S, candidate scoring and the append update.

    ``value`` is the objective of S recomputed from the retained state after every refresh.
    ``score(c)`` returns the objective of S + [c] as ``base`` + gain (-inf if a block is not PD), where
    ``base`` is the objective of S: ``value`` unless the caller sets it to the accepted score of the
    last pick.  The drivers do that, so reported values are sums of per-step gains (whose small
    matrices are fp64) rather than functions of the fp32 factor; in fp64 the two agree to round-off.
    """

    def __init__(self, prob, objective, velocity="paired", dtype=torch.float32, factor64=True):
        self.factor64 = bool(factor64)  # single precision: factor Kt with double-precision arithmetic
        if objective not in OBJECTIVES:
            raise ValueError(f"objective must be one of {OBJECTIVES}")
        if velocity not in ("none", "paired"):
            raise ValueError("velocity must be none or paired")
        self.p, self.obj, self.paired = prob, objective, velocity == "paired"
        self.dev, self.dt, self.sd = prob.device, dtype, torch.float64
        self.s, self.rs = float(prob.s), math.sqrt(float(prob.s))
        self.nt, self.n = prob.nt, prob.n
        self.goal, self.stda = objective in ("qoi", "aqoi"), objective == "aoptimal"
        self.S = []
        z = lambda *shape, dt=self.sd: torch.zeros(shape, dtype=dt, device=self.dev)
        self.eye = torch.eye(self.nt, dtype=self.sd, device=self.dev)
        self.Kt, self.Lt = z(0, 0, dt=dtype), None
        if self.paired:
            self._need(prob.a is not None and prob.gamma is not None, "a_tensor and gamma_red")
            self.Lam, self.u = z(0, 0), z(self.n, 0, self.nt)
        if self.goal:
            self._need(prob.nqt > 0, "B")
            self.Bt, self.E0, self.trWW, self.e0sq = z(0, prob.nqt, dt=dtype), None, 0.0, 0.0
            if self.paired:
                self._need(prob.aq is not None, "aq_tensor")
                self.nq, self.ntq = prob.aq.shape[0], prob.aq.shape[2]
                self._need(self.nq * self.ntq == prob.nqt, "aq_tensor consistent with the B columns")
                self.wq = z(0, self.nq, self.ntq)
            if objective == "qoi":
                self._need(prob.Gq is not None, "Gamma_q")
                self.Gt = prob.Gq.to(self.sd).clone()  # Gq - Wt^T Wt
                self.logdet_gq = _logdet_spd(self.Gt)
                self._need(math.isfinite(self.logdet_gq), "a positive definite Gamma_q")
        if self.stda:
            self.Mt, self.Q = z(0, 0, dt=dtype), None
            if self.paired:
                self._need(prob.a2 is not None and prob.gamma2 is not None, "a2_tensor and gamma2_red")
                self.u2, self.G2 = z(self.n, 0, self.nt), z(0, 0)
        self.refresh()

    @staticmethod
    def _need(ok, what):
        if not ok:
            raise ValueError(f"this objective / velocity mode needs {what}")

    # -- per-step quantities ----------------------------------------------------------------
    def _drop_factors(self):
        self.Lt = self.E0 = self.Q = None
        self.gp = None
        for name in ("lam_all", "lamcc", "uS", "USt", "w2", "W2St", "u2S", "g_all", "gcc_all", "S_t"):
            setattr(self, name, None)
        if self.dev.type == "cuda":
            torch.cuda.empty_cache()

    def refresh(self):
        """Refactor Kt and rebuild everything that is constant during one greedy step."""
        self._drop_factors()
        p, s, nt, sd, k = self.p, self.s, self.nt, self.sd, len(self.S)
        self.S_t = torch.as_tensor(self.S, dtype=torch.long, device=self.dev)
        if k and self.dt == torch.float32 and self.factor64:
            self.Lt, self.logdet_kt = cholesky_fp64_arith(self.Kt)
        elif k:
            # F-ordered copy of the symmetric Kt: the factorisation then runs in place.
            self.Lt = self.Kt.t().clone()
            torch.linalg.cholesky(self.Lt, out=self.Lt)
            self.logdet_kt = float(2.0 * torch.log(self.Lt.diagonal().to(sd)).sum())
        else:
            self.Lt = torch.zeros((0, 0), dtype=self.dt, device=self.dev)
            self.logdet_kt = 0.0
        if self.goal:
            self.E0 = lower_solve(self.Lt, self.Bt).mul_(s)
            if self.obj == "qoi":
                G0 = _gram64(self.E0)
                self.e0sq = float(G0.diagonal().sum())
                Gp = G0.mul_(-1.0 / s).add_(self.Gt)  # Gq_post(S) = Gt - E0^T E0 / s
                Gp = 0.5 * (Gp + Gp.T)
                L, info = torch.linalg.cholesky_ex(Gp)
                if int(info) == 0:
                    self.gp = ("chol", L)
                    self.logdet_gp = float(2.0 * torch.log(L.diagonal()).sum())
                else:  # fp32 round-off in E0 can leave Gq_post slightly indefinite: fall back to LU
                    sign, lad = torch.linalg.slogdet(Gp)
                    self.gp = ("lu",) + tuple(torch.linalg.lu_factor(Gp))
                    self.logdet_gp = float(lad) if float(sign) > 0 else float("nan")
                del G0, Gp
            else:
                self.e0sq = float(sum(float((self.E0[r : r + 8192].to(sd) ** 2).sum())
                                      for r in range(0, self.E0.shape[0], 8192)))
        if self.stda:
            if k:
                self.Q = _two_sided_solve_(self.Lt, self.Mt.clone())
                self.trq = float(self.Q.diagonal().to(sd).sum())
            else:
                self.Q, self.trq = torch.zeros((0, 0), dtype=self.dt, device=self.dev), 0.0
        if self.paired:
            gS = s * p.gamma[self.S_t]  # (k, n)
            self.lam_all = torch.linalg.solve_triangular(self.Lam, gS, upper=False) if k else gS
            self.lamcc = torch.sqrt(1.0 + s * p.gamma.diagonal() - (self.lam_all ** 2).sum(0))
            self.uS = self.u[self.S_t]  # (k, k, nt): [a, m, t]
            self.USt = self.uS.permute(0, 2, 1).reshape(k * nt, k)
            if self.stda:
                # w2[i, m] = -sqrt(s) u2[i, m] + (s/2) sum_m' G2[m, m'] u[i, m']:
                #   M^S[(i, .), (i', .)] = M + diag_cumsum(u[i]^T w2[i'] + w2[i]^T u[i'])
                self.w2 = -self.rs * self.u2 + (0.5 * s) * torch.einsum("mp,ipt->imt", self.G2, self.u)
                self.W2St = self.w2[self.S_t].permute(0, 2, 1).reshape(k * nt, k)
                self.u2S = self.u2[self.S_t]
                g2t = torch.linalg.solve_triangular(self.Lam, p.gamma2[self.S_t], upper=False) if k \
                    else p.gamma2[self.S_t]
                G2lam = self.G2 @ self.lam_all
                self.g_all = (g2t - G2lam) / self.lamcc  # new column of G2 = Lam^-1 Gamma2 Lam^-T
                self.gcc_all = (p.gamma2.diagonal() - 2.0 * (self.lam_all * g2t).sum(0)
                                + (self.lam_all * G2lam).sum(0)) / self.lamcc ** 2
        self.value = self.base = self._value()

    def _value(self):
        s, nt = self.s, self.nt
        vel = 2.0 * nt * float(torch.log(self.Lam.diagonal()).sum()) if self.paired else 0.0
        if self.obj == "doptimal":  # log det of the (paired) data-space Hessian
            return vel + self.logdet_kt
        if self.obj == "qoi":  # log det Gq - log det Gq_post
            return self.logdet_gq - self.logdet_gp
        if self.obj == "aqoi":  # tr(Gq - Gq_post) / s
            return self.trWW / s + self.e0sq / s ** 2
        g2 = nt * float(self.G2.diagonal().sum()) if self.paired else 0.0
        return g2 + self.trq  # tr(K_paired^-1 M_paired)

    # -- one candidate ----------------------------------------------------------------------
    def _new_slices(self, c, rows_u, rows_idx, lam, lcc):
        """Lag vectors of the new velocity slice for the given rows: u_c[rows] (len(rows), nt)."""
        return (self.rs * self.p.a[rows_idx, c] - torch.einsum("amt,m->at", rows_u, lam)) / lcc

    def _cond_b(self, braw, uc_rows, wq):
        """B^S rows of one sensor: B - sum_m P(u[c, m], wq[m, q]) for every QoI q."""
        nt, k = self.nt, wq.shape[0]
        x = (uc_rows.T @ wq.reshape(k, self.nq * self.ntq)).view(nt, self.nq, self.ntq).permute(1, 0, 2)
        return braw - diag_cumsum(x).permute(1, 0, 2).reshape(nt, self.nq * self.ntq)

    def _omega(self, wqc):
        """Om[tau, (q, t'')] = wq_c[q, t'' - tau]  (nt, nqt): the QoI cross-covariance of the new
        whitened velocity rows, divided by sqrt(s)."""
        return toeplitz(wqc, self.ntq, self.nt).permute(2, 0, 1).reshape(self.nt, self.nq * self.ntq)

    def score(self, c):
        p, s, rs, nt, sd, dt = self.p, self.s, self.rs, self.nt, self.sd, self.dt
        k, eye, c = len(self.S), self.eye, int(c)
        Ccc = p.k_diag(c).to(sd)
        CS = p.k_cross(c).to(sd) if k else None
        if self.paired:
            lam, lcc, ucr = self.lam_all[:, c], self.lamcc[c], self.u[c]  # ucr: (k, nt) rows of u for c
            if not bool(torch.isfinite(lcc)) or float(lcc) <= 0:
                return NEG_INF
            uc_c = (rs * p.a[c, c] - lam @ ucr) / lcc
            Tc = rs * toeplitz(uc_c, nt, nt)
            Ccc = Ccc - diag_cumsum(ucr.T @ ucr)
            K0 = torch.cat([torch.cat([eye + s * Ccc, Tc], 1), torch.cat([Tc.T, eye], 1)], 0)
            if k:
                CS = CS - diag_cumsum((self.USt @ ucr).view(k, nt, nt))
                uc_S = self._new_slices(c, self.uS, self.S_t, lam, lcc)
                cols = [(s * CS).reshape(k * nt, nt), (rs * toeplitz(uc_S, nt, nt)).reshape(k * nt, nt)]
        else:
            K0 = eye + s * Ccc
            if k:
                cols = [(s * CS).reshape(k * nt, nt)]
        w = K0.shape[0]
        if self.stda:
            Mcc = p.m_diag(c).to(sd)
            if self.paired:
                w2c, g, gcc = self.w2[c], self.g_all[:, c], self.gcc_all[c]
                Mcc = Mcc + diag_cumsum(ucr.T @ w2c + w2c.T @ ucr)
                y_c = (p.a2[c, c] - lam @ self.u2[c]) / lcc - rs * (g @ ucr)
                Ty = toeplitz(y_c, nt, nt)
                M0 = torch.cat([torch.cat([Mcc, Ty], 1), torch.cat([Ty.T, gcc * eye], 1)], 0)
                if k:
                    MS = p.m_cross(c).to(sd) + diag_cumsum((self.USt @ w2c + self.W2St @ ucr).view(k, nt, nt))
                    y_S = (p.a2[self.S_t, c] - torch.einsum("amt,m->at", self.u2S, lam)) / lcc \
                        - rs * torch.einsum("amt,m->at", self.uS, g)
                    cols += [MS.reshape(k * nt, nt), toeplitz(y_S, nt, nt).reshape(k * nt, nt)]
            else:
                M0 = Mcc
                if k:
                    cols += [p.m_cross(c).to(sd).reshape(k * nt, nt)]
        if k:
            FN = lower_solve(self.Lt, torch.cat(cols, 1).to(dt))
            Fm = FN[:, :w]
            Fd = Fm.to(sd)  # the small Gram matrices are accumulated in fp64
            Kc = K0 - Fd.T @ Fd
        else:
            Kc = K0
        Lkc, info = torch.linalg.cholesky_ex(0.5 * (Kc + Kc.T))
        if int(info) != 0:
            return NEG_INF

        if self.obj == "doptimal":
            gain = float(2.0 * torch.log(Lkc.diagonal()).sum())
            if self.paired:
                gain += 2.0 * nt * math.log(float(lcc))
        elif self.goal:
            H0 = p.b_rows(c).to(sd)
            if self.paired:
                wqc = (rs * p.aq[:, c] - torch.einsum("mql,m->ql", self.wq, lam)) / lcc
                H0 = torch.cat([s * self._cond_b(H0, ucr, self.wq), rs * self._omega(wqc)], 0)
            else:
                H0 = s * H0
            if k:
                H0 = H0 - (Fm.T @ self.E0).to(sd)
            Jc = torch.linalg.solve_triangular(Lkc, H0, upper=False)
            if self.obj == "aqoi":
                gain = float((Jc ** 2).sum()) / s ** 2
            else:
                if self.gp[0] == "chol":
                    X = torch.linalg.solve_triangular(self.gp[1], Jc.T, upper=False)
                    Wd = X.T @ X
                else:
                    Wd = Jc @ torch.linalg.lu_solve(self.gp[1], self.gp[2], Jc.T)
                Wd = torch.eye(w, dtype=sd, device=self.dev) - Wd / s
                gain = -_logdet_spd(Wd)
                if not math.isfinite(gain):
                    return NEG_INF
        else:
            if k:
                X = Fd.T @ FN[:, w:].to(sd)
                Rc = M0 - X - X.T + Fd.T @ (self.Q @ Fm).to(sd)
            else:
                Rc = M0
            gain = float(torch.cholesky_solve(Rc, Lkc).diagonal().sum())
        val = self.base + gain
        return val if math.isfinite(val) else NEG_INF

    # -- append the selected sensor -----------------------------------------------------------
    def append(self, c, refresh=True):
        p, s, rs, nt, sd, dt = self.p, self.s, self.rs, self.nt, self.sd, self.dt
        k, c = len(self.S), int(c)
        n_k = k * nt
        self._drop_factors()
        S_t = torch.as_tensor(self.S, dtype=torch.long, device=self.dev)
        rows = torch.as_tensor(self.S + [c], dtype=torch.long, device=self.dev)
        # raw blocks of the new column (rows S, then c itself) before the sensor is registered
        raw = p.k_diag(c).to(sd)[None]
        if k:
            raw = torch.cat([p.k_cross(c).to(sd), raw], 0)
        if self.stda:
            mraw = p.m_diag(c).to(sd)[None]
            if k:
                mraw = torch.cat([p.m_cross(c).to(sd), mraw], 0)
        if self.goal:
            bnew = p.b_rows(c).to(sd)

        if self.paired:
            lam = torch.linalg.solve_triangular(self.Lam, (s * p.gamma[S_t, c])[:, None], upper=False)[:, 0] \
                if k else torch.zeros(0, dtype=sd, device=self.dev)
            lcc = torch.sqrt(1.0 + s * p.gamma[c, c] - lam @ lam)
            if not bool(torch.isfinite(lcc)) or float(lcc) <= 0:
                raise RuntimeError(f"velocity block not positive definite when appending sensor {c}")
            uc = (rs * p.a[:, c, :] - torch.einsum("imt,m->it", self.u, lam)) / lcc  # (n, nt)
            # rank-nt change of the retained pressure-sized matrices: every row block i in S loses
            # P(u_c[i], .), i.e. uh = [T(u_c[i])]_{i in S}
            uh = toeplitz(uc[S_t], nt, nt).reshape(n_k, nt).to(dt) if k else None
            if k:
                self.Kt.addmm_(uh, uh.T, alpha=-s)
            if self.goal:
                wqc = (rs * p.aq[:, c] - torch.einsum("mql,m->ql", self.wq, lam)) / lcc
                Om = self._omega(wqc)
                if k:
                    self.Bt.addmm_(uh, Om.to(dt), alpha=-1.0)
                if self.obj == "qoi":
                    self.Gt.addmm_(Om.T, Om, alpha=-1.0)
                self.trWW += float((Om ** 2).sum())
                self.wq = torch.cat([self.wq, wqc[None]], 0)
                del Om
            if self.stda:
                g2 = torch.linalg.solve_triangular(self.Lam, p.gamma2[S_t, c][:, None], upper=False)[:, 0] \
                    if k else lam
                G2lam = self.G2 @ lam
                g = (g2 - G2lam) / lcc
                gcc = (p.gamma2[c, c] - 2.0 * (lam @ g2) + lam @ G2lam) / lcc ** 2
                u2c = (p.a2[:, c, :] - torch.einsum("imt,m->it", self.u2, lam)) / lcc
                if k:
                    # M^{S+c} = M^S + uh z^T + z uh^T,  z_c = -sqrt(s) y_c + (s g_cc / 2) u_c
                    zc = -rs * (u2c[S_t] - rs * torch.einsum("amt,m->at", self.u[S_t], g)) + (0.5 * s * gcc) * uc[S_t]
                    zh = toeplitz(zc, nt, nt).reshape(n_k, nt).to(dt)
                    self.Mt.addmm_(uh, zh.T)
                    self.Mt.addmm_(zh, uh.T)
                    del zh
                self.u2 = torch.cat([self.u2, u2c[:, None, :]], 1)
                G2 = torch.zeros((k + 1, k + 1), dtype=sd, device=self.dev)
                G2[:k, :k], G2[:k, k], G2[k, :k], G2[k, k] = self.G2, g, g, gcc
                self.G2 = G2
            del uh
            self.u = torch.cat([self.u, uc[:, None, :]], 1)
            Lam = torch.zeros((k + 1, k + 1), dtype=sd, device=self.dev)
            Lam[:k, :k], Lam[k, :k], Lam[k, k] = self.Lam, lam, lcc
            self.Lam = Lam
            # new column, conditioned on the velocity data of S + c
            ur = self.u[rows]  # (k+1, k+1, nt)
            URt = ur.permute(0, 2, 1).reshape((k + 1) * nt, k + 1)
            raw = raw - diag_cumsum((URt @ ur[k]).view(k + 1, nt, nt))
            if self.goal:
                bnew = self._cond_b(bnew, ur[k], self.wq)
            if self.stda:
                w2r = -rs * self.u2[rows] + (0.5 * s) * torch.einsum("mp,apt->amt", self.G2, ur)
                W2Rt = w2r.permute(0, 2, 1).reshape((k + 1) * nt, k + 1)
                mraw = mraw + diag_cumsum((URt @ w2r[k] + W2Rt @ ur[k]).view(k + 1, nt, nt))

        self.Kt = self._border(self.Kt, s * raw, unit_diag=True)
        if self.stda:
            self.Mt = self._border(self.Mt, mraw, unit_diag=False)
        if self.goal:
            self.Bt = torch.cat([self.Bt, bnew.to(dt)], 0)
        self.S.append(c)
        p.register(c)
        if self.dev.type == "cuda":
            torch.cuda.empty_cache()
        if refresh:
            self.refresh()

    def _border(self, A, col, unit_diag):
        """[[A, col_S], [col_S^T, sym(col_c) (+ I)]] with col (k+1, nt, nt) = blocks (rows S + c, column c)."""
        nt, n_k = self.nt, A.shape[0]
        k = n_k // nt
        out = torch.empty((n_k + nt, n_k + nt), dtype=self.dt, device=self.dev)
        out[:n_k, :n_k] = A
        del A
        if k:
            cs = col[:k].reshape(n_k, nt).to(self.dt)
            out[:n_k, n_k:] = cs
            out[n_k:, :n_k] = cs.T
        d = 0.5 * (col[k] + col[k].T)
        if unit_diag:
            d = d + self.eye
        out[n_k:, n_k:] = d.to(self.dt)
        return out

    def retained_gb(self):
        tot = 0
        for name in ("Kt", "Lt", "Bt", "E0", "Mt", "Q", "u", "u2", "wq", "Gt"):
            x = getattr(self, name, None)
            if torch.is_tensor(x):
                tot += x.numel() * x.element_size()
        if getattr(self, "gp", None):
            tot += sum(x.numel() * x.element_size() for x in self.gp[1:])
        return tot / 1e9


def greedy(state, budget, candidates=None, exclude=(), on_step=None):
    """Serial greedy loop on one GreedyState (tests, small problems).  Returns (sensors, values)."""
    cands = list(range(state.n)) if candidates is None else list(candidates)
    out_s, out_v = list(state.S), []
    while len(state.S) < budget:
        best, best_c = NEG_INF, -1
        for c in cands:
            if c in state.S or c in exclude:
                continue
            v = state.score(c)
            if v > best:
                best, best_c = v, c
        if best_c < 0:
            break
        state.append(best_c)
        state.base = best
        out_s.append(best_c)
        out_v.append(best)
        if on_step is not None:
            on_step(best_c, best, state)
    return out_s, out_v


# ------------------------------------------------------------------------------------------------
# Command line (MPI over candidates, one GPU per rank, every rank keeps its own retained state)
# ------------------------------------------------------------------------------------------------
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("h5_store", help="pressure-only K file (K_matrix (N, N), chunks (nt, nt), sensor-major)")
    ap.add_argument("budget_pos", nargs="?", type=int, default=None, metavar="budget")
    ap.add_argument("--budget", type=int, default=None, help="number of sensors to select")
    ap.add_argument("--r_sq", type=float, required=True, help="prior scale s (K = I + s C)")
    ap.add_argument("--objective", choices=OBJECTIVES, default="doptimal")
    ap.add_argument("--velocity", choices=("none", "paired"), default="paired",
                    help="paired: every selected sensor also carries a velocity channel")
    ap.add_argument("--lagrangian", action="store_true",
                    help="the pressure files are Lagrangian: use a - rho g Gamma_red (and a2 - rho g Gamma2)")
    ap.add_argument("--h5_store_B", default=None, help="B = cov(pressure rows, QoI) (N, nqt): qoi, aqoi")
    ap.add_argument("--gamma_q", default=FILES + "/Kq_prior_4.h5", help="Gamma_q, dataset mat (nqt^2,): qoi")
    ap.add_argument("--h5_store_M", default=None, help="M = G G^* (M_matrix, same layout as K): aoptimal")
    ap.add_argument("--a_tensor", default=FILES + "/a_tensor_600_sensors.npz")
    ap.add_argument("--gamma_red", default=OUT + "/gamma_red_600_sensors.npz")
    ap.add_argument("--aq_tensor", default=OUT + "/aq_tensor_600_sensors.npz")
    ap.add_argument("--a2_tensor", default=OUT + "/a2_tensor_600_sensors.npz")
    ap.add_argument("--gamma2_red", default=OUT + "/gamma2_red_600_sensors.npz")
    ap.add_argument("--rho_g", type=float, default=RHO_G, help=argparse.SUPPRESS)
    ap.add_argument("--checkpoint_file", default="checkpoint.txt")
    ap.add_argument("--restart_from", default=None)
    ap.add_argument("--exclude_file", default=None, help="sensor ids (first column) never selected")
    ap.add_argument("--precision", choices=("single", "double"), default="single")
    ap.add_argument("--factor_arith", choices=("double", "single"), default="double",
                    help="single precision only: arithmetic of the Cholesky factorisation of the retained Kt "
                         "(double: accurate against the noise floor, ~2.5x the factorisation time; single: cuSOLVER spotrf)")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--no_mpi", action="store_true", help="run serially without mpi4py")
    ap.add_argument("--device", default=None, help="torch device override (default: one GPU per rank, else cpu)")
    return ap


def _load_npz(path, key):
    z = np.load(path)
    if key not in z.files:
        raise KeyError(f"{path}: no array '{key}' (has {z.files})")
    return z[key]


def _k_is_lagrangian(attrs):
    """True / False from the K file attributes, None when they do not say."""
    if "lagrangian" in attrs:
        return bool(attrs["lagrangian"])
    src = attrs.get("source")
    if src is not None:
        src = src.decode() if isinstance(src, bytes) else str(src)
        return "lagrangian" in os.path.basename(src).lower()
    return None


def _read_ids(path):
    arr = np.loadtxt(path, ndmin=2)
    return [int(x) for x in arr[:, 0]] if arr.size else []


def main(argv=None):
    args = build_parser().parse_args(argv)
    budget = args.budget if args.budget is not None else args.budget_pos
    if budget is None:
        raise SystemExit("a budget is required (positional or --budget)")
    paired, obj = args.velocity == "paired", args.objective
    goal, stda = obj in ("qoi", "aqoi"), obj == "aoptimal"
    if goal and not args.h5_store_B:
        raise SystemExit(f"--objective {obj} needs --h5_store_B")
    if stda and not args.h5_store_M:
        raise SystemExit("--objective aoptimal needs --h5_store_M")

    if args.no_mpi:
        comm, rank, size = None, 0, 1
    else:
        from mpi4py import MPI

        comm = MPI.COMM_WORLD
        rank, size = comm.Get_rank(), comm.Get_size()
    bcast = (lambda x: comm.bcast(x, root=0)) if comm else (lambda x: x)

    def abort(msg):
        print(f"[rank {rank}] fatal: {msg}", flush=True)
        if comm:
            comm.Abort(1)
        raise SystemExit(1)

    torch.set_grad_enabled(False)
    if args.device:
        device = torch.device(args.device)
    else:
        from cuda_device import resolve_local_rank, resolve_torch_device

        device = resolve_torch_device(local_rank=resolve_local_rank(rank), mpi_rank=rank)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    elif rank == 0 and not args.device and torch.cuda.is_available():
        print("Warning: CUDA is available but no GPU is accessible to this process; running on the CPU. "
              "Launch with srun inside a GPU allocation (demo/select_wrapper.sh).", flush=True)
    dtype = torch.float64 if args.precision == "double" else torch.float32
    s = float(args.r_sq)

    exclude = set(bcast(sorted(set(_read_ids(args.exclude_file))) if (rank == 0 and args.exclude_file) else []))
    S0, vals = [], []
    if rank == 0 and args.restart_from and os.path.exists(args.restart_from) and os.path.getsize(args.restart_from):
        arr = np.loadtxt(args.restart_from, ndmin=2)
        S0, vals = [int(x) for x in arr[:, 0]], [float(x) for x in arr[:, 1]]
        if len(S0) > budget:
            S0, vals = S0[:budget], vals[:budget]
        if exclude & set(S0):
            keep = [i for i, c in enumerate(S0) if c not in exclude]
            print(f"Loaded {len(S0)} sensors; dropped {len(S0) - len(keep)} excluded (their objective values "
                  "are replaced by the value of the kept prefix).")
            S0, vals = [S0[i] for i in keep], None
        else:
            print(f"Loaded {len(S0)} sensors from {args.restart_from}.")
    S0 = bcast(S0)
    if vals is None and not S0:
        vals = []

    # ---- data ------------------------------------------------------------------------------
    t_load = time.time()
    try:
        import h5py

        with h5py.File(args.h5_store, "r") as h:
            d = h["K_matrix" if "K_matrix" in h else list(h.keys())[0]]
            n = d.shape[0] // d.chunks[0]
            k_attrs = dict(d.attrs)
        if int(k_attrs.get("paired", 0)):
            abort(f"{args.h5_store} is a paired (2 nt block) file; select_velocity.py takes the pressure-only K")
        if len(k_attrs.get("vel_set", ())):
            abort(f"{args.h5_store} is already conditioned on a fixed velocity set")
        k_lag = _k_is_lagrangian(k_attrs)
        if paired and k_lag is not None and k_lag != args.lagrangian:
            abort(f"{args.h5_store} holds {'Lagrangian' if k_lag else 'Eulerian'} pressure but --lagrangian is "
                  f"{'set' if args.lagrangian else 'not set'}")
        per = math.ceil(n / size)
        lo, hi = min(n, rank * per), min(n, (rank + 1) * per)
        prob = H5Problem(args.h5_store, s, lo, hi, device, dtype, b_path=args.h5_store_B, m_path=args.h5_store_M,
                         need_b=goal, need_m=stda)
        if obj == "qoi":
            with h5py.File(args.gamma_q, "r") as h:
                g = h["mat"][:] if "mat" in h else h[list(h.keys())[0]][:]
            if g.size != prob.nqt ** 2:
                abort(f"{args.gamma_q}: {g.size} entries, expected {prob.nqt}^2")
            prob.Gq = torch.as_tensor(g.reshape(prob.nqt, prob.nqt), dtype=torch.float64, device=device)
            del g
        if paired:
            vel = dict(a=_load_npz(args.a_tensor, "a_tensor"), gamma=_load_npz(args.gamma_red, "gamma"),
                       lagrangian=args.lagrangian, rho_g=args.rho_g)
            if goal:
                vel["aq"] = _load_npz(args.aq_tensor, "aq_tensor")
            if stda:
                vel["a2"] = _load_npz(args.a2_tensor, "a2_tensor")
                vel["gamma2"] = _load_npz(args.gamma2_red, "gamma2")
            for key in ("a", "gamma", "a2", "gamma2"):
                if key in vel and vel[key].shape[:2] != (n, n):
                    abort(f"{key} tensor has shape {vel[key].shape}, expected ({n}, {n}, ...)")
            if vel["a"].shape[2] < prob.nt:
                abort(f"a_tensor has {vel['a'].shape[2]} lags, fewer than nt = {prob.nt}")
            prob.set_velocity_tensors(**vel)
            del vel
        state = GreedyState(prob, obj, args.velocity, dtype, factor64=args.factor_arith == "double")
        prob.Gq = None  # the state keeps its own conditioned copy
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001 - any rank failing to load must stop the whole job
        import traceback

        traceback.print_exc()
        abort(f"loading inputs failed: {e}")
    nt = prob.nt
    cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "(unset)")
    print(f"Rank {rank}: device={device}, CUDA_VISIBLE_DEVICES={cuda_visible}, candidates [{lo}, {hi}), "
          f"inputs loaded in {time.time() - t_load:.1f}s", flush=True)
    if rank == 0:
        print(f"--- {LABEL[obj]} selection, velocity={args.velocity}"
              f"{' (Lagrangian pressure)' if args.lagrangian else ''}: {n} candidates, nt={nt}, budget={budget}, "
              f"r_sq={s:g}, {args.precision} precision, {size} rank(s) ---", flush=True)

    if rank == 0 and stda and args.precision == "single":
        print("Note: standard A in single precision is only reliable while K is well conditioned (paired "
              "velocity: gains to ~1e-4 at 100 sensors; pressure-only Eulerian 420 s: off by 1-4 %). "
              "--precision double is the safe choice.", flush=True)

    # ---- restart: rebuild the retained state from the sensor list ------------------------------
    if S0:
        t0 = time.time()
        for c in S0:
            state.append(c, refresh=False)
        state.refresh()
        if rank == 0:
            if vals is None:
                vals = [state.value] * len(S0)
            print(f"Rebuilt the retained state for {len(S0)} sensors in {time.time() - t0:.1f}s: objective "
                  f"{state.value:.10e} (checkpoint {vals[-1]:.10e})", flush=True)
        base = None
        if rank == 0:
            base = vals[-1]  # continue from the checkpointed value ...
            if abs(base - state.value) > 1e-3 * max(abs(state.value), 1e-300):
                # ... unless it belongs to another objective / setup (e.g. a design used as a sensor list)
                print("Warning: the checkpointed objective does not match the rebuilt state; new values "
                      "continue from the rebuilt objective.", flush=True)
                base = state.value
        state.base = bcast(base)
    n_start = len(S0)
    S = list(S0)
    steps = []
    t_sel0 = time.time()

    def save():
        if S:
            np.savetxt(args.checkpoint_file, np.array(list(zip(S, vals)), dtype="d"), fmt="%d %.18e")

    try:
        while len(S) < budget:
            t0 = time.time()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            taken = set(S)
            best, best_c = NEG_INF, -1
            for c in range(lo, hi):
                if c in taken or c in exclude:
                    continue
                v = state.score(c)
                if v > best:
                    best, best_c = v, c
            t_score = time.time() - t0
            pairs = comm.gather((best, best_c), root=0) if comm else [(best, best_c)]
            if rank == 0:
                pairs = [(v, c) for v, c in pairs if c >= 0 and math.isfinite(v)]
                best, best_c = max(pairs, key=lambda x: (x[0], -x[1])) if pairs else (NEG_INF, -1)
            best, best_c = bcast((best, best_c))
            if best_c < 0:
                if rank == 0:
                    print("No valid candidate found.", flush=True)
                break
            prev = state.base
            S.append(best_c)
            if rank == 0:
                vals.append(best)
                save()  # before the state update, so a failed update cannot lose the pick
            t1 = time.time()
            state.append(best_c)
            state.base = best
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_upd = time.time() - t1
            if rank == 0:
                peak = torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0
                step = dict(k=len(S), sensor=best_c, objective=best, gain=best - prev,
                            recomputed=state.value, seconds=round(time.time() - t0, 3),
                            score_seconds=round(t_score, 3), update_seconds=round(t_upd, 3),
                            gpu_peak_gb=round(peak, 3), retained_gb=round(state.retained_gb(), 3),
                            host_cache_gb=round(prob.host_cache_gb(), 3))
                steps.append(step)
                msg = f"Iter {len(S)}: Selected {best_c} (Objective: {best:.8e}, Gain: {best - prev:.6e}, " \
                      f"GPU Peak: {peak:.2f}GB"
                if args.verbose:
                    msg += f", recomputed {state.value:.8e}, score {t_score:.1f}s, update {t_upd:.1f}s"
                print(msg + ")", flush=True)
                print("PROGRESS %d/%d" % (len(S), budget), flush=True)
    except KeyboardInterrupt:
        if rank == 0:
            print("Interrupted.", flush=True)
    except Exception as e:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        if rank == 0:
            save()
        abort(f"selection failed at |S| = {len(S)}: {e}")
    finally:
        prob.close()
    if rank == 0:
        save()
        sel_s = time.time() - t_sel0
        print(f"Saved {len(S)} sensors to {args.checkpoint_file}")
        timing = {"selection_seconds": round(sel_s, 2), "n_start": int(n_start), "n_end": len(S),
                  "n_new": len(S) - n_start, "objective": obj, "velocity": args.velocity, "nt": nt,
                  "ranks": size, "precision": args.precision, "factor_arith": args.factor_arith, "steps": steps}
        with open(args.checkpoint_file + ".timing.json", "w") as f:
            json.dump(timing, f, indent=1)
        print(f"SELECTION_SECONDS={sel_s:.2f} N_NEW={len(S) - n_start}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
