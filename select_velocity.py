#!/usr/bin/env python
"""Greedy sensor selection with a velocity channel at every selected sensor, and exact standard
A-optimality, with the memory footprint of a pressure-only run.

Math: lagrangian/VELOCITY_SCHUR.md.  Summary of what is kept and what a candidate costs:

  retained set S (k sensors, nt steps each), s = r_sq, stored matrices are noise-free covariances

    Lam   (k, k)        Cholesky factor of A_S = I + s Gamma_SS            (velocity block, fp64)
    u     (n, k, nt)    conditioned pressure/velocity lag vectors of every candidate   (fp64)
    wq    (k, nq, ntq)  conditioned QoI/velocity lag vectors                           (fp64)
    Kt    (k nt)^2 / 2  I + s C^S_SS : pressure Hessian given the velocity data of S   (upper triangle)
    Lt    (k nt)^2 / 2  Cholesky factor of Kt, refactored once per greedy step       (lower triangle)
    Bt,E0 (k nt, nqt)   B^S_S and E0 = Lt^-1 (s Bt)                      (goal objectives)
    Mt    (k nt)^2 / 2  M^S_SS                                           (standard A, upper triangle)

  Kt and Lt share one (k nt) x (k nt + 1) array (PackedStore), allocated once for the budget.
  Without velocity Kt only gains a border, so Lt is bordered in place and Kt is not stored: its
  triangle then holds Mt.  Square arrays kept: one (D, goal objectives, standard A without
  velocity) or two (standard A with paired velocity).

  A candidate c adds the 2 nt rows [p_c ; v~_c] (pressure, and its velocity whitened against the
  velocity data of S).  With the right-hand sides R = [s C^S_{S,c}, sqrt(s) T(u_c[S])] and
  F = Lt^-1 R (one triangular solve with 2 nt right-hand sides):

    Kc = K0 - F^T F              (2nt x 2nt)   residual Hessian of the new rows given the data of S
    Hc = H0 - F^T E0             (2nt x nqt)   residual cross-covariance with the QoI
    Rc = Z^T M_hat Z,  Z = [-X; I],  X = Lt^-T F = Kt^-1 R        (standard A)
       = M0 - X^T Mc - Mc^T X + X^T Mt X,   Mc = [M^S_{S,c}, T(y_c[S])]

    D          gain = 2 nt log lam_cc + log det Kc
    goal D     gain = -log det(I - Jc Gq_post(S)^-1 Jc^T / s),   Jc = chol(Kc)^-1 Hc
    goal A     gain = |Jc|_F^2 / s^2
    standard A gain = tr(Kc^-1 Rc)

  Standard A does its two solves and the product Mt X in fp64 arithmetic on the fp32-stored factor
  and Mt (products of stored entries are exact in fp64), so the big arrays stay single precision.

  adisp / ahist (lagrangian/DISP_GOAL.md) are standard A for the final displacement D^* m and the
  displacement history C m: tr(K^-1 G W G^*) with the temporal weight W = 1 1^T or C^T C instead of I,
  an M file built for that weight (build_m_weighted.py) and the velocity blocks of M changed through
  TimeWeight (P(x, y) -> T(x) W T(y)^T, T(y) -> T(y) W, Gamma2 (x) I -> Gamma2 (x) W).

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
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import aoed_paths  # noqa: E402  (data locations; AOED_DATA_ROOT redirects them)

FILES = aoed_paths.FILES
OUT = aoed_paths.OUT
RHO_G = 1025.0 * 9.80665e-6

OBJECTIVES = ("doptimal", "qoi", "aqoi", "aoptimal", "adisp", "ahist")
LABEL = {"doptimal": "D-optimal", "qoi": "goal-oriented D", "aqoi": "goal-oriented A", "aoptimal": "standard A",
         "adisp": "final-displacement A", "ahist": "displacement-history A"}
# Parameter-space A objectives tr(K^-1 G W G^*) and their temporal weight W (lagrangian/DISP_GOAL.md):
#   aoptimal  W = I         space-time parameter (seafloor velocity)        M   = G G^*
#   adisp     W = 1 1^T     final displacement D^* m = sum_tau m(., tau)    M^d = G D D^* G^*
#   ahist     W = C^T C     displacement history u(t) = sum_{tau<=t} m      M^h = G C^* C G^*
STDA_WEIGHT = {"aoptimal": "identity", "adisp": "ones", "ahist": "hist"}
PARAM_STEPS = 420  # parameter time steps of the Cascadia problem (rows of C for ahist)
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


def _xty(X, Y):
    """X^T Y over the second-to-last axis (batched).  A contraction of length 1 is done as a broadcast
    product: recent torch routes a batched outer product to a Triton kernel that it compiles at run time
    (fails without a matching host compiler on the compute nodes)."""
    if X.shape[-2] == 1:
        return X.transpose(-1, -2) * Y
    return X.transpose(-1, -2) @ Y


class TimeWeight:
    """Temporal weight W (nt x nt, parameter steps tau < nt) of a parameter-space A objective.

    The parameter-space matrix of two observation rows with lag vectors x (pressure: the prior-smoothed
    adjoint vector, lag-major) is  T(x) W T(y)^T  instead of the  T(x) T(y)^T = P(x, y)  of standard A,
    and a velocity row (observes m(x_j, t)) contributes the unit vector e_t.  So every velocity-related
    block of M changes as   P(x, y) -> T(x) W T(y)^T,   T(y) -> T(y) W,   Gamma2 (x) I -> Gamma2 (x) W.

      identity  W = I                     P = diag_cumsum(x^T y)
      ones      W = 1 1^T                 T(x) W T(y)^T = cx cy^T          (cx = cumsum of x)
      hist      W = C^T C, C[t'', tau] = [tau <= t''], t'' < np_steps:  W[tau, tau'] = np - max(tau, tau')
                T(x) W T(y)^T = np cx cy^T - cx Ey^T - Ex cy^T + P(cx, cy) shifted by (1, 1)
                (Ex[t] = sum_{b<t} cx[b])
    Everything is O(nt^2) per pair of lag vectors, like diag_cumsum."""

    def __init__(self, kind, nt, np_steps=None, device="cpu"):
        if kind not in ("identity", "ones", "hist"):
            raise ValueError(f"unknown time weight {kind}")
        if kind == "hist" and (np_steps is None or int(np_steps) < nt):
            raise ValueError(f"the history weight needs param_steps >= nt = {nt} (got {np_steps})")
        self.kind, self.nt = kind, int(nt)
        self.np = float(np_steps) if np_steps is not None else float(nt)
        f64 = dict(dtype=torch.float64, device=device)
        tau = torch.arange(self.nt, **f64)
        if kind == "identity":
            self.W = torch.eye(self.nt, **f64)
        elif kind == "ones":
            self.W = torch.ones((self.nt, self.nt), **f64)
        else:
            self.W = self.np - torch.maximum(tau[:, None], tau[None, :])
        self.trace = float(self.W.diagonal().sum())
        self._tp = torch.arange(self.nt, device=device)

    def pair(self, X, Y):
        """sum_m T(X_m) W T(Y_m)^T for lag vectors X (..., m, nt), Y (..., m, nt) (batch broadcast): (..., nt, nt)."""
        if self.kind == "identity":
            return diag_cumsum(_xty(X, Y))
        cX, cY = X.cumsum(-1), Y.cumsum(-1)
        O = _xty(cX, cY)
        if self.kind == "ones":
            return O
        EX, EY = cX.cumsum(-1) - cX, cY.cumsum(-1) - cY
        out = self.np * O - _xty(cX, EY) - _xty(EX, cY)
        out[..., 1:, 1:] += diag_cumsum(O)[..., :-1, :-1]
        return out

    def sym_pair(self, X, Y):
        """pair(X, Y) + pair(Y, X); the identity weight keeps the original single diag_cumsum."""
        if self.kind == "identity":
            return diag_cumsum(_xty(X, Y) + _xty(Y, X))
        return self.pair(X, Y) + self.pair(Y, X)

    def tw(self, y):
        """T(y) W for lag vectors y (..., nt): (..., nt, nt)."""
        nt = self.nt
        if self.kind == "identity":
            return toeplitz(y, nt, nt)
        cy = y.cumsum(-1)
        if self.kind == "ones":
            return cy[..., :, None].expand(*cy.shape, nt).clone()
        # (T(y) W)[t, t'] = (np - t') cy[t] - sum_{b <= t - 1 - t'} cy[b]
        icy = cy.cumsum(-1)
        idx = self._tp[:, None] - 1 - self._tp[None, :]
        ok = (idx >= 0).to(y.dtype)
        return (self.np - self._tp.to(y.dtype))[None, :] * cy[..., :, None] - icy[..., idx.clamp(min=0)] * ok


class PackedStore:
    """One (cap, cap + 1) array for two n x n matrices that each need only a triangle: the lower
    triangle (with diagonal) of ``lower(n)`` and the upper triangle (with diagonal) of ``upper(n)``
    do not overlap -- entry (i, j) of the first lives in column j, of the second in column j + 1.
    Used for the Cholesky factor Lt (lower) next to the symmetric Kt or Mt (upper).  The *other*
    triangle of either view holds the neighbour's entries: every routine below reads and writes
    only the triangle it owns.  Leading principal parts are views, so the store is allocated once
    for the budget and nothing is copied when the design grows."""

    def __init__(self, cap, dtype, device):
        self.cap = int(cap)
        self.A = torch.zeros((self.cap, self.cap + 1), dtype=dtype, device=device)

    def lower(self, n):
        return self.A[:n, :n]

    def upper(self, n):
        return self.A[:n, 1 : n + 1]

    def ensure(self, n):
        if n > self.cap:
            cap = max(n, 2 * self.cap)
            A = torch.zeros((cap, cap + 1), dtype=self.A.dtype, device=self.A.device)
            A[: self.cap, : self.cap + 1] = self.A
            self.A, self.cap = A, cap

    def nbytes(self):
        return self.A.numel() * self.A.element_size()


class HostUpper:
    """Upper triangle (with diagonal) of the symmetric Kt in (pinned) host memory.  Kt is touched once
    per greedy step -- the rank-nt downdate and the refactorisation both walk it in row panels
    (block (p, >= p)), which are streamed through the GPU -- so it does not need to live there."""

    def __init__(self, cap, dtype, device):
        self.cap, self.device = int(cap), device
        self.A = self._alloc(self.cap, dtype)
        self.pending = []

    def _alloc(self, cap, dtype):
        A = torch.zeros((cap, cap), dtype=dtype)
        if self.device.type == "cuda":
            try:
                A = A.pin_memory()
            except RuntimeError:
                pass
        return A

    def ensure(self, n):
        if n > self.cap:
            cap = max(n, 2 * self.cap)
            A = self._alloc(cap, self.A.dtype)
            A[: self.cap, : self.cap] = self.A
            self.A, self.cap = A, cap

    def rank_update(self, a, b, alpha, limit=2 << 30):
        """Queue Kt[:m, :m] += alpha a b^T (m = rows of a).  Queued updates are applied when the rows
        are next read (the factorisation reads every row panel exactly once), so a greedy step
        streams Kt once; a long queue (state rebuilt for a restart) is flushed when it exceeds ``limit``."""
        self.pending.append((a, b, float(alpha)))
        if sum(x.numel() * x.element_size() + y.numel() * y.element_size() for x, y, _ in self.pending) > limit:
            self.flush()

    def _panel(self, n, p0, p1):
        """Block (rows p0:p1, columns p0:n) on the device with the queued updates applied and written
        back; its part left of the diagonal is not valid."""
        blk = self.A[p0:p1, p0:n].to(self.device)
        if self.pending:
            for a, b, alpha in self.pending:
                m = a.shape[0]
                if p0 < m:
                    q1 = min(p1, m)
                    blk[: q1 - p0, : m - p0].addmm_(a[p0:q1], b[p0:m].T, alpha=alpha)
            self.A[p0:p1, p0:n] = blk.cpu()
        return blk

    def flush(self, nb=2048):
        if self.pending:
            m = max(a.shape[0] for a, _, _ in self.pending)
            for p0 in range(0, m, nb):
                self._panel(m, p0, min(m, p0 + nb))
            self.pending = []

    def read_all(self, n, nb=2048):
        """Generator-free helper for the factorisation: returns rows(j0, j1) and a ``done`` callback."""
        return (lambda j0, j1: self._panel(n, j0, j1)), self._done

    def _done(self):
        self.pending = []

    def set_border(self, n_k, col_s, d):
        nt = d.shape[0]
        if n_k:
            self.A[:n_k, n_k : n_k + nt] = col_s.to(self.A.dtype).cpu()
        self.A[n_k : n_k + nt, n_k : n_k + nt] = d.to(self.A.dtype).cpu()

    def nbytes(self):
        return self.A.numel() * self.A.element_size()


def _tri_mask(n, device, upper):
    m = torch.ones((n, n), dtype=torch.bool, device=device)
    return m.triu() if upper else m.tril()


def _sym_from_upper(d):
    """Full symmetric block from a block whose upper triangle (with diagonal) is valid."""
    return torch.triu(d) + torch.triu(d, 1).T


def set_upper_(U, r0, blk):
    """Write the upper triangle (with diagonal) of the square block ``blk`` at U[r0:, r0:] (to its end)."""
    dst = U[r0 : r0 + blk.shape[0], r0 : r0 + blk.shape[1]]
    dst.copy_(torch.where(_tri_mask(blk.shape[0], U.device, True), blk.to(U.dtype), dst))


def set_lower_(L, r0, blk):
    dst = L[r0 : r0 + blk.shape[0], r0 : r0 + blk.shape[1]]
    dst.copy_(torch.where(_tri_mask(blk.shape[0], L.device, False), blk.to(L.dtype), dst))


# AOED_SV_COL_PANELS=1 (frontier/env.sh): solve_lower_ and symm_upper_mm stream the stored triangle in column
# panels (right-looking), so every GEMM has the operand layouts rocBLAS runs fast.  The row-panel forms put a
# transposed (n x 2048) panel against 2048 x nt columns (fp64: ~5 TF/s on MI250X / MI210, ~22 TF/s for the
# column-panel form) or contract a 2048 x n row panel over n (~11 TF/s at n = 40000).  Same products,
# summed in another order (fp64 round-off); default off, so other sites keep the original order.
_COL_PANELS = os.environ.get("AOED_SV_COL_PANELS", "0") == "1"
# AOED_SV_E0_F64=1 (or GreedyState(e0_double=True), cross_eval_gpu --e0-double): with fp32 storage, the per-step
# solve E0 = Lt^-1 (s Bt) of the goal objectives runs in fp64 arithmetic on the stored fp32 factor and Bt
# (exact products, fp64 sums); Gq_post / tr(E0^T E0) are taken from the fp64 E0, which is then stored in fp32.
# Default off: the fp32 solve (ROCm: rocm_compat's blocked trsm) is kept, and selections are unchanged.
_E0_F64 = os.environ.get("AOED_SV_E0_F64", "0") == "1"


def _diag_solve_(L, B, j0, j1, upper, cache):
    """B[j0:j1] <- tri(L_jj)^-1 B[j0:j1] (tri(L_jj)^-T for ``upper``) for the diagonal block L_jj =
    L[j0:j1, j0:j1].  ``cache`` (a dict, or None) keeps the inverted diagonal blocks of the ROCm
    triangular solve (rocm_compat) between calls with the same factor -- the arithmetic is unchanged,
    only the inversion is not repeated.  The owner clears it whenever L changes."""
    D = torch.tril(L[j0:j1, j0:j1]).to(B.dtype)
    if upper:
        D = D.T
    Bj = B[j0:j1]
    rc = sys.modules.get("rocm_compat")
    if cache is not None and rc is not None and rc.active() and rc._use(D, Bj):
        key = (L.data_ptr(), tuple(L.stride()), j0, j1, bool(upper), B.dtype)
        dinv = cache.get(key)
        if dinv is None:
            dinv = cache[key] = rc.diag_block_inverses(D, upper)
        B[j0:j1] = rc.trsm_left_(D, Bj.clone(), upper, dinv=dinv)
    else:
        B[j0:j1] = torch.linalg.solve_triangular(D, Bj, upper=upper)


def solve_lower_(L, B, nb=2048, cache=None, cols=None):
    """B <- L^-1 B in place, panel by panel.  Only the lower triangle of the (possibly strided) view
    L is read.  The arithmetic is that of B: with a double-precision B and a single-precision L the
    products of the stored entries are exact and accumulate in double precision.  ``cols``: right-looking
    (column panels; default AOED_SV_COL_PANELS) instead of left-looking; ``cache``: see _diag_solve_."""
    n = L.shape[0]
    cols = _COL_PANELS if cols is None else cols
    for j0 in range(0, n, nb):
        j1 = min(n, j0 + nb)
        if j0 and not cols:
            B[j0:j1].addmm_(L[j0:j1, :j0].to(B.dtype), B[:j0], alpha=-1.0)
        _diag_solve_(L, B, j0, j1, False, cache)
        if cols and j1 < n:
            B[j1:].addmm_(L[j1:, j0:j1].to(B.dtype), B[j0:j1], alpha=-1.0)
    return B


def solve_lower_t_(L, B, nb=2048, cache=None):
    """B <- L^-T B in place (same conventions as solve_lower_; its column panels are already the fast form)."""
    n = L.shape[0]
    for j0 in reversed(range(0, n, nb)):
        j1 = min(n, j0 + nb)
        if j1 < n:
            B[j0:j1].addmm_(L[j1:, j0:j1].to(B.dtype).T, B[j1:], alpha=-1.0)
        _diag_solve_(L, B, j0, j1, True, cache)
    return B


def cholesky_packed_(U, L, nb=2048, cb=4096, rows=None):
    """Left-looking block Cholesky in double-precision arithmetic: reads the upper triangle of the
    symmetric K from the view U and writes the factor into the lower triangle of the view L (the
    two slots of one PackedStore, or any two arrays).  Returns log det K.

    K = I + s C has eigenvalues from 1 (the noise floor) to ~1e5 (1e8 for Eulerian pressure), so the
    backward error of a single-precision factorisation (measured 3e-7 |K| for cuSOLVER spotrf) is
    not small against the noise floor.  Accumulating the block columns in double precision from the
    stored single-precision columns (their products are exact in double) leaves only the rounding
    of the stored entries: 3e-8 |K|, as good as a double-precision factorisation of the stored K.
    ``rows(j0, j1)`` may supply the block (rows j0:j1, columns j0:n) of K instead of U (HostUpper)."""
    n = L.shape[0]
    f64 = torch.float64
    logdet = 0.0
    for j0 in range(0, n, nb):
        j1 = min(n, j0 + nb)
        b = j1 - j0
        blk = U[j0:j1, j0:] if rows is None else rows(j0, j1)
        col = torch.empty((n - j0, b), dtype=f64, device=L.device)
        col[:b] = _sym_from_upper(blk[:, :b].to(f64))
        if j1 < n:
            col[b:] = blk[:, b:].T
        del blk
        for c0 in range(0, j0, cb):
            c1 = min(j0, c0 + cb)
            col.addmm_(L[j0:, c0:c1].to(f64), L[j0:j1, c0:c1].to(f64).T, alpha=-1.0)
        Ljj = torch.linalg.cholesky(col[:b])
        logdet += float(2.0 * torch.log(Ljj.diagonal()).sum())
        set_lower_(L, j0, Ljj)
        if j1 < n:
            L[j1:, j0:j1] = torch.linalg.solve_triangular(Ljj, col[b:].T, upper=False).T
    return logdet


def symm_upper_mm(U, X, nb=2048, cols=None):
    """M X for the symmetric M whose upper triangle (with diagonal) is stored in the view U.
    Arithmetic of X (double-precision X with single-precision U: exact products, fp64 sums).
    ``cols``: walk U in column panels (default AOED_SV_COL_PANELS, see there) instead of row panels."""
    n = U.shape[0]
    out = torch.zeros_like(X)
    if _COL_PANELS if cols is None else cols:
        for q0 in range(0, n, nb):
            q1 = min(n, q0 + nb)
            out[q0:q1].addmm_(_sym_from_upper(U[q0:q1, q0:q1].to(X.dtype)), X[q0:q1])
            if q0:
                C = U[:q0, q0:q1].to(X.dtype)  # strict upper part of block column q
                out[:q0].addmm_(C, X[q0:q1])
                out[q0:q1].addmm_(C.T, X[:q0])
        return out
    for p0 in range(0, n, nb):
        p1 = min(n, p0 + nb)
        out[p0:p1].addmm_(_sym_from_upper(U[p0:p1, p0:p1].to(X.dtype)), X[p0:p1])
        if p1 < n:
            R = U[p0:p1, p1:].to(X.dtype)
            out[p0:p1].addmm_(R, X[p1:])
            out[p1:].addmm_(R.T, X[p0:p1])
    return out


def rank_update_upper_(U, A, B, alpha=1.0, nb=4096):
    """U += alpha A B^T on the upper triangle (with diagonal) only."""
    n = U.shape[0]
    for p0 in range(0, n, nb):
        p1 = min(n, p0 + nb)
        if p1 < n:
            U[p0:p1, p1:].addmm_(A[p0:p1], B[p1:].T, alpha=alpha)
        d = U[p0:p1, p0:p1]
        d.add_(torch.triu(A[p0:p1] @ B[p0:p1].T), alpha=alpha)
    return U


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
    noise_ratio = 1.0

    def __init__(self):
        self.sel = []

    def register(self, c):
        self.sel.append(int(c))

    def set_velocity_tensors(self, a=None, gamma=None, aq=None, a2=None, gamma2=None, lagrangian=False,
                             rho_g=RHO_G, noise_ratio=1.0):
        """Truncate the lag tensors to the observation window, apply the Lagrangian correction
        (a - rho g Gamma_red, a2 - rho g Gamma2: the same for every lag) and move them to the device.

        ``noise_ratio`` = alpha = sigma_v^2 / sigma_p^2: the velocity noise covariance is alpha I while the
        pressure noise is I (K = blockdiag(I, alpha I) + s C).  This is the standard form after whitening
        the velocity rows by alpha^-1/2, so every velocity covariance is scaled once here: the cross
        tensors a, aq, a2 by alpha^-1/2 (after the Lagrangian correction, which is a pressure-side
        change) and Gamma_red, Gamma2 by 1/alpha.  The objectives are then those of the whitened
        problem (D = expected information gain; the A values are unchanged in meaning)."""
        alpha = float(noise_ratio)
        if not alpha > 0.0:
            raise ValueError(f"noise_ratio must be positive, got {noise_ratio}")
        self.noise_ratio = alpha
        w, w2 = alpha ** -0.5, 1.0 / alpha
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
        if alpha != 1.0:  # out of place: on the CPU torch.as_tensor shares memory with the caller's arrays
            for key, f in (("a", w), ("aq", w), ("a2", w), ("gamma", w2), ("gamma2", w2)):
                if getattr(self, key) is not None:
                    setattr(self, key, getattr(self, key) * f)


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

    def __init__(self, prob, objective, velocity="paired", dtype=torch.float32, capacity=None,
                 stda_arith="double", kt_host=False, param_steps=None, e0_double=None):
        if objective not in OBJECTIVES:
            raise ValueError(f"objective must be one of {OBJECTIVES}")
        if velocity not in ("none", "paired"):
            raise ValueError("velocity must be none or paired")
        self.p, self.obj, self.paired = prob, objective, velocity == "paired"
        self.dev, self.dt, self.sd = prob.device, dtype, torch.float64
        self.s, self.rs = float(prob.s), math.sqrt(float(prob.s))
        self.nt, self.n = prob.nt, prob.n
        self.goal, self.stda = objective in ("qoi", "aqoi"), objective in STDA_WEIGHT
        # temporal weight of the parameter-space A objectives (identity for standard A); prob.M must be the
        # matching pressure-pressure matrix G W G^* (M_<tag>, M_disp_<tag>, M_hist_<tag>)
        self.tw = TimeWeight(STDA_WEIGHT[objective], self.nt, param_steps, self.dev) if self.stda else None
        self.S = []
        z = lambda *shape, dt=self.sd: torch.zeros(shape, dtype=dt, device=self.dev)
        self.eye = torch.eye(self.nt, dtype=self.sd, device=self.dev)
        # Retained square matrices, allocated once for ``capacity`` sensors (grown by doubling if exceeded):
        #   P  lower: Lt (Cholesky factor of Kt);  upper: Kt (paired) -- or Mt when there is no velocity,
        #             where Lt is bordered in place and Kt itself is never needed again
        #   P2 upper: Mt (standard A with paired velocity)
        #   Kh      : with kt_host, Kt of a paired run lives in host memory instead (HostUpper); P's upper
        #             triangle is then free for Mt and P2 is not needed
        self.cap = int(capacity) if capacity else 4
        self.P = PackedStore(self.cap * self.nt, dtype, self.dev)
        self.Kh = HostUpper(self.cap * self.nt, dtype, self.dev) if (kt_host and self.paired) else None
        self.P2 = PackedStore(self.cap * self.nt, dtype, self.dev) \
            if (self.stda and self.paired and self.Kh is None) else None
        self.logdet_kt = 0.0
        # standard A: arithmetic of the two triangular solves and of Mt X for a candidate
        # ("double" = fp64 accumulation of the fp32-stored operands; "mixed" = fp64 solves, fp32 Mt X)
        self.solve64 = stda_arith in ("double", "mixed") or dtype == torch.float64
        self.mx64 = stda_arith == "double" or dtype == torch.float64
        # goal objectives: E0 solve in fp64 arithmetic with fp32 storage (see _E0_F64)
        self.e0_64 = (_E0_F64 if e0_double is None else bool(e0_double)) and dtype != torch.float64
        self._value = self._base = None
        # want_grad: score() also leaves the relaxation gradient d f / d w_c in last_grad (certificates.py)
        self.want_grad, self.last_grad = False, float("nan")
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
        self.E0 = self.gp = None
        self._tri = {}  # inverted diagonal blocks of the factor (solve_lower_ cache), valid until it changes
        self._value = self._base = None
        for name in ("lam_all", "lamcc", "uS", "USt", "w2", "W2St", "u2S", "g_all", "gcc_all", "S_t"):
            setattr(self, name, None)
        if self.dev.type == "cuda":
            torch.cuda.empty_cache()

    def refresh(self):
        """Refactor Kt and rebuild everything that is constant during one greedy step."""
        self._drop_factors()
        p, s, nt, sd, k = self.p, self.s, self.nt, self.sd, len(self.S)
        self.S_t = torch.as_tensor(self.S, dtype=torch.long, device=self.dev)
        n = k * nt
        if self.paired:  # without velocity the factor was bordered in append()
            rows, done = (None, None) if self.Kh is None else self.Kh.read_all(n)
            self.logdet_kt = cholesky_packed_(self.P.upper(n), self.P.lower(n), rows=rows) if k else 0.0
            if done is not None:  # every row panel was read once: the queued downdates are applied
                done()
        if self.goal:
            rhs = self.Bt.to(sd).mul_(s) if self.e0_64 else self.Bt * s
            E0 = solve_lower_(self.P.lower(n), rhs, cache=self._tri, cols=False)  # kept: original order
            del rhs
            if self.obj == "qoi":
                G0 = _gram64(E0)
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
                self.e0sq = float(sum(float((E0[r : r + 8192].to(sd) ** 2).sum())
                                      for r in range(0, E0.shape[0], 8192)))
            self.E0 = E0 if E0.dtype == self.dt else E0.to(self.dt)  # score() uses E0 in the storage dtype
            del E0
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
        if not self.stda:  # standard A: tr(Kt^-1 Mt) costs 2 n^3; computed only when somebody asks
            self._value = self._compute_value()

    @property
    def value(self):
        if self._value is None:
            self._value = self._compute_value()
        return self._value

    @property
    def base(self):
        return self.value if self._base is None else self._base

    @base.setter
    def base(self, v):
        self._base = float(v)

    def _mt_upper(self, n):
        return (self.P if self.P2 is None else self.P2).upper(n)

    def _trace_kinv_m(self, cb=1024):
        """tr(Kt^-1 Mt) from the retained factor and the upper triangle of Mt (fp64 arithmetic)."""
        n, sd = len(self.S) * self.nt, self.sd
        L, Mu, tr = self.P.lower(n), self._mt_upper(n), 0.0
        for c0 in range(0, n, cb):
            c1 = min(n, c0 + cb)
            cols = torch.empty((n, c1 - c0), dtype=sd, device=self.dev)
            if c0:
                cols[:c0] = Mu[:c0, c0:c1]
            cols[c0:c1] = _sym_from_upper(Mu[c0:c1, c0:c1].to(sd))
            if c1 < n:
                cols[c1:] = Mu[c0:c1, c1:].T
            solve_lower_t_(L, solve_lower_(L, cols, cache=self._tri), cache=self._tri)
            tr += float(cols[c0:c1].diagonal().sum())
        return tr

    def _compute_value(self):
        s, nt = self.s, self.nt
        vel = 2.0 * nt * float(torch.log(self.Lam.diagonal()).sum()) if self.paired else 0.0
        if self.obj == "doptimal":  # log det of the (paired) data-space Hessian
            return vel + self.logdet_kt
        if self.obj == "qoi":  # log det Gq - log det Gq_post
            return self.logdet_gq - self.logdet_gp
        if self.obj == "aqoi":  # tr(Gq - Gq_post) / s
            return self.trWW / s + self.e0sq / s ** 2
        g2 = self.tw.trace * float(self.G2.diagonal().sum()) if self.paired else 0.0
        return g2 + self._trace_kinv_m()  # tr(K_paired^-1 M_paired), velocity part tr(A^-1 Gamma2) tr(W)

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
        self.last_grad = float("nan")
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
                tw = self.tw
                Mcc = Mcc + tw.sym_pair(ucr, w2c)
                y_c = (p.a2[c, c] - lam @ self.u2[c]) / lcc - rs * (g @ ucr)
                Ty = tw.tw(y_c)  # T(y_c) W
                M0 = torch.cat([torch.cat([Mcc, Ty], 1), torch.cat([Ty.T, gcc * tw.W], 1)], 0)
                if k:
                    if tw.kind == "identity":
                        MS = p.m_cross(c).to(sd) + diag_cumsum((self.USt @ w2c + self.W2St @ ucr).view(k, nt, nt))
                    else:
                        MS = p.m_cross(c).to(sd) + tw.pair(self.uS, w2c[None]) + tw.pair(self.w2[self.S_t], ucr[None])
                    y_S = (p.a2[self.S_t, c] - torch.einsum("amt,m->at", self.u2S, lam)) / lcc \
                        - rs * torch.einsum("amt,m->at", self.uS, g)
                    mcols = [MS.reshape(k * nt, nt), tw.tw(y_S).reshape(k * nt, nt)]
            else:
                M0 = Mcc
                if k:
                    mcols = [p.m_cross(c).to(sd).reshape(k * nt, nt)]
        if k:
            L = self.P.lower(k * nt)
            R = torch.cat(cols, 1)
            # F = Lt^-1 R; standard A solves in fp64 arithmetic (R stays fp64), the others in fp32
            Fm = solve_lower_(L, R if (self.stda and self.solve64) else R.to(dt), cache=self._tri)
            Fd = Fm.to(sd)  # the small Gram matrices are accumulated in fp64
            Kc = K0 - Fd.T @ Fd
        else:
            Kc = K0
        # Relaxation gradient (want_grad): d f / d w_c at w_c = 0, where w_c scales the noise precision of
        # both channels of c.  In the candidate's own coordinates Kc = T (I + s C^post_cc) T with
        # T = diag(I, I / lam_cc) (the velocity rows are innovations scaled by 1 / lam_cc), and
        # H0 - F^T E0 = T s cov^post(y_c, q), Rc = T (G_c Gamma_post^2 G_c^T) T, so with t2 = diag(T^-2):
        #   D: tr(t2 Kc) - dim,  goal A: ||T^-1 H||^2 / s^2,  goal D: tr(H' Gq_post^-1 H'^T) / s,  A: tr(t2 Rc).
        want = self.want_grad
        t2 = None
        if want:
            t2 = torch.ones(w, dtype=sd, device=self.dev)
            if self.paired:
                t2[nt:] = lcc ** 2
            if self.obj == "doptimal":
                self.last_grad = float((t2 * Kc.diagonal()).sum()) - w
        Lkc, info = torch.linalg.cholesky_ex(0.5 * (Kc + Kc.T))
        ok = int(info) == 0
        if not ok and not want:
            return NEG_INF

        if self.obj == "doptimal":
            if not ok:
                return NEG_INF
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
            if want:
                Ht = H0 * t2.sqrt()[:, None]
                if self.obj == "aqoi":
                    self.last_grad = float((Ht ** 2).sum()) / s ** 2
                elif self.gp[0] == "chol":
                    self.last_grad = float((torch.linalg.solve_triangular(self.gp[1], Ht.T, upper=False) ** 2).sum()) / s
                else:
                    self.last_grad = float((Ht * torch.linalg.lu_solve(self.gp[1], self.gp[2], Ht.T).T).sum()) / s
                del Ht
            if not ok:
                return NEG_INF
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
                # Rc = Z^T M_hat Z, Z = [-X; I], X = Kt^-1 R: the Gram matrix of the new rows of G minus
                # their K-regression on the rows of S.  No Q = Lt^-1 Mt Lt^-T is kept.
                del Fd
                X = solve_lower_t_(L, Fm, cache=self._tri)  # in place: Fm is not needed any more
                Mu = self._mt_upper(k * nt)
                MX = symm_upper_mm(Mu, X if self.mx64 else X.to(dt)).to(sd)
                X = X.to(sd)
                XM = X.T @ torch.cat(mcols, 1)
                Rc = M0 - XM - XM.T + X.T @ MX
            else:
                Rc = M0
            if want:
                self.last_grad = float((t2 * Rc.diagonal()).sum())
            if not ok:
                return NEG_INF
            gain = float(torch.cholesky_solve(Rc, Lkc).diagonal().sum())
        val = self.base + gain
        return val if math.isfinite(val) else NEG_INF

    # -- append the selected sensor -----------------------------------------------------------
    def append(self, c, refresh=True):
        p, s, rs, nt, sd, dt = self.p, self.s, self.rs, self.nt, self.sd, self.dt
        k, c = len(self.S), int(c)
        n_k = k * nt
        n_new = n_k + nt
        self._drop_factors()
        self.P.ensure(n_new)
        for store in (self.P2, self.Kh):
            if store is not None:
                store.ensure(n_new)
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
                if self.Kh is None:
                    rank_update_upper_(self.P.upper(n_k), uh, uh, alpha=-s)
                else:
                    self.Kh.rank_update(uh, uh, -s)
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
                    zh = self.tw.tw(zc).reshape(n_k, nt).to(dt)  # T(z_c) W: M^{S+c} = M^S + uh W zh^T + zh W uh^T
                    rank_update_upper_(self._mt_upper(n_k), uh, zh)
                    rank_update_upper_(self._mt_upper(n_k), zh, uh)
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
                if self.tw.kind == "identity":
                    W2Rt = w2r.permute(0, 2, 1).reshape((k + 1) * nt, k + 1)
                    mraw = mraw + diag_cumsum((URt @ w2r[k] + W2Rt @ ur[k]).view(k + 1, nt, nt))
                else:
                    mraw = mraw + self.tw.pair(ur, w2r[k][None]) + self.tw.pair(w2r, ur[k][None])

            if self.Kh is None:
                self._set_border(self.P.upper(n_new), s * raw, unit_diag=True)
            else:
                self.Kh.set_border(n_k, (s * raw[:k]).reshape(n_k, nt), self.eye + (0.5 * s) * (raw[k] + raw[k].T))
        else:
            # No velocity: Kt only gains a border, so the factor is bordered in place (fp64 arithmetic)
            # and Kt itself is not stored:  Y = Lt^-1 (s C_{S,c}),  Lc Lc^T = I + s C_cc - Y^T Y.
            d = self.eye + (0.5 * s) * (raw[k] + raw[k].T)
            L = self.P.lower(n_new)
            if k:
                # left-looking here whatever AOED_SV_COL_PANELS says: Y is stored in the fp32 factor, which so
                # stays bit-identical across settings (and with designs being resumed)
                Y = solve_lower_(self.P.lower(n_k), (s * raw[:k]).reshape(n_k, nt), cols=False)
                d = d - Y.T @ Y
                L[n_k:, :n_k] = Y.T
            Lc = torch.linalg.cholesky(d)
            set_lower_(L, n_k, Lc)
            self.logdet_kt += float(2.0 * torch.log(Lc.diagonal()).sum())
        if self.stda:
            self._set_border(self._mt_upper(n_new), mraw, unit_diag=False)
        if self.goal:
            self.Bt = torch.cat([self.Bt, bnew.to(dt)], 0)
        self.S.append(c)
        p.register(c)
        if self.dev.type == "cuda":
            torch.cuda.empty_cache()
        if refresh:
            self.refresh()

    def _set_border(self, U, col, unit_diag):
        """New last block column of a symmetric matrix kept as an upper triangle: col (k+1, nt, nt) =
        blocks (rows S + c, column c); the diagonal block is symmetrised (+ I)."""
        nt = self.nt
        n_k = U.shape[0] - nt
        k = n_k // nt
        if k:
            U[:n_k, n_k:] = col[:k].reshape(n_k, nt)
        d = 0.5 * (col[k] + col[k].T)
        if unit_diag:
            d = d + self.eye
        set_upper_(U, n_k, d)

    def retained_gb(self):
        tot = self.P.nbytes() + (self.P2.nbytes() if self.P2 is not None else 0)
        for name in ("Bt", "E0", "u", "u2", "wq", "Gt"):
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
    ap.add_argument("--h5_store_M", default=None,
                    help="parameter-space matrix (M_matrix, same layout as K): G G^* for aoptimal, G D D^* G^* "
                         "(M_disp_<tag>) for adisp, G C^* C G^* (M_hist_<tag>) for ahist")
    ap.add_argument("--param_steps", type=int, default=PARAM_STEPS,
                    help="ahist: parameter time steps (rows of the cumulative-sum operator C)")
    ap.add_argument("--a_tensor", default=FILES + "/a_tensor_600_sensors.npz")
    ap.add_argument("--gamma_red", default=OUT + "/gamma_red_600_sensors.npz")
    ap.add_argument("--aq_tensor", default=OUT + "/aq_tensor_600_sensors.npz")
    ap.add_argument("--a2_tensor", default=OUT + "/a2_tensor_600_sensors.npz")
    ap.add_argument("--gamma2_red", default=OUT + "/gamma2_red_600_sensors.npz")
    ap.add_argument("--rho_g", type=float, default=RHO_G, help=argparse.SUPPRESS)
    ap.add_argument("--vel_noise_ratio", type=float, default=1.0,
                    help="paired velocity: alpha = sigma_v^2 / sigma_p^2 in solver units, i.e. the noise covariance is "
                         "blockdiag(I, alpha I) (default 1: the same noise level as pressure)")
    ap.add_argument("--checkpoint_file", default="checkpoint.txt")
    ap.add_argument("--restart_from", default=None)
    ap.add_argument("--exclude_file", default=None, help="sensor ids (first column) never selected")
    ap.add_argument("--precision", choices=("single", "double"), default="single")
    ap.add_argument("--stda_arith", choices=("double", "mixed", "single"), default="double",
                    help="standard A in single precision: arithmetic of the per-candidate solves and of Mt X "
                         "(double: fp64 accumulation of the fp32-stored factor and Mt; mixed: fp64 solves, fp32 Mt X; "
                         "single: all fp32 -- not accurate without velocity)")
    ap.add_argument("--kt_host", action="store_true",
                    help="paired velocity: keep Kt in host memory and stream it through the GPU once per step "
                         "(standard A then needs one (k nt)^2 GPU array instead of two)")
    ap.add_argument("--recompute_objective", action="store_true",
                    help="standard A restart: recompute tr(K^-1 M) of the restart set (2 n^3 work) instead of "
                         "continuing from the checkpointed value")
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


def check_m_weight(attrs, objective, path="M", param_steps=PARAM_STEPS):
    """The M file must hold the matrix of the objective's time weight (attribute ``time_weight``; files
    without it are the standard-A G G^*), and an ahist file the same number of parameter steps."""
    tw = attrs.get("time_weight", "identity")
    tw = tw.decode() if isinstance(tw, bytes) else str(tw)
    if tw != STDA_WEIGHT[objective]:
        raise ValueError(f"{path} has time_weight {tw!r}; --objective {objective} needs {STDA_WEIGHT[objective]!r}")
    if objective == "ahist" and int(attrs.get("param_steps", param_steps)) != int(param_steps):
        raise ValueError(f"{path} was built for {int(attrs['param_steps'])} parameter steps, not {param_steps}")


def _read_ids(path):
    arr = np.loadtxt(path, ndmin=2)
    return [int(x) for x in arr[:, 0]] if arr.size else []


def main(argv=None):
    args = build_parser().parse_args(argv)
    budget = args.budget if args.budget is not None else args.budget_pos
    if budget is None:
        raise SystemExit("a budget is required (positional or --budget)")
    paired, obj = args.velocity == "paired", args.objective
    goal, stda = obj in ("qoi", "aqoi"), obj in STDA_WEIGHT
    if goal and not args.h5_store_B:
        raise SystemExit(f"--objective {obj} needs --h5_store_B")
    if stda and not args.h5_store_M:
        raise SystemExit(f"--objective {obj} needs --h5_store_M")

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
        if stda:
            check_m_weight(prob.dm.attrs, obj, args.h5_store_M, args.param_steps)
        if obj == "qoi":
            with h5py.File(args.gamma_q, "r") as h:
                g = h["mat"][:] if "mat" in h else h[list(h.keys())[0]][:]
            if g.size != prob.nqt ** 2:
                abort(f"{args.gamma_q}: {g.size} entries, expected {prob.nqt}^2")
            prob.Gq = torch.as_tensor(g.reshape(prob.nqt, prob.nqt), dtype=torch.float64, device=device)
            del g
        if paired:
            vel = dict(a=_load_npz(args.a_tensor, "a_tensor"), gamma=_load_npz(args.gamma_red, "gamma"),
                       lagrangian=args.lagrangian, rho_g=args.rho_g, noise_ratio=args.vel_noise_ratio)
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
        state = GreedyState(prob, obj, args.velocity, dtype, capacity=budget, stda_arith=args.stda_arith,
                            kt_host=args.kt_host, param_steps=args.param_steps)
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
              f"r_sq={s:g}, {args.precision} precision, {size} rank(s)"
              f"{f', velocity noise ratio {args.vel_noise_ratio:g}' if paired else ''} ---", flush=True)

    # ---- restart: rebuild the retained state from the sensor list ------------------------------
    cheap_value = not stda  # tr(K^-1 M) of the restart set costs 2 n^3: only on request
    if S0:
        t0 = time.time()
        for c in S0:
            state.append(c, refresh=False)
        state.refresh()
        base = None
        if rank == 0:
            dt_rebuild = time.time() - t0
            if vals is None or cheap_value or args.recompute_objective:
                value = state.value
                if vals is None:
                    vals = [value] * len(S0)
                print(f"Rebuilt the retained state for {len(S0)} sensors in {dt_rebuild:.1f}s: objective "
                      f"{value:.10e} (checkpoint {vals[-1]:.10e})", flush=True)
                base = vals[-1]  # continue from the checkpointed value ...
                if abs(base - value) > 1e-3 * max(abs(value), 1e-300):
                    # ... unless it belongs to another objective / setup (e.g. a design used as a sensor list)
                    print("Warning: the checkpointed objective does not match the rebuilt state; new values "
                          "continue from the rebuilt objective.", flush=True)
                    base = value
            else:
                base = vals[-1]
                print(f"Rebuilt the retained state for {len(S0)} sensors in {dt_rebuild:.1f}s; continuing from "
                      f"the checkpointed objective {base:.10e}", flush=True)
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
                recomputed = state.value if cheap_value else None
                step = dict(k=len(S), sensor=best_c, objective=best, gain=best - prev,
                            recomputed=recomputed, seconds=round(time.time() - t0, 3),
                            score_seconds=round(t_score, 3), update_seconds=round(t_upd, 3),
                            gpu_peak_gb=round(peak, 3), retained_gb=round(state.retained_gb(), 3),
                            host_cache_gb=round(prob.host_cache_gb(), 3))
                steps.append(step)
                msg = f"Iter {len(S)}: Selected {best_c} (Objective: {best:.8e}, Gain: {best - prev:.6e}, " \
                      f"GPU Peak: {peak:.2f}GB"
                if args.verbose:
                    msg += (f", recomputed {recomputed:.8e}" if cheap_value else "") + \
                        f", score {t_score:.1f}s, update {t_upd:.1f}s"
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
                  "ranks": size, "precision": args.precision,
                  "vel_noise_ratio": args.vel_noise_ratio if paired else None, "stda_arith": args.stda_arith if stda else None,
                  "param_steps": args.param_steps if obj == "ahist" else None, "steps": steps}
        with open(args.checkpoint_file + ".timing.json", "w") as f:
            json.dump(timing, f, indent=1)
        print(f"SELECTION_SECONDS={sel_s:.2f} N_NEW={len(S) - n_start}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
