"""A posteriori optimality certificates for greedy sensor designs, for all four objectives of
``select_velocity.py`` (``doptimal``, ``qoi``, ``aqoi``, ``aoptimal``).

Statements, assumptions and proofs: ``lagrangian/CERTIFICATES.md``.  Summary (OPT_k = the best value of
any design with at most k sensors; every bound below is an upper bound on OPT_k in exact arithmetic):

* ``submodular_bound``      f(S) + sum of the k largest marginal gains at S.  Valid for monotone
                             submodular f only: the standard D objective (log det K_S), with or without
                             a velocity channel per sensor.  For the other objectives the same number is
                             reported as a heuristic only.
* ``frank_wolfe_bound``     f(w) + max_{w' in P_k} grad f(w).(w' - w),  P_k = {0 <= w' <= 1, sum w' <= k},
                             for the relaxation of f to sensor precision weights w.  Valid for every
                             objective here (all four are concave and nondecreasing in w), at any w in P_k.
* ``frank_wolfe_bound_unsel`` the same at w = 1_S with the selected sensors' gradients dropped (they enter
                             with a nonpositive sign when the k largest gradients are all unselected and
                             never decrease the bound otherwise): f(S) + top-k unselected gradients.
* ``QoiOracle``              QoI-sufficient ("oracle nuisance") relaxation for the goal-oriented
                             objectives: revealing the part of the parameter independent of the QoI can
                             only increase information about the QoI, which turns the goal D objective
                             into a submodular log-det over an nqt-dimensional space.
* prior saturation           goal A <= tr(Gamma_q) / s (all QoI variance removed).

Data-space conventions are those of ``select_velocity.py``: stored covariances are noise-free, K = I + s C,
the D objective is log det K_S, goal A is tr(Gamma_q - Gamma_q,post) / s, goal D is
log det Gamma_q - log det Gamma_q,post, standard A is tr(K_S^-1 M_S) with M = G G^*.
"""
from __future__ import annotations

import math

import numpy as np

try:  # the scalar bounds and diagnostics work without torch (summaries on a login node)
    import torch
except ImportError:  # pragma: no cover
    torch = None


# ------------------------------------------------------------------------------------------------
# Scalar bounds from gains / gradients
# ------------------------------------------------------------------------------------------------
def topk_sum(values, k):
    """Sum of the k largest entries (all entries if fewer).  Non-finite entries are an error: dropping a
    candidate can only make an upper bound too small."""
    v = np.asarray(values, dtype=float).ravel()
    if v.size and not np.all(np.isfinite(v)):
        raise ValueError("non-finite gain/gradient: substitute a valid upper bound before summing")
    if v.size <= k:
        return float(v.sum())
    return float(np.partition(v, v.size - k)[v.size - k:].sum())


def submodular_bound(f_S, gains, k):
    """U(S) = f(S) + sum of the k largest marginal gains of the candidates outside S (negative gains of a
    monotone objective are round-off and count as 0).  OPT_k <= U(S) for monotone submodular f
    (Nemhauser-Wolsey-Fisher 1978; Krause & Golovin 2014, eq. (8))."""
    return float(f_S) + topk_sum(np.maximum(np.asarray(gains, dtype=float), 0.0), k)


def frank_wolfe_bound(f_w, grad, w, k):
    """Requires w in P_k (checked).  OPT_k <= f(w) + max_{w' in P_k} grad.(w' - w) for f concave on [0, 1]^n (and P_k containing every
    0/1 design of size <= k).  The max of a linear function over P_k takes the k largest positive
    gradient entries."""
    g = np.asarray(grad, dtype=float)
    w = np.asarray(w, dtype=float)
    if w.min() < 0 or w.max() > 1 + 1e-12 or w.sum() > k * (1 + 1e-12):
        raise ValueError("w is not in P_k: the Frank-Wolfe bound needs a feasible point")
    return float(f_w) + topk_sum(np.maximum(g, 0.0), k) - float(g @ w)


def frank_wolfe_bound_unsel(f_S, grad_unsel, k):
    """FW bound at w = 1_S using only the gradients of the unselected candidates.  Valid because every
    gradient entry is >= 0 (f nondecreasing in w): grad.(w' - 1_S) <= sum_{i not in S} grad_i w'_i."""
    return float(f_S) + topk_sum(np.maximum(np.asarray(grad_unsel, dtype=float), 0.0), k)


def submodularity_violations(gains, rtol=1e-6, atol=0.0):
    """Diminishing-returns check along nested sets S_0 c S_1 c ...: gains[j, c] = Delta_c(S_j) (NaN where
    c is in S_j).  A violation is gains[j + 1, c] > gains[j, c] (beyond round-off).  Returns a dict of
    counts and magnitudes over all consecutive checkpoint pairs and candidates outside both sets."""
    G = np.asarray(gains, dtype=float)
    a, b = G[:-1], G[1:]
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    tol = rtol * np.maximum(np.abs(a), np.abs(b)) + atol
    viol = b > a + tol
    ratio = np.where(a > 0, b / np.where(a > 0, a, 1.0), np.inf)
    out = dict(pairs=int(ok.sum()), violations=int(viol.sum()),
               fraction=float(viol.mean()) if viol.size else 0.0,
               max_ratio=float(ratio[viol].max()) if viol.any() else None,
               max_increase=float((b - a)[viol].max()) if viol.any() else None,
               sum_increase=float((b - a)[viol].sum()) if viol.any() else 0.0)
    # per consecutive pair of checkpoints
    per = []
    for j in range(G.shape[0] - 1):
        m = np.isfinite(G[j]) & np.isfinite(G[j + 1])
        x, y = G[j][m], G[j + 1][m]
        v = y > x + rtol * np.maximum(np.abs(x), np.abs(y)) + atol
        per.append(dict(n=int(m.sum()), violations=int(v.sum()),
                        max_ratio=float((y[v] / np.where(x[v] > 0, x[v], np.nan)).max()) if v.any() else None))
    out["per_step"] = per
    return out


def bian_gamma_lower_bound(s_lmax_sensor_max):
    """Lower bound on the submodularity ratio of the Bayesian A-optimal objective of Bian, Buhmann, Krause &
    Tschiatschek (ICML 2017, Prop. 6 in whitened form, prior covariance I):
        gamma >= 1 / (1 + s * max_i ||G_i||^2)^2 ... see CERTIFICATES.md.
    Only an order-of-magnitude device: with s max_i lambda_max(C_ii) >= 1e4 it is vacuous."""
    x = float(s_lmax_sensor_max)
    return 1.0 / (1.0 + x) ** 2


# ------------------------------------------------------------------------------------------------
# Quantities of a select_velocity.GreedyState (prefix S already appended and refreshed)
# ------------------------------------------------------------------------------------------------
def scan_candidates(state, candidates):
    """[(c, gain, grad)] for the candidates: gain = f(S + c) - f(S) (NaN if the Schur block is not PD in
    the working precision) and grad = d f / d w_c at w = 1_S (select_velocity.GreedyState.last_grad)."""
    old_want, old_base = getattr(state, "want_grad", False), state._base
    state.want_grad = True
    state.base = 0.0
    out = []
    try:
        for c in candidates:
            v = state.score(c)
            out.append((int(c), v if math.isfinite(v) else float("nan"), float(state.last_grad)))
    finally:
        state.want_grad = old_want
        state._base = old_base
    return out


def selected_gradients(state, blocks):
    """Relaxation gradients d f / d w_j at w = 1_S of the selected sensors j (positions in S) of a
    pressure-only state (Lt Lt^T = K_S = I + s C_SS):

        doptimal : tr(I - K^-1)_jj
        aqoi     : ||(K^-1 B_S)_j||_F^2
        qoi      : s tr(Gq_post^-1 (K^-1 B_S)_j^T (K^-1 B_S)_j)
        aoptimal : tr(K^-1 M K^-1)_jj

    Returns {j: gradient}.  (With a velocity channel the selected sensors' gradients are not implemented;
    ``frank_wolfe_bound_unsel`` does not need them.)"""
    import select_velocity as sv

    if state.paired:
        raise NotImplementedError("selected-sensor gradients need a pressure-only state")
    nt, sd, s = state.nt, state.sd, state.s
    n = len(state.S) * nt
    L = state.P.lower(n)
    out = {}
    if not blocks:
        return out
    if state.goal:
        Z = sv.solve_lower_t_(L, state.E0.clone())  # s K^-1 B_S  (E0 = Lt^-1 (s B_S)), working precision
        for j in blocks:
            Zj = Z[j * nt:(j + 1) * nt].to(sd) / s
            if state.obj == "aqoi":
                out[j] = float((Zj ** 2).sum())
            elif state.gp[0] == "chol":
                X = torch.linalg.solve_triangular(state.gp[1], Zj.T, upper=False)
                out[j] = s * float((X ** 2).sum())
            else:
                out[j] = s * float((Zj * torch.linalg.lu_solve(state.gp[1], state.gp[2], Zj.T).T).sum())
        return out
    eye = torch.eye(nt, dtype=sd, device=state.dev)
    for j in blocks:
        r0 = j * nt
        if state.obj == "doptimal":
            # (K^-1)_jj = Y^T Y, Y = Lt^-1 E_j (zero above row r0)
            Y = torch.zeros((n - r0, nt), dtype=sd, device=state.dev)
            Y[:nt] = eye
            Y = sv.solve_lower_(L[r0:, r0:], Y)
            out[j] = float(nt - (Y ** 2).sum())
        else:  # aoptimal
            X = torch.zeros((n, nt), dtype=sd, device=state.dev)
            X[r0:r0 + nt] = eye
            X = sv.solve_lower_t_(L, sv.solve_lower_(L, X))  # K^-1 E_j
            MX = sv.symm_upper_mm(state._mt_upper(n), X if state.mx64 else X.to(state.dt)).to(sd)
            out[j] = float((X * MX).sum())
    return out


def trace_kinv_m(state, panels):
    """Part of tr(Kt^-1 Mt) over the given column panels [(c0, c1)] (fp64 arithmetic), the panel-split
    version of GreedyState._trace_kinv_m (so that MPI ranks can share it)."""
    import select_velocity as sv

    n, sd = len(state.S) * state.nt, state.sd
    if n == 0:
        return 0.0
    L, Mu, tr = state.P.lower(n), state._mt_upper(n), 0.0
    for c0, c1 in panels:
        cols = torch.empty((n, c1 - c0), dtype=sd, device=state.dev)
        if c0:
            cols[:c0] = Mu[:c0, c0:c1]
        cols[c0:c1] = sv._sym_from_upper(Mu[c0:c1, c0:c1].to(sd))
        if c1 < n:
            cols[c1:] = Mu[c0:c1, c1:].T
        sv.solve_lower_t_(L, sv.solve_lower_(L, cols))
        tr += float(cols[c0:c1].diagonal().sum())
    return tr


def objective_value(state, panels=None):
    """f(S) of a refreshed state; for standard A only the given panels of tr(Kt^-1 Mt) are summed when
    ``panels`` is given (the caller adds the other ranks' parts and, with velocity, nt tr(G2))."""
    if state.obj != "aoptimal":
        return float(state.value)
    if panels is None:
        return float(state.value)
    return trace_kinv_m(state, panels)


# ------------------------------------------------------------------------------------------------
# QoI-sufficient (oracle-nuisance) relaxation of the goal-oriented objectives
# ------------------------------------------------------------------------------------------------
class QoiOracle:
    """Goal objectives after revealing the QoI-independent part of the parameter.

    With q = P m (prior per unit s: Gamma_q = Gq, data/QoI cross-covariance B), write
    m = Gamma P^T Gq^-1 q + m_perp with m_perp independent of q.  Given m_perp, sensor i observes
    y_i - F_i m_perp = B_i Gq^-1 q + noise, so with q = Lq z (Gq = Lq Lq^T) and Z_i = B_i Lq^-T:

        g_D(S) = log det(I + s sum_{i in S} Z_i^T Z_i)           >= goal D(S)        (submodular)
        g_A(S) = [tr Gq - tr(Lq H_S^-1 Lq^T)] / s,  H_S = I + s sum Z_i^T Z_i   >= goal A(S)

    Z: (n, r, nqt) tensor (r = rows per sensor: nt, or 2 nt with the velocity rows of the sensor).
    Everything is fp64 on Z's device.  The weighted versions (w in [0, 1]^n) replace the sum by
    sum_i w_i Z_i^T Z_i and are concave in w.
    """

    def __init__(self, Z, Lq, s, chunk=64):
        self.Z, self.Lq, self.s = Z, Lq, float(s)
        self.n, self.r, self.m = Z.shape
        self.dev, self.dt = Z.device, Z.dtype
        self.chunk = int(chunk)
        self.trgq = float((Lq ** 2).sum())

    # -- information matrices ---------------------------------------------------------------
    def gram(self, w):
        """sum_i w_i Z_i^T Z_i  (m, m)."""
        w = torch.as_tensor(np.asarray(w, dtype=float), dtype=self.dt, device=self.dev)
        out = torch.zeros((self.m, self.m), dtype=self.dt, device=self.dev)
        idx = torch.nonzero(w > 0).ravel().tolist()
        for a in range(0, len(idx), self.chunk):
            sel = idx[a: a + self.chunk]
            Zs = (self.Z[sel] * w[sel].sqrt()[:, None, None]).reshape(-1, self.m)
            out.addmm_(Zs.T, Zs)
        return out

    def H(self, w):
        H = self.gram(w).mul_(self.s)
        H.diagonal().add_(1.0)
        return H

    def values(self, H):
        """(g_D, g_A) for the information matrix H."""
        L = torch.linalg.cholesky(H)
        gD = float(2.0 * torch.log(L.diagonal()).sum())
        X = torch.linalg.solve_triangular(L, self.Lq.T, upper=False)  # L^-1 Lq^T
        gA = (self.trgq - float((X ** 2).sum())) / self.s
        return gD, gA, L

    def gradients(self, L):
        """d g_D / d w_i = s tr(Z_i H^-1 Z_i^T),  d g_A / d w_i = ||Z_i H^-1 Lq^T||_F^2, for every i."""
        Hinv = torch.cholesky_inverse(L)
        V = Hinv @ self.Lq.T  # H^-1 Lq^T
        gD = torch.empty(self.n, dtype=self.dt, device=self.dev)
        gA = torch.empty_like(gD)
        for a in range(0, self.n, self.chunk):
            Zc = self.Z[a: a + self.chunk].reshape(-1, self.m)
            nc = Zc.shape[0] // self.r
            gD[a: a + nc] = self.s * ((Zc @ Hinv) * Zc).sum(1).view(nc, self.r).sum(1)
            gA[a: a + nc] = ((Zc @ V) ** 2).sum(1).view(nc, self.r).sum(1)
        return gD.cpu().numpy(), gA.cpu().numpy()

    def marginals_D(self, L, exclude=()):
        """Delta_i g_D(S) = log det(I_r + s Z_i H_S^-1 Z_i^T) for every i (NaN for i in exclude)."""
        out = np.full(self.n, np.nan)
        ex = set(int(e) for e in exclude)
        eye = torch.eye(self.r, dtype=self.dt, device=self.dev)
        for a in range(0, self.n, self.chunk):
            Zc = self.Z[a: a + self.chunk]
            nc = Zc.shape[0]
            Y = torch.linalg.solve_triangular(L, Zc.reshape(-1, self.m).T, upper=False)  # (m, nc r)
            Y = Y.T.reshape(nc, self.r, self.m)
            G = eye + self.s * torch.bmm(Y, Y.transpose(1, 2))
            Lc, info = torch.linalg.cholesky_ex(G)
            ld = 2.0 * torch.log(Lc.diagonal(dim1=1, dim2=2)).sum(1)
            vals = ld.cpu().numpy()
            for j in range(nc):
                if a + j not in ex:
                    out[a + j] = vals[j] if int(info[j]) == 0 else np.nan
        return out

    # -- greedy on the submodular oracle with the bound at every step ----------------------------
    def greedy_D(self, k, start=(), log=None, max_size=None):
        """Greedy on g_D; at every set S_j along the way returns U(S_j) = g_D(S_j) + top-k marginals
        (a valid bound for any S_j, also beyond k sensors: the greedy runs to ``max_size``, default k).
        Returns (sensors, rows) with rows[j] = dict(size, g, topk, U)."""
        max_size = k if max_size is None else int(max_size)
        S = [int(c) for c in start]
        w = np.zeros(self.n)
        w[S] = 1.0
        H = self.H(w)
        rows = []
        while True:
            gD, gA, L = self.values(H)
            marg = self.marginals_D(L, exclude=S)
            fin = np.isfinite(marg) | np.isin(np.arange(self.n), S)
            if not fin.all():
                raise RuntimeError("non-PD oracle marginal")
            cand = np.where(np.isnan(marg), -np.inf, marg)
            top = topk_sum(np.maximum(marg[~np.isin(np.arange(self.n), S)], 0.0), k)
            rows.append(dict(size=len(S), g=gD, gA=gA, topk=top, U=gD + top))
            if log:
                log(f"oracle greedy |S|={len(S)} g={gD:.6e} U={gD + top:.6e}")
            if len(S) >= max_size or len(S) >= self.n:
                break
            c = int(np.argmax(cand))
            S.append(c)
            Zc = self.Z[c]
            H.addmm_(Zc.T, Zc, alpha=self.s)
        return S, rows

    def bound_D_at(self, S, k):
        """U(S) for the submodular oracle g_D at a given set."""
        w = np.zeros(self.n)
        w[list(S)] = 1.0
        gD, gA, L = self.values(self.H(w))
        marg = self.marginals_D(L, exclude=S)
        return gD, gD + topk_sum(np.maximum(marg[~np.isin(np.arange(self.n), list(S))], 0.0), k)

    # -- Frank-Wolfe on the concave relaxation --------------------------------------------------
    def frank_wolfe(self, k, which="A", w0=None, iters=100, ls_evals=20, log=None):
        """Maximise g_which(w) over P_k = {0 <= w <= 1, sum w = k} by Frank-Wolfe with an exact
        (golden-section) line search.  Every iterate gives the valid upper bound
        g(w_t) + max_{v in P_k} grad.(v - w_t); returns the best one and the history."""
        if w0 is None:
            w = np.full(self.n, k / self.n)
        else:
            w = np.asarray(w0, dtype=float).copy()
        if w.min() < 0 or w.max() > 1 or w.sum() > k * (1 + 1e-12):
            raise ValueError("Frank-Wolfe start point outside P_k (the bound would not be valid)")
        H = self.H(w)
        hist, best = [], math.inf
        for t in range(iters + 1):
            gD, gA, L = self.values(H)
            dD, dA = self.gradients(L)
            val, g = (gA, dA) if which == "A" else (gD, dD)
            ub = frank_wolfe_bound(val, g, w, k)
            best = min(best, ub)
            hist.append(dict(it=t, value=val, bound=ub, best_bound=best))
            if log and (t % 10 == 0 or t == iters):
                log(f"FW[{which}] it={t} value={val:.8e} bound={ub:.8e} best={best:.8e}")
            if t == iters:
                break
            v = np.zeros(self.n)
            v[np.argsort(-g)[:k]] = 1.0
            Hv = self.H(v)

            def phi(gam):
                Hg = (1.0 - gam) * H + gam * Hv
                L2, info = torch.linalg.cholesky_ex(Hg)
                if int(info) != 0:
                    return -math.inf
                if which == "A":
                    X = torch.linalg.solve_triangular(L2, self.Lq.T, upper=False)
                    return (self.trgq - float((X ** 2).sum())) / self.s
                return float(2.0 * torch.log(L2.diagonal()).sum())

            a, b = 0.0, 1.0
            gr = (math.sqrt(5.0) - 1.0) / 2.0
            c, d = b - gr * (b - a), a + gr * (b - a)
            fc, fd = phi(c), phi(d)
            for _ in range(ls_evals):
                if fc >= fd:
                    b, d, fd = d, c, fc
                    c = b - gr * (b - a)
                    fc = phi(c)
                else:
                    a, c, fc = c, d, fd
                    d = a + gr * (b - a)
                    fd = phi(d)
            gam = 0.5 * (a + b)
            if phi(gam) < val:  # no ascent along the FW direction (round-off): keep w
                gam = 0.0
            w = (1.0 - gam) * w + gam * v
            H = (1.0 - gam) * H + gam * Hv
            del Hv
        return dict(best_bound=best, w=w, history=hist)


def oracle_from_B(B, Gq, s, device="cpu", dtype=None):
    """Build QoiOracle from per-sensor QoI cross-covariances B: (n, r, nqt) (noise-free, per unit s) and
    the QoI prior covariance Gq (nqt, nqt)."""
    dtype = torch.float64 if dtype is None else dtype
    Gq = torch.as_tensor(np.asarray(Gq), dtype=dtype, device=device)
    Lq = torch.linalg.cholesky(0.5 * (Gq + Gq.T))
    Bt = torch.as_tensor(np.asarray(B), dtype=dtype, device=device)
    n, r, m = Bt.shape
    # Z_i = B_i Lq^-T  <=>  Z_i^T = Lq^-1 B_i^T
    Z = torch.linalg.solve_triangular(Lq, Bt.reshape(n * r, m).T, upper=False).T.reshape(n, r, m).contiguous()
    return QoiOracle(Z, Lq, s)
