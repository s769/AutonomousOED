"""Pressure-only provider conditioned on the velocity data of a fixed set Vc (exact Schur elimination).

The velocity rows of Vc observe the parameter (white in time), so their Hessian block is
A (x) I_nt with A = I + s Gamma_red[Vc, Vc] = Lam Lam^T and conditioning on them is a rank-|Vc|
update of the spatial prior (lagrangian/VELOCITY_SCHUR.md).  With
u[i, m, l] = sqrt(s) sum_j a[i, Vc_j, l] Lam^-1[m, j] and wq[m, q, l] = sqrt(s) sum_j Lam^-1[m, j] aq[q, Vc_j, l]:

    C^V[(i,.),(i',.)] = C - sum_m P(u_im, u_i'm)        B^V = B - sum_m P(u_im, wq_mq)
    Gq^V = Gq - Gv,  Gv = sum_m P_v(wq_m, wq_m)          d~_p = d_p - sqrt(s) sum_m T(u_im) z_m,  z = Lam^-1 d_v

and every objective of a design (Vc, then pressure channels S) is the value of the velocity part plus
the pressure-only value on these conditioned operators:

    D = nt log det A + log det(I + s C^V_SS),  aqoi = tr(Gv)/s + tr(B^V_S^T K^-1 B^V_S),
    goal D = log det Gq - log det(Gq^V - s B^V_S^T K^-1 B^V_S),   q = s B_v^T Wv d_v + s B^V_S^T K^-1 d~_S.

The data-space solution of the velocity rows (for the parameter MAP) is
y_v = Lam^-T (z - sqrt(s) w),  w[m, tau] = sum_i sum_{t >= tau} u[i, m, t - tau] y_p[i, t].
This makes "velocity at all 600 candidates + any pressure subset" a pressure-sized problem.
"""
import numpy as np
import torch


def diag_cumsum_(G):
    """In place along the last two axes: G[..., t, t'] += G[..., t-1, t'-1]."""
    for t in range(1, G.shape[-2]):
        G[..., t, 1:] += G[..., t - 1, :-1]
    return G


class VelocityConditioned:
    """Wraps a channel_ops.StructuredOps (with pp_rows / pp_diag / bp_rows); only pressure channels."""

    def __init__(self, base, Vc):
        self.base = base
        self.n, self.nt, self.s, self.dev = base.n, base.nt, base.s, base.dev
        self.nrhs, self.rhs_names, self.q_true = base.nrhs, base.rhs_names, base.q_true
        self.Vc = [int(v) for v in Vc]
        s, nt = self.s, self.nt
        f64 = dict(dtype=torch.float64, device=self.dev)
        Av = torch.eye(len(self.Vc), **f64) + s * base.gamma[self.Vc][:, self.Vc]
        Lam = torch.linalg.cholesky(Av)
        self.Linv = torch.linalg.solve_triangular(Lam, torch.eye(len(self.Vc), **f64), upper=False)
        rs = s ** 0.5
        self.u = rs * torch.einsum("ijl,mj->iml", base.a[:, self.Vc, :], self.Linv).contiguous()  # (n, m, nt)
        logdet_A = float(2 * torch.log(torch.diagonal(Lam)).sum())
        self.val0 = {"doptimal": nt * logdet_A, "aqoi": 0.0, "qoi": 0.0}
        self.nqt = base.nqt
        dv = torch.as_tensor(base.data_v[self.Vc], **f64)  # (k, nt, nrhs)
        self.z = torch.einsum("mj,jtr->mtr", self.Linv, dv)  # (m, nt, nrhs)
        if base.aq is not None:
            aq = base.aq[:, self.Vc, :]  # (nq, k, ntq)
            self.nq, self.ntq = aq.shape[0], aq.shape[2]
            self.wq = rs * torch.einsum("mj,qjl->mql", self.Linv, aq).contiguous()  # (m, nq, ntq)
            W = self.wq.reshape(len(self.Vc), -1)
            G = (W.T @ W).reshape(self.nq, self.ntq, self.nq, self.ntq).permute(0, 2, 1, 3).contiguous()
            diag_cumsum_(G)
            if nt < self.ntq:
                G[:, :, nt:, nt:] -= G[:, :, : self.ntq - nt, : self.ntq - nt].clone()
            Gv = G.permute(0, 2, 1, 3).reshape(self.nqt, self.nqt)
            Gq = torch.as_tensor(base.Gq, **f64)
            self.Gq = (Gq - Gv).cpu().numpy()
            ld = lambda M: float(2 * torch.log(torch.diagonal(torch.linalg.cholesky(0.5 * (M + M.T)))).sum())  # noqa: E731
            self.val0["aqoi"] = float(torch.trace(Gv)) / s
            self.val0["qoi"] = ld(Gq) - ld(Gq - Gv)
            self.tr_Gq_ref = float(torch.trace(Gq))
            # q0 = s B_v^T Wv d_v = sqrt(s) sum_m (wq_m * z_m)  (causal convolution, u >= tau, tau < nt)
            n2 = self.ntq + nt
            Wf = torch.fft.rfft(self.wq, n=n2)  # (m, q, F)
            Zf = torch.fft.rfft(self.z.permute(2, 0, 1), n=n2)  # (r, m, F)
            c = torch.fft.irfft(torch.einsum("mqf,rmf->rqf", Wf, Zf), n=n2)[..., : self.ntq]
            self.q0 = (rs * c.reshape(self.nrhs, -1).T).contiguous()  # (nqt, nrhs)
        else:
            self.Gq = None
        # conditioned pressure data d~_p = d_p - sqrt(s) sum_m T(u_im) z_m
        n2 = 2 * nt
        Uf = torch.fft.rfft(self.u, n=n2)  # (i, m, F)
        Zf = torch.fft.rfft(self.z.permute(2, 0, 1), n=n2)  # (r, m, F)
        conv = torch.fft.irfft(torch.einsum("imf,rmf->irf", Uf, Zf), n=n2)[..., :nt]  # (i, r, nt)
        dp = torch.as_tensor(base.data_p, **f64)  # (n, nt, r)
        self.data_p = (dp - rs * conv.permute(0, 2, 1)).cpu().numpy()

    # ---------------------------------------------------------------------------------------
    def _check(self, cols):
        assert all(c < self.n for c in cols), "VelocityConditioned has pressure channels only"

    def _pp_corr(self, i, P):
        """sum_m P(u_im, u_jm) for j in P: (|P|, nt, nt)."""
        G = torch.einsum("ml,jmk->jlk", self.u[i], self.u[P])
        return diag_cumsum_(G)

    def k_rows(self, c, cols):
        self._check(cols)
        nt, s = self.nt, self.s
        r = self.base.k_rows(c, cols).clone()
        corr = self._pp_corr(c, list(cols))  # (|P|, t, t')
        r -= s * corr.permute(1, 0, 2).reshape(nt, len(cols) * nt)
        return r

    def k_diag(self, cols):
        self._check(cols)
        d = self.base.k_diag(cols).clone()
        G = torch.einsum("jml,jmk->jlk", self.u[cols], self.u[cols])
        return d - self.s * diag_cumsum_(G)

    def b_rows(self, cols, chunk=8):
        self._check(cols)
        B = self.base.b_rows(cols).clone()
        nt = self.nt
        for c0 in range(0, len(cols), chunk):
            cc = list(cols)[c0 : c0 + chunk]
            G = torch.einsum("jml,mqu->jqlu", self.u[cc], self.wq)  # (b, q, t, u)
            diag_cumsum_(G)
            B[c0 * nt : (c0 + len(cc)) * nt] -= G.permute(0, 2, 1, 3).reshape(len(cc) * nt, self.nqt)
        return B

    def data(self, cols):
        self._check(cols)
        return torch.as_tensor(self.data_p[cols].reshape(len(cols) * self.nt, -1), dtype=torch.float64, device=self.dev)

    # ---------------------------------------------------------------------------------------
    def y_velocity(self, picks, y):
        """Velocity-row solution for a pressure solution y ((k nt, nrhs), channels ``picks``):
        returns (velocity channel ids, (|Vc| nt, nrhs) numpy)."""
        nt = self.nt
        f64 = dict(dtype=torch.float64, device=self.dev)
        yp = torch.zeros(self.n, nt, y.shape[1], **f64)
        yt = torch.as_tensor(y, **f64).reshape(len(picks), nt, -1)
        for k, c in enumerate(picks):
            yp[c] = yt[k]
        # w[m, tau] = sum_i sum_{t >= tau} u[i, m, t - tau] yp[i, t]   (correlation)
        n2 = 2 * nt
        Uf = torch.fft.rfft(self.u, n=n2)  # (i, m, F)
        Yf = torch.fft.rfft(yp.permute(2, 0, 1), n=n2)  # (r, i, F)
        w = torch.fft.irfft(torch.einsum("imf,rif->rmf", Uf.conj(), Yf), n=n2)[..., :nt]  # (r, m, nt)
        z = self.z.permute(2, 0, 1)  # (r, m, nt)
        yv = torch.einsum("mj,rmt->rjt", self.Linv, z - self.s ** 0.5 * w)  # Lam^-T: (Linv^T)[j, m]
        return [self.n + v for v in self.Vc], yv.permute(1, 2, 0).reshape(len(self.Vc) * nt, -1).cpu().numpy()
