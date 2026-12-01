"""Operator providers for block_greedy.BlockGreedy: blocks of K = I + s C, the QoI covariance B and the
data for mixed pressure / velocity channels.

Channel c < n: pressure at candidate c; channel n + j: velocity at candidate j (nt rows each).
Pressure-pressure blocks come from a provider (dense array in tests, the flat AutInv K on disk for
Cascadia); everything that involves a velocity channel is built from the lag tensors

    C[(p_i, t), (v_j, t')] = a[i, j, t - t']   (t >= t', else 0; Lagrangian pressure: a - rho g Gamma_red)
    C[(v_c, t), (v_j, t')] = Gamma_red[c, j] delta_{t t'}           (prior white in time)
    B[(v_j, t'), (q, u)]   = aq[q, j, u - t']  (u >= t')

(lagrangian/VELOCITY_SCHUR.md).  Everything is returned as fp64 torch tensors on ``device``.
"""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch


def toeplitz_rows(A, nr, nc):
    """A (m, L) lag vectors -> (m, nr, nc) with [., t, t'] = A[., t - t'] for t >= t' (else 0)."""
    t = torch.arange(nr, device=A.device)[:, None]
    tp = torch.arange(nc, device=A.device)[None, :]
    lag = t - tp
    ok = (lag >= 0) & (lag < A.shape[-1])
    out = A[:, lag.clamp(0, A.shape[-1] - 1)]
    return out * ok.to(A.dtype)


class StructuredOps:
    """Generic provider.  Subclasses (or the constructor arguments) supply

      pp_rows(i, P) -> (nt, len(P) nt)   C rows of pressure i against pressure channels P (prior scale 1)
      pp_diag(P)    -> (len(P), nt, nt)
      bp_rows(P)    -> (len(P) nt, nqt)  pressure-QoI covariance rows (Lagrangian correction applied)
      data_p (n, nt, nrhs), data_v (n, nt, nrhs) numpy

    and the tensors a (n, n, >= nt) [pressure i, velocity j, lag] (Lagrangian correction applied),
    gamma (n, n), aq (nq, n, ntq), Gq (nqt, nqt)."""

    def __init__(self, n, nt, s, a, gamma, aq=None, Gq=None, data_p=None, data_v=None, q_true=None,
                 rhs_names=("noisy", "clean"), device="cpu"):
        self.n, self.nt, self.s = int(n), int(nt), float(s)
        self.dev = torch.device(device)
        f64 = dict(dtype=torch.float64, device=self.dev)
        self.a = torch.as_tensor(np.ascontiguousarray(np.asarray(a)[:, :, : self.nt]), **f64)
        self.gamma = torch.as_tensor(np.asarray(gamma), **f64)
        self.aq = None if aq is None else torch.as_tensor(np.asarray(aq), **f64)
        self.nqt = 0 if aq is None else int(self.aq.shape[0] * self.aq.shape[2])
        self.Gq = None if Gq is None else np.asarray(Gq, dtype=np.float64)
        self.data_p = None if data_p is None else np.asarray(data_p, dtype=np.float64)[:, : self.nt]
        self.data_v = None if data_v is None else np.asarray(data_v, dtype=np.float64)[:, : self.nt]
        self.nrhs = len(rhs_names) if data_p is not None else 1
        self.rhs_names = list(rhs_names)
        self.q_true = q_true

    # to be provided ------------------------------------------------------------------------------
    def pp_rows(self, i, P):
        raise NotImplementedError

    def pp_diag(self, P):
        raise NotImplementedError

    def bp_rows(self, P):
        raise NotImplementedError

    # -------------------------------------------------------------------------------------------
    def _split(self, cols):
        P = [c for c in cols if c < self.n]
        V = [c - self.n for c in cols if c >= self.n]
        assert list(cols) == sorted(cols), "columns must be sorted (pressure first)"
        return P, V

    def k_rows(self, c, cols):
        n, nt, s = self.n, self.nt, self.s
        P, V = self._split(cols)
        f64 = dict(dtype=torch.float64, device=self.dev)
        parts = []
        if c < n:
            if P:
                rp = s * torch.as_tensor(self.pp_rows(c, P), **f64)
                if c in P:
                    b = P.index(c)
                    rp[:, b * nt : (b + 1) * nt] += torch.eye(nt, **f64)
                parts.append(rp)
            if V:
                T = toeplitz_rows(self.a[c, V, :], nt, nt)  # (|V|, t, t')
                parts.append(s * T.permute(1, 0, 2).reshape(nt, len(V) * nt))
        else:
            cv = c - n
            if P:
                T = toeplitz_rows(self.a[P, cv, :], nt, nt)  # (|P|, t (pressure), t' (velocity))
                parts.append(s * T.permute(2, 0, 1).reshape(nt, len(P) * nt))
            if V:
                g = s * self.gamma[cv, V].clone()
                if cv in V:
                    g[V.index(cv)] += 1.0
                eye = torch.eye(nt, **f64)
                parts.append((g[None, :, None] * eye[:, None, :]).reshape(nt, len(V) * nt))
        return torch.cat(parts, dim=1)

    def k_diag(self, cols):
        nt, s = self.nt, self.s
        P, V = self._split(cols)
        f64 = dict(dtype=torch.float64, device=self.dev)
        eye = torch.eye(nt, **f64)
        out = []
        if P:
            out.append(eye[None] + s * torch.as_tensor(self.pp_diag(P), **f64))
        if V:
            g = 1.0 + s * torch.diagonal(self.gamma)[V]
            out.append(g[:, None, None] * eye[None])
        return torch.cat(out, dim=0)

    def bv_rows(self, V):
        nq, _, ntq = self.aq.shape
        T = toeplitz_rows(self.aq[:, V, :].reshape(nq * len(V), ntq), ntq, self.nt)  # (q j, u, t')
        T = T.reshape(nq, len(V), ntq, self.nt).permute(1, 3, 0, 2)  # (j, t', q, u)
        return T.reshape(len(V) * self.nt, nq * ntq)

    def b_rows(self, cols):
        P, V = self._split(cols)
        f64 = dict(dtype=torch.float64, device=self.dev)
        out = []
        if P:
            out.append(torch.as_tensor(self.bp_rows(P), **f64))
        if V:
            out.append(self.bv_rows(V))
        return torch.cat(out, dim=0)

    def data(self, cols):
        P, V = self._split(cols)
        nt = self.nt
        parts = []
        if P:
            parts.append(self.data_p[P].reshape(len(P) * nt, -1))
        if V:
            parts.append(self.data_v[V].reshape(len(V) * nt, -1))
        return torch.as_tensor(np.concatenate(parts, axis=0), dtype=torch.float64, device=self.dev)


class DenseOps(StructuredOps):
    """Pressure blocks from in-memory arrays: C (n nt, n nt), B (n nt, nqt) (both for the window nt)."""

    def __init__(self, C, B, **kw):
        super().__init__(**kw)
        self.C, self.B = np.asarray(C, dtype=np.float64), None if B is None else np.asarray(B, dtype=np.float64)

    def _rows(self, P):
        nt = self.nt
        return np.concatenate([np.arange(j * nt, (j + 1) * nt) for j in P])

    def pp_rows(self, i, P):
        nt = self.nt
        return self.C[i * nt : (i + 1) * nt][:, self._rows(P)]

    def pp_diag(self, P):
        nt = self.nt
        return np.stack([self.C[j * nt : (j + 1) * nt, j * nt : (j + 1) * nt] for j in P])

    def bp_rows(self, P):
        return self.B[self._rows(P)]


# ---------------------------------------------------------------------------------------------
# Cascadia (600 candidates, AutInv flat fp64 files)
# ---------------------------------------------------------------------------------------------
FILES = "/pscratch/sd/s/skw/CDS_SHARED/mw-mesh-420s/files"
CFS = "/global/cfs/cdirs/m5080/cascadia/mw-mesh-420s/files"
OUT = FILES + "/lagr_oed"
MAIN = FILES + "/acoustic-elastic-coupled-mw"
RHO_G = 1025.0 * 9.80665e-6
NT_FULL = 420


def _flat_offset(path, dset="mat"):
    import h5py

    with h5py.File(path, "r") as h:
        d = h[dset]
        assert d.chunks is None and d.compression is None and d.dtype == np.float64, path
        return int(d.id.get_offset()), dict(d.attrs), d.shape[0]


def _pread(fd, nbytes, off):
    buf = bytearray(nbytes)
    mv = memoryview(buf)
    done = 0
    while done < nbytes:
        k = os.preadv(fd, [mv[done:]], off + done)
        if k <= 0:
            raise IOError(f"short read at {off + done}")
        done += k
    return np.frombuffer(buf, dtype=np.float64)


def _read_vec(path):
    import h5py

    with h5py.File(path, "r") as h:
        return h["vec"][:]


def cascadia_paths(pressure):
    if pressure == "lag":
        return dict(K=FILES + "/K_prior_4_lagrangian.h5",
                    p_noisy=MAIN + "/Fm_true_lagrangian_600_sensors_noisy.h5",
                    p_clean=MAIN + "/Fm_true_lagrangian_600_sensors.h5")
    return dict(K=FILES + "/K_prior_4.h5", p_noisy=MAIN + "/Fm_true_600_sensors_noisy.h5", p_clean=MAIN + "/Fm_true.h5")


class CascadiaOps(StructuredOps):
    """Flat AutInv operators over the 600 candidates (prior scale 1, fp64):
    pressure K = K_prior_4[_lagrangian].h5 (sensor-major, 420 steps), B = GFqs_prior_4.h5 (QoI-major,
    Eulerian; the Lagrangian correction is subtracted), Gq = Kq_prior_4.h5; the window ``nt`` keeps the
    leading nt steps of every observation block.  Data: the existing noisy (1 % l2) and clean
    vectors used by the AutInv design inversions."""

    def __init__(self, pressure, nt, s=1e4, device="cpu", need_q=True, threads=16):
        import h5py

        self.pressure = pressure
        n = 600
        za = np.load(FILES + "/a_tensor_600_sensors.npz")
        idx = za["indices"]
        a = za["a_tensor"][:, :, :nt].astype(np.float64)
        zg = np.load(OUT + "/gamma_red_600_sensors.npz")
        gamma = zg["gamma"]
        assert np.array_equal(zg["indices"], idx)
        if pressure == "lag":
            a = a - RHO_G * gamma[:, :, None]
        aq = Gq = q_true = None
        if need_q:
            zq = np.load(OUT + "/aq_tensor_600_sensors.npz")
            assert np.array_equal(zq["indices"], idx)
            aq = zq["aq_tensor"].astype(np.float64)
            with h5py.File(FILES + "/Kq_prior_4.h5", "r") as h:
                g = h["mat"][:]
            nqt = int(round(np.sqrt(g.size)))
            Gq = g.reshape(nqt, nqt)
            Gq = 0.5 * (Gq + Gq.T)
            q_true = _read_vec(MAIN + "/F_qm_true.h5") if os.path.exists(MAIN + "/F_qm_true.h5") else _read_vec(
                CFS + "/acoustic-elastic-coupled-mw/F_qm_true.h5")
        P = cascadia_paths(pressure)
        dp = np.stack([_read_vec(P["p_noisy"]), _read_vec(P["p_clean"])], axis=-1).reshape(n, NT_FULL, 2)
        dv = np.stack([_read_vec(MAIN + "/aug_obs_vec_noisy.h5"), _read_vec(MAIN + "/aug_obs_vec.h5")],
                      axis=-1).reshape(n, NT_FULL, 2)
        super().__init__(n, nt, s, a, gamma, aq=aq, Gq=Gq, data_p=dp, data_v=dv, q_true=q_true, device=device)
        self.k_path = P["K"]
        self.k_off, attrs, size = _flat_offset(self.k_path)
        assert int(attrs["n_obs"]) == n and int(attrs["obs_steps"]) == NT_FULL and int(attrs["noise_added"]) == 0
        self.N = n * NT_FULL
        self.kfd = os.open(self.k_path, os.O_RDONLY)
        if need_q:
            self.b_path = FILES + "/GFqs_prior_4.h5"
            self.b_off, battrs, bsize = _flat_offset(self.b_path)
            assert bsize == self.N * self.nqt, (bsize, self.N, self.nqt)
            self.bfd = os.open(self.b_path, os.O_RDONLY)
            self.aq_np = aq
        self.pool = ThreadPoolExecutor(threads)
        self.files = dict(K=self.k_path, B=getattr(self, "b_path", None), data=P)

    def _span_rows(self, rows, P):
        """K[rows, (j, t') for j in P, t' < nt] by one pread per row over the span of P."""
        nt, N, NT = self.nt, self.N, NT_FULL
        j0, j1 = min(P), max(P) + 1
        width = (j1 - j0) * NT
        cols = (np.asarray(P)[:, None] * NT + np.arange(nt)[None, :]).reshape(-1) - j0 * NT

        def one(r):
            return _pread(self.kfd, 8 * width, self.k_off + 8 * (int(r) * N + j0 * NT))[cols]

        return np.stack(list(self.pool.map(one, rows)))

    def pp_rows(self, i, P):
        return self._span_rows(np.arange(self.nt) + i * NT_FULL, P)

    def pp_diag(self, P):
        nt = self.nt

        def one(j):
            return self._span_rows(np.arange(nt) + j * NT_FULL, [j])

        return np.stack([one(j) for j in P])

    def bp_rows(self, P):
        """B[(j, t), (q, u)] for j in P, t < nt (QoI-major file: mat[(q u) N + j 420 + t])."""
        nt, N, NT, nqt = self.nt, self.N, NT_FULL, self.nqt
        j0, j1 = min(P), max(P) + 1
        width = (j1 - j0) * NT
        rows = (np.asarray(P)[:, None] * NT + np.arange(nt)[None, :]).reshape(-1) - j0 * NT

        def one(qc):
            return _pread(self.bfd, 8 * width, self.b_off + 8 * (int(qc) * N + j0 * NT))[rows]

        out = np.stack(list(self.pool.map(one, range(nqt))), axis=1)  # (|P| nt, nqt)
        if self.pressure == "lag":
            out -= lagrangian_b_correction(self.aq_np, list(P), nt)
        return out


def lagrangian_b_correction(aq, sensors, nt_obs, rho_g=RHO_G):
    """B_lag = B_eul - corr, corr[(i,t),(q,u)] = rho g sum_{tau <= min(t,u)} aq[q,i,u-tau]
    (same as lagrangian/lagr_common.lagrangian_b_correction)."""
    nq, _, ntq = aq.shape
    nt = nt_obs
    cs = np.cumsum(aq[:, sensors, :], axis=-1)
    cs_ext = np.concatenate([np.zeros(cs.shape[:-1] + (1,)), cs], axis=-1)
    t = np.arange(nt)[:, None]
    u = np.arange(ntq)[None, :]
    lo = np.clip(u - t - 1, -1, ntq - 1) + 1
    out = np.empty((len(sensors) * nt, nq * ntq))
    for q in range(nq):
        m = cs[q][:, None, :] - cs_ext[q][:, lo]
        out[:, q * ntq : (q + 1) * ntq] = m.reshape(len(sensors) * nt, ntq)
    return rho_g * out
