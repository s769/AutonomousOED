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
import sys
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
                 rhs_names=("noisy", "clean"), device="cpu", vel_noise_ratio=1.0):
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
        # velocity noise variance alpha x the pressure noise variance (noise blockdiag(I, alpha I)):
        # whitened velocity rows, i.e. pressure-velocity and QoI-velocity covariances and velocity data
        # x alpha^-1/2, velocity-velocity covariance x 1/alpha (its identity part stays I).  alpha = 1
        # leaves every tensor untouched.
        self.vel_noise_ratio = float(vel_noise_ratio)
        if self.vel_noise_ratio != 1.0:
            w = self.vel_noise_ratio ** -0.5
            self.a = self.a * w
            self.gamma = self.gamma / self.vel_noise_ratio
            if self.aq is not None:
                self.aq = self.aq * w
            if self.data_v is not None:
                self.data_v = self.data_v * w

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
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import aoed_paths  # noqa: E402  (data locations; AOED_DATA_ROOT redirects them)

FILES = aoed_paths.FILES
CFS = aoed_paths.CFS
OUT = aoed_paths.OUT
MAIN = FILES + "/acoustic-elastic-coupled-mw"
RHO_G = 1025.0 * 9.80665e-6
NT_FULL = 420


def _flat_offset(path, dset="mat"):
    import h5py

    with h5py.File(path, "r") as h:
        d = h[dset]
        assert d.chunks is None and d.compression is None and d.dtype == np.float64, path
        return int(d.id.get_offset()), dict(d.attrs), d.shape[0]


def _open_ro(path):
    """Open for the scattered preads below.  AOED_FADV_RANDOM=1 turns kernel readahead off for the descriptor:
    on a disk-backed Lustre (OLCF Orion) readahead on the strided small reads stalls for seconds at a time."""
    fd = os.open(path, os.O_RDONLY)
    if os.environ.get("AOED_FADV_RANDOM", "0") == "1" and hasattr(os, "posix_fadvise"):
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
    return fd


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
    # AOED_KFLAT_DIR: a directory with identical copies of the two flat K operators to read instead (on OLCF
    # Orion: wide-striped copies, frontier/README.md section 7)
    kdir = os.environ.get("AOED_KFLAT_DIR") or FILES
    if pressure == "lag":
        return dict(K=kdir + "/K_prior_4_lagrangian.h5",
                    p_noisy=MAIN + "/Fm_true_lagrangian_600_sensors_noisy.h5",
                    p_clean=MAIN + "/Fm_true_lagrangian_600_sensors.h5")
    return dict(K=kdir + "/K_prior_4.h5", p_noisy=MAIN + "/Fm_true_600_sensors_noisy.h5", p_clean=MAIN + "/Fm_true.h5")


VEL_CLEAN = MAIN + "/aug_obs_vec.h5"
VEL_NOISY = {0.0154: OUT + "/vel_noise/data/aug_obs_vec_noisy_{p}_a0.0154.h5"}


# ---------------------------------------------------------------------------------------------
# noise-realisation ensembles (frontier/tools/make_noise_draws.py writes the draws)
# ---------------------------------------------------------------------------------------------
NOISE_P, NOISE_V, NOISE_META = "noise_p.npy", "noise_v.npy", "draws.json"


def ensemble_rhs_names(n_draws, orig=False):
    """Column names of an ensemble provider: noisy_000 .. noisy_<n-1>, clean[, orig]."""
    return [f"noisy_{i:03d}" for i in range(int(n_draws))] + ["clean"] + (["orig"] if orig else [])


def load_noise_draws(ddir, n_draws=None):
    """(e_p (n, 600 * 420), e_v (n, 600 * 420), meta) of the first n draws (memory-mapped, fp64).
    e_p is added to the clean Eulerian and to the clean Lagrangian pressure (paired), e_v to the clean velocity."""
    import json

    meta = json.load(open(f"{ddir}/{NOISE_META}"))
    ep = np.load(f"{ddir}/{NOISE_P}", mmap_mode="r")
    ev = np.load(f"{ddir}/{NOISE_V}", mmap_mode="r")
    n = ep.shape[0] if n_draws is None else int(n_draws)
    assert ep.shape == ev.shape and ep.shape[1] == 600 * NT_FULL and ep.dtype == np.float64, (ep.shape, ev.shape)
    assert 0 < n <= ep.shape[0], f"{n} draws asked, {ep.shape[0]} in {ddir}"
    return ep[:n], ev[:n], meta


def ensemble_data(clean, e, orig=None):
    """(600 * 420, ncol) fp64 columns [clean + e_0, ..., clean + e_{n-1}, clean(, orig)] (vector layout of the
    data files: sensor-major, 420 steps)."""
    n = e.shape[0]
    out = np.empty((clean.size, n + 1 + (orig is not None)), dtype=np.float64)
    for i in range(n):
        out[:, i] = clean + e[i]
    out[:, n] = clean
    if orig is not None:
        out[:, n + 1] = orig
    return out


def velocity_noisy_path(pressure, alpha):
    """Noisy velocity data whose noise level matches alpha (vel_noise/README.md: the existing
    realisation rescaled; alpha = 0.0154 is the data-consistent value, alpha = 1 the legacy file)."""
    if float(alpha) == 1.0:
        return MAIN + "/aug_obs_vec_noisy.h5"
    for a, path in VEL_NOISY.items():
        if abs(float(alpha) - a) <= 1e-12 * a:
            return path.format(p=pressure)
    raise ValueError(f"no noisy velocity file registered for alpha = {alpha}; pass vel_noisy=")


class CascadiaOps(StructuredOps):
    """Flat AutInv operators over the 600 candidates (prior scale 1, fp64):
    pressure K = K_prior_4[_lagrangian].h5 (sensor-major, 420 steps), B = GFqs_prior_4.h5 (QoI-major,
    Eulerian; the Lagrangian correction is subtracted), Gq = Kq_prior_4.h5; the window ``nt`` keeps the
    leading nt steps of every observation block.  Data: the existing noisy (1 % l2) and clean
    vectors used by the AutInv design inversions (columns "noisy", "clean").

    noise = dict(dir=<draws directory>, n=<number of draws or None: all>, orig=<bool>): an ensemble of noise
    realisations instead (columns ensemble_rhs_names(n, orig): clean + draw i for i < n, the clean data, and
    with orig the noisy files of the two-column mode, i.e. p_noisy / vel_noisy, as an extra column)."""

    def __init__(self, pressure, nt, s=1e4, device="cpu", need_q=True, threads=16, vel_noise_ratio=1.0,
                 vel_noisy=None, p_noisy=None, noise=None):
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
        if p_noisy:  # another noise realisation of the pressure data (e.g. the paired-noise study)
            P["p_noisy"] = p_noisy
        vel_noisy = vel_noisy or velocity_noisy_path(pressure, vel_noise_ratio)
        if noise is None:
            names = ("noisy", "clean")
            dp = np.stack([_read_vec(P["p_noisy"]), _read_vec(P["p_clean"])], axis=-1).reshape(n, NT_FULL, 2)
            dv = np.stack([_read_vec(vel_noisy), _read_vec(VEL_CLEAN)], axis=-1).reshape(n, NT_FULL, 2)
        else:
            orig = bool(noise.get("orig"))
            ep, ev, nmeta = load_noise_draws(noise["dir"], noise.get("n"))
            names = ensemble_rhs_names(ep.shape[0], orig)
            dp = ensemble_data(_read_vec(P["p_clean"]), ep, _read_vec(P["p_noisy"]) if orig else None)
            dv = ensemble_data(_read_vec(VEL_CLEAN), ev, _read_vec(vel_noisy) if orig else None)
            dp, dv = dp.reshape(n, NT_FULL, -1), dv.reshape(n, NT_FULL, -1)
            del ep, ev
        super().__init__(n, nt, s, a, gamma, aq=aq, Gq=Gq, data_p=dp, data_v=dv, q_true=q_true, device=device,
                         vel_noise_ratio=vel_noise_ratio, rhs_names=names)
        P["v_noisy"] = vel_noisy
        if noise is not None:
            P["noise_draws"] = dict(dir=noise["dir"], n=len(names) - 1 - int(bool(noise.get("orig"))),
                                    base_seed=nmeta.get("base_seed"), orig=bool(noise.get("orig")))
            if not noise.get("orig"):
                P.pop("p_noisy")
                P.pop("v_noisy")
        self.k_path = P["K"]
        self.k_off, attrs, size = _flat_offset(self.k_path)
        assert int(attrs["n_obs"]) == n and int(attrs["obs_steps"]) == NT_FULL and int(attrs["noise_added"]) == 0
        self.N = n * NT_FULL
        self.kfd = _open_ro(self.k_path)
        if need_q:
            self.b_path = FILES + "/GFqs_prior_4.h5"
            self.b_off, battrs, bsize = _flat_offset(self.b_path)
            assert bsize == self.N * self.nqt, (bsize, self.N, self.nqt)
            self.bfd = _open_ro(self.b_path)
            self.aq_np = aq
        # many small preads per block row: the read latency, not the bandwidth, sets the pace
        self.pool = ThreadPoolExecutor(int(os.environ.get("AOED_IO_THREADS", threads)))
        if "AOED_MAX_GAP" in os.environ:
            g = os.environ["AOED_MAX_GAP"]
            self.max_gap = None if g == "span" else int(g)
        self.files = dict(K=self.k_path, B=getattr(self, "b_path", None), data=P)

    # sensors between two runs of P read anyway (one pread) instead of starting a new read
    max_gap = 4

    def _span_rows(self, rows, P):
        """K[rows, (j, t') for j in P, t' < nt]: per row one pread per run of P (sensors closer than
        ``max_gap`` share a read; ``max_gap=None``: one read over the whole span of P)."""
        nt, N, NT = self.nt, self.N, NT_FULL
        P = np.asarray(P, dtype=np.int64)
        runs = coalesce_runs(P, self.max_gap)
        jobs = []  # (row position, run start, run width in sensors, column picks within the run)
        for j0, j1, a, b in runs:
            cols = ((P[a:b] - j0)[:, None] * NT + np.arange(nt)[None, :]).reshape(-1)
            jobs.append((j0, j1 - j0, cols))
        out = np.empty((len(rows), len(P) * nt))

        def one(r):
            pos = 0
            for j0, w, cols in jobs:
                v = _pread(self.kfd, 8 * w * NT, self.k_off + 8 * (int(rows[r]) * N + j0 * NT))
                out[r, pos : pos + len(cols)] = v[cols]
                pos += len(cols)

        list(self.pool.map(one, range(len(rows))))
        return out

    def prefetch(self, i, P):
        """Start reading pp_rows(i, P) in the background (the next forced channel)."""
        if not hasattr(self, "_pf"):
            self._pf, self._pf_pool = {}, ThreadPoolExecutor(1)
        key = (int(i), tuple(int(p) for p in P))
        if key not in self._pf and len(self._pf) < 4:
            self._pf[key] = self._pf_pool.submit(self._span_rows, np.arange(self.nt) + int(i) * NT_FULL, list(P))

    def pp_rows(self, i, P):
        pf = getattr(self, "_pf", None)
        if pf:
            f = pf.pop((int(i), tuple(int(p) for p in P)), None)
            if f is not None:
                return f.result()
        return self._span_rows(np.arange(self.nt) + i * NT_FULL, P)

    def pp_diag(self, P):
        nt = self.nt
        # the diagonal block of a sensor does not depend on the design: keep it (at most 600 x nt x nt x 8 B =
        # 0.85 GB per rank), so that only the first designs of a setup pay the nt strided reads per sensor
        cache = self.__dict__.setdefault("_diag_cache", {})

        def one(j):
            b = cache.get(int(j))
            if b is None:
                b = cache[int(j)] = self._span_rows(np.arange(nt) + j * NT_FULL, [j])
            return b

        return np.stack([one(j) for j in P])

    cache_b = os.environ.get("AOED_CACHE_B", "1") == "1"  # off: AOED_CACHE_B=0

    def _b_all(self):
        """B rows of all n sensors for the window (n nt, nqt), Lagrangian correction applied; read once
        (one pread per QoI row) when ``cache_b`` and kept: many designs on one provider."""
        if getattr(self, "_bcache", None) is None:
            nt, N, NT, nqt, n = self.nt, self.N, NT_FULL, self.nqt, self.n
            cols = (np.arange(n)[:, None] * NT + np.arange(nt)[None, :]).reshape(-1)
            outT = np.empty((nqt, n * nt))

            def one(qc):
                outT[qc] = _pread(self.bfd, 8 * N, self.b_off + 8 * int(qc) * N)[cols]

            list(self.pool.map(one, range(nqt)))
            B = np.ascontiguousarray(outT.T)
            del outT
            if self.pressure == "lag":
                for a in range(0, n, 50):  # chunks: bounded temporaries
                    B[a * nt : min(n, a + 50) * nt] -= lagrangian_b_correction(self.aq_np, list(range(a, min(n, a + 50))), nt)
            self._bcache = B
        return self._bcache

    def bp_rows(self, P):
        """B[(j, t), (q, u)] for j in P, t < nt (QoI-major file: mat[(q u) N + j 420 + t])."""
        nt, N, NT, nqt = self.nt, self.N, NT_FULL, self.nqt
        if self.cache_b:
            rows = (np.asarray(P)[:, None] * nt + np.arange(nt)[None, :]).reshape(-1)
            return self._b_all()[rows]
        Pa = np.asarray(P, dtype=np.int64)
        jobs = []
        for j0, j1, a, b in coalesce_runs(Pa, self.max_gap):
            jobs.append((j0, j1 - j0, ((Pa[a:b] - j0)[:, None] * NT + np.arange(nt)[None, :]).reshape(-1)))
        outT = np.empty((nqt, len(P) * nt))

        def one(qc):
            pos = 0
            for j0, w, rows in jobs:
                v = _pread(self.bfd, 8 * w * NT, self.b_off + 8 * (int(qc) * N + j0 * NT))
                outT[qc, pos : pos + len(rows)] = v[rows]
                pos += len(rows)

        list(self.pool.map(one, range(nqt)))
        out = np.ascontiguousarray(outT.T)  # (|P| nt, nqt)
        del outT
        if self.pressure == "lag":
            out -= lagrangian_b_correction(self.aq_np, list(P), nt)
        return out


def coalesce_runs(P, max_gap):
    """Sorted sensor ids -> reads [(j0, j1, a, b)]: read sensors j0..j1-1, they hold P[a:b].
    Consecutive ids closer than ``max_gap`` + 1 share a read; ``max_gap=None`` gives one read."""
    P = np.asarray(P, dtype=np.int64)
    assert len(P) and np.all(np.diff(P) > 0), "P must be sorted and unique"
    if max_gap is None:
        return [(int(P[0]), int(P[-1]) + 1, 0, len(P))]
    cut = np.nonzero(np.diff(P) - 1 > max_gap)[0] + 1
    bounds = [0, *cut.tolist(), len(P)]
    return [(int(P[a]), int(P[b - 1]) + 1, a, b) for a, b in zip(bounds[:-1], bounds[1:])]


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
