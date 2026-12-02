"""Shared helpers for Lagrangian-pressure / velocity-channel OED utilities.

Conventions (all verified numerically against existing Cascadia files, 2026-11-29)
----------------------------------------------------------------------------------
* Index layout is sensor-major: global row = sensor * Nt + t.
* AutInv "flat" matrices: dataset ``mat`` 1-D of length N*N (symmetric), attrs
  ``n_obs, obs_steps, reindex, factorized, prior_scale, noise_added``.
* OED "2d" matrices: dataset ``K_matrix`` (N, N) chunked (Nt, Nt); ``B`` (N, Nq).
* Stored matrices are noise-free covariances C; solvers use K = I + s*C with
  s = prior scale = r_sq (identity noise for every channel).
* Lagrangian pressure:  d_lag(i,t) = d_eul(i,t) - rho*g*dt * sum_{tau<=t} m(x_i,tau).
* a_tensor[i,j,lag] = cov(pressure_i(t'+lag), velocity_j(t')), zero for lag<0
  (velocity channel j = parameter time series at sensor j's mesh index).
  a_lag = a_eul - rho*g*dt * Gamma_red[i,j]  (constant in lag).
* aq[q,j,lag] = cov(qoi_q(t'+lag), velocity_j(t')), zero for lag<0.
* Prior is white in time: cov(velocity_j(t), velocity_j'(t')) = Gamma_red[j,j'] * delta_tt'.
"""
import multiprocessing as mp
import os as _os
import sys as _sys

_sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import aoed_paths  # noqa: E402  (data locations; AOED_DATA_ROOT redirects them)

import numpy as np
import h5py

RHO = 1025.0
GRAV = 9.80665e-6
FILES = aoed_paths.FILES
CFS = aoed_paths.CFS
OUT = aoed_paths.OUT
MESH = aoed_paths.MESH
IDX600 = aoed_paths.MESH + "/casc_600_sensors_param_idx.txt"
IDX175 = aoed_paths.MESH + "/casc_175_sensors_param_idx.txt"
POS175 = aoed_paths.MESH + "/subsample_idx_175.csv"
COORDS600 = aoed_paths.MESH + "/mw-mesh-300m-sens-12x50-latlon.csv"


def rho_g(deltat=1.0):
    return RHO * GRAV * deltat


def read_vec(path):
    with h5py.File(path, "r") as h:
        return h["vec"][:]


def toeplitz_lower(a, nt_row=None, nt_col=None):
    """Block T[t, t'] = a[t - t'] for t >= t', else 0. a: (..., Nt)."""
    nt = a.shape[-1]
    nr = nt if nt_row is None else nt_row
    nc = nt if nt_col is None else nt_col
    t = np.arange(nr)[:, None]
    tp = np.arange(nc)[None, :]
    lag = t - tp
    out = np.where(lag >= 0, a[..., np.clip(lag, 0, nt - 1)], 0.0)
    return out


def pv_block_matrix(a, rows, cols, nt_obs=None):
    """C_pv for pressure sensors `rows` (first a-index) and velocity channels
    `cols` (second a-index): shape (len(rows)*nt, len(cols)*nt), sensor-major."""
    nt = a.shape[-1] if nt_obs is None else nt_obs
    out = np.empty((len(rows) * nt, len(cols) * nt))
    for c, j in enumerate(cols):
        blk = toeplitz_lower(a[rows, j, :], nt, nt)  # (nrows, nt, nt)
        out[:, c * nt:(c + 1) * nt] = blk.reshape(len(rows) * nt, nt)
    return out


def qv_block_matrix(aq, cols, nt_obs=None):
    """B_v = cov(velocity_j(t'), qoi_q(s)): shape (len(cols)*nt_obs, nq*Ntq).
    Entry [(j,t'),(q,s)] = aq[q,j,s-t'] for s >= t'."""
    nq, _, ntq = aq.shape
    nt = ntq if nt_obs is None else nt_obs
    out = np.empty((len(cols) * nt, nq * ntq))
    for c, j in enumerate(cols):
        blk = toeplitz_lower(aq[:, j, :], ntq, nt)  # (nq, s, t')
        out[c * nt:(c + 1) * nt, :] = blk.transpose(2, 0, 1).reshape(nt, nq * ntq)
    return out


def lagrangian_b_correction(aq, sensors, nt_obs=None, deltat=1.0):
    """Correction such that B_lag = B_eul - corr, for pressure sensors `sensors`
    (second aq-index). corr[(i,t),(q,s)] = rho*g*dt * sum_{tau<=min(t,s)} aq[q,i,s-tau]."""
    nq, _, ntq = aq.shape
    nt = ntq if nt_obs is None else nt_obs
    cs = np.cumsum(aq[:, sensors, :], axis=-1)  # (nq, ns, ntq)
    cs_ext = np.concatenate([np.zeros(cs.shape[:-1] + (1,)), cs], axis=-1)  # index k+1 -> cs[k]
    t = np.arange(nt)[:, None]
    s = np.arange(ntq)[None, :]
    lo = np.clip(s - t - 1, -1, ntq - 1) + 1  # index into cs_ext of cs[s-t-1] (0 if negative)
    out = np.empty((len(sensors) * nt, nq * ntq))
    for q in range(nq):
        m = cs[q][:, None, :] - cs_ext[q][:, lo]  # (ns, nt, ntq): cs[s] - cs[s-t-1]
        out[:, q * ntq:(q + 1) * ntq] = m.reshape(len(sensors) * nt, ntq)
    return rho_g(deltat) * out


def read_flat_sym(path, order="F", dset="mat"):
    """Read an AutInv flat symmetric matrix into an (N, N) array (F-ordered by default)."""
    with h5py.File(path, "r") as h:
        d = h[dset]
        n = int(round(np.sqrt(d.shape[0])))
        assert n * n == d.shape[0]
        out = np.empty((n, n), order=order)
        step = max(1, (1 << 31) // (8 * n))  # ~2 GiB reads
        for j0 in range(0, n, step):
            j1 = min(n, j0 + step)
            blk = d[j0 * n:j1 * n].reshape(j1 - j0, n)
            out[:, j0:j1] = blk.T  # symmetric: row j == column j
        attrs = dict(d.attrs)
    return out, attrs


def read_2d_blocks(path, sensors, nt_file, nt_use=None, dset="K_matrix", order="F"):
    """Read the sub-matrix for `sensors` from a 2-D chunked K, optionally keeping
    only the leading nt_use steps of each block."""
    nt = nt_file if nt_use is None else nt_use
    k = len(sensors)
    out = np.empty((k * nt, k * nt), order=order)
    with h5py.File(path, "r") as h:
        d = h[dset]
        for a, i in enumerate(sensors):
            row = d[i * nt_file:i * nt_file + nt, :]  # (nt, N)
            for b, j in enumerate(sensors):
                out[a * nt:(a + 1) * nt, b * nt:(b + 1) * nt] = row[:, j * nt_file:j * nt_file + nt]
    return out


# ---------------------------------------------------------------------------------------------
# Paired velocity channels (one velocity channel at every pressure sensor) and standard
# A-optimality (control-point quadrature of the parameter-space trace).
#   gamma_red_600_sensors.npz : gamma[i, j]  = Gamma at the 600 sensor nodes
#   control_600_sensors.npz   : c_tensor[i, k, lag] = cov(pressure_i(t'+lag), m(x_k, t')),
#                               gamma_sc[i, k] = Gamma(sensor_i, x_k), gamma_cc_diag[k] = Gamma(x_k, x_k)
# Control "QoI" theta_(k,tau) = m(x_k, tau) for control nodes x_k (area-uniform sample) and
# parameter times tau in range(0, nt_obs, stride).  W[(row), (k, tau)] = cov(row, theta)/s.
# ---------------------------------------------------------------------------------------------
def load_gamma_red():
    return np.load(OUT + "/gamma_red_600_sensors.npz")["gamma"]


def load_control(n_control=None):
    z = np.load(OUT + "/control_600_sensors.npz")
    k = slice(None, n_control)
    return {"c": z["c_tensor"][:, k, :], "gsc": z["gamma_sc"][:, k], "gcc": z["gamma_cc_diag"][k]}


def control_taus(nt_obs, stride):
    return np.arange(0, nt_obs, stride)


def w_pressure_rows(c_i, nt_obs, taus):
    """Rows of W for one pressure sensor: (nt_obs, nc*len(taus)); entry [s, (k, tau)] = c_i[k, s - tau]
    for s >= tau, else 0.  c_i: (nc, Nt) (already Lagrangian-corrected if needed)."""
    lag = np.arange(nt_obs)[:, None] - taus[None, :]
    vals = np.where(lag >= 0, c_i[:, np.clip(lag, 0, c_i.shape[-1] - 1)], 0.0)  # (nc, nt_obs, ntau)
    return vals.transpose(1, 0, 2).reshape(nt_obs, -1)


def w_velocity_rows(gsc_i, nt_obs, taus):
    """Rows of W for one velocity channel: entry [t, (k, tau)] = gsc_i[k] * (t == tau)."""
    out = np.zeros((nt_obs, gsc_i.size, taus.size))
    out[taus, :, np.arange(taus.size)] = gsc_i[None, :]
    return out.reshape(nt_obs, -1)


def control_prior_trace(gcc, stride, nt_param=420):
    """sum of prior variances over the control quadrature (all parameter times, incl. tau >= nt_obs)."""
    return float(gcc.sum()) * len(np.arange(0, nt_param, stride))


def paired_row_block(cpp, a_x, gamma, i, nt):
    """Row block of the paired covariance for sensor i: (2nt, NS, 2nt), sensor block = [pressure; velocity].
    cpp: (nt, NS, nt) pressure-pressure rows; a_x[i, j, lag] = cov(pressure_i(t'+lag), velocity_j(t'));
    gamma[i, j] = cov(velocity_i(t), velocity_j(t))."""
    ns = cpp.shape[1]
    out = np.empty((2 * nt, ns, 2 * nt), dtype=cpp.dtype)
    out[:nt, :, :nt] = cpp
    out[:nt, :, nt:] = toeplitz_lower(a_x[i, :, :], nt, nt).transpose(1, 0, 2)   # [t, j, t'] = a[i,j,t-t']
    out[nt:, :, :nt] = toeplitz_lower(a_x[:, i, :], nt, nt).transpose(2, 0, 1)   # [t, j, s]  = a[j,i,s-t]
    out[nt:, :, nt:] = gamma[i][None, :, None] * np.eye(nt, dtype=cpp.dtype)[:, None, :]
    return out


# ---------------------------------------------------------------------------------------------
# eval_design.py helpers (K row strips through a process pool; velocity-row whitening)
# ---------------------------------------------------------------------------------------------
def read_k_strip(i, cols, nt, path, two_d, nt_file=420, ns=600):
    """Row strip of sensor i restricted to the sensors `cols` (in the given order) and the leading nt
    steps of every block: shape (nt, len(cols)*nt), sensor-major (column a*nt + l = sensor cols[a], step l).
    two_d: 2-D ``K_matrix`` chunked (nt_file, nt_file) -- only the design's column blocks are read;
    else AutInv flat ``mat`` (rows contiguous, the whole strip is read and the columns picked in memory).
    Workers return only these columns: returning the full 600-sensor strip (850 MB at nt = 420) sent
    3.4x the data through the pool pipe and, for the 2-D file, read 3.4x the chunks from Lustre.
    On a GPU node (32 cores, 224 GiB cgroup cap that also counts page cache) the old full-strip
    read of the 2-D file took ~700 s per 175-sensor design; this one takes ~120 s."""
    N = ns * nt_file
    if two_d:
        out = np.empty((nt, len(cols) * nt))
        with h5py.File(path, "r") as h:
            d = h["K_matrix"]
            for a, j in enumerate(cols):
                out[:, a * nt:(a + 1) * nt] = d[i * nt_file:i * nt_file + nt, j * nt_file:j * nt_file + nt]
        return out
    with h5py.File(path, "r") as h:
        blk = h["mat"][(i * nt_file) * N:(i * nt_file + nt) * N]
    return np.ascontiguousarray(blk.reshape(nt, ns, nt_file)[:, cols, :nt]).reshape(nt, len(cols) * nt)


def pool_k_rows(K, S, nt, workers, reader, log=None):
    """Fill K[:len(S)*nt, :len(S)*nt] row strip by row strip; reader(i) -> (nt, len(S)*nt) for sensor i,
    run in a fork pool, results placed in the order of S."""
    k = len(S)
    with mp.get_context("fork").Pool(workers) as pool:
        for a, blk in enumerate(pool.imap(reader, list(map(int, S)), chunksize=1)):
            K[a * nt:(a + 1) * nt, :k * nt] = blk
            if log is not None and ((a + 1) % 25 == 0 or a + 1 == k):
                log(a + 1)


def whiten_velocity_rows(K, B, d, r0, alpha):
    """Noise blockdiag(I, alpha I) -> I, in place: rows/columns r0: of K (noise-free covariance), rows r0: of
    B and of every data vector in the dict d are scaled by alpha^-1/2 (no-op for alpha == 1)."""
    if alpha != 1.0:
        w = alpha ** -0.5
        K[r0:, :] *= w
        K[:, r0:] *= w
        B[r0:] *= w
        for key in d:
            d[key][r0:] *= w
