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
import numpy as np
import h5py

RHO = 1025.0
GRAV = 9.80665e-6
FILES = "/pscratch/sd/s/skw/CDS_SHARED/mw-mesh-420s/files"
CFS = "/global/cfs/cdirs/m5080/cascadia/mw-mesh-420s/files"
OUT = FILES + "/lagr_oed"
IDX600 = "/global/homes/s/srvenkat/mesh_generation/casc_600_sensors_param_idx.txt"
IDX175 = "/global/homes/s/srvenkat/mesh_generation/casc_175_sensors_param_idx.txt"
POS175 = "/global/homes/s/srvenkat/mesh_generation/subsample_idx_175.csv"
COORDS600 = "/global/homes/s/srvenkat/mesh_generation/mw-mesh-300m-sens-12x50-latlon.csv"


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
