#!/usr/bin/env python
"""Cross-check the full prior columns at the 600 sensors (gamma_rstar_600_sensors.h5) against the
175-sensor file (gamma_rstar_175_sensors.h5, column c = sensor pos175[c]) and gamma2 = rstar^T rstar."""
import numpy as np, h5py
import lagr_common as lc

pos = np.loadtxt(lc.POS175, dtype=int)
with h5py.File(lc.OUT + "/gamma_rstar_600_sensors.h5", "r") as h6, h5py.File(lc.FILES + "/gamma_rstar_175_sensors.h5", "r") as h1:
    a, b = h6["mat"], h1["mat"]
    assert a.shape[0] == b.shape[0], (a.shape, b.shape)
    n = a.shape[0]
    err = np.zeros(175); nrm = np.zeros(175); g2 = np.zeros((600, 600))
    step = 200000
    for r0 in range(0, n, step):
        A = a[r0:r0 + step, :]
        B = b[r0:r0 + step, :]
        err = np.maximum(err, np.abs(A[:, pos] - B).max(axis=0))
        nrm = np.maximum(nrm, np.abs(B).max(axis=0))
        g2 += A.T @ A
z = np.load(lc.OUT + "/gamma2_red_600_sensors.npz")["gamma2"]
gr = lc.load_gamma_red()
idx = np.loadtxt(lc.IDX600, dtype=np.int64)
print(f"rstar600 vs rstar175: max abs err {err.max():.3e}, max rel (per column, vs max|col|) {(err / nrm).max():.3e}")
print(f"gamma2 file vs recomputed: {np.abs(z - g2).max() / np.abs(g2).max():.3e}; asymmetry {np.abs(z - z.T).max() / np.abs(z).max():.3e}")
with h5py.File(lc.OUT + "/gamma_rstar_600_sensors.h5", "r") as h6:
    red = np.stack([h6["mat"][i, :] for i in idx])  # Gamma at the sensor nodes, should equal gamma_red
print(f"rstar at sensor nodes vs gamma_red_600: {np.abs(red - gr).max() / np.abs(gr).max():.3e}")
