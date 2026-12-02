"""K row-strip fetch and velocity whitening used by lagrangian/eval_design.py (lagr_common helpers), CPU.

* read_k_strip on tiny synthetic files in both production layouts -- AutInv flat ``mat`` (1-D, row-major)
  and the 2-D ``K_matrix`` chunked (Nt, Nt) -- against explicit indexing of the dense matrix with the
  sensor-major convention row = x*Nt + l, an observation window nt < Nt and an unsorted (greedy-order)
  design.  The test matrix is NOT symmetric, so a transposed read would be caught.
* pool_k_rows: the fork-pool assembly of the design block (the path eval_design runs), both layouts.
* whiten_velocity_rows: whitening K, B and the data by alpha^-1/2 on the velocity rows gives the posterior
  of the unwhitened noise blockdiag(I, alpha I) (QoI covariance reduction, MAP, log det).
"""
import os
import sys

import h5py
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "lagrangian"))
import lagr_common as lc  # noqa: E402

NS, NTF = 5, 6  # candidates, steps per block in the file


@pytest.fixture(scope="module")
def kfiles(tmp_path_factory):
    d = tmp_path_factory.mktemp("k")
    N = NS * NTF
    K = np.random.default_rng(1).standard_normal((N, N))  # deliberately non-symmetric
    flat, two = str(d / "K_flat.h5"), str(d / "K_2d.h5")
    with h5py.File(flat, "w") as h:
        h.create_dataset("mat", data=K.reshape(-1))
    with h5py.File(two, "w") as h:
        h.create_dataset("K_matrix", data=K, chunks=(NTF, NTF))
    return K, flat, two


def dense_strip(K, i, cols, nt):
    rows = i * NTF + np.arange(nt)
    cidx = np.concatenate([j * NTF + np.arange(nt) for j in cols])
    return K[np.ix_(rows, cidx)]


@pytest.mark.parametrize("two_d", (False, True))
@pytest.mark.parametrize("nt", (NTF, 4))
def test_read_k_strip_layouts(kfiles, two_d, nt):
    K, flat, two = kfiles
    cols = [3, 0, 4]  # greedy order, not sorted
    for i in (0, 2, 4):
        got = lc.read_k_strip(i, cols, nt, two if two_d else flat, two_d, NTF, NS)
        assert got.shape == (nt, len(cols) * nt)
        np.testing.assert_array_equal(got, dense_strip(K, i, cols, nt))


@pytest.mark.parametrize("two_d", (False, True))
def test_pool_assembly(kfiles, two_d):
    import functools
    K, flat, two = kfiles
    S = np.array([4, 1, 3])
    nt = 4
    reader = functools.partial(lc.read_k_strip, cols=S, nt=nt, path=two if two_d else flat, two_d=two_d,
                               nt_file=NTF, ns=NS)
    n = (len(S) + 2) * nt  # room for velocity rows as in eval_design
    out = np.full((n, n), np.nan, order="F")
    seen = []
    lc.pool_k_rows(out, S, nt, 2, reader, log=seen.append)
    idx = np.concatenate([j * NTF + np.arange(nt) for j in S])
    np.testing.assert_array_equal(out[:len(S) * nt, :len(S) * nt], K[np.ix_(idx, idx)])
    assert np.isnan(out[len(S) * nt:]).all() and np.isnan(out[:, len(S) * nt:]).all()
    assert seen == [len(S)]


@pytest.mark.parametrize("alpha", (0.0154, 1.0, 9.0))
def test_whitening_equals_unwhitened_noise(alpha):
    rng = np.random.default_rng(2)
    npr, nv, nq, s = 6, 4, 3, 30.0
    n = npr + nv
    F = rng.standard_normal((n, 12))
    Fq = rng.standard_normal((nq, 12))
    C, B, d0 = F @ F.T, F @ Fq.T, rng.standard_normal(n)
    noise = np.r_[np.ones(npr), np.full(nv, alpha)]
    # reference: noise covariance D / s (solver units, K = I + s C for D = I)
    Kref = np.diag(noise) + s * C
    red_ref = s * B.T @ np.linalg.solve(Kref, B)
    qmap_ref = s * B.T @ np.linalg.solve(Kref, d0)
    ld_ref = np.linalg.slogdet(Kref)[1] - nv * np.log(alpha)  # log det of the whitened Hessian
    K, Bw, d = C.copy(), B.copy(), {"noisy": d0.copy(), "clean": 2 * d0}
    lc.whiten_velocity_rows(K, Bw, d, npr, alpha)
    Kw = np.eye(n) + s * K
    np.testing.assert_allclose(s * Bw.T @ np.linalg.solve(Kw, Bw), red_ref, rtol=1e-10)
    np.testing.assert_allclose(s * Bw.T @ np.linalg.solve(Kw, d["noisy"]), qmap_ref, rtol=1e-10)
    np.testing.assert_allclose(s * Bw.T @ np.linalg.solve(Kw, d["clean"]), 2 * qmap_ref, rtol=1e-10)
    assert np.isclose(np.linalg.slogdet(Kw)[1], ld_ref, rtol=1e-12)
    np.testing.assert_array_equal(K[:npr, :npr], C[:npr, :npr])  # pressure block untouched
