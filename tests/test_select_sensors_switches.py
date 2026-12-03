"""select_sensors.py round-2 switches: AOED_SS_GOAL_F64's goal term against compute_goal_score in fp64 (CPU)."""
import os
import sys
import types

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
if "tqdm" not in sys.modules:
    try:
        import tqdm  # noqa: F401
    except ImportError:  # not installed in every environment; select_sensors only uses the progress bar
        sys.modules["tqdm"] = types.SimpleNamespace(tqdm=lambda *a, **k: None)
pytest.importorskip("mpi4py")
import select_sensors as ss  # noqa: E402
import qoi_ops  # noqa: E402


def _case(n=60, nq=7, s=30.0, seed=3):
    """One joint Gaussian: m ~ N(0, I), data F m + noise, QoI Fq m; K = I + s F F^T, B = F Fq^T, Gq = Fq Fq^T."""
    rng = np.random.default_rng(seed)
    F = rng.standard_normal((n, 40)) * np.sqrt(np.logspace(-3, 0, 40)) / np.sqrt(40)
    Fq = rng.standard_normal((nq, 40)) / np.sqrt(40)
    K = np.eye(n) + s * F @ F.T
    return K, F @ Fq.T, np.linalg.inv(s * Fq @ Fq.T), s


def test_goal_f64_matches_fp64_goal_score():
    K, H, A_inv, s = _case()
    n, nq = H.shape
    L32 = torch.linalg.cholesky(torch.as_tensor(K, dtype=torch.float32))
    H32 = torch.as_tensor(H, dtype=torch.float32)
    A64 = torch.as_tensor(A_inv)
    old = ss._GOAL_F64_COLS
    try:
        for cols in (3, 1024):  # several column chunks and one
            ss._GOAL_F64_COLS = cols
            v = float(ss.goal_score_f64(L32, H32.clone(), A64, s, n))
            ref = float(qoi_ops.compute_goal_score(L32.double(), H32.double().clone(), A64, torch.eye(nq, dtype=torch.float64),
                                                   s, torch.empty((n, nq), dtype=torch.float64),
                                                   torch.empty((nq, nq), dtype=torch.float64), n))
            assert np.isfinite(ref) and abs(v - ref) <= 1e-7 * abs(ref)  # result returned in the storage dtype (fp32)
    finally:
        ss._GOAL_F64_COLS = old


def test_switches_default_off():
    for name in ("AOED_SS_SYNC_PINNED_H", "AOED_SS_GOAL_F64", "AOED_SS_DUMP_SCORES"):
        if name in os.environ:
            pytest.skip(f"{name} set in the environment")
    assert not ss._SYNC_PINNED_H and not ss._GOAL_F64 and ss._DUMP_SCORES is None
