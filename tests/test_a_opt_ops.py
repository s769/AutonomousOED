"""Unit tests for A-optimality scoring (no MPI / HDF5)."""

import numpy as np
import torch

from a_opt_ops import compute_a_score, evaluate_a_config


def _spd(n, seed=0):
    rng = np.random.RandomState(seed)
    a = rng.randn(n, n).astype(np.float64)
    return (a @ a.T + n * np.eye(n)).astype(np.float32)


def test_compute_a_score_matches_dense_trace():
    nt, n_cols = 4, 3
    k = 2
    n = k * nt
    K = torch.from_numpy(_spd(n, seed=1))
    W = torch.from_numpy(np.random.RandomState(2).randn(n, n_cols).astype(np.float32))
    L = torch.linalg.cholesky(K.clone())
    X = torch.empty_like(W)
    score = compute_a_score(L, W.clone(), X, n)
    Kinv_W = torch.linalg.solve(K, W)
    f_a = float(torch.sum(W * Kinv_W).item())
    assert torch.isfinite(score)
    assert abs(float(score.item()) - f_a) < 1e-4


def test_evaluate_a_config_singleton_ordering():
    """Larger aligned W rows → larger f_A (maximize)."""
    nt = 2

    def build_k(h5, Nt, S, device, r_sq, dtype):
        n = len(S) * Nt
        return torch.eye(n, device=device, dtype=dtype) * 2.0

    W_np = np.zeros((6, 2), dtype=np.float32)  # Nd=3
    W_np[0:2, :] = [[1, 0], [0, 1]]
    W_np[2:4, :] = [[0.1, 0], [0, 0.1]]
    W_np[4:6, :] = [[5, 0], [0, 5]]

    u0, _ = evaluate_a_config(
        [0], None, W_np, nt, 1.0, torch.device("cpu"), torch.float32, build_k
    )
    u1, _ = evaluate_a_config(
        [1], None, W_np, nt, 1.0, torch.device("cpu"), torch.float32, build_k
    )
    u2, _ = evaluate_a_config(
        [2], None, W_np, nt, 1.0, torch.device("cpu"), torch.float32, build_k
    )
    # Larger W → larger tr → preferred under maximization
    assert u2 > u0 > u1


if __name__ == "__main__":
    test_compute_a_score_matches_dense_trace()
    test_evaluate_a_config_singleton_ordering()
    print("ok")
