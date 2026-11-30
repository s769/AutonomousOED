"""A-optimality operators shared across selection and analysis scripts.

Criteria (greedy **maximizes** these; they grow as sensors are added):

  Goal-oriented A:  f_A(S) = tr[ K_S^{-1} (G_S F_q^*) (F_q G_S^*) ]
                    with W_S = G_S F_q  (same B = G @ F_q layout as QoI)

  Regular A:        f_A(S) = tr[ K_S^{-1} G_S G_S^* ]
                    with W_S = G_S

K_S = I + r_sq * C_S already folds the noise/prior scaling; W is used as stored
(no extra r_sq on W), matching the formulae above.

Checkpoint column 2 stores f_A (positive, increasing). This is the data-space
trace form (information / variance-reduction energy), not a negated utility.
"""

from __future__ import annotations

import numpy as np
import torch

from qoi_ops import (
    assemble_candidate_cholesky,
    fill_h_submatrix_pinned,
    get_h_submatrix,
)


def compute_a_score(L_temp, W_temp, X, temp_size):
    """Evaluate f_A = tr[W^T K^{-1} W] for the candidate in L_temp, W_temp.

    Returns a scalar tensor on device, or -inf on failure.
    """
    W_view = W_temp[:temp_size, :]
    X_view = X[:temp_size, :]
    try:
        torch.cholesky_solve(W_view, L_temp[:temp_size, :temp_size], out=X_view)
        # tr(W^T X) = sum_ij W_ij X_ij
        trace = torch.sum(W_view * X_view)
        return trace.to(dtype=L_temp.dtype)
    except torch.linalg.LinAlgError:
        return torch.tensor(float("-inf"), device=L_temp.device, dtype=L_temp.dtype)


# Back-compat alias (previously returned -tr; now +tr).
compute_a_utility = compute_a_score


def evaluate_a_config(
    config,
    h5_k,
    W_np,
    Nt,
    r_sq,
    device,
    dtype,
    build_k_fn,
):
    """Full-rebuild A-opt score for a sensor config.

    build_k_fn(h5_dset, Nt, S_indices, device, r_sq, dtype) -> K_S tensor

    Returns (f_A, bad_sensor_idx_or_None). f_A is -inf on failure.
    """
    K_S = build_k_fn(h5_k, Nt, config, device, r_sq, dtype)
    try:
        torch.linalg.cholesky(K_S, out=K_S)
        L_S = K_S
    except torch.linalg.LinAlgError as e:
        import re

        bad = None
        match = re.search(r"leading minor of order (\d+)", str(e))
        if match:
            bad = (int(match.group(1)) - 1) // Nt
        del K_S
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return float("-inf"), bad

    W_S = get_h_submatrix(W_np, Nt, config, device, dtype)
    X = torch.empty_like(W_S)
    score = compute_a_score(L_S, W_S, X, W_S.shape[0])
    val = float(score.item()) if torch.is_tensor(score) else float(score)
    del W_S, X, L_S
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if not np.isfinite(val):
        return float("-inf"), None
    return val, None


def a_score_from_factor(L_S, W_np, config, Nt, device, dtype):
    """A-opt score from an existing Cholesky factor of K_S."""
    temp_size = len(config) * Nt
    W_temp = get_h_submatrix(W_np, Nt, config, device, dtype)
    X = torch.empty_like(W_temp)
    score = compute_a_score(L_S, W_temp, X, temp_size)
    val = float(score.item()) if torch.is_tensor(score) else float(score)
    return val if np.isfinite(val) else float("-inf")


def score_a_from_schur_buffers(
    buf_idx,
    row_bufs,
    L_S,
    l_inv_k_si,
    l_block,
    w_np,
    s_indices,
    candidate_idx,
    k,
    nt,
):
    """Evaluate A-opt score after a Schur complement Cholesky update."""
    temp_size = (k + 1) * nt
    fill_h_submatrix_pinned(
        w_np, nt, s_indices, candidate_idx, row_bufs["pinned_W"][buf_idx].numpy()
    )
    assemble_candidate_cholesky(
        row_bufs["L_temp"][buf_idx],
        L_S,
        l_inv_k_si,
        l_block,
        k,
        nt,
    )
    row_bufs["W_temp"][buf_idx][:temp_size, :].copy_(
        row_bufs["pinned_W"][buf_idx][:temp_size, :], non_blocking=True
    )
    return compute_a_score(
        row_bufs["L_temp"][buf_idx],
        row_bufs["W_temp"][buf_idx],
        row_bufs["X"][buf_idx],
        temp_size,
    )
