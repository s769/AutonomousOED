"""Goal-oriented (QOI) OED operators shared across selection and analysis scripts."""

import numpy as np
import torch


def get_h_submatrix(B_np, Nt, S_indices, device, dtype, out_tensor=None):
    """Extract H_S rows from the pre-loaded B matrix (G @ F_q)."""
    s_indices_np = np.array(S_indices, dtype=np.int64)
    start_indices = s_indices_np * Nt
    row_indices = start_indices[:, np.newaxis] + np.arange(Nt)
    row_indices = row_indices.flatten()
    h_submatrix_np = B_np[row_indices, :]

    if out_tensor is None:
        return torch.from_numpy(h_submatrix_np).to(device=device, dtype=dtype)
    out_tensor.copy_(torch.from_numpy(h_submatrix_np))
    return out_tensor


def fill_h_submatrix_pinned(B_np, Nt, S_indices, candidate_idx, dest_view):
    """CPU-side H_S extraction for S ∪ {candidate} into a pinned (k+1)*Nt × Nq buffer."""
    s_indices_np = np.array(S_indices + [candidate_idx], dtype=np.int64)
    start_indices = s_indices_np * Nt
    row_indices = (start_indices[:, np.newaxis] + np.arange(Nt)).flatten()
    n_rows = len(s_indices_np) * Nt
    dest_view[:n_rows, :] = B_np[row_indices, :]


def assemble_candidate_cholesky(L_temp, L_S, L_inv_K_Si, L_block, k, Nt):
    """Assemble L for S ∪ {candidate} from maintained L_S and Schur-update pieces."""
    if k == 0:
        L_temp[:Nt, :Nt].copy_(L_block)
        return
    k_nt = k * Nt
    L_temp[:k_nt, :k_nt].copy_(L_S)
    L_temp[k_nt:, :k_nt].copy_(L_inv_K_Si.T)
    L_temp[k_nt:, k_nt:].copy_(L_block)


def compute_goal_score(
    L_temp,
    H_temp,
    A_inv,
    identity_nq,
    r_sq,
    X,
    M_core,
    temp_size,
):
    """
    Evaluate -log|M_inner| for candidate set encoded in L_temp and H_temp.

    Returns a scalar tensor on device, or -inf on failure.
    """
    H_view = H_temp[:temp_size, :]
    X_view = X[:temp_size, :]

    try:
        H_view.mul_(r_sq)
        torch.cholesky_solve(H_view, L_temp[:temp_size, :temp_size], out=X_view)
        torch.matmul(H_view.T, X_view, out=M_core)
        M_inner = torch.addmm(identity_nq, A_inv, M_core, beta=1, alpha=-1)
        sign, logabsdet = torch.linalg.slogdet(M_inner)
        if sign <= 0 or logabsdet > 0:
            return torch.tensor(float("-inf"), device=L_temp.device, dtype=L_temp.dtype)
        return -(sign * logabsdet)
    except torch.linalg.LinAlgError:
        return torch.tensor(float("-inf"), device=L_temp.device, dtype=L_temp.dtype)


def evaluate_config(config, h5_k, B_np, A_inv_np, Nt, r_sq, device, dtype, build_k_fn):
    """
    Evaluate both D-optimal and goal-oriented objectives for a sensor configuration.

    build_k_fn(h5_dset, Nt, S_indices, device, r_sq, dtype) -> K_S tensor
    """
    K_S = build_k_fn(h5_k, Nt, config, device, r_sq, dtype)

    max_diag = torch.max(torch.abs(K_S.diagonal())).item()
    if max_diag == 0:
        max_diag = 1.0

    L_S = None
    bad_sensor_idx = -1

    for jitter_factor in [0.0]:
        try:
            if jitter_factor > 0:
                K_S_temp = K_S.clone()
                K_S_temp.diagonal().add_(jitter_factor * max_diag)
                L_S = torch.linalg.cholesky(K_S_temp)
                del K_S_temp
            else:
                L_S = torch.linalg.cholesky(K_S)
            break
        except torch.linalg.LinAlgError as e:
            import re

            error_msg = str(e)
            match = re.search(r"leading minor of order (\d+)", error_msg)
            if match:
                minor_order = int(match.group(1))
                bad_sensor_idx = (minor_order - 1) // Nt
            continue

    del K_S
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if L_S is None:
        return -np.inf, -np.inf, bad_sensor_idx

    reg_obj = 2 * torch.sum(torch.log(torch.diag(L_S))).item()

    H_S = get_h_submatrix(B_np, Nt, config, device, dtype)
    H_S.mul_(r_sq)

    Y = torch.linalg.solve_triangular(L_S, H_S, upper=False)
    del H_S
    if device.type == "cuda":
        torch.cuda.empty_cache()

    M_core = torch.matmul(Y.T, Y)
    del Y, L_S
    if device.type == "cuda":
        torch.cuda.empty_cache()

    identity_nq = torch.eye(A_inv_np.shape[0], device=device, dtype=dtype)
    A_inv = torch.from_numpy(A_inv_np).to(device=device, dtype=dtype)
    M_inner = torch.addmm(identity_nq, A_inv, M_core, beta=1, alpha=-1)

    del identity_nq, A_inv, M_core
    if device.type == "cuda":
        torch.cuda.empty_cache()

    sign, logabsdet = torch.linalg.slogdet(M_inner)
    if sign <= 0 or logabsdet > 0:
        del M_inner
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return -np.inf, -np.inf, None

    goal_obj = -(sign * logabsdet).item()
    del M_inner
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return reg_obj, goal_obj, None
