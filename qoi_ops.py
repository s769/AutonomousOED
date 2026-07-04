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
    temp_size = (k + 1) * Nt
    L_temp[:k_nt, :k_nt].copy_(L_S)
    L_temp[k_nt:temp_size, :k_nt].copy_(L_inv_K_Si.T)
    L_temp[k_nt:temp_size, k_nt:temp_size].copy_(L_block)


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


def evaluate_config(
    config,
    h5_k,
    B_np,
    A_inv_np,
    Nt,
    r_sq,
    device,
    dtype,
    build_k_fn,
    a_inv=None,
    identity_nq=None,
):
    """
    Evaluate both D-optimal and goal-oriented objectives for a sensor configuration.

    build_k_fn(h5_dset, Nt, S_indices, device, r_sq, dtype) -> K_S tensor

    a_inv and identity_nq may be pre-uploaded device tensors reused across calls;
    when omitted they are built from A_inv_np on each call.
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

    if L_S is None:
        return -np.inf, -np.inf, bad_sensor_idx

    reg_obj = 2 * torch.sum(torch.log(torch.diag(L_S))).item()

    if a_inv is None:
        a_inv = torch.from_numpy(A_inv_np).to(device=device, dtype=dtype)
    if identity_nq is None:
        identity_nq = torch.eye(a_inv.shape[0], device=device, dtype=dtype)

    H_S = get_h_submatrix(B_np, Nt, config, device, dtype)
    H_S.mul_(r_sq)

    Y = torch.linalg.solve_triangular(L_S, H_S, upper=False)
    del H_S, L_S

    M_core = torch.matmul(Y.T, Y)
    del Y

    M_inner = torch.addmm(identity_nq, a_inv, M_core, beta=1, alpha=-1)
    del M_core

    sign, logabsdet = torch.linalg.slogdet(M_inner)
    if sign <= 0 or logabsdet > 0:
        return -np.inf, -np.inf, None

    goal_obj = -(sign * logabsdet).item()
    return reg_obj, goal_obj, None


def goal_score_from_factor(L_S, B_np, config, Nt, r_sq, a_inv, identity_nq, device, dtype):
    """Evaluate the goal-oriented (QOI) objective for a fully-built config.

    L_S is the Cholesky factor of the (already-SPD) full K_S for `config`, as produced
    by the sequential random-config builder. a_inv and identity_nq are pre-uploaded
    device tensors. Returns the goal objective, or -inf on failure.
    """
    H_S = get_h_submatrix(B_np, Nt, config, device, dtype)
    H_S.mul_(r_sq)

    Y = torch.linalg.solve_triangular(L_S, H_S, upper=False)
    del H_S

    M_core = torch.matmul(Y.T, Y)
    del Y

    # For random, low-information configs det(M_inner) sits right at ~1, so
    # single-precision round-off can spuriously trip the guard below to -inf.
    # These matrices are only Nq x Nq, so evaluate the determinant in float64.
    M_inner = torch.addmm(
        identity_nq.double(), a_inv.double(), M_core.double(), beta=1, alpha=-1
    )
    del M_core

    sign, logabsdet = torch.linalg.slogdet(M_inner)
    if sign <= 0 or logabsdet > 0:
        return -np.inf
    return -(sign * logabsdet).item()


def goal_score_from_k(K_S, B_np, config, Nt, r_sq, a_inv, identity_nq, device, dtype):
    """Evaluate the goal-oriented (QOI) objective directly from K_S.

    Uses a direct linear solve instead of a Cholesky factor, which is more robust
    when K_S is only numerically SPD (e.g. uniform grid subsamples).
    """
    H_S = get_h_submatrix(B_np, Nt, config, device, dtype)
    H_S.mul_(r_sq)

    Y = torch.linalg.solve(K_S, H_S)
    del H_S

    M_core = torch.matmul(Y.T, Y)
    del Y

    M_inner = torch.addmm(
        identity_nq.double(), a_inv.double(), M_core.double(), beta=1, alpha=-1
    )
    del M_core

    sign, logabsdet = torch.linalg.slogdet(M_inner)
    if sign <= 0 or logabsdet > 0:
        return -np.inf
    return -(sign * logabsdet).item()


def allocate_qoi_candidate_buffers(max_size, nq_dim, dtype, device, num_buffers=2):
    """Pre-allocate double-buffered QOI workspace for pipelined candidate evaluation."""
    return {
        "L_temp": [
            torch.empty((max_size, max_size), dtype=dtype, device=device)
            for _ in range(num_buffers)
        ],
        "pinned_H": [
            torch.empty((max_size, nq_dim), dtype=dtype).pin_memory()
            for _ in range(num_buffers)
        ],
        "H_temp": [
            torch.empty((max_size, nq_dim), dtype=dtype, device=device)
            for _ in range(num_buffers)
        ],
        "X": [
            torch.empty((max_size, nq_dim), dtype=dtype, device=device)
            for _ in range(num_buffers)
        ],
        "M_core": [
            torch.empty((nq_dim, nq_dim), dtype=dtype, device=device)
            for _ in range(num_buffers)
        ],
    }


def make_synthetic_qoi_auxiliary(n_rows, nq_dim, dtype, device, seed=0):
    """Create in-memory B and A^{-1} for micro-benchmarks without HDF5."""
    rng = np.random.RandomState(seed)
    b_np = rng.randn(n_rows, nq_dim).astype(
        np.float64 if dtype == torch.float64 else np.float32
    )
    a = rng.randn(nq_dim, nq_dim).astype(b_np.dtype)
    a = a @ a.T + nq_dim * np.eye(nq_dim, dtype=b_np.dtype)
    a_inv_np = np.linalg.inv(a).astype(b_np.dtype)
    a_inv = torch.from_numpy(a_inv_np).to(device=device, dtype=dtype)
    identity_nq = torch.eye(nq_dim, device=device, dtype=dtype)
    return b_np, a_inv, identity_nq


def score_goal_from_schur_buffers(
    buf_idx,
    qoi_bufs,
    L_S,
    l_inv_k_si,
    l_block,
    b_np,
    s_indices,
    candidate_idx,
    a_inv,
    identity_nq,
    r_sq,
    k,
    nt,
):
    """Evaluate goal score after a Schur complement Cholesky update."""
    temp_size = (k + 1) * nt
    fill_h_submatrix_pinned(
        b_np, nt, s_indices, candidate_idx, qoi_bufs["pinned_H"][buf_idx].numpy()
    )
    assemble_candidate_cholesky(
        qoi_bufs["L_temp"][buf_idx],
        L_S,
        l_inv_k_si,
        l_block,
        k,
        nt,
    )
    qoi_bufs["H_temp"][buf_idx][:temp_size, :].copy_(
        qoi_bufs["pinned_H"][buf_idx][:temp_size, :], non_blocking=True
    )
    return compute_goal_score(
        qoi_bufs["L_temp"][buf_idx],
        qoi_bufs["H_temp"][buf_idx],
        a_inv,
        identity_nq,
        r_sq,
        qoi_bufs["X"][buf_idx],
        qoi_bufs["M_core"][buf_idx],
        temp_size,
    )
