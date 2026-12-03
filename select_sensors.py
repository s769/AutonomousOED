import os

# Must be set before the first CUDA allocation. cuda_device repeats this for
# the other GPU entry points; an existing user value is left alone.
if not os.environ.get("PYTORCH_CUDA_ALLOC_CONF") and not os.environ.get(
    "PYTORCH_ALLOC_CONF"
):
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = (
        "garbage_collection_threshold:0.5,expandable_segments:True"
    )

import h5py
import torch
import numpy as np
from mpi4py import MPI
from tqdm import tqdm
import argparse
import json
import math
import time

from cuda_device import resolve_local_rank, resolve_torch_device
from h5_batch_io import build_si_read_plan, load_ii_block, load_si_column_blocks
from pipelined_loader import PipelinedLoader
from a_opt_ops import compute_a_utility, evaluate_a_config
from qoi_ops import (
    assemble_candidate_cholesky,
    compute_goal_score,
    evaluate_config,
    fill_h_submatrix_pinned,
)


def _write_demo_progress(checkpoint_file, k, budget, phase, order=None):
    """Sidecar JSON so the demo UI is not stuck behind srun stdout buffering."""
    if not checkpoint_file:
        return
    path = checkpoint_file + ".progress.json"
    tmp = path + ".tmp"
    payload = {"k": int(k), "budget": int(budget), "phase": phase}
    if order is not None:
        payload["order"] = [int(x) for x in order]
    with open(tmp, "w") as f:
        json.dump(payload, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# solve_triangular copies a non-contiguous view of L_S. That copy grows with
# the sensor count, so keep each triangular solve at this size.
_SOLVE_BLOCK = 8192

# Diagnostic / repair switches (round 2, frontier/tools/fp32_goal_bias.py); all default off = unchanged behaviour.
#   AOED_SS_SYNC_PINNED_H=1  before the host refills the single pinned H buffer for the next candidate, wait until
#                            the previous candidate's non-blocking H2D copy from it has run (that copy is queued on
#                            the candidate's stream and the loop does not otherwise wait for it)
#   AOED_SS_GOAL_F64=1       goal D (qoi): -log|I - A_inv M|, M = (s H)^T K^-1 (s H),
#                            in fp64 arithmetic on the fp32-stored factor and H (column chunks; no fp64 copy of L)
#                            (M symmetrised; compute_goal_score uses H^T X as it comes); A_inv used in fp64 as read
#   AOED_SS_DUMP_SCORES=DIR  write every rank's candidate scores of every step to DIR/step<k>_r<rank>.npz
_SYNC_PINNED_H = os.environ.get("AOED_SS_SYNC_PINNED_H", "0") == "1"
_GOAL_F64 = os.environ.get("AOED_SS_GOAL_F64", "0") == "1"
_DUMP_SCORES = os.environ.get("AOED_SS_DUMP_SCORES") or None
_GOAL_F64_COLS = 1024


def _dump_scores(step, rank, cands, scores):
    os.makedirs(_DUMP_SCORES, exist_ok=True)
    path = os.path.join(_DUMP_SCORES, f"step{step}_r{rank}.npz")
    np.savez(path + ".tmp.npz", cand=cands.detach().cpu().numpy().astype(np.int64),
             score=scores.detach().double().cpu().numpy())
    os.replace(path + ".tmp.npz", path)


def goal_score_f64(L_temp, H_temp, A_inv_f64, r_sq, temp_size):
    """compute_goal_score with the solve and the accumulation in fp64 arithmetic (AOED_SS_GOAL_F64): the
    factor and H stay in their (fp32) storage.  Column chunk by column chunk of H: X_c = K^-1 (s H_c) by the two
    triangular solves of select_velocity (fp64 arithmetic, panels of L cast on the fly), then
    M[:, c] = (s H)^T X_c accumulated in fp64 over row panels of H.  Extra GPU memory: one fp64 chunk of X and
    one fp64 panel of L or H (~2 GB at 420 s, k = 175).  Same rejection rules as compute_goal_score."""
    from select_velocity import solve_lower_, solve_lower_t_

    f64 = torch.float64
    L = L_temp[:temp_size, :temp_size]
    H = H_temp[:temp_size, :]
    nq = H.shape[1]
    M = torch.zeros((nq, nq), dtype=f64, device=H.device)
    for j0 in range(0, nq, _GOAL_F64_COLS):
        j1 = min(nq, j0 + _GOAL_F64_COLS)
        X = H[:, j0:j1].to(f64).mul_(r_sq)
        solve_lower_t_(L, solve_lower_(L, X, cols=False))
        for r0 in range(0, temp_size, _SOLVE_BLOCK):
            r1 = min(temp_size, r0 + _SOLVE_BLOCK)
            M[:, j0:j1].addmm_(H[r0:r1].to(f64).mul_(r_sq).T, X[r0:r1])
        del X
    M = 0.5 * (M + M.T)
    M_inner = torch.eye(nq, dtype=f64, device=H.device) - A_inv_f64 @ M
    sign, logabsdet = torch.linalg.slogdet(M_inner)
    if sign <= 0 or logabsdet > 1e-6:
        return torch.tensor(float("-inf"), device=H.device, dtype=L_temp.dtype)
    return -(sign * logabsdet).to(dtype=L_temp.dtype)


def apply_lower_solve(factor, rhs, panel_storage):
    """Solve L Y = rhs in place, one panel at a time.

    ``panel_storage`` is a 1-D buffer private to the caller stream.
    """
    n = rhs.shape[0]
    if n == 0:
        return

    start = 0
    while start < n:
        stop = min(start + _SOLVE_BLOCK, n)
        col = 0
        while col < start:
            col1 = min(col + _SOLVE_BLOCK, start)
            rhs[start:stop].addmm_(
                factor[start:stop, col:col1],
                rhs[col:col1],
                beta=1.0,
                alpha=-1.0,
            )
            col = col1

        b = stop - start
        panel = torch.as_strided(panel_storage, (b, b), (1, b))
        panel.copy_(factor[start:stop, start:stop])
        block = rhs[start:stop]
        torch.linalg.solve_triangular(panel, block, upper=False, out=block)
        start = stop


# Absolute (checkpoint) objectives vs Schur-marginal D-opt.
_ABS_OBJECTIVES = frozenset({"qoi", "aqoi", "aoptimal"})
# Need a tall sensor-row matrix W (B=GFq or G) + growing L factor scratch.
_ROW_FACTOR_OBJECTIVES = frozenset({"qoi", "aqoi", "aoptimal"})


def _is_abs_objective(objective: str) -> bool:
    return objective in _ABS_OBJECTIVES


def _needs_row_factor(objective: str) -> bool:
    return objective in _ROW_FACTOR_OBJECTIVES


def _objective_label(objective: str) -> str:
    return {
        "doptimal": "D-Optimal",
        "qoi": "QOI Goal-Oriented (D)",
        "aqoi": "A-Optimal Goal-Oriented",
        "aoptimal": "A-Optimal (regular)",
    }.get(objective, objective)


def _merge_top_m(scores, cands, m):
    """Return up to m (score, cand) pairs sorted by score descending (finite only)."""
    pairs = [
        (float(s), int(c))
        for s, c in zip(scores, cands)
        if np.isfinite(s) and int(c) >= 0
    ]
    pairs.sort(key=lambda x: x[0], reverse=True)
    # Deduplicate candidate indices (keep best score).
    seen = set()
    out = []
    for s, c in pairs:
        if c in seen:
            continue
        seen.add(c)
        out.append((s, c))
        if len(out) >= m:
            break
    return out


def _should_rebuild_tiebreak(
    top_pairs,
    rel_gap_tau,
    gain_factor,
    recent_marginals,
    k,
    max_k,
    prev_obj=0.0,
    scores_are_absolute=True,
    rel_gap_min=0.0,
):
    """True if top-2 warrant a full rebuild.

    Relative gap is (s1-s2)/|best_marginal| (marginal = s1-prev_obj for absolute
    QoI scores). Rebuild when rel is in [rel_gap_min, rel_gap_tau):

    - below rel_gap_min: near-indifferent (either pick ≈ same f); skip
    - in band: Schur error can flip a meaningful ranking (e.g. ~3% at step 14)
    - at/above rel_gap_tau: clear update winner; trust scan
    """
    if len(top_pairs) < 2 or (max_k is not None and k >= max_k):
        return False, 0.0, 0.0
    s1, _ = top_pairs[0]
    s2, _ = top_pairs[1]
    gap = abs(s1 - s2)
    if scores_are_absolute:
        marg1 = s1 - float(prev_obj)
    else:
        marg1 = s1
    rel = gap / max(abs(marg1), 1.0)
    if rel_gap_tau > 0 and rel_gap_min <= rel < rel_gap_tau:
        return True, gap, rel
    if recent_marginals and gain_factor > 0:
        med = float(np.median(recent_marginals))
        if med > 0:
            gain_rel = gap / med
            if rel_gap_min <= gain_rel < gain_factor:
                return True, gap, rel
    return False, gap, rel


def _free_qoi_row_bufs(
    L_temp_bufs,
    H_temp_bufs,
    X_bufs,
    pinned_H,
    n_qoi_bufs,
    device,
    free_L_temp=True,
):
    if n_qoi_bufs <= 0:
        return
    for b in range(n_qoi_bufs):
        if free_L_temp:
            L_temp_bufs[b] = None
        H_temp_bufs[b] = None
        X_bufs[b] = None
        pinned_H[b] = None
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _expand_L_factor(L_S_global, need, device, dtype, rank=0):
    """Grow square factor workspace to need×need; returns new tensor.

    Uses CPU staging if a direct GPU realloc OOMs (peak would be ~2×).
    """
    cur = 0 if L_S_global is None else int(L_S_global.shape[0])
    if cur >= need:
        return L_S_global

    new_L = None
    try:
        new_L = torch.zeros((need, need), device=device, dtype=dtype)
        if cur > 0:
            new_L[:cur, :cur] = L_S_global
        del L_S_global
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return new_L
    except torch.cuda.OutOfMemoryError:
        if rank == 0:
            print(f"  L expand OOM to {need}; staging via CPU")
        old_cpu = None if L_S_global is None else L_S_global.detach().cpu()
        del L_S_global
        if new_L is not None:
            del new_L
        if device.type == "cuda":
            torch.cuda.empty_cache()
        new_L = torch.zeros((need, need), device=device, dtype=dtype)
        if old_cpu is not None:
            new_L[:cur, :cur].copy_(old_cpu)
            del old_cpu
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return new_L


def _rebuild_L_S_from_h5(
    h5_dset,
    Nt,
    S_indices,
    device,
    r_sq,
    dtype,
    grow_L=None,
    L_S_global=None,
):
    """Replace L_S by a fresh Cholesky of K_S loaded from HDF5.

    Returns (L_S_global, L_S). Caller must drop references to the old L_S
    before calling so peak GPU memory stays ~1× n² (reuses Cholesky buffer).
    """
    del grow_L, L_S_global  # API compat; caller frees the old factor.
    current_k_size = len(S_indices) * Nt
    if current_k_size == 0:
        empty = torch.zeros((0, 0), device=device, dtype=dtype)
        return empty, empty

    if device.type == "cuda":
        torch.cuda.empty_cache()

    K_S = build_k_submatrix_from_h5(
        h5_dset, Nt, S_indices, device, r_sq, dtype
    )
    torch.linalg.cholesky(K_S, out=K_S)
    # K_S now holds L; reuse storage (no second n×n alloc).
    return K_S, K_S


def _rebuild_L_S_by_replay(
    h5_dset,
    Nt,
    S_indices,
    device,
    r_sq,
    dtype,
    torch_h5_dtype,
):
    """Rebuild L_S by replaying Schur updates over S (no full K_S).

    Same peak memory as the live grow path. Used if full-matrix rebuild OOMs.
    """
    if not S_indices:
        empty = torch.zeros((0, 0), device=device, dtype=dtype)
        return empty, empty

    L_S_global = None
    panel_storage = torch.empty(
        (_SOLVE_BLOCK * _SOLVE_BLOCK,), dtype=dtype, device=device
    )
    for k, sens in enumerate(S_indices):
        col_start = sens * Nt
        col_end = col_start + Nt
        pinned_ii = torch.empty((Nt, Nt), dtype=torch_h5_dtype).pin_memory()
        load_ii_block(h5_dset, col_start, col_end, pinned_ii.numpy())
        K_ii = torch.empty((Nt, Nt), dtype=dtype, device=device)
        K_ii.copy_(pinned_ii, non_blocking=device.type == "cuda")
        K_ii.mul_(r_sq).diagonal().add_(1.0)

        if k == 0:
            torch.linalg.cholesky(K_ii, out=K_ii)
            L_S_global = K_ii
            continue

        update_plan, update_slab_np = make_si_read_context(
            S_indices[:k], Nt, torch_h5_dtype
        )
        pinned_col = torch.empty((k * Nt, Nt), dtype=torch_h5_dtype).pin_memory()
        load_si_column_blocks(
            h5_dset,
            col_start,
            col_end,
            Nt,
            pinned_col.numpy(),
            update_plan,
            slab_view=update_slab_np,
        )
        K_Si = torch.empty((k * Nt, Nt), dtype=dtype, device=device)
        K_Si.copy_(pinned_col, non_blocking=device.type == "cuda")
        K_Si.mul_(r_sq)

        L_S = L_S_global[: k * Nt, : k * Nt]
        apply_lower_solve(L_S, K_Si, panel_storage)
        K_ii.addmm_(K_Si.T, K_Si, beta=1.0, alpha=-1.0)
        torch.linalg.cholesky(K_ii, out=K_ii)

        new_n = (k + 1) * Nt
        old_n = k * Nt
        new_L = None
        try:
            new_L = torch.zeros((new_n, new_n), device=device, dtype=dtype)
            new_L[:old_n, :old_n] = L_S_global
            new_L[old_n:new_n, :old_n] = K_Si.T
            new_L[old_n:new_n, old_n:new_n] = K_ii
            del L_S_global, K_Si, K_ii
            L_S_global = new_L
        except torch.cuda.OutOfMemoryError:
            old_cpu = L_S_global.detach().cpu()
            si_cpu = K_Si.detach().cpu()
            ii_cpu = K_ii.detach().cpu()
            del L_S_global, K_Si, K_ii
            if new_L is not None:
                del new_L
            if device.type == "cuda":
                torch.cuda.empty_cache()
            new_L = torch.zeros((new_n, new_n), device=device, dtype=dtype)
            new_L[:old_n, :old_n].copy_(old_cpu)
            new_L[old_n:new_n, :old_n].copy_(si_cpu.T)
            new_L[old_n:new_n, old_n:new_n].copy_(ii_cpu)
            del old_cpu, si_cpu, ii_cpu
            L_S_global = new_L
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return L_S_global, L_S_global

def _rebuild_rescore_candidates(
    candidates,
    S_indices,
    h5_dset,
    Nt,
    r_sq,
    device,
    dtype,
    objective,
    B_np,
    A_inv,
    identity_nq,
    A_inv_f64,
    identity_f64,
    M_core_f64,
    M_inner_f64,
    current_log_det,
):
    """
    Full-rebuild scores for candidates. Returns list of (score, cand) comparable
    to the update-path objective (absolute f/utility for QOI/A; Schur gain for D).
    Raises torch.cuda.OutOfMemoryError on OOM.
    """
    fp64_scratch = None
    if objective == "qoi" and A_inv is not None:
        fp64_scratch = {
            "A_inv_f64": A_inv_f64,
            "identity_f64": identity_f64,
            "M_core_f64": M_core_f64,
            "M_inner_f64": M_inner_f64,
        }

    scored = []
    prev = (
        float(current_log_det.item())
        if torch.is_tensor(current_log_det)
        else float(current_log_det)
    )
    for cand in candidates:
        cfg = list(S_indices) + [int(cand)]
        if objective == "qoi":
            _reg, goal, _bad = evaluate_config(
                cfg,
                h5_dset,
                B_np,
                None,
                Nt,
                r_sq,
                device,
                dtype,
                build_k_submatrix_from_h5,
                a_inv=A_inv,
                identity_nq=identity_nq,
                fp64_scratch=fp64_scratch,
            )
            scored.append((float(goal), int(cand)))
        elif objective in ("aqoi", "aoptimal"):
            util, _bad = evaluate_a_config(
                cfg,
                h5_dset,
                B_np,
                Nt,
                r_sq,
                device,
                dtype,
                build_k_submatrix_from_h5,
            )
            scored.append((float(util), int(cand)))
        else:
            K_S = build_k_submatrix_from_h5(
                h5_dset, Nt, cfg, device, r_sq, dtype
            )
            torch.linalg.cholesky(K_S, out=K_S)
            full = float(2 * torch.sum(torch.log(torch.diag(K_S))).item())
            del K_S
            if device.type == "cuda":
                torch.cuda.empty_cache()
            scored.append((full - prev, int(cand)))
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored


def make_si_read_context(s_indices, nt, torch_h5_dtype):
    plan = build_si_read_plan(np.asarray(s_indices), nt)
    max_si_rows = max(
        (entry["h5_row_end"] - entry["h5_row_start"] for entry in plan),
        default=nt,
    )
    slab = torch.empty((max_si_rows, nt), dtype=torch_h5_dtype).pin_memory()
    return plan, slab.numpy()


def build_k_submatrix_from_h5(h5_dset, Nt, S_indices, device, r_sq, dtype):
    current_size = len(S_indices) * Nt
    K_S = torch.zeros((current_size, current_size), dtype=dtype, device=device)

    for row_idx, s_row in enumerate(S_indices):
        for col_idx, s_col in enumerate(S_indices):
            if col_idx >= row_idx:
                block_start_row, block_start_col = s_row * Nt, s_col * Nt
                block_numpy = h5_dset[
                    block_start_row : block_start_row + Nt,
                    block_start_col : block_start_col + Nt,
                ]
                block_gpu = torch.from_numpy(block_numpy).to(device, dtype=dtype)
                block_gpu.mul_(r_sq)

                K_S[
                    row_idx * Nt : (row_idx + 1) * Nt, col_idx * Nt : (col_idx + 1) * Nt
                ] = block_gpu
                if col_idx > row_idx:
                    K_S[
                        col_idx * Nt : (col_idx + 1) * Nt,
                        row_idx * Nt : (row_idx + 1) * Nt,
                    ] = block_gpu.T

    K_S.diagonal().add_(1.0)
    return K_S


def main():
    parser = argparse.ArgumentParser(
        description="Low-Memory HDF5-Optimized Parallel Greedy Selection (Pipelined)"
    )
    parser.add_argument("h5_store", type=str, help="Path to 2D Chunked HDF5 file.")
    parser.add_argument("budget", type=int, help="Number of sensors to select.")
    parser.add_argument("--r_sq", type=float, required=True, help="Scaling factor.")
    parser.add_argument("--verbose", action="store_true", help="Verbose output.")
    parser.add_argument("--checkpoint_file", type=str, default="checkpoint.txt")
    parser.add_argument("--restart_from", type=str, default=None)
    parser.add_argument(
        "--precision", type=str, choices=["single", "double"], default="single"
    )
    parser.add_argument(
        "--objective",
        type=str,
        choices=["doptimal", "qoi", "aqoi", "aoptimal"],
        default="doptimal",
        help=(
            "Greedy objective: doptimal=log|K_S|; qoi=goal-oriented D "
            "(-log|I-A_inv H^T K^{-1} H|); aqoi=goal-oriented A "
            "aqoi=goal-oriented A f_A=tr[K^{-1} B B^T] with B=G F_q; "
            "aoptimal=regular A f_A=tr[K^{-1} G G^T] "
            "(both maximized; checkpoint stores f_A)."
        ),
    )
    parser.add_argument(
        "--h5_store_A_inv",
        type=str,
        default=None,
        help="HDF5 path to A^{-1} (required for --objective qoi).",
    )
    parser.add_argument(
        "--h5_store_B",
        type=str,
        default=None,
        help=(
            "HDF5 path to B = G @ F_q (required for --objective qoi|aqoi)."
        ),
    )
    parser.add_argument(
        "--h5_store_G",
        type=str,
        default=None,
        help=(
            "HDF5 path to G (Nd*Nt × n_state row layout; required for "
            "--objective aoptimal). Not needed for aqoi (uses --h5_store_B)."
        ),
    )
    parser.add_argument(
        "--rebuild_top_m",
        type=int,
        default=0,
        help=(
            "If >0, keep top-m update-path candidates and optionally full-rebuild "
            "rescore them when the gap is small (0 disables). Default: 0 "
            "(tie-break off; worse certified ratio on rebuilt QoI)."
        ),
    )
    parser.add_argument(
        "--rebuild_rel_gap_min",
        type=float,
        default=3e-2,
        help=(
            "Lower end of rebuild band: skip if (s1-s2)/|marginal| is below this "
            "(near-indifferent ties). Default: 3e-2."
        ),
    )
    parser.add_argument(
        "--rebuild_rel_gap",
        type=float,
        default=4e-2,
        help=(
            "Upper end of rebuild band: rebuild if rel_gap_min <= "
            "(s1-s2)/|best_marginal| < this. Default: 4e-2. "
            "Targets ~3%% step-gain near-ties (e.g. step-14 106 vs 414)."
        ),
    )
    parser.add_argument(
        "--rebuild_gain_factor",
        type=float,
        default=0.0,
        help=(
            "Optional second band vs median recent marginal: rebuild if "
            "rel_gap_min <= gap/median < factor. Default: 0 (disabled)."
        ),
    )
    parser.add_argument(
        "--rebuild_gain_window",
        type=int,
        default=5,
        help="Window for median recent marginal gains. Default: 5.",
    )
    parser.add_argument(
        "--rebuild_max_k",
        type=int,
        default=None,
        help=(
            "Skip rebuild tie-break once |S| >= this (cost control). "
            "Default: never skip."
        ),
    )
    parser.add_argument(
        "--exclude_file",
        type=str,
        default=None,
        help=(
            "Text file of sensor indices (one per line or first column) to "
            "exclude from the candidate set. Used for deployment-restriction "
            "demos / repair runs. Excluded indices already in --restart_from "
            "are dropped from the restart prefix."
        ),
    )
    parser.add_argument(
        "--forced_order",
        type=str,
        default=None,
        help=(
            "Design file (first column = sensor index): instead of choosing the best "
            "candidate, step k scores only the k-th sensor of this file through the "
            "same update path, so the checkpoint holds the objective trajectory of a "
            "given order at --precision. Budget is capped at the file length."
        ),
    )
    parser.add_argument(
        "--wait_for_go",
        type=str,
        default=None,
        help=(
            "After loading K and rebuilding the retained Cholesky factor, "
            "block until this file exists, then run the greedy loop. Used by "
            "the demo to split prepare vs selection."
        ),
    )
    args = parser.parse_args()
    forced_order = None
    if args.forced_order:
        _fo = np.loadtxt(args.forced_order, ndmin=2)
        forced_order = [int(x) for x in _fo[:, 0]]
        args.budget = min(args.budget, len(forced_order))
    n_at_rebuild = 0
    t_sel0 = None

    if args.objective == "qoi" and (not args.h5_store_A_inv or not args.h5_store_B):
        raise ValueError("--objective qoi requires --h5_store_A_inv and --h5_store_B")
    if args.objective == "aqoi" and not args.h5_store_B:
        raise ValueError("--objective aqoi requires --h5_store_B (G @ F_q)")
    if args.objective == "aoptimal" and not args.h5_store_G:
        raise ValueError(
            "--objective aoptimal requires --h5_store_G (sensor-row G matrix)"
        )

    exclude_set: set[int] = set()
    if args.exclude_file:
        excl = np.loadtxt(args.exclude_file)
        if excl.ndim == 0:
            exclude_set = {int(excl)}
        elif excl.ndim == 1:
            exclude_set = {int(x) for x in excl.tolist()}
        else:
            exclude_set = {int(x) for x in excl[:, 0].tolist()}

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    exclude_set = set(comm.bcast(sorted(exclude_set), root=0))
    if rank == 0 and exclude_set:
        print(f"Excluding {len(exclude_set)} candidate sensors from selection.")

    local_rank = resolve_local_rank(rank)
    device = resolve_torch_device(local_rank=local_rank, mpi_rank=rank)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    elif rank == 0 and torch.cuda.is_available():
        print(
            "Warning: CUDA is available but no GPU is accessible to this process. "
            "Launch with srun inside your GPU allocation."
        )

    torch.set_grad_enabled(False)
    compute_dtype = torch.float64 if args.precision == "double" else torch.float32

    # --- HDF5 POSIX I/O Initialization (Removed MPI Driver) ---
    try:
        h5_file = h5py.File(args.h5_store, mode="r", rdcc_nbytes=0)
        dset_name = "K_matrix" if "K_matrix" in h5_file else list(h5_file.keys())[0]
        h5_dset = h5_file[dset_name]

        N, _ = h5_dset.shape
        Nt = h5_dset.chunks[0]
        Nd = N // Nt

        h5_dtype = h5_dset.dtype
        torch_h5_dtype = torch.float64 if h5_dtype == np.float64 else torch.float32

    except Exception as e:
        if rank == 0:
            print(f"Error opening HDF5: {e}")
        comm.Abort()
        return

    B_np = None
    A_inv = None
    identity_nq = None
    A_inv_f64 = None
    identity_f64 = None
    M_core_f64 = None
    M_inner_f64 = None
    Nq_dim = 0
    if args.objective == "qoi":
        try:
            if rank == 0:
                print("Pre-loading A_inv and B matrices into memory on each rank...")
            with h5py.File(args.h5_store_A_inv, mode="r", rdcc_nbytes=0) as h5_a:
                dset_a = "A_inv" if "A_inv" in h5_a else list(h5_a.keys())[0]
                A_inv_np = h5_a[dset_a][:]
            with h5py.File(args.h5_store_B, mode="r", rdcc_nbytes=0) as h5_b:
                dset_b = "B" if "B" in h5_b else list(h5_b.keys())[0]
                B_np = h5_b[dset_b][:]
            Nq_dim = A_inv_np.shape[0]
            A_inv = torch.from_numpy(A_inv_np).to(device=device, dtype=compute_dtype)
            identity_nq = torch.eye(Nq_dim, device=device, dtype=compute_dtype)
            # Persistent fp64 scratch for slogdet (no per-candidate .double() allocs)
            A_inv_f64 = A_inv.double()
            if _GOAL_F64:  # the fp64 goal term takes A_inv as read (not rounded to the storage dtype first)
                A_inv_f64 = torch.from_numpy(A_inv_np).to(device=device, dtype=torch.float64)
            identity_f64 = torch.eye(Nq_dim, device=device, dtype=torch.float64)
            M_core_f64 = torch.empty(
                (Nq_dim, Nq_dim), device=device, dtype=torch.float64
            )
            M_inner_f64 = torch.empty(
                (Nq_dim, Nq_dim), device=device, dtype=torch.float64
            )
            if rank == 0:
                print(f"QOI matrices loaded (Nq={Nq_dim}).")
        except Exception as e:
            if rank == 0:
                print(f"Error opening QOI HDF5 stores: {e}")
            comm.Abort()
            return
    elif args.objective in ("aqoi", "aoptimal"):
        w_path = args.h5_store_B if args.objective == "aqoi" else args.h5_store_G
        w_label = "B=G@F_q" if args.objective == "aqoi" else "G"
        try:
            if rank == 0:
                print(f"Pre-loading {w_label} into memory on each rank...")
            with h5py.File(w_path, mode="r", rdcc_nbytes=0) as h5_w:
                # Prefer conventional names; else first dataset.
                if args.objective == "aqoi":
                    dset_w = "B" if "B" in h5_w else list(h5_w.keys())[0]
                else:
                    dset_w = (
                        "G"
                        if "G" in h5_w
                        else ("GG" if "GG" in h5_w else list(h5_w.keys())[0])
                    )
                B_np = h5_w[dset_w][:]
            if B_np.ndim != 2:
                raise ValueError(f"{w_label} must be 2D (Nd*Nt × n_cols), got {B_np.shape}")
            if B_np.shape[0] != N:
                raise ValueError(
                    f"{w_label} rows {B_np.shape[0]} != K rows {N} "
                    "(expected Nd*Nt sensor-time layout)"
                )
            Nq_dim = B_np.shape[1]
            if rank == 0:
                print(f"A-opt {w_label} loaded (n_cols={Nq_dim}).")
        except Exception as e:
            if rank == 0:
                print(f"Error opening A-opt HDF5 store ({w_path}): {e}")
            comm.Abort()
            return

    all_indices = list(range(Nd))
    candidates_per_worker = math.ceil(Nd / size)
    start_idx = rank * candidates_per_worker
    end_idx = min((rank + 1) * candidates_per_worker, Nd)
    local_candidate_indices = all_indices[start_idx:end_idx]

    S_indices = []
    log_dets = []
    current_log_det = 0.0

    # --- GLOBAL PRE-ALLOCATION ---
    max_size = args.budget * Nt
    # Row-factor objectives need L scratch for candidate scoring. Pre-reserving two
    # budget×budget L factors OOMs 40GB GPUs, so grow L_S / L_temp with k instead.
    grow_L = _needs_row_factor(args.objective)
    if grow_L:
        L_S_global = torch.zeros((0, 0), device=device, dtype=compute_dtype)
    else:
        L_S_global = torch.zeros(
            (max_size, max_size), device=device, dtype=compute_dtype
        )
    L_S = L_S_global[0:0, 0:0]

    # --- PIPELINE MEMORY PRE-ALLOCATION (2-STAGE) ---
    needs_cast = torch_h5_dtype != compute_dtype

    pinned_Si = [
        torch.empty((max_size, Nt), dtype=torch_h5_dtype).pin_memory() for _ in range(2)
    ]
    pinned_ii = [
        torch.empty((Nt, Nt), dtype=torch_h5_dtype).pin_memory() for _ in range(2)
    ]

    K_Si_gpu_raw = [
        torch.empty((max_size, Nt), dtype=torch_h5_dtype, device=device)
        for _ in range(2)
    ]
    K_ii_gpu_raw = [
        torch.empty((Nt, Nt), dtype=torch_h5_dtype, device=device) for _ in range(2)
    ]

    K_Si_gpu_math = (
        [
            torch.empty((max_size, Nt), dtype=compute_dtype, device=device)
            for _ in range(2)
        ]
        if needs_cast
        else K_Si_gpu_raw
    )
    K_ii_gpu_math = (
        [torch.empty((Nt, Nt), dtype=compute_dtype, device=device) for _ in range(2)]
        if needs_cast
        else K_ii_gpu_raw
    )

    # Pre-allocate Cholesky out buffers
    dummy_info = [torch.empty((), dtype=torch.int32, device=device) for _ in range(2)]
    panel_storage = [
        torch.empty(
            (_SOLVE_BLOCK * _SOLVE_BLOCK,), dtype=compute_dtype, device=device
        )
        for _ in range(2)
    ]

    L_temp_bufs = None
    pinned_H = None
    H_temp_bufs = None
    X_bufs = None
    M_core_bufs = None
    # Row-factor scratch is single-buffered: dual L_temp+H+X at k~160 exceeds 80GB.
    # K I/O stays double-buffered; GPU scoring is serialized onto these bufs.
    n_qoi_bufs = 1 if grow_L else 0
    if grow_L:
        # Grown to (k+1)*Nt each outer iteration (not pre-sized to budget).
        L_temp_bufs = [None] * n_qoi_bufs
        pinned_H = [None] * n_qoi_bufs
        H_temp_bufs = [None] * n_qoi_bufs
        X_bufs = [None] * n_qoi_bufs
        if args.objective == "qoi":
            M_core_bufs = [
                torch.empty((Nq_dim, Nq_dim), dtype=compute_dtype, device=device)
                for _ in range(n_qoi_bufs)
            ]

    # Explicit CUDA streams for overlap
    streams = []
    gpu_done_events = []
    if device.type == "cuda":
        streams = [torch.cuda.Stream(device=device) for _ in range(2)]
        gpu_done_events = [torch.cuda.Event() for _ in range(2)]
        for e, stream in zip(gpu_done_events, streams):
            e.record(stream)

    cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "(unset)")
    print(
        f"Rank {rank}: local_rank={local_rank}, device={device}, "
        f"CUDA_VISIBLE_DEVICES={cuda_visible}",
        flush=True,
    )
    if device.type == "cuda":
        gib = 1024**3
        print(
            f"Rank {rank}: L_S {L_S_global.nbytes / gib:.2f} GiB, "
            f"allocated {torch.cuda.memory_allocated(device) / gib:.2f} GiB, "
            f"reserved {torch.cuda.memory_reserved(device) / gib:.2f} GiB",
            flush=True,
        )
    if rank == 0:
        print(
            f"--- Low-Memory Pipelined {_objective_label(args.objective)} "
            f"Selection (Rank 0 on {device}) ---"
        )
        print(
            f"MPI size={size}, local_rank={local_rank}, "
            f"CUDA_VISIBLE_DEVICES={cuda_visible}"
        )
        print(
            "PYTORCH_CUDA_ALLOC_CONF="
            + os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "(unset)")
        )
        if args.rebuild_top_m > 0:
            print(
                f"Rebuild tie-break: top_m={args.rebuild_top_m}, "
                f"rel_band=[{args.rebuild_rel_gap_min}, {args.rebuild_rel_gap}), "
                f"gain_factor={args.rebuild_gain_factor}, "
                f"gain_window={args.rebuild_gain_window}, "
                f"max_k={args.rebuild_max_k}"
            )
        if args.restart_from:
            try:
                loaded = np.loadtxt(args.restart_from)
                if loaded.ndim == 1:
                    loaded = loaded.reshape(1, -1)
                S_indices = loaded[:, 0].astype(int).tolist()
                log_dets = loaded[:, 1].tolist()
                if exclude_set:
                    kept = [
                        (s, f)
                        for s, f in zip(S_indices, log_dets)
                        if int(s) not in exclude_set
                    ]
                    n_drop = len(S_indices) - len(kept)
                    S_indices = [s for s, _ in kept]
                    log_dets = [f for _, f in kept]
                    print(
                        f"Loaded {len(S_indices) + n_drop} sensors; "
                        f"dropped {n_drop} excluded → keep {len(S_indices)} "
                        "(repair mode: scores after drop may be stale until "
                        "next append)."
                    )
                else:
                    print(f"Loaded {len(S_indices)} sensors.")
            except Exception as e:
                print(f"Restart failed: {e}. Starting fresh.")
                S_indices = []
                log_dets = []

    S_indices = comm.bcast(S_indices, root=0)

    if args.wait_for_go and rank == 0:
        _write_demo_progress(
            args.checkpoint_file,
            len(S_indices),
            args.budget,
            "preparing",
            order=S_indices,
        )

    if len(S_indices) > 0:
        if rank == 0:
            print("Rebuilding Cholesky factor...", flush=True)
        current_k_size = len(S_indices) * Nt

        K_S_rebuilt = None
        skip_full = False
        if device.type == "cuda":
            n = len(S_indices) * Nt
            # Two n×n float32 buffers (~workspace + K) plus slack; 40GB A100s
            # OOM at k≈166 and leave cusolver unusable for the replay path.
            need = n * n * 4 * 2
            try:
                free, _total = torch.cuda.mem_get_info()
            except Exception:
                free = 0
            if need > 0.45 * max(free, 1):
                skip_full = True
                if rank == 0:
                    print(
                        f"  skip full K_S rebuild "
                        f"(need {need/1e9:.1f} GB, free {free/1e9:.1f} GB); "
                        "replaying Schur updates instead"
                    )
        if device.type == "cuda" and not skip_full:
            try:
                K_S_rebuilt = build_k_submatrix_from_h5(
                    h5_dset, Nt, S_indices, device, args.r_sq, compute_dtype
                )
                torch.linalg.cholesky(K_S_rebuilt, out=K_S_rebuilt)
            except torch.cuda.OutOfMemoryError:
                if rank == 0:
                    print(
                        "  restart full K_S OOM; "
                        "replaying Schur updates instead"
                    )
                torch.cuda.empty_cache()
                try:
                    torch.cuda.synchronize()
                except Exception:
                    pass
                K_S_rebuilt = None

        if K_S_rebuilt is None:
            L_replay, _ = _rebuild_L_S_by_replay(
                h5_dset,
                Nt,
                S_indices,
                device,
                args.r_sq,
                compute_dtype,
                torch_h5_dtype,
            )
            n = int(L_replay.shape[0])
            # Replay returns an exact |S|×|S| factor. D-opt preallocates the
            # budget-sized buffer; copy back so the next Schur write fits.
            if grow_L or L_S_global is None or L_S_global.shape[0] < n:
                L_S_global = L_replay
            else:
                L_S_global[:n, :n] = L_replay
                del L_replay
            L_S = L_S_global[:n, :n]
        elif grow_L:
            # Reuse Cholesky storage as L_S (do not allocate a second n×n).
            L_S_global = K_S_rebuilt
            L_S = L_S_global[:current_k_size, :current_k_size]
        else:
            L_S_global[:current_k_size, :current_k_size] = K_S_rebuilt
            del K_S_rebuilt
            if device.type == "cuda":
                torch.cuda.empty_cache()
            L_S = L_S_global[:current_k_size, :current_k_size]

        if args.objective == "doptimal":
            current_log_det = 2 * torch.sum(torch.log(torch.diag(L_S)))
            # After exclude-repair, historical per-step logdets are stale; keep
            # a flat list so checkpoint length matches |S| (value = f(S_kept)).
            if rank == 0:
                cur = float(
                    current_log_det.item()
                    if torch.is_tensor(current_log_det)
                    else current_log_det
                )
                log_dets = [cur] * len(S_indices)
        elif rank == 0 and log_dets:
            current_log_det = log_dets[-1]
        if rank == 0:
            print("Cholesky rebuild finished.", flush=True)

    # All ranks finish the rebuild above before rank 0 advertises ready.
    if args.wait_for_go:
        comm.Barrier()

    recent_marginals = []
    if rank == 0 and len(log_dets) >= 2:
        diffs = np.diff(np.asarray(log_dets, dtype=float))
        recent_marginals = diffs[-args.rebuild_gain_window :].tolist()

    n_at_rebuild = len(S_indices)
    t_sel0 = None
    if args.wait_for_go:
        if rank == 0:
            print("DEMO_PHASE=ready", flush=True)
            print(
                f"READY_FOR_SELECTION n={n_at_rebuild} waiting on {args.wait_for_go}",
                flush=True,
            )
            _write_demo_progress(
                args.checkpoint_file,
                n_at_rebuild,
                args.budget,
                "ready",
                order=S_indices,
            )
            while not os.path.isfile(args.wait_for_go):
                time.sleep(0.05)
            print("DEMO_PHASE=selecting", flush=True)
            print("GO received — starting selection", flush=True)
            _write_demo_progress(
                args.checkpoint_file,
                n_at_rebuild,
                args.budget,
                "selecting",
                order=S_indices,
            )
        comm.Barrier()

    t_sel0 = time.time()
    if rank == 0:
        if not args.wait_for_go:
            _write_demo_progress(
                args.checkpoint_file,
                len(S_indices),
                args.budget,
                "selecting",
                order=S_indices,
            )
        pbar = tqdm(total=args.budget, initial=len(S_indices), desc="Selecting")

    try:
        k = len(S_indices)
        refreshed_L = False
        refreshed_full = False
        while k < args.budget:
            if forced_order is not None:
                fc = forced_order[k]
                valid_candidates = [fc] if fc in local_candidate_indices else []
            else:
                valid_candidates = [
                    i
                    for i in local_candidate_indices
                    if i not in S_indices and i not in exclude_set
                ]
            actual_evals = len(valid_candidates)

            if grow_L:
                temp_need = (k + 1) * Nt

                def _grow_qoi_row_bufs(need):
                    """Ensure shared L workspace + H/X/pinned_H for `need` rows.

                    L_temp shares storage with L_S_global so peak is ~1× n²
                    (separate L_S + L_temp OOMs near k≥165 on 40GB GPUs).
                    """
                    nonlocal L_S_global, L_S
                    L_S_global = _expand_L_factor(
                        L_S_global, need, device, compute_dtype, rank=rank
                    )
                    L_S = (
                        L_S_global[: k * Nt, : k * Nt]
                        if k > 0
                        else L_S_global[0:0, 0:0]
                    )
                    for b in range(n_qoi_bufs):
                        # View into shared factor workspace (not a second alloc).
                        L_temp_bufs[b] = L_S_global[:need, :need]

                    need_hx = any(
                        buf is None or buf.shape[0] < need
                        for buf in (H_temp_bufs[0], X_bufs[0], pinned_H[0])
                    )
                    if not need_hx:
                        return
                    _free_qoi_row_bufs(
                        L_temp_bufs,
                        H_temp_bufs,
                        X_bufs,
                        pinned_H,
                        n_qoi_bufs,
                        device,
                        free_L_temp=False,
                    )
                    for b in range(n_qoi_bufs):
                        L_temp_bufs[b] = L_S_global[:need, :need]
                        H_temp_bufs[b] = torch.empty(
                            (need, Nq_dim), dtype=compute_dtype, device=device
                        )
                        X_bufs[b] = torch.empty(
                            (need, Nq_dim), dtype=compute_dtype, device=device
                        )
                        pinned_H[b] = torch.empty(
                            (need, Nq_dim), dtype=compute_dtype
                        ).pin_memory()

                _grow_qoi_row_bufs(temp_need)

            # Per-candidate score log (filled on-stream; top-m taken after sync).
            top_m = max(int(args.rebuild_top_m), 1)
            n_score_slots = max(actual_evals, 1)
            local_scores_buf = torch.full(
                (n_score_slots,),
                -float("inf"),
                dtype=compute_dtype,
                device=device,
            )
            local_cands_buf = torch.full(
                (n_score_slots,),
                -1.0,
                dtype=compute_dtype,
                device=device,
            )
            failure_count_gpu = [
                torch.tensor([0], dtype=torch.int32, device=device) for _ in range(2)
            ]
            h_copied = [None]  # AOED_SS_SYNC_PINNED_H: event after the last H2D copy from pinned_H[0]

            si_read_plan = []
            si_slab_np = None
            if k > 0:
                si_read_plan, si_slab_np = make_si_read_context(
                    S_indices, Nt, torch_h5_dtype
                )

            def load_candidate_to_buffer(c_idx, buf_idx):
                cand_idx = valid_candidates[c_idx]
                col_start = cand_idx * Nt
                col_end = col_start + Nt

                np_Si_pinned_view = pinned_Si[buf_idx].numpy()
                np_ii_pinned_view = pinned_ii[buf_idx].numpy()

                if k > 0:
                    load_si_column_blocks(
                        h5_dset,
                        col_start,
                        col_end,
                        Nt,
                        np_Si_pinned_view[: k * Nt, :],
                        si_read_plan,
                        slab_view=si_slab_np,
                    )

                load_ii_block(h5_dset, col_start, col_end, np_ii_pinned_view)

            loader = PipelinedLoader(
                load_candidate_to_buffer,
                cuda_device=device if device.type == "cuda" else None,
            )

            if actual_evals > 0:
                loader.load_sync(0, buf_idx=0)

            for c, i in enumerate(valid_candidates):
                curr_b = c % 2
                next_b = (c + 1) % 2

                if c > 0:
                    loader.wait()

                if c + 1 < actual_evals:
                    before_load = None
                    if device.type == "cuda":
                        before_load = gpu_done_events[next_b].synchronize
                    loader.start_async(c + 1, buf_idx=next_b, before_load=before_load)

                if grow_L:
                    if _SYNC_PINNED_H and h_copied[0] is not None:
                        # the previous candidate's H2D copy from pinned_H[0] is queued on its stream and may not
                        # have run yet: wait for it before the host overwrites the buffer
                        h_copied[0].synchronize()
                    fill_h_submatrix_pinned(
                        B_np, Nt, S_indices, i, pinned_H[0].numpy()
                    )

                # Slice buffers to current active K size
                curr_Si_raw = K_Si_gpu_raw[curr_b][: k * Nt, :] if k > 0 else None
                curr_Si_math = K_Si_gpu_math[curr_b][: k * Nt, :] if k > 0 else None

                # ------------------------------------------------
                # ASYNC GPU PIPELINE
                # ------------------------------------------------
                with torch.cuda.stream(streams[curr_b]):
                    if k > 0:
                        curr_Si_raw.copy_(
                            pinned_Si[curr_b][: k * Nt, :], non_blocking=True
                        )
                    K_ii_gpu_raw[curr_b].copy_(pinned_ii[curr_b], non_blocking=True)

                    if needs_cast:
                        if k > 0:
                            curr_Si_math.copy_(curr_Si_raw, non_blocking=True)
                        K_ii_gpu_math[curr_b].copy_(
                            K_ii_gpu_raw[curr_b], non_blocking=True
                        )

                    if k > 0:
                        curr_Si_math.mul_(args.r_sq)
                        apply_lower_solve(
                            L_S, curr_Si_math, panel_storage[curr_b]
                        )

                    K_ii_gpu_math[curr_b].mul_(args.r_sq).diagonal().add_(1.0)

                    if k > 0:
                        # Strict In-Place Schur
                        K_ii_gpu_math[curr_b].addmm_(
                            curr_Si_math.T, curr_Si_math, beta=1.0, alpha=-1.0
                        )

                    torch.linalg.cholesky_ex(
                        K_ii_gpu_math[curr_b],
                        check_errors=False,
                        out=(K_ii_gpu_math[curr_b], dummy_info[curr_b]),
                    )

                    if args.objective == "doptimal":
                        current_score = 2 * torch.sum(
                            torch.log(torch.diag(K_ii_gpu_math[curr_b]))
                        )
                    else:
                        temp_size = (k + 1) * Nt
                        # Serialize row-factor scoring onto the single shared scratch.
                        if device.type == "cuda":
                            streams[curr_b].wait_stream(streams[1 - curr_b])
                        q = 0
                        assemble_candidate_cholesky(
                            L_temp_bufs[q],
                            L_S,
                            curr_Si_math if k > 0 else None,
                            K_ii_gpu_math[curr_b],
                            k,
                            Nt,
                        )
                        H_temp_bufs[q][:temp_size, :].copy_(
                            pinned_H[q][:temp_size, :], non_blocking=True
                        )
                        if _SYNC_PINNED_H and device.type == "cuda":
                            h_copied[0] = torch.cuda.Event()
                            h_copied[0].record(streams[curr_b])
                        if args.objective == "qoi" and _GOAL_F64:
                            current_score = goal_score_f64(
                                L_temp_bufs[q],
                                H_temp_bufs[q],
                                A_inv_f64,
                                args.r_sq,
                                temp_size,
                            )
                        elif args.objective == "qoi":
                            current_score = compute_goal_score(
                                L_temp_bufs[q],
                                H_temp_bufs[q],
                                A_inv,
                                identity_nq,
                                args.r_sq,
                                X_bufs[q],
                                M_core_bufs[q],
                                temp_size,
                                A_inv_f64=A_inv_f64,
                                identity_f64=identity_f64,
                                M_core_f64=M_core_f64,
                                M_inner_f64=M_inner_f64,
                            )
                        else:
                            # aqoi / aoptimal: maximize f_A = tr[W^T K^{-1} W]
                            current_score = compute_a_utility(
                                L_temp_bufs[q],
                                H_temp_bufs[q],
                                X_bufs[q],
                                temp_size,
                            )

                    local_scores_buf[c] = current_score
                    local_cands_buf[c] = float(i)

                    failure_count_gpu[curr_b] += (dummy_info[curr_b] > 0).to(
                        torch.int32
                    )

                    gpu_done_events[curr_b].record(streams[curr_b])

            loader.wait()
            if device.type == "cuda":
                torch.cuda.synchronize()
            h_copied[0] = None
            if _DUMP_SCORES and actual_evals > 0:
                _dump_scores(k + 1, rank, local_cands_buf[:actual_evals], local_scores_buf[:actual_evals])

            local_failures = failure_count_gpu[0].item() + failure_count_gpu[1].item()
            if actual_evals > 0:
                local_top = _merge_top_m(
                    local_scores_buf[:actual_evals].detach().cpu().numpy(),
                    local_cands_buf[:actual_evals].detach().cpu().numpy(),
                    top_m,
                )
            else:
                local_top = []

            # Pack fixed-size top-m for MPI gather: [s0,c0,s1,c1,...,fail]
            local_pack = np.full(2 * top_m + 1, -np.inf, dtype="d")
            for j, (s, c_id) in enumerate(local_top):
                local_pack[2 * j] = s
                local_pack[2 * j + 1] = float(c_id)
            local_pack[-1] = float(local_failures)

            global_pack = (
                np.empty([size, 2 * top_m + 1], dtype="d") if rank == 0 else None
            )
            comm.Gather(local_pack, global_pack, root=0)

            best_candidate_idx = -1
            new_gain = 0.0

            if rank == 0:
                all_scores = []
                all_cands = []
                for r in range(size):
                    for j in range(top_m):
                        all_scores.append(global_pack[r, 2 * j])
                        all_cands.append(global_pack[r, 2 * j + 1])
                top_pairs = _merge_top_m(all_scores, all_cands, top_m)

                update_best_idx = top_pairs[0][1] if top_pairs else -1
                update_best_score = top_pairs[0][0] if top_pairs else -np.inf
                best_candidate_idx = update_best_idx
                new_gain = update_best_score

                prev_obj = (
                    float(current_log_det.item())
                    if torch.is_tensor(current_log_det)
                    else float(current_log_det)
                )
                do_rebuild, gap, rel = _should_rebuild_tiebreak(
                    top_pairs,
                    args.rebuild_rel_gap,
                    args.rebuild_gain_factor,
                    recent_marginals[-args.rebuild_gain_window :],
                    k,
                    args.rebuild_max_k,
                    prev_obj=prev_obj,
                    scores_are_absolute=_is_abs_objective(args.objective),
                    rel_gap_min=args.rebuild_rel_gap_min,
                )
                # Disable rebuild machinery when top_m feature off.
                if args.rebuild_top_m <= 0:
                    do_rebuild = False

                if do_rebuild and top_pairs:
                    cand_list = [c for _, c in top_pairs]
                    print(
                        f"Iter {k + 1}: rebuild tie-break "
                        f"(gap={gap:.4e}, rel={rel:.3e}) over {cand_list}"
                    )
                    # Free QoI row scratch so rebuild K/L has room; regrown next k.
                    _free_qoi_row_bufs(
                        L_temp_bufs,
                        H_temp_bufs,
                        X_bufs,
                        pinned_H,
                        n_qoi_bufs,
                        device,
                    )
                    try:
                        rebuilt = _rebuild_rescore_candidates(
                            cand_list,
                            S_indices,
                            h5_dset,
                            Nt,
                            args.r_sq,
                            device,
                            compute_dtype,
                            args.objective,
                            B_np,
                            A_inv,
                            identity_nq,
                            A_inv_f64,
                            identity_f64,
                            M_core_f64,
                            M_inner_f64,
                            current_log_det,
                        )
                        if rebuilt and np.isfinite(rebuilt[0][0]):
                            rb_score, rb_cand = rebuilt[0]
                            if rb_cand != update_best_idx:
                                print(
                                    f"  rebuild FLIP {update_best_idx} "
                                    f"(update {update_best_score:.6g}) -> "
                                    f"{rb_cand} (rebuild {rb_score:.6g})"
                                )
                            else:
                                print(
                                    f"  rebuild confirms {rb_cand} "
                                    f"(update {update_best_score:.6g}, "
                                    f"rebuild {rb_score:.6g})"
                                )
                            best_candidate_idx = rb_cand
                            # Prefer rebuild score for QoI absolute objective.
                            new_gain = rb_score
                        else:
                            print("  rebuild returned no finite scores; keeping update")
                    except torch.cuda.OutOfMemoryError:
                        print(
                            "  rebuild OOM; keeping update-path ranking "
                            f"(cand={update_best_idx})"
                        )
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                        best_candidate_idx = update_best_idx
                        new_gain = update_best_score

                if args.verbose and not do_rebuild:
                    mem_used = (
                        torch.cuda.max_memory_allocated(device) / 1e9
                        if torch.cuda.is_available()
                        else 0
                    )
                    print(
                        f"Iter {k + 1}: Selected {best_candidate_idx} "
                        f"(Gain: {new_gain:.4f}, GPU Peak: {mem_used:.2f}GB)"
                    )

            best_candidate_idx = comm.bcast(best_candidate_idx, root=0)
            new_gain = comm.bcast(new_gain, root=0)

            if best_candidate_idx == -1:
                # Schur-updated L_S can drift until every QoI/D-opt score is
                # non-finite. Rebuild L_S from K_S once and retry this step.
                can_refresh = (not refreshed_L) and len(S_indices) > 0
                can_refresh = bool(comm.bcast(can_refresh, root=0))
                if can_refresh:
                    if rank == 0:
                        print(
                            f"Iter {k + 1}: all candidate scores non-finite; "
                            "rebuilding L_S from K_S and retrying scan"
                        )
                    _free_qoi_row_bufs(
                        L_temp_bufs,
                        H_temp_bufs,
                        X_bufs,
                        pinned_H,
                        n_qoi_bufs,
                        device,
                        free_L_temp=False,
                    )
                    try:
                        # Drop caller refs before rebuild so peak is ~1× n².
                        L_S_global = None
                        L_S = None
                        for b in range(n_qoi_bufs):
                            L_temp_bufs[b] = None
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                        try:
                            L_S_global, L_S = _rebuild_L_S_from_h5(
                                h5_dset,
                                Nt,
                                S_indices,
                                device,
                                args.r_sq,
                                compute_dtype,
                            )
                        except torch.cuda.OutOfMemoryError:
                            if rank == 0:
                                print(
                                    "  full K_S rebuild OOM; "
                                    "replaying Schur updates instead"
                                )
                            if device.type == "cuda":
                                torch.cuda.empty_cache()
                            L_S_global, L_S = _rebuild_L_S_by_replay(
                                h5_dset,
                                Nt,
                                S_indices,
                                device,
                                args.r_sq,
                                compute_dtype,
                                torch_h5_dtype,
                            )
                        refreshed_L = True
                        if grow_L:
                            # Force reallocate scratch for the retry scan.
                            try:
                                _grow_qoi_row_bufs((k + 1) * Nt)
                            except torch.cuda.OutOfMemoryError:
                                if device.type == "cuda":
                                    torch.cuda.empty_cache()
                                _grow_qoi_row_bufs((k + 1) * Nt)
                        continue
                    except torch.cuda.OutOfMemoryError:
                        if rank == 0:
                            print("  L_S rebuild OOM; cannot recover this step")
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                    except Exception as e:
                        if rank == 0:
                            print(f"  L_S rebuild failed: {e}")

                # Last resort (once): full HDF5 rebuild score of local candidates.
                # Needed late in QoI when Schur path stays non-finite after L_S refresh.
                can_full = (
                    (not refreshed_full)
                    and _is_abs_objective(args.objective)
                    and len(S_indices) > 0
                )
                can_full = bool(comm.bcast(can_full, root=0))
                if can_full:
                    if rank == 0:
                        print(
                            f"Iter {k + 1}: Schur scores still non-finite after "
                            "L_S refresh; full-rebuild scoring candidates"
                        )
                    _free_qoi_row_bufs(
                        L_temp_bufs,
                        H_temp_bufs,
                        X_bufs,
                        pinned_H,
                        n_qoi_bufs,
                        device,
                        free_L_temp=False,
                    )
                    # Free maintained L so evaluate_config has room for K_S.
                    L_S_global = None
                    L_S = None
                    for b in range(n_qoi_bufs):
                        L_temp_bufs[b] = None
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

                    local_score = -float("inf")
                    local_idx = -1
                    try:
                        scored = _rebuild_rescore_candidates(
                            valid_candidates,
                            S_indices,
                            h5_dset,
                            Nt,
                            args.r_sq,
                            device,
                            compute_dtype,
                            args.objective,
                            B_np,
                            A_inv,
                            identity_nq,
                            A_inv_f64,
                            identity_f64,
                            M_core_f64,
                            M_inner_f64,
                            current_log_det,
                        )
                        if scored and np.isfinite(scored[0][0]):
                            local_score, local_idx = scored[0]
                    except torch.cuda.OutOfMemoryError:
                        if rank == 0:
                            print("  full-rebuild candidate scan OOM on this rank")
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                    except Exception as e:
                        if rank == 0:
                            print(f"  full-rebuild candidate scan failed: {e}")

                    gathered = comm.gather((local_score, local_idx), root=0)
                    best_candidate_idx = -1
                    new_gain = -float("inf")
                    if rank == 0:
                        finite = [
                            (s, i)
                            for s, i in gathered
                            if i is not None and int(i) >= 0 and np.isfinite(s)
                        ]
                        if finite:
                            finite.sort(key=lambda x: x[0], reverse=True)
                            new_gain, best_candidate_idx = finite[0]
                            best_candidate_idx = int(best_candidate_idx)
                            print(
                                f"  full-rebuild selected {best_candidate_idx} "
                                f"(score {new_gain:.6g}) from {len(finite)} "
                                f"finite ranks"
                            )
                        else:
                            print("  full-rebuild found no finite candidates")
                    best_candidate_idx = comm.bcast(best_candidate_idx, root=0)
                    new_gain = comm.bcast(new_gain, root=0)
                    refreshed_full = True

                    if best_candidate_idx != -1:
                        # Rebuild L_S so the Schur update path can append.
                        try:
                            L_S_global, L_S = _rebuild_L_S_from_h5(
                                h5_dset,
                                Nt,
                                S_indices,
                                device,
                                args.r_sq,
                                compute_dtype,
                            )
                        except torch.cuda.OutOfMemoryError:
                            L_S_global, L_S = _rebuild_L_S_by_replay(
                                h5_dset,
                                Nt,
                                S_indices,
                                device,
                                args.r_sq,
                                compute_dtype,
                                torch_h5_dtype,
                            )
                        if grow_L:
                            _grow_qoi_row_bufs((k + 1) * Nt)
                        # Fall through to append selected sensor.
                    else:
                        if rank == 0:
                            print("No valid candidate found.")
                        break
                else:
                    if rank == 0:
                        print("No valid candidate found.")
                    break

            if best_candidate_idx == -1:
                if rank == 0:
                    print("No valid candidate found.")
                break

            prev_obj = (
                float(current_log_det.item())
                if torch.is_tensor(current_log_det)
                else float(current_log_det)
            )

            S_indices.append(best_candidate_idx)
            if args.objective == "doptimal":
                current_log_det += new_gain
                marginal = (
                    float(new_gain.item())
                    if torch.is_tensor(new_gain)
                    else float(new_gain)
                )
            else:
                current_log_det = new_gain
                marginal = float(new_gain) - prev_obj

            if rank == 0 and np.isfinite(marginal):
                recent_marginals.append(marginal)
                if len(recent_marginals) > max(args.rebuild_gain_window * 4, 20):
                    recent_marginals = recent_marginals[-args.rebuild_gain_window * 4 :]

            # Persist selection before L_S update so a failed Schur update cannot
            # lose the chosen sensor (seen at k→175 with full-rebuild picks).
            if rank == 0:
                log_dets.append(
                    current_log_det.item()
                    if torch.is_tensor(current_log_det)
                    else current_log_det
                )
                save_arr = np.array(list(zip(S_indices, log_dets)), dtype="d")
                np.savetxt(args.checkpoint_file, save_arr, fmt="%d %.18e")

            # --- ONE-TIME SYNCHRONOUS L_S UPDATE ---
            col_start = best_candidate_idx * Nt
            col_end = col_start + Nt

            pinned_ii_new = torch.empty((Nt, Nt), dtype=torch_h5_dtype).pin_memory()
            load_ii_block(h5_dset, col_start, col_end, pinned_ii_new.numpy())

            K_ii_new = torch.empty((Nt, Nt), dtype=compute_dtype, device=device)
            K_ii_new.copy_(pinned_ii_new, non_blocking=device.type == "cuda")
            K_ii_new.mul_(args.r_sq).diagonal().add_(1.0)

            if k == 0:
                info = torch.empty((), dtype=torch.int32, device=device)
                torch.linalg.cholesky_ex(
                    K_ii_new, check_errors=False, out=(K_ii_new, info)
                )
                if int(info.item()) != 0:
                    if rank == 0:
                        print(
                            f"  warning: Cholesky failed for first sensor "
                            f"{best_candidate_idx}; keeping selection"
                        )
                else:
                    if grow_L:
                        if L_S_global is None or L_S_global.shape[0] < Nt:
                            L_S_global = torch.zeros(
                                (Nt, Nt), device=device, dtype=compute_dtype
                            )
                    L_S_global[0:Nt, 0:Nt] = K_ii_new
                    L_S = L_S_global[0:Nt, 0:Nt]
            else:
                update_plan, update_slab_np = make_si_read_context(
                    S_indices[:-1], Nt, torch_h5_dtype
                )
                pinned_col = torch.empty((k * Nt, Nt), dtype=torch_h5_dtype).pin_memory()
                load_si_column_blocks(
                    h5_dset,
                    col_start,
                    col_end,
                    Nt,
                    pinned_col.numpy(),
                    update_plan,
                    slab_view=update_slab_np,
                )

                K_Si_new = torch.empty((k * Nt, Nt), dtype=compute_dtype, device=device)
                K_Si_new.copy_(pinned_col, non_blocking=device.type == "cuda")
                K_Si_new.mul_(args.r_sq)

                apply_lower_solve(L_S, K_Si_new, panel_storage[0])
                K_ii_new.addmm_(K_Si_new.T, K_Si_new, beta=1.0, alpha=-1.0)
                info = torch.empty((), dtype=torch.int32, device=device)
                torch.linalg.cholesky_ex(K_ii_new, out=(K_ii_new, info))
                if int(info.item()) != 0:
                    if rank == 0:
                        print(
                            f"  warning: Schur Cholesky failed for sensor "
                            f"{best_candidate_idx} at k={k + 1}; "
                            "selection kept, rebuilding L_S from HDF5"
                        )
                    try:
                        L_S_global, L_S = _rebuild_L_S_from_h5(
                            h5_dset,
                            Nt,
                            S_indices,
                            device,
                            args.r_sq,
                            compute_dtype,
                        )
                    except torch.cuda.OutOfMemoryError:
                        L_S_global, L_S = _rebuild_L_S_by_replay(
                            h5_dset,
                            Nt,
                            S_indices,
                            device,
                            args.r_sq,
                            compute_dtype,
                            torch_h5_dtype,
                        )
                else:
                    new_n = (k + 1) * Nt
                    if grow_L:
                        old_n = k * Nt
                        # Free H/X only; L_temp shares L_S_global.
                        _free_qoi_row_bufs(
                            L_temp_bufs,
                            H_temp_bufs,
                            X_bufs,
                            pinned_H,
                            n_qoi_bufs,
                            device,
                            free_L_temp=False,
                        )
                        # Scan already expanded L_S_global to (k+1)*Nt for L_temp;
                        # write the selected border in place (no second n×n).
                        if L_S_global is None or L_S_global.shape[0] < new_n:
                            L_S_global = _expand_L_factor(
                                L_S_global, new_n, device, compute_dtype, rank=rank
                            )
                        L_S_global[old_n:new_n, :old_n] = K_Si_new.T
                        L_S_global[old_n:new_n, old_n:new_n] = K_ii_new
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                    else:
                        if L_S_global is None or L_S_global.shape[0] < new_n:
                            L_S_global = _expand_L_factor(
                                L_S_global, new_n, device, compute_dtype, rank=rank
                            )
                        L_S_global[k * Nt : (k + 1) * Nt, : k * Nt] = K_Si_new.T
                        L_S_global[
                            k * Nt : (k + 1) * Nt, k * Nt : (k + 1) * Nt
                        ] = K_ii_new

                    L_S = L_S_global[: (k + 1) * Nt, : (k + 1) * Nt]
                del K_Si_new

            del K_ii_new

            if rank == 0:
                pbar.update(1)
                # log_dets already appended above before L update
                n_now = len(S_indices)
                print("PROGRESS %d/%d" % (n_now, args.budget), flush=True)
                _write_demo_progress(
                    args.checkpoint_file,
                    n_now,
                    args.budget,
                    "selecting",
                    order=S_indices,
                )

            k = len(S_indices)
            refreshed_L = False
            refreshed_full = False

    except KeyboardInterrupt:
        if rank == 0:
            print("\nInterrupted.")
    except torch.cuda.OutOfMemoryError:
        if rank == 0:
            print(
                "\nOOM Error. Try reducing precision (--precision single) or checking budget."
            )
    except Exception as e:
        if rank == 0:
            print(f"\nError: {e}")
        import traceback

        traceback.print_exc()
    finally:
        if "h5_file" in locals():
            h5_file.close()

        if rank == 0:
            if "pbar" in locals():
                pbar.close()
            if len(S_indices) > 0:
                save_arr = np.array(list(zip(S_indices, log_dets)), dtype="d")
                np.savetxt(args.checkpoint_file, save_arr, fmt="%d %.18e")
                print(f"Saved {len(S_indices)} sensors to {args.checkpoint_file}")
            if t_sel0 is not None:
                sel_s = time.time() - t_sel0
                n_start = int(n_at_rebuild) if "n_at_rebuild" in locals() else 0
                n_new = max(0, len(S_indices) - n_start)
                timing = {
                    "selection_seconds": round(sel_s, 2),
                    "n_start": n_start,
                    "n_end": int(len(S_indices)),
                    "n_new": int(n_new),
                }
                tfile = args.checkpoint_file + ".timing.json"
                with open(tfile, "w") as tf:
                    json.dump(timing, tf, indent=2)
                print(
                    f"DEMO_SELECTION_SECONDS={sel_s:.2f} DEMO_N_NEW={n_new}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
