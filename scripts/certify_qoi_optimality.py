#!/usr/bin/env python3
"""A-posteriori "certificate" for goal-oriented (QOI) sensor designs -- HEURISTIC.

The goal-oriented D objective is not submodular (lagrangian/CERTIFICATES.md, section 4), so the number
computed here, min_S U(S), is NOT a proven upper bound on the optimum and the reported ratio is not a
certified ratio.  The singleton fallback for failed candidates (Delta_i(S) <= Delta_i(empty)) also relies
on diminishing returns.  For rigorous bounds use certificates.py / lagrangian/certify_oracle.py
(QoI-sufficient oracle, Frank-Wolfe relaxation bound).

Submodular-style bounds along prefixes of a fixed selection trajectory:

    f(∅) = 0
    Δ_i(S) = f(S ∪ {i}) - f(S)
    U(S) = f(S) + sum of the top-k remaining marginals
    ratio = f(S★) / min_S U(S)

where the QoI objective is

    f(S) = -log|I - A^{-1} H_S^T K_S^{-1} H_S|
    H_S = r_sq * B_S
    K_S = I + r_sq * C_S

As with D-opt, the top-k sum uses budget k (not k-|S|), because the unknown
optimum need not contain the checkpoint set.

Example (16 GPUs, adaptive min-U search):

  srun -n 16 --ntasks-per-node=4 --gpus-per-task=1 --gpu-bind=none \\
    python scripts/certify_qoi_optimality.py K_prior_4_2d_rebuilt.h5 \\
      --selection oed175_qoi.txt --r_sq 1e4 \\
      --h5_store_A_inv Kq_inv_prior4_1e4_2d.h5 \\
      --h5_store_B GFqs_prior_4_2d.h5 \\
      --search_min_u --search_lo 50 --search_hi 150 \\
      --output_prefix certificates/qoi175
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import h5py
import numpy as np
import torch
from mpi4py import MPI

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from cuda_device import resolve_local_rank, resolve_torch_device  # noqa: E402
from d_opt_certificate import (  # noqa: E402
    extend_cholesky_with_sensor,
    load_selection_file,
    parse_checkpoints,
    solve_triangular_leading_dim,
)
from h5_batch_io import (  # noqa: E402
    build_si_read_plan,
    load_ii_block,
    load_si_column_blocks,
)
from qoi_ops import (  # noqa: E402
    assemble_candidate_cholesky,
    compute_goal_score,
    fill_h_submatrix_pinned,
    goal_score_from_factor,
    make_fp64_slogdet_scratch,
)


def _score_kwargs(fp64_scratch):
    if fp64_scratch is None:
        return {}
    return {
        "A_inv_f64": fp64_scratch["A_inv_f64"],
        "identity_f64": fp64_scratch["identity_f64"],
        "M_core_f64": fp64_scratch["M_core_f64"],
        "M_inner_f64": fp64_scratch["M_inner_f64"],
    }


def _grow_row_bufs(need, nq, dtype, device, L_temp, H_temp, X, pinned_H):
    """Ensure QoI scratch has about `need` rows; free-before-alloc; shrink if huge."""
    if (
        L_temp is not None
        and L_temp.shape[0] >= need
        and H_temp is not None
        and H_temp.shape[0] >= need
        # Keep oversized buffers only if <2x needed (avoid holding 150-sensor
        # scratch while evaluating a 50-sensor prefix).
        and L_temp.shape[0] <= max(need * 2, need + 8 * 420)
    ):
        return L_temp, H_temp, X, pinned_H
    L_temp = H_temp = X = pinned_H = None
    if device.type == "cuda":
        torch.cuda.empty_cache()
    L_temp = torch.empty((need, need), dtype=dtype, device=device)
    H_temp = torch.empty((need, nq), dtype=dtype, device=device)
    X = torch.empty((need, nq), dtype=dtype, device=device)
    pinned_H = torch.empty((need, nq), dtype=dtype).pin_memory()
    return L_temp, H_temp, X, pinned_H


def _candidate_goal_score(
    h5_dset,
    B_np,
    A_inv,
    identity_nq,
    Nt,
    S_indices,
    cand,
    r_sq,
    device,
    dtype,
    L_S,
    L_temp,
    H_temp,
    X,
    M_core,
    pinned_H,
    fp64_scratch,
    si_plan=None,
    si_slab=None,
    pinned_Si=None,
    pinned_ii=None,
):
    """f(S ∪ {cand}) via Schur update + QoI score (same path as select_sensors)."""
    k = len(S_indices)
    temp_size = (k + 1) * Nt
    col_start = cand * Nt
    col_end = col_start + Nt
    h5_dtype = h5_dset.dtype

    if pinned_ii is None:
        pinned_ii = np.empty((Nt, Nt), dtype=h5_dtype)
    load_ii_block(h5_dset, col_start, col_end, pinned_ii)
    K_ii = torch.from_numpy(np.ascontiguousarray(pinned_ii)).to(
        device=device, dtype=dtype
    )
    if torch.is_floating_point(K_ii):
        K_ii = 0.5 * (K_ii + K_ii.T)
    K_ii.mul_(r_sq).diagonal().add_(1.0)

    L_inv_K_Si = None
    if k > 0:
        if si_plan is None:
            si_plan = build_si_read_plan(np.asarray(S_indices), Nt)
            max_rows = max(
                (e["h5_row_end"] - e["h5_row_start"] for e in si_plan), default=Nt
            )
            si_slab = np.empty((max_rows, Nt), dtype=h5_dtype)
        if pinned_Si is None:
            pinned_Si = np.empty((k * Nt, Nt), dtype=h5_dtype)
        load_si_column_blocks(
            h5_dset, col_start, col_end, Nt, pinned_Si, si_plan, slab_view=si_slab
        )
        K_Si = torch.from_numpy(np.ascontiguousarray(pinned_Si)).to(
            device=device, dtype=dtype
        )
        K_Si.mul_(r_sq)
        # L_S may be a leading principal view of a larger factor (lda > n).
        solve_triangular_leading_dim(L_S, k * Nt, K_Si)
        L_inv_K_Si = K_Si
        K_ii.addmm_(L_inv_K_Si.T, L_inv_K_Si, beta=1.0, alpha=-1.0)

    try:
        info = torch.empty((), dtype=torch.int32, device=device)
        torch.linalg.cholesky_ex(K_ii, check_errors=False, out=(K_ii, info))
        if int(info.item()) != 0:
            return float("-inf")
    except torch.linalg.LinAlgError:
        return float("-inf")

    assemble_candidate_cholesky(L_temp, L_S, L_inv_K_Si, K_ii, k, Nt)
    fill_h_submatrix_pinned(B_np, Nt, S_indices, cand, pinned_H.numpy())
    H_temp[:temp_size, :].copy_(pinned_H[:temp_size, :])
    score = compute_goal_score(
        L_temp,
        H_temp,
        A_inv,
        identity_nq,
        r_sq,
        X,
        M_core,
        temp_size,
        **_score_kwargs(fp64_scratch),
    )
    val = float(score.item()) if torch.is_tensor(score) else float(score)
    return val if np.isfinite(val) else float("-inf")


def _scan_marginals(
    h5_dset,
    B_np,
    A_inv,
    identity_nq,
    Nt,
    S_indices,
    remaining,
    f_S,
    r_sq,
    device,
    dtype,
    L_S,
    L_temp,
    H_temp,
    X,
    M_core,
    pinned_H,
    fp64_scratch,
    budget_k,
    singleton_scores,
    neg_tol,
    comm,
):
    """Return (top_sum, max_gain, n_fallback, n_clamped, n_fail) on rank 0."""
    rank = comm.Get_rank()
    size = comm.Get_size()
    k = len(S_indices)
    h5_dtype = h5_dset.dtype

    si_plan = si_slab = pinned_Si = None
    if k > 0:
        si_plan = build_si_read_plan(np.asarray(S_indices), Nt)
        max_rows = max(
            (e["h5_row_end"] - e["h5_row_start"] for e in si_plan), default=Nt
        )
        si_slab = np.empty((max_rows, Nt), dtype=h5_dtype)
        pinned_Si = np.empty((k * Nt, Nt), dtype=h5_dtype)
    pinned_ii = np.empty((Nt, Nt), dtype=h5_dtype)

    local = list(remaining)[rank::size]
    gains = []
    n_fallback = 0
    n_clamped = 0
    n_fail = 0

    for cand in local:
        f_aug = _candidate_goal_score(
            h5_dset,
            B_np,
            A_inv,
            identity_nq,
            Nt,
            S_indices,
            cand,
            r_sq,
            device,
            dtype,
            L_S,
            L_temp,
            H_temp,
            X,
            M_core,
            pinned_H,
            fp64_scratch,
            si_plan=si_plan,
            si_slab=si_slab,
            pinned_Si=pinned_Si,
            pinned_ii=pinned_ii,
        )
        if not np.isfinite(f_aug):
            # Fallback Δ_i(S) <= Δ_i(∅) = f({i}): diminishing returns, i.e. assumes submodularity
            # (NOT implied by monotonicity; not valid for this objective in general)
            if singleton_scores is not None and np.isfinite(singleton_scores[cand]):
                raw = float(singleton_scores[cand])
                n_fallback += 1
            else:
                n_fail += 1
                continue
        else:
            raw = f_aug - f_S

        if raw < -neg_tol:
            if singleton_scores is not None and np.isfinite(singleton_scores[cand]):
                raw = float(singleton_scores[cand])
                n_fallback += 1
            else:
                n_fail += 1
                continue
        if raw < 0.0:
            raw = 0.0
            n_clamped += 1
        gains.append(raw)

    gathered = comm.gather(gains, root=0)
    stats = comm.gather((n_fallback, n_clamped, n_fail, len(local)), root=0)
    if rank != 0:
        return None, None, 0, 0, 0

    all_gains = [g for part in gathered for g in part]
    n_fallback = int(sum(s[0] for s in stats))
    n_clamped = int(sum(s[1] for s in stats))
    n_fail = int(sum(s[2] for s in stats))
    n_remaining = int(sum(s[3] for s in stats))
    if n_fail > 0 or len(all_gains) != n_remaining:
        return None, None, n_fallback, n_clamped, n_fail

    n_take = min(budget_k, len(all_gains))
    top = sorted(all_gains, reverse=True)[:n_take]
    top_sum = float(sum(top))
    max_gain = float(top[0]) if top else 0.0
    return top_sum, max_gain, n_fallback, n_clamped, n_fail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("h5_store", type=str, help="HDF5 signal covariance C")
    parser.add_argument("--selection", type=str, required=True)
    parser.add_argument("--r_sq", type=float, required=True)
    parser.add_argument("--h5_store_A_inv", type=str, required=True)
    parser.add_argument("--h5_store_B", type=str, required=True)
    parser.add_argument("--budget", type=int, default=None)
    parser.add_argument("--precision", choices=["single", "double"], default="single")
    parser.add_argument(
        "--checkpoint_stride",
        type=int,
        default=None,
        help="Evaluate U(S) every N sensors along the selection (plus 0 and k).",
    )
    parser.add_argument(
        "--checkpoints",
        type=int,
        nargs="*",
        default=None,
        help="Explicit prefix lengths (in addition to stride / defaults).",
    )
    parser.add_argument(
        "--search_min_u",
        action="store_true",
        help="Binary-search the unimodal valley of U(S) down to single-sensor steps.",
    )
    parser.add_argument(
        "--search_lo",
        type=int,
        default=None,
        help="Lower end of adaptive search bracket (default: 0).",
    )
    parser.add_argument(
        "--search_hi",
        type=int,
        default=None,
        help="Upper end of adaptive search bracket (default: budget k).",
    )
    parser.add_argument(
        "--neg_tol",
        type=float,
        default=1e-4,
        help="Treat marginals above -neg_tol as numerical noise (clamp to 0).",
    )
    parser.add_argument("--output_prefix", type=str, default="qoi_certificate")
    args = parser.parse_args()

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    local_rank = resolve_local_rank(rank)
    device = resolve_torch_device(local_rank)
    dtype = torch.float64 if args.precision == "double" else torch.float32

    selected, _cum = load_selection_file(args.selection)
    if args.budget is not None:
        selected = selected[: args.budget]
    budget_k = len(selected)
    if args.search_min_u:
        lo0 = 0 if args.search_lo is None else max(0, args.search_lo)
        hi0 = budget_k if args.search_hi is None else min(budget_k, args.search_hi)
        if lo0 > hi0:
            raise SystemExit(f"search_lo={lo0} > search_hi={hi0}")
        cps = []  # filled by adaptive planner
        search_lo, search_hi = lo0, hi0
    else:
        search_lo = search_hi = None
        cps = parse_checkpoints(
            len(selected),
            budget_k,
            checkpoints=args.checkpoints,
            checkpoint_stride=args.checkpoint_stride,
        )

    with h5py.File(args.h5_store, mode="r", rdcc_nbytes=0) as h5_file:
        dset = "K_matrix" if "K_matrix" in h5_file else list(h5_file.keys())[0]
        h5_dset = h5_file[dset]
        Nt = int(h5_dset.chunks[0])
        Nd = h5_dset.shape[0] // Nt

        with h5py.File(args.h5_store_A_inv, mode="r", rdcc_nbytes=0) as h5_a:
            da = "A_inv" if "A_inv" in h5_a else list(h5_a.keys())[0]
            A_inv_np = h5_a[da][:]
        with h5py.File(args.h5_store_B, mode="r", rdcc_nbytes=0) as h5_b:
            db = "B" if "B" in h5_b else list(h5_b.keys())[0]
            B_np = h5_b[db][:]

        nq = A_inv_np.shape[0]
        A_inv = torch.from_numpy(A_inv_np).to(device=device, dtype=dtype)
        identity_nq = torch.eye(nq, device=device, dtype=dtype)
        fp64_scratch = make_fp64_slogdet_scratch(A_inv, device=device)
        del A_inv_np

        if rank == 0:
            print(
                f"QoI certificate: Nd={Nd}, Nt={Nt}, Nq={nq}, k={budget_k}, "
                f"r_sq={args.r_sq}, precision={args.precision}, ranks={size}",
                flush=True,
            )
            if args.search_min_u:
                print(
                    f"Adaptive min-U search on [|S|={search_lo}, {search_hi}] "
                    f"(binary search to single-sensor resolution).",
                    flush=True,
                )
            else:
                print(f"Checkpoints: {cps}", flush=True)

        L_temp = H_temp = X = pinned_H = None
        M_core = torch.empty((nq, nq), dtype=dtype, device=device)
        L_empty = torch.empty((0, 0), device=device, dtype=dtype)

        if rank == 0:
            print("Precomputing singleton gains f({i})...", flush=True)
        L_temp, H_temp, X, pinned_H = _grow_row_bufs(
            Nt, nq, dtype, device, L_temp, H_temp, X, pinned_H
        )
        my_cands = list(range(rank, Nd, size))
        local_sing = []
        for c in my_cands:
            s = _candidate_goal_score(
                h5_dset,
                B_np,
                A_inv,
                identity_nq,
                Nt,
                [],
                c,
                args.r_sq,
                device,
                dtype,
                L_empty,
                L_temp,
                H_temp,
                X,
                M_core,
                pinned_H,
                fp64_scratch,
            )
            local_sing.append(s)
        gathered = comm.gather(local_sing, root=0)
        if rank == 0:
            singleton_scores = np.full(Nd, np.nan, dtype=np.float64)
            for r, scores in enumerate(gathered):
                for j, s in enumerate(scores):
                    singleton_scores[r + j * size] = s
            n_finite = int(np.isfinite(singleton_scores).sum())
            print(f"Singleton gains OK for {n_finite}/{Nd} candidates.", flush=True)
        else:
            singleton_scores = None
        singleton_scores = comm.bcast(singleton_scores, root=0)

        _sel, stored_objs = load_selection_file(args.selection)
        if args.budget is not None:
            stored_objs = stored_objs[: args.budget]

        # f(S*) from the selection file (same values select_sensors wrote) — avoids
        # a 175-sensor contiguous factor + cholesky_solve peak on top of L_full.
        if stored_objs is not None and len(stored_objs) >= budget_k:
            f_star = float(stored_objs[budget_k - 1])
        else:
            f_star = None

        # Only factor up to the largest prefix we plan to scan. Building L for
        # k=175 (~22 GiB) plus a contiguous prefix copy plus L_temp OOMs at |S|=150.
        if args.search_min_u:
            L_cap = int(search_hi)
        else:
            L_cap = max(cps) if cps else budget_k
        L_cap = max(L_cap, 1)

        L_temp = H_temp = X = pinned_H = None
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if rank == 0:
            print(
                f"Building Cholesky through |S|={L_cap} "
                f"({L_cap * Nt} x {L_cap * Nt}); f(S*)={f_star}",
                flush=True,
            )
        L_full = torch.empty((0, 0), device=device, dtype=dtype)
        prefix_build: list[int] = []

        def _ensure_L(up_to: int):
            """Grow L_full / prefix_build through selected[:up_to]."""
            nonlocal L_full, L_cap
            up_to = min(int(up_to), budget_k)
            if up_to <= len(prefix_build):
                return
            # Drop scan scratch while growing L (free-before-alloc).
            nonlocal L_temp, H_temp, X, pinned_H, L_S_contig
            L_temp = H_temp = X = pinned_H = L_S_contig = None
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if rank == 0 and up_to > L_cap:
                print(
                    f"Extending Cholesky {len(prefix_build)} → {up_to} "
                    f"({up_to * Nt} x {up_to * Nt})...",
                    flush=True,
                )
            for new_s in selected[len(prefix_build) : up_to]:
                L_full, _ = extend_cholesky_with_sensor(
                    h5_dset,
                    Nt,
                    L_full,
                    prefix_build,
                    new_s,
                    device,
                    args.r_sq,
                    dtype,
                )
                prefix_build.append(new_s)
            L_cap = max(L_cap, up_to)

        L_S_contig = None
        _ensure_L(L_cap)
        if rank == 0:
            print(f"Cholesky ready through |S|={len(prefix_build)}.", flush=True)

        cache: dict[int, dict] = {}
        rows: list[dict] = []
        u_best = float("inf")
        best_cp = None

        def _prefix_factor(cp: int):
            """Factor storage for selected[:cp]: always L_full (strided-safe TRSM)."""
            nonlocal L_S_contig, L_temp, H_temp, X, pinned_H
            if cp == 0:
                L_S_contig = None
                return L_empty
            _ensure_L(cp)
            # Drop any old contiguous clone — Schur uses solve_triangular_leading_dim.
            L_S_contig = None
            return L_full

        def _f_of_prefix(cp: int):
            """Prefer select_sensors checkpoint value (exact for this trajectory)."""
            if cp == 0:
                return 0.0
            if stored_objs is not None and len(stored_objs) >= cp:
                return float(stored_objs[cp - 1])
            # Rare fallback: live score (allocates H/X — keep L_temp cleared).
            L_S = _prefix_factor(cp)
            f_S = goal_score_from_factor(
                L_S,
                B_np,
                selected[:cp],
                Nt,
                args.r_sq,
                A_inv,
                identity_nq,
                device,
                dtype,
                fp64_scratch=fp64_scratch,
            )
            return float(f_S) if np.isfinite(f_S) else float("-inf")

        def eval_checkpoint(cp: int):
            """Compute and cache U(selected[:cp]); returns row dict (all ranks)."""
            nonlocal L_temp, H_temp, X, pinned_H, u_best, best_cp, L_S_contig
            if cp in cache:
                return cache[cp]

            prefix = selected[:cp]
            f_S = _f_of_prefix(cp)
            if not np.isfinite(f_S):
                row = {
                    "k_prefix": cp,
                    "f_S": f_S,
                    "U_S": None,
                    "top_marginal_sum": None,
                    "max_marginal": None,
                    "n_fallback": 0,
                    "n_clamped": 0,
                    "n_fail": -1,
                    "valid": False,
                }
                cache[cp] = row
                if rank == 0:
                    print(f"Checkpoint |S|={cp}: f(S) non-finite; skip", flush=True)
                return row

            scan_need = Nt if cp == 0 else (cp + 1) * Nt
            # Materialize L_S first (may free scratch), then grow scan buffers.
            L_S = _prefix_factor(cp)
            L_temp, H_temp, X, pinned_H = _grow_row_bufs(
                scan_need, nq, dtype, device, L_temp, H_temp, X, pinned_H
            )
            # If grow freed nothing but _prefix_factor returned L_full, OK.
            # If grow reallocated and we had L_S_contig, it still exists.
            if cp > 0 and (L_S is None or (L_S is not L_full and L_S.shape[0] != cp * Nt)):
                L_S = _prefix_factor(cp)

            remaining = [i for i in range(Nd) if i not in set(prefix)]
            if rank == 0:
                print(
                    f"Checkpoint |S|={cp}: f(S)={f_S:.6e}; "
                    f"scanning {len(remaining)} candidates...",
                    flush=True,
                )

            if cp == 0:
                if rank == 0:
                    finite = [float(s) for s in singleton_scores if np.isfinite(s)]
                    top = sorted(finite, reverse=True)[:budget_k]
                    top_sum = float(sum(top))
                    max_gain = float(top[0]) if top else 0.0
                    n_fallback = n_clamped = n_fail = 0
                else:
                    top_sum = max_gain = None
                    n_fallback = n_clamped = n_fail = 0
            else:
                top_sum, max_gain, n_fallback, n_clamped, n_fail = _scan_marginals(
                    h5_dset,
                    B_np,
                    A_inv,
                    identity_nq,
                    Nt,
                    prefix,
                    remaining,
                    f_S,
                    args.r_sq,
                    device,
                    dtype,
                    L_S,
                    L_temp,
                    H_temp,
                    X,
                    M_core,
                    pinned_H,
                    fp64_scratch,
                    budget_k,
                    singleton_scores,
                    args.neg_tol,
                    comm,
                )

            if rank == 0:
                if top_sum is None:
                    print(
                        f"  |S|={cp}: INVALID bound (failures={n_fail})",
                        flush=True,
                    )
                    row = {
                        "k_prefix": cp,
                        "f_S": f_S,
                        "U_S": None,
                        "top_marginal_sum": None,
                        "max_marginal": None,
                        "n_fallback": n_fallback,
                        "n_clamped": n_clamped,
                        "n_fail": n_fail,
                        "valid": False,
                    }
                else:
                    U_S = f_S + top_sum
                    print(
                        f"  |S|={cp}: U(S)={U_S:.6e} "
                        f"(f={f_S:.6e} + topk={top_sum:.6e}; "
                        f"fallback={n_fallback}, clamp={n_clamped})",
                        flush=True,
                    )
                    row = {
                        "k_prefix": cp,
                        "f_S": f_S,
                        "U_S": U_S,
                        "top_marginal_sum": top_sum,
                        "max_marginal": max_gain,
                        "n_fallback": n_fallback,
                        "n_clamped": n_clamped,
                        "n_fail": n_fail,
                        "valid": True,
                    }
                    if U_S < u_best:
                        u_best = U_S
                        best_cp = cp
            else:
                row = {
                    "k_prefix": cp,
                    "f_S": f_S,
                    "U_S": None,
                    "valid": False,
                }

            payload = comm.bcast(
                (
                    row.get("valid", False),
                    row.get("U_S"),
                    row.get("f_S"),
                    n_fallback if rank == 0 else 0,
                    n_clamped if rank == 0 else 0,
                    n_fail if rank == 0 else 0,
                    top_sum if rank == 0 else None,
                    max_gain if rank == 0 else None,
                ),
                root=0,
            )
            (
                valid,
                U_S_b,
                f_S_b,
                n_fallback,
                n_clamped,
                n_fail,
                top_sum,
                max_gain,
            ) = payload
            row = {
                "k_prefix": cp,
                "f_S": f_S_b,
                "U_S": U_S_b,
                "top_marginal_sum": top_sum,
                "max_marginal": max_gain,
                "n_fallback": n_fallback,
                "n_clamped": n_clamped,
                "n_fail": n_fail,
                "valid": bool(valid),
            }
            if rank != 0 and valid and U_S_b is not None and U_S_b < u_best:
                u_best = U_S_b
                best_cp = cp
            cache[cp] = row
            return row

        def u_or_inf(cp: int) -> float:
            row = eval_checkpoint(cp)
            if row["valid"] and row["U_S"] is not None:
                return float(row["U_S"])
            return float("inf")

        if f_star is None:
            f_star = float("nan")
        f_star = comm.bcast(f_star, root=0)
        if rank == 0:
            print(f"f(S*) = {f_star:.6e} (from selection file)", flush=True)
        eval_checkpoint(0)

        if args.search_min_u:
            lo, hi = int(search_lo), int(search_hi)
            eval_checkpoint(lo)
            if hi != lo:
                eval_checkpoint(hi)

            if rank == 0:
                print(
                    f"Binary-searching min U(S) on [{lo}, {hi}] "
                    f"(compare U(mid) vs U(mid+1); single-sensor resolution)...",
                    flush=True,
                )

            def _binsearch_min(lo_b: int, hi_b: int) -> int:
                while hi_b - lo_b > 1:
                    mid = (lo_b + hi_b) // 2
                    u_mid = u_or_inf(mid)
                    u_mid1 = u_or_inf(mid + 1)
                    if rank == 0:
                        print(
                            f"  compare |S|={mid}: U={u_mid:.6e} vs "
                            f"|S|={mid + 1}: U={u_mid1:.6e}",
                            flush=True,
                        )
                    if u_mid <= u_mid1:
                        hi_b = mid
                    else:
                        lo_b = mid + 1
                return lo_b

            best = _binsearch_min(lo, hi)
            # Local polish: evaluate neighbors in case of flat/noisy U.
            for cp in range(max(0, best - 2), min(budget_k, best + 2) + 1):
                eval_checkpoint(cp)

            if rank == 0:
                best = min(
                    (c for c, r in cache.items() if r.get("valid")),
                    key=lambda c: cache[c]["U_S"],
                )
            else:
                best = None
            best = comm.bcast(best, root=0)

            if best == search_lo and search_lo > 0:
                new_lo = max(0, search_lo - max(25, (search_hi - search_lo) // 2))
                if rank == 0:
                    print(
                        f"Min at lower wall |S|={best}; expanding to "
                        f"[{new_lo}, {best}]",
                        flush=True,
                    )
                best = _binsearch_min(new_lo, best)
            elif best == search_hi and search_hi < budget_k:
                new_hi = min(
                    budget_k, search_hi + max(25, (search_hi - search_lo) // 2)
                )
                if rank == 0:
                    print(
                        f"Min at upper wall |S|={best}; expanding to "
                        f"[{best}, {new_hi}]",
                        flush=True,
                    )
                best = _binsearch_min(best, new_hi)

            for cp in range(max(0, best - 2), min(budget_k, best + 2) + 1):
                eval_checkpoint(cp)
            cps = sorted(cache.keys())
        else:
            for cp in cps:
                if cp == 0:
                    continue
                eval_checkpoint(cp)

        rows = [cache[c] for c in sorted(cache.keys())]

        # Recompute best from cache (all ranks)
        u_best = float("inf")
        best_cp = None
        for c, r in cache.items():
            if r.get("valid") and r.get("U_S") is not None and r["U_S"] < u_best:
                u_best = float(r["U_S"])
                best_cp = c

        if rank == 0:
            empty_row = cache.get(0)
            U_empty = (
                empty_row["U_S"] if empty_row and empty_row.get("valid") else None
            )
            if u_best < float("inf") and f_star and f_star > 0:
                ratio = f_star / u_best
                gap = u_best - f_star
            else:
                ratio = float("nan")
                gap = float("nan")

            summary = {
                "objective": "qoi",
                "f_formula": "-log|I - A_inv @ (H^T K^{-1} H)| with H=r_sq*B",
                "checkpoints": cps,
                "search_min_u": bool(args.search_min_u),
                "search_bracket": [search_lo, search_hi] if args.search_min_u else None,
                "best_bound_checkpoint": best_cp,
                "budget_k": budget_k,
                "f_star": float(f_star) if f_star is not None else None,
                "U_best": u_best if u_best < float("inf") else None,
                "U_empty": U_empty,
                "certified_ratio": ratio,
                "absolute_gap_bound": gap,
                "r_sq": args.r_sq,
                "precision": args.precision,
                "selection": args.selection,
                "checkpoint_rows": rows,
                "rigorous": False,
                "notes": [
                    "HEURISTIC: goal-oriented D is not submodular, so U(S) is not a proven bound "
                    "(see lagrangian/CERTIFICATES.md).",
                    "U(S)=f(S)+sum of top-k remaining marginals Δ_i(S).",
                    "Top-k uses budget k (not k-|S|), matching d_opt_certificate.",
                    "Failed Schur/QoI evals fall back to singleton Δ_i(∅)=f({i}).",
                    "Full L built once; prefixes use contiguous leading principal submatrices.",
                    (
                        "Adaptive binary search for min U(S) (unimodal valley)."
                        if args.search_min_u
                        else "Fixed checkpoint list / stride."
                    ),
                ],
            }
            out_json = f"{args.output_prefix}_summary.json"
            out_csv = f"{args.output_prefix}_checkpoints.csv"
            os.makedirs(os.path.dirname(out_json) or ".", exist_ok=True)
            with open(out_json, "w") as f:
                json.dump(summary, f, indent=2)
            if rows:
                with open(out_csv, "w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                    writer.writeheader()
                    writer.writerows(rows)
            print(
                json.dumps(
                    {k: v for k, v in summary.items() if k != "checkpoint_rows"},
                    indent=2,
                )
            )
            print(f"Wrote {out_json}")
            if rows:
                print(f"Wrote {out_csv}")


if __name__ == "__main__":
    main()
