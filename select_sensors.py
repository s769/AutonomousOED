import h5py
import torch
import numpy as np
from mpi4py import MPI
from tqdm import tqdm
import argparse
import math
import os

from cuda_device import resolve_local_rank, resolve_torch_device
from h5_batch_io import build_si_read_plan, load_ii_block, load_si_column_blocks
from pipelined_loader import PipelinedLoader
from qoi_ops import (
    assemble_candidate_cholesky,
    compute_goal_score,
    fill_h_submatrix_pinned,
)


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
        choices=["doptimal", "qoi"],
        default="doptimal",
        help="Greedy objective: D-optimal log|K_S| or goal-oriented QOI.",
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
        help="HDF5 path to B = G @ F_q (required for --objective qoi).",
    )
    args = parser.parse_args()

    if args.objective == "qoi" and (not args.h5_store_A_inv or not args.h5_store_B):
        raise ValueError("--objective qoi requires --h5_store_A_inv and --h5_store_B")

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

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
            if rank == 0:
                print(f"QOI matrices loaded (Nq={Nq_dim}).")
        except Exception as e:
            if rank == 0:
                print(f"Error opening QOI HDF5 stores: {e}")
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
    L_S_global = torch.zeros((max_size, max_size), device=device, dtype=compute_dtype)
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

    L_temp_bufs = None
    pinned_H = None
    H_temp_bufs = None
    X_bufs = None
    M_core_bufs = None
    if args.objective == "qoi":
        L_temp_bufs = [
            torch.empty((max_size, max_size), dtype=compute_dtype, device=device)
            for _ in range(2)
        ]
        pinned_H = [
            torch.empty((max_size, Nq_dim), dtype=compute_dtype).pin_memory()
            for _ in range(2)
        ]
        H_temp_bufs = [
            torch.empty((max_size, Nq_dim), dtype=compute_dtype, device=device)
            for _ in range(2)
        ]
        X_bufs = [
            torch.empty((max_size, Nq_dim), dtype=compute_dtype, device=device)
            for _ in range(2)
        ]
        M_core_bufs = [
            torch.empty((Nq_dim, Nq_dim), dtype=compute_dtype, device=device)
            for _ in range(2)
        ]

    # Explicit CUDA streams for overlap
    streams = []
    gpu_done_events = []
    if device.type == "cuda":
        streams = [torch.cuda.Stream(device=device) for _ in range(2)]
        gpu_done_events = [torch.cuda.Event() for _ in range(2)]
        for e, stream in zip(gpu_done_events, streams):
            e.record(stream)

    if rank == 0:
        cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "(unset)")
        obj_label = "QOI Goal-Oriented" if args.objective == "qoi" else "D-Optimal"
        print(f"--- Low-Memory Pipelined {obj_label} Selection (Rank 0 on {device}) ---")
        print(
            f"MPI size={size}, local_rank={local_rank}, "
            f"CUDA_VISIBLE_DEVICES={cuda_visible}"
        )
        if args.restart_from:
            try:
                loaded = np.loadtxt(args.restart_from)
                if loaded.ndim == 1:
                    loaded = loaded.reshape(1, -1)
                S_indices = loaded[:, 0].astype(int).tolist()
                log_dets = loaded[:, 1].tolist()
                print(f"Loaded {len(S_indices)} sensors.")
            except Exception as e:
                print(f"Restart failed: {e}. Starting fresh.")
                S_indices = []

    S_indices = comm.bcast(S_indices, root=0)

    if len(S_indices) > 0:
        if rank == 0:
            print("Rebuilding Cholesky factor...")
        K_S_rebuilt = build_k_submatrix_from_h5(
            h5_dset, Nt, S_indices, device, args.r_sq, compute_dtype
        )
        torch.linalg.cholesky(K_S_rebuilt, out=K_S_rebuilt)

        current_k_size = len(S_indices) * Nt
        L_S_global[:current_k_size, :current_k_size] = K_S_rebuilt
        L_S = L_S_global[:current_k_size, :current_k_size]

        if args.objective == "doptimal":
            current_log_det = 2 * torch.sum(torch.log(torch.diag(L_S)))
        elif rank == 0 and log_dets:
            current_log_det = log_dets[-1]
        del K_S_rebuilt
        torch.cuda.empty_cache()

    if rank == 0:
        pbar = tqdm(total=args.budget, initial=len(S_indices), desc="Selecting")

    try:
        for k in range(len(S_indices), args.budget):
            valid_candidates = [
                i for i in local_candidate_indices if i not in S_indices
            ]
            actual_evals = len(valid_candidates)

            # Double-buffered trackers to prevent stream race conditions
            best_tracker_gpu = [
                torch.tensor([-float("inf"), -1.0], dtype=compute_dtype, device=device)
                for _ in range(2)
            ]
            failure_count_gpu = [
                torch.tensor([0], dtype=torch.int32, device=device) for _ in range(2)
            ]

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

                if args.objective == "qoi":
                    fill_h_submatrix_pinned(
                        B_np, Nt, S_indices, i, pinned_H[curr_b].numpy()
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
                        # Strict In-Place Solve
                        torch.linalg.solve_triangular(
                            L_S, curr_Si_math, upper=False, out=curr_Si_math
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
                        assemble_candidate_cholesky(
                            L_temp_bufs[curr_b],
                            L_S,
                            curr_Si_math if k > 0 else None,
                            K_ii_gpu_math[curr_b],
                            k,
                            Nt,
                        )
                        H_temp_bufs[curr_b][:temp_size, :].copy_(
                            pinned_H[curr_b][:temp_size, :], non_blocking=True
                        )
                        current_score = compute_goal_score(
                            L_temp_bufs[curr_b],
                            H_temp_bufs[curr_b],
                            A_inv,
                            identity_nq,
                            args.r_sq,
                            X_bufs[curr_b],
                            M_core_bufs[curr_b],
                            temp_size,
                        )

                    is_better = current_score > best_tracker_gpu[curr_b][0]
                    best_tracker_gpu[curr_b][0] = torch.where(
                        is_better, current_score, best_tracker_gpu[curr_b][0]
                    )
                    best_tracker_gpu[curr_b][1] = torch.where(
                        is_better,
                        torch.tensor(float(i), device=device, dtype=compute_dtype),
                        best_tracker_gpu[curr_b][1],
                    )

                    failure_count_gpu[curr_b] += (dummy_info[curr_b] > 0).to(
                        torch.int32
                    )

                    gpu_done_events[curr_b].record(streams[curr_b])

            loader.wait()
            if device.type == "cuda":
                torch.cuda.synchronize()

            # Reduce the two stream trackers to find local best
            score_0, cand_0 = (
                best_tracker_gpu[0][0].item(),
                best_tracker_gpu[0][1].item(),
            )
            score_1, cand_1 = (
                best_tracker_gpu[1][0].item(),
                best_tracker_gpu[1][1].item(),
            )

            if score_0 >= score_1:
                local_best_score = score_0
                local_best_candidate = int(cand_0)
            else:
                local_best_score = score_1
                local_best_candidate = int(cand_1)

            local_failures = failure_count_gpu[0].item() + failure_count_gpu[1].item()

            local_result = np.array(
                [local_best_score, local_best_candidate, local_failures], dtype="d"
            )

            global_results = np.empty([size, 3], dtype="d") if rank == 0 else None
            comm.Gather(local_result, global_results, root=0)

            best_candidate_idx = -1
            new_gain = 0.0

            if rank == 0:
                best_worker = np.argmax(global_results[:, 0])
                new_gain = global_results[best_worker, 0]
                best_candidate_idx = int(global_results[best_worker, 1])

                if args.verbose:
                    mem_used = (
                        torch.cuda.max_memory_allocated(device) / 1e9
                        if torch.cuda.is_available()
                        else 0
                    )
                    print(
                        f"Iter {k + 1}: Selected {best_candidate_idx} (Gain: {new_gain:.4f}, GPU Peak: {mem_used:.2f}GB)"
                    )

            best_candidate_idx = comm.bcast(best_candidate_idx, root=0)
            new_gain = comm.bcast(new_gain, root=0)

            if best_candidate_idx == -1:
                if rank == 0:
                    print("No valid candidate found.")
                break

            S_indices.append(best_candidate_idx)
            if args.objective == "doptimal":
                current_log_det += new_gain
            else:
                current_log_det = new_gain

            # --- ONE-TIME SYNCHRONOUS L_S UPDATE ---
            col_start = best_candidate_idx * Nt
            col_end = col_start + Nt

            pinned_ii_new = torch.empty((Nt, Nt), dtype=torch_h5_dtype).pin_memory()
            load_ii_block(h5_dset, col_start, col_end, pinned_ii_new.numpy())

            K_ii_new = torch.empty((Nt, Nt), dtype=compute_dtype, device=device)
            K_ii_new.copy_(pinned_ii_new, non_blocking=device.type == "cuda")
            K_ii_new.mul_(args.r_sq).diagonal().add_(1.0)

            if k == 0:
                torch.linalg.cholesky(K_ii_new, out=K_ii_new)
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

                # Strict In-Place Math for Synchronous Update
                torch.linalg.solve_triangular(L_S, K_Si_new, upper=False, out=K_Si_new)
                K_ii_new.addmm_(K_Si_new.T, K_Si_new, beta=1.0, alpha=-1.0)
                torch.linalg.cholesky(K_ii_new, out=K_ii_new)

                L_S_global[k * Nt : (k + 1) * Nt, : k * Nt] = K_Si_new.T
                L_S_global[k * Nt : (k + 1) * Nt, k * Nt : (k + 1) * Nt] = K_ii_new

                L_S = L_S_global[: (k + 1) * Nt, : (k + 1) * Nt]
                del K_Si_new

            del K_ii_new

            if rank == 0:
                pbar.update(1)
                log_dets.append(
                    current_log_det.item()
                    if torch.is_tensor(current_log_det)
                    else current_log_det
                )

                if (k + 1) % 10 == 0:
                    save_arr = np.array(list(zip(S_indices, log_dets)), dtype="d")
                    np.savetxt(args.checkpoint_file, save_arr, fmt="%d %.18e")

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


if __name__ == "__main__":
    main()
