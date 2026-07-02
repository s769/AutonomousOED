from mpi4py import MPI
import torch
import torch.cuda.nvtx as nvtx  # NVTX markers for Nsight Systems profiling
import argparse
import numpy as np
import os
import gc
import h5py
import math
from tqdm import tqdm

from cuda_device import resolve_local_rank, resolve_torch_device
from h5_batch_io import build_si_read_plan, load_ii_block, load_si_column_blocks
from pipelined_loader import PipelinedLoader
from qoi_ops import (
    allocate_qoi_candidate_buffers,
    fill_h_submatrix_pinned,
    score_goal_from_schur_buffers,
)


def cleanup():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_benchmark(
    filename,
    h5_path,
    total_candidates,
    Nt,
    k,
    runs,
    max_evals,
    r_sq,
    seed_s,
    seed_candidates,
    objective="doptimal",
    h5_store_a_inv=None,
    h5_store_b=None,
):
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    if not torch.cuda.is_available():
        if rank == 0:
            print("CUDA is not available!")
        comm.Abort()

    local_rank = resolve_local_rank(rank)
    device = resolve_torch_device(local_rank=local_rank, mpi_rank=rank)
    torch.cuda.set_device(device)
    dtype = torch.float32

    local_candidates = total_candidates // size
    actual_evals = local_candidates
    if max_evals > 0:
        actual_evals = min(local_candidates, max_evals)

    if actual_evals == 0:
        if rank == 0:
            print("Error: No candidates to evaluate. Check scaling parameters.")
        comm.Abort()

    cleanup()

    # ---------------------------------------------------------
    # 1. OPEN HDF5 & DETECT NATIVE DTYPES (POSIX I/O)
    # ---------------------------------------------------------
    if rank == 0:
        print(f"Opening HDF5 store at: {h5_path}")
        print(
            f"Ranks: {size} | Local pool: {local_candidates} | Actually evaluating: {actual_evals}"
        )

    try:
        # Standard POSIX reads
        h5_file = h5py.File(h5_path, mode="r", rdcc_nbytes=0)
        dset_name = "K_matrix" if "K_matrix" in h5_file else list(h5_file.keys())[0]
        h5_dset = h5_file[dset_name]
        total_h5_cols = h5_dset.shape[1]
        Nd = total_h5_cols // Nt

        h5_dtype = h5_dset.dtype
        torch_h5_dtype = torch.float64 if h5_dtype == np.float64 else torch.float32

    except Exception as e:
        if rank == 0:
            print(f"Error opening HDF5: {e}")
        comm.Abort()

    b_np = None
    a_inv = None
    identity_nq = None
    nq_dim = 0
    qoi_bufs = None
    if objective == "qoi":
        if not h5_store_a_inv or not h5_store_b:
            if rank == 0:
                print("Error: QOI scaling requires --h5_store_A_inv and --h5_store_B")
            comm.Abort()
        if rank == 0:
            print("Pre-loading B and A_inv on each rank...")
        with h5py.File(h5_store_a_inv, mode="r", rdcc_nbytes=0) as h5_a:
            dset_a = "A_inv" if "A_inv" in h5_a else list(h5_a.keys())[0]
            a_inv_np = h5_a[dset_a][:]
        with h5py.File(h5_store_b, mode="r", rdcc_nbytes=0) as h5_b:
            dset_b = "B" if "B" in h5_b else list(h5_b.keys())[0]
            b_np = h5_b[dset_b][:]
        nq_dim = a_inv_np.shape[0]
        a_inv = torch.from_numpy(a_inv_np).to(device=device, dtype=dtype)
        identity_nq = torch.eye(nq_dim, device=device, dtype=dtype)
        qoi_bufs = allocate_qoi_candidate_buffers(
            (k + 1) * Nt, nq_dim, dtype, device, num_buffers=2
        )

    # Setup zero-copy memory pipeline & streams
    current_size = k * Nt

    L_S_cpu = torch.eye(current_size, dtype=dtype) * math.sqrt(r_sq)
    L_S = L_S_cpu.to(device)

    needs_cast = torch_h5_dtype != dtype

    # Stage 1: Pinned CPU Memory (Source for H2D Transfers)
    pinned_Si = [
        torch.empty((current_size, Nt), dtype=torch_h5_dtype).pin_memory()
        for _ in range(2)
    ]
    pinned_ii = [
        torch.empty((Nt, Nt), dtype=torch_h5_dtype).pin_memory() for _ in range(2)
    ]

    # Stage 2: GPU Memory (Double Buffered)
    K_Si_gpu_raw = [
        torch.empty((current_size, Nt), dtype=torch_h5_dtype, device=device)
        for _ in range(2)
    ]
    K_ii_gpu_raw = [
        torch.empty((Nt, Nt), dtype=torch_h5_dtype, device=device) for _ in range(2)
    ]

    K_Si_gpu_math = (
        [torch.empty((current_size, Nt), dtype=dtype, device=device) for _ in range(2)]
        if needs_cast
        else K_Si_gpu_raw
    )
    K_ii_gpu_math = (
        [torch.empty((Nt, Nt), dtype=dtype, device=device) for _ in range(2)]
        if needs_cast
        else K_ii_gpu_raw
    )

    dummy_info = [torch.empty((), dtype=torch.int32, device=device) for _ in range(2)]

    # Setup isolated CUDA streams for overlap
    streams = [torch.cuda.Stream(device=device) for _ in range(2)]

    start_events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    end_events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]

    gpu_done_events = [torch.cuda.Event() for _ in range(2)]
    for e in gpu_done_events:
        e.record()

    np.random.seed(seed_s)
    mock_S_indices = np.random.choice(Nd, k, replace=False)
    si_read_plan = build_si_read_plan(mock_S_indices, Nt)
    max_si_rows = max(
        (entry["h5_row_end"] - entry["h5_row_start"] for entry in si_read_plan),
        default=Nt,
    )
    si_slab = torch.empty((max_si_rows, Nt), dtype=torch_h5_dtype).pin_memory()
    si_slab_np = si_slab.numpy()
    if rank == 0:
        print(
            f"Batched HDF5 reads: {len(si_read_plan)} hyperslabs for {k} sensor rows "
            f"(was {k} per candidate)"
        )
    valid_pool = np.setdiff1d(np.arange(Nd), mock_S_indices)

    np.random.seed(seed_candidates)
    global_random_sequence = np.random.choice(
        valid_pool, size=total_candidates, replace=True
    )

    start_idx = rank * local_candidates
    local_random_sequence = global_random_sequence[start_idx : start_idx + actual_evals]

    def load_candidate_to_buffer(c_idx, buf_idx):
        t0 = MPI.Wtime()
        col_start = local_random_sequence[c_idx] * Nt
        col_end = col_start + Nt

        np_Si_pinned_view = pinned_Si[buf_idx].numpy()
        np_ii_pinned_view = pinned_ii[buf_idx].numpy()

        load_si_column_blocks(
            h5_dset,
            col_start,
            col_end,
            Nt,
            np_Si_pinned_view,
            si_read_plan,
            slab_view=si_slab_np,
        )
        load_ii_block(h5_dset, col_start, col_end, np_ii_pinned_view)

        return MPI.Wtime() - t0

    global_best_io = float("inf")
    global_best_comp = float("inf")
    global_best_wall = float("inf")
    global_best_imbalance = float("inf")
    global_best_comm = float("inf")

    for r in range(runs):
        comm.Barrier()

        local_io_time = 0.0
        local_compute_time = 0.0

        # Split score trackers to prevent stream write collisions
        local_best_score_gpu = [
            torch.tensor([-float("inf")], dtype=dtype, device=device) for _ in range(2)
        ]

        t_wall_start = MPI.Wtime()
        loader = PipelinedLoader(load_candidate_to_buffer, cuda_device=device)

        if actual_evals > 0:
            loader.load_sync(0, buf_idx=0)

        for c in tqdm(range(actual_evals), disable=rank != 0):
            curr_b = c % 2
            next_b = (c + 1) % 2

            nvtx.range_push(f"Candidate_Loop_{c}")

            if c > 0:
                loader.wait()

            if c >= 2:
                done_b = (c - 2) % 2
                local_compute_time += (
                    start_events[done_b].elapsed_time(end_events[done_b]) / 1000.0
                )

            # Prefetch on the I/O thread; GPU-buffer sync also runs there.
            if c + 1 < actual_evals:
                loader.start_async(
                    c + 1,
                    buf_idx=next_b,
                    before_load=gpu_done_events[next_b].synchronize,
                )

            # ------------------------------------------------
            # 1. ASYNC GPU PIPELINE (ISOLATED STREAM)
            # ------------------------------------------------
            with torch.cuda.stream(streams[curr_b]):
                nvtx.range_push("GPU_Dispatch")

                K_Si_gpu_raw[curr_b].copy_(pinned_Si[curr_b], non_blocking=True)
                K_ii_gpu_raw[curr_b].copy_(pinned_ii[curr_b], non_blocking=True)

                if needs_cast:
                    K_Si_gpu_math[curr_b].copy_(K_Si_gpu_raw[curr_b], non_blocking=True)
                    K_ii_gpu_math[curr_b].copy_(K_ii_gpu_raw[curr_b], non_blocking=True)

                start_events[curr_b].record(streams[curr_b])

                K_Si_gpu_math[curr_b].mul_(r_sq)
                torch.linalg.solve_triangular(
                    L_S, K_Si_gpu_math[curr_b], upper=False, out=K_Si_gpu_math[curr_b]
                )

                K_ii_gpu_math[curr_b].mul_(r_sq).diagonal().add_(1.0)
                K_ii_gpu_math[curr_b].addmm_(
                    K_Si_gpu_math[curr_b].T, K_Si_gpu_math[curr_b], alpha=-1.0, beta=1.0
                )

                torch.linalg.cholesky_ex(
                    K_ii_gpu_math[curr_b],
                    check_errors=False,
                    out=(K_ii_gpu_math[curr_b], dummy_info[curr_b]),
                )

                if objective == "doptimal":
                    current_score = 2.0 * torch.sum(
                        torch.log(torch.diag(K_ii_gpu_math[curr_b]))
                    )
                else:
                    cand_idx = int(local_random_sequence[c])
                    fill_h_submatrix_pinned(
                        b_np,
                        Nt,
                        mock_S_indices.tolist(),
                        cand_idx,
                        qoi_bufs["pinned_H"][curr_b].numpy(),
                    )
                    current_score = score_goal_from_schur_buffers(
                        curr_b,
                        qoi_bufs,
                        L_S,
                        K_Si_gpu_math[curr_b],
                        K_ii_gpu_math[curr_b],
                        b_np,
                        mock_S_indices.tolist(),
                        cand_idx,
                        a_inv,
                        identity_nq,
                        r_sq,
                        k,
                        Nt,
                    )

                local_best_score_gpu[curr_b] = torch.max(
                    local_best_score_gpu[curr_b], current_score
                )

                end_events[curr_b].record(streams[curr_b])
                gpu_done_events[curr_b].record(streams[curr_b])
                nvtx.range_pop()

            nvtx.range_pop()

        loader.wait()
        torch.cuda.synchronize()

        if actual_evals >= 1:
            last_b = (actual_evals - 1) % 2
            local_compute_time += (
                start_events[last_b].elapsed_time(end_events[last_b]) / 1000.0
            )
        if actual_evals >= 2:
            prev_b = (actual_evals - 2) % 2
            local_compute_time += (
                start_events[prev_b].elapsed_time(end_events[prev_b]) / 1000.0
            )

        local_best_score = max(
            local_best_score_gpu[0].item(), local_best_score_gpu[1].item()
        )

        local_io_time = loader.io_time
        local_wall_time = MPI.Wtime() - t_wall_start

        comm.Barrier()
        t_comm_start = MPI.Wtime()
        _ = comm.allreduce(local_best_score, op=MPI.MAX)
        t_comm_end = MPI.Wtime()

        local_comm_time = t_comm_end - t_comm_start

        max_io_time = comm.allreduce(local_io_time, op=MPI.MAX)
        sum_comp_time = comm.allreduce(local_compute_time, op=MPI.SUM)
        max_comp_time = comm.allreduce(local_compute_time, op=MPI.MAX)
        max_wall_time = comm.allreduce(local_wall_time, op=MPI.MAX)
        max_comm_time = comm.allreduce(local_comm_time, op=MPI.MAX)

        avg_comp_time = sum_comp_time / size
        run_imbalance = max_comp_time - avg_comp_time

        global_best_io = min(global_best_io, max_io_time)
        global_best_comp = min(global_best_comp, avg_comp_time)
        global_best_wall = min(global_best_wall, max_wall_time)
        global_best_imbalance = min(global_best_imbalance, run_imbalance)
        global_best_comm = min(global_best_comm, max_comm_time)

    h5_file.close()

    if rank == 0:
        obj_label = "QOI" if objective == "qoi" else "D-optimal"
        print(f"Objective: {obj_label}")
        file_exists = os.path.isfile(filename)
        with open(filename, "a") as f:
            if not file_exists:
                f.write(
                    "ranks,actual_evals,objective,io_time,compute_time,wall_time,imbalance_time,comm_time\n"
                )
            f.write(
                f"{size},{actual_evals},{objective},{global_best_io:.6f},{global_best_comp:.6f},{global_best_wall:.6f},{global_best_imbalance:.6f},{global_best_comm:.6f}\n"
            )

        print(
            f"Ranks={size} | Evals/GPU={actual_evals} | Wall Time: {global_best_wall:.4f}s | MAX I/O: {global_best_io:.4f}s | MEAN Comp: {global_best_comp:.4f}s"
        )



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=str, default="mpi_results_scaling.csv")
    parser.add_argument("--h5_path", type=str, required=True)
    parser.add_argument("--total_candidates", type=int, default=10000)
    parser.add_argument("--Nt", type=int, default=420)
    parser.add_argument("--k", type=int, default=175)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--r_sq", type=float, default=1e4, help="Scaling factor r^2.")
    parser.add_argument("--seed_s", type=int, default=100, help="Seed for initial selected-set mock indices.")
    parser.add_argument("--seed_candidates", type=int, default=42, help="Seed for candidate evaluation order.")
    parser.add_argument(
        "--max_evals",
        type=int,
        default=256,
        help="Cap the number of evals per rank to prevent excessive runtimes.",
    )
    parser.add_argument(
        "--objective",
        type=str,
        choices=["doptimal", "qoi"],
        default="doptimal",
        help="Benchmark D-optimal or goal-oriented QOI candidate evaluation.",
    )
    parser.add_argument("--h5_store_A_inv", type=str, default=None)
    parser.add_argument("--h5_store_B", type=str, default=None)
    args = parser.parse_args()

    run_benchmark(
        args.file,
        args.h5_path,
        args.total_candidates,
        args.Nt,
        args.k,
        args.runs,
        args.max_evals,
        args.r_sq,
        args.seed_s,
        args.seed_candidates,
        objective=args.objective,
        h5_store_a_inv=args.h5_store_A_inv,
        h5_store_b=args.h5_store_B,
    )
