import argparse
import json
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import h5py
import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile, record_function
from tqdm import tqdm

from cuda_device import resolve_torch_device
from h5_batch_io import build_si_read_plan, load_ii_block, load_si_column_blocks
from pipelined_loader import PipelinedLoader
from qoi_ops import (
    allocate_qoi_candidate_buffers,
    fill_h_submatrix_pinned,
    score_goal_from_schur_buffers,
)


@dataclass
class TimelineTracer:
    """Thread-safe wall-clock intervals for overlap timeline plots."""

    events: list[dict[str, Any]] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    t0: float = field(default_factory=time.perf_counter)

    def now(self) -> float:
        return time.perf_counter()

    def rel_ms(self, t: float) -> float:
        return (t - self.t0) * 1000.0

    def record(self, lane: str, name: str, start: float, end: float, **meta: Any) -> None:
        if end < start:
            return
        event = {
            "lane": lane,
            "name": name,
            "start_ms": self.rel_ms(start),
            "dur_ms": (end - start) * 1000.0,
            **meta,
        }
        with self._lock:
            self.events.append(event)

    def export(self, path: str, **meta: Any) -> None:
        payload = {"format": "pipelined_timeline_v1", "events": self.events, **meta}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)


def _setup_pipeline(
    h5_path,
    Nt,
    k,
    max_evals,
    r_sq,
    precision,
    device=None,
    objective="doptimal",
    h5_store_a_inv=None,
    h5_store_b=None,
):
    if device is None:
        device = resolve_torch_device()
    if device.type != "cuda":
        raise RuntimeError("CUDA is not available!")

    torch.cuda.set_device(device)
    torch.set_grad_enabled(False)

    compute_dtype = torch.float64 if precision == "double" else torch.float32
    h5_element_size = 8 if precision == "double" else 4

    print(f"Opening HDF5 store at: {h5_path}")
    h5_file = h5py.File(h5_path, mode="r", rdcc_nbytes=0)
    dset_name = "K_matrix" if "K_matrix" in h5_file else list(h5_file.keys())[0]
    h5_dset = h5_file[dset_name]
    Nd = h5_dset.shape[0] // Nt

    h5_dtype = h5_dset.dtype
    torch_h5_dtype = torch.float64 if h5_dtype == np.float64 else torch.float32
    needs_cast = torch_h5_dtype != compute_dtype

    current_size = k * Nt
    L_S = (torch.eye(current_size, dtype=compute_dtype) * math.sqrt(r_sq)).to(device)

    pinned_Si = [
        torch.empty((current_size, Nt), dtype=torch_h5_dtype).pin_memory() for _ in range(2)
    ]
    pinned_ii = [
        torch.empty((Nt, Nt), dtype=torch_h5_dtype).pin_memory() for _ in range(2)
    ]

    K_Si_gpu_raw = [
        torch.empty((current_size, Nt), dtype=torch_h5_dtype, device=device) for _ in range(2)
    ]
    K_ii_gpu_raw = [
        torch.empty((Nt, Nt), dtype=torch_h5_dtype, device=device) for _ in range(2)
    ]

    K_Si_gpu_math = (
        [torch.empty((current_size, Nt), dtype=compute_dtype, device=device) for _ in range(2)]
        if needs_cast
        else K_Si_gpu_raw
    )
    K_ii_gpu_math = (
        [torch.empty((Nt, Nt), dtype=compute_dtype, device=device) for _ in range(2)]
        if needs_cast
        else K_ii_gpu_raw
    )

    dummy_info = [torch.empty((), dtype=torch.int32, device=device) for _ in range(2)]
    streams = [torch.cuda.Stream(device=device) for _ in range(2)]
    gpu_done_events = [torch.cuda.Event() for _ in range(2)]
    for event, stream in zip(gpu_done_events, streams):
        event.record(stream)

    np.random.seed(100)
    mock_S_indices = np.random.choice(Nd, k, replace=False)
    si_read_plan = build_si_read_plan(mock_S_indices, Nt)
    max_si_rows = max(
        (entry["h5_row_end"] - entry["h5_row_start"] for entry in si_read_plan),
        default=Nt,
    )
    si_slab = torch.empty((max_si_rows, Nt), dtype=torch_h5_dtype).pin_memory()
    si_slab_np = si_slab.numpy()
    print(
        f"Batched HDF5 reads: {len(si_read_plan)} hyperslabs for {k} sensor rows "
        f"(was {k} per candidate)"
    )

    valid_pool = np.setdiff1d(np.arange(Nd), mock_S_indices)
    candidate_sequence = np.random.choice(valid_pool, size=max_evals, replace=False)
    bytes_per_candidate = (k * Nt * Nt + Nt * Nt) * h5_element_size

    b_np = None
    a_inv = None
    identity_nq = None
    qoi_bufs = None
    if objective == "qoi":
        if not h5_store_a_inv or not h5_store_b:
            raise ValueError("QOI profiling requires --h5_store_A_inv and --h5_store_B")
        with h5py.File(h5_store_a_inv, mode="r", rdcc_nbytes=0) as h5_a:
            dset_a = "A_inv" if "A_inv" in h5_a else list(h5_a.keys())[0]
            a_inv_np = h5_a[dset_a][:]
        with h5py.File(h5_store_b, mode="r", rdcc_nbytes=0) as h5_b:
            dset_b = "B" if "B" in h5_b else list(h5_b.keys())[0]
            b_np = h5_b[dset_b][:]
        nq_dim = a_inv_np.shape[0]
        a_inv = torch.from_numpy(a_inv_np).to(device=device, dtype=compute_dtype)
        identity_nq = torch.eye(nq_dim, device=device, dtype=compute_dtype)
        qoi_bufs = allocate_qoi_candidate_buffers(
            (k + 1) * Nt, nq_dim, compute_dtype, device, num_buffers=2
        )

    return {
        "device": device,
        "h5_file": h5_file,
        "h5_dset": h5_dset,
        "compute_dtype": compute_dtype,
        "needs_cast": needs_cast,
        "L_S": L_S,
        "pinned_Si": pinned_Si,
        "pinned_ii": pinned_ii,
        "K_Si_gpu_raw": K_Si_gpu_raw,
        "K_ii_gpu_raw": K_ii_gpu_raw,
        "K_Si_gpu_math": K_Si_gpu_math,
        "K_ii_gpu_math": K_ii_gpu_math,
        "dummy_info": dummy_info,
        "streams": streams,
        "gpu_done_events": gpu_done_events,
        "candidate_sequence": candidate_sequence,
        "si_read_plan": si_read_plan,
        "si_slab_np": si_slab_np,
        "Nt": Nt,
        "bytes_per_candidate": bytes_per_candidate,
        "r_sq": r_sq,
        "objective": objective,
        "mock_S_indices": mock_S_indices,
        "b_np": b_np,
        "a_inv": a_inv,
        "identity_nq": identity_nq,
        "qoi_bufs": qoi_bufs,
    }


def _dispatch_gpu(ctx, curr_b, candidate_idx=None):
    needs_cast = ctx["needs_cast"]
    r_sq = ctx["r_sq"]

    with torch.cuda.stream(ctx["streams"][curr_b]):
        ctx["K_Si_gpu_raw"][curr_b].copy_(ctx["pinned_Si"][curr_b], non_blocking=True)
        ctx["K_ii_gpu_raw"][curr_b].copy_(ctx["pinned_ii"][curr_b], non_blocking=True)

        if needs_cast:
            ctx["K_Si_gpu_math"][curr_b].copy_(
                ctx["K_Si_gpu_raw"][curr_b], non_blocking=True
            )
            ctx["K_ii_gpu_math"][curr_b].copy_(
                ctx["K_ii_gpu_raw"][curr_b], non_blocking=True
            )

        ctx["K_Si_gpu_math"][curr_b].mul_(r_sq)
        torch.linalg.solve_triangular(
            ctx["L_S"],
            ctx["K_Si_gpu_math"][curr_b],
            upper=False,
            out=ctx["K_Si_gpu_math"][curr_b],
        )

        ctx["K_ii_gpu_math"][curr_b].mul_(r_sq).diagonal().add_(1.0)
        ctx["K_ii_gpu_math"][curr_b].addmm_(
            ctx["K_Si_gpu_math"][curr_b].T,
            ctx["K_Si_gpu_math"][curr_b],
            alpha=-1.0,
            beta=1.0,
        )

        torch.linalg.cholesky_ex(
            ctx["K_ii_gpu_math"][curr_b],
            check_errors=False,
            out=(ctx["K_ii_gpu_math"][curr_b], ctx["dummy_info"][curr_b]),
        )

        if ctx["objective"] == "qoi" and candidate_idx is not None:
            fill_h_submatrix_pinned(
                ctx["b_np"],
                ctx["Nt"],
                ctx["mock_S_indices"].tolist(),
                candidate_idx,
                ctx["qoi_bufs"]["pinned_H"][curr_b].numpy(),
            )
            _ = score_goal_from_schur_buffers(
                curr_b,
                ctx["qoi_bufs"],
                ctx["L_S"],
                ctx["K_Si_gpu_math"][curr_b],
                ctx["K_ii_gpu_math"][curr_b],
                ctx["b_np"],
                ctx["mock_S_indices"].tolist(),
                candidate_idx,
                ctx["a_inv"],
                ctx["identity_nq"],
                r_sq,
                len(ctx["mock_S_indices"]),
                ctx["Nt"],
            )

        ctx["gpu_done_events"][curr_b].record(ctx["streams"][curr_b])


def _print_io_summary(total_bytes_read, loader, trace_file, extra_lines=None):
    total_io_time = loader.io_time
    total_gb_read = total_bytes_read / (1024**3)
    bandwidth = total_gb_read / total_io_time if total_io_time > 0 else 0.0

    print("\n" + "=" * 40)
    print("        PROFILING RESULTS")
    print("=" * 40)
    print(f"Total I/O Data Read : {total_gb_read:.4f} GB")
    print(f"Total I/O Time      : {total_io_time:.4f} sec")
    print(f"I/O Bandwidth       : {bandwidth:.4f} GB/s")
    if extra_lines:
        for line in extra_lines:
            print(line)
    print(f"Trace saved to      : {trace_file}")
    print("=" * 40 + "\n")


def run_timeline(
    h5_path,
    Nt,
    k,
    max_evals,
    r_sq,
    precision,
    trace_file,
    start_candidate,
    num_plot_candidates,
    timeline_record_from=0,
    objective="doptimal",
    h5_store_a_inv=None,
    h5_store_b=None,
):
    if timeline_record_from < 0 or timeline_record_from >= max_evals:
        raise ValueError(
            f"--timeline_record_from must be in [0, {max_evals - 1}], "
            f"got {timeline_record_from}"
        )

    ctx = _setup_pipeline(
        h5_path,
        Nt,
        k,
        max_evals,
        r_sq,
        precision,
        objective=objective,
        h5_store_a_inv=h5_store_a_inv,
        h5_store_b=h5_store_b,
    )

    tracer = TimelineTracer()
    record_state = {"enabled": timeline_record_from == 0, "tracer": tracer}
    total_bytes_read = 0
    gpu_start_events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    gpu_end_events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    gpu_wall_starts = [0.0, 0.0]
    loader = None

    def _begin_recording(c):
        record_state["enabled"] = True
        record_state["tracer"] = TimelineTracer()
        loader.tracer = record_state["tracer"]
        print(f"Recording timeline from candidate {c} (warmup complete).")

    def _record_gpu(done_candidate, done_b):
        if not record_state["enabled"] or done_candidate < timeline_record_from:
            return
        gpu_ms = gpu_start_events[done_b].elapsed_time(gpu_end_events[done_b])
        record_state["tracer"].record(
            "gpu",
            "compute",
            gpu_wall_starts[done_b],
            gpu_wall_starts[done_b] + gpu_ms / 1000.0,
            candidate=done_candidate,
            buffer=done_b,
        )

    def load_candidate_to_buffer(c_idx, buf_idx):
        nonlocal total_bytes_read

        t0 = time.perf_counter()
        col_start = ctx["candidate_sequence"][c_idx] * ctx["Nt"]
        col_end = col_start + ctx["Nt"]

        np_Si_pinned_view = ctx["pinned_Si"][buf_idx].numpy()
        np_ii_pinned_view = ctx["pinned_ii"][buf_idx].numpy()
        load_si_column_blocks(
            ctx["h5_dset"],
            col_start,
            col_end,
            ctx["Nt"],
            np_Si_pinned_view,
            ctx["si_read_plan"],
            slab_view=ctx["si_slab_np"],
        )
        load_ii_block(ctx["h5_dset"], col_start, col_end, np_ii_pinned_view)

        t1 = time.perf_counter()
        if record_state["enabled"] and c_idx >= timeline_record_from:
            record_state["tracer"].record(
                "io",
                "hdf5_read",
                t0,
                t1,
                candidate=c_idx,
                buffer=buf_idx,
            )
        total_bytes_read += ctx["bytes_per_candidate"]
        return t1 - t0

    loader = PipelinedLoader(
        load_candidate_to_buffer,
        cuda_device=ctx["device"],
        tracer=tracer if record_state["enabled"] else None,
    )
    loader.load_sync(0, 0)
    torch.cuda.synchronize()

    if timeline_record_from > 0:
        print(
            f"\nRunning {timeline_record_from} warmup evals, then capturing overlap "
            f"timeline through candidate {max_evals - 1}..."
        )
    else:
        print(f"\nCapturing overlap timeline for {max_evals} candidates...")

    for c in tqdm(range(max_evals)):
        if c == timeline_record_from and timeline_record_from > 0:
            _begin_recording(c)

        curr_b = c % 2
        next_b = (c + 1) % 2

        if c > 0:
            loader.wait()

        if c + 1 < max_evals:
            loader.start_async(
                c + 1,
                next_b,
                before_load=ctx["gpu_done_events"][next_b].synchronize,
            )

        if c >= 2:
            _record_gpu(c - 2, (c - 2) % 2)

        gpu_wall_starts[curr_b] = (
            record_state["tracer"].now() if record_state["enabled"] else time.perf_counter()
        )
        with torch.cuda.stream(ctx["streams"][curr_b]):
            gpu_start_events[curr_b].record(ctx["streams"][curr_b])
            cand_idx = int(ctx["candidate_sequence"][c])
            _dispatch_gpu(ctx, curr_b, candidate_idx=cand_idx)
            gpu_end_events[curr_b].record(ctx["streams"][curr_b])

    loader.wait()
    torch.cuda.synchronize()

    if max_evals >= 1:
        _record_gpu(max_evals - 1, (max_evals - 1) % 2)
    if max_evals >= 2:
        _record_gpu(max_evals - 2, (max_evals - 2) % 2)

    ctx["h5_file"].close()
    plot_start = start_candidate if start_candidate > 0 else timeline_record_from
    record_state["tracer"].export(
        trace_file,
        start_candidate=plot_start,
        num_candidates=num_plot_candidates,
        focus_candidate=plot_start,
        timeline_record_from=timeline_record_from,
        max_evals=max_evals,
        k=k,
        Nt=Nt,
        objective=objective,
    )
    _print_io_summary(
        total_bytes_read,
        loader,
        trace_file,
        extra_lines=[
            f"Events recorded     : {len(record_state['tracer'].events)}",
            f"Recording started at: candidate {timeline_record_from}",
        ],
    )


def run_profiler(
    h5_path,
    Nt,
    k,
    max_evals,
    r_sq,
    precision,
    trace_file,
    objective="doptimal",
    h5_store_a_inv=None,
    h5_store_b=None,
):
    # Single-GPU profiling script: avoid multi-device probe overhead.
    ctx = _setup_pipeline(
        h5_path,
        Nt,
        k,
        max_evals,
        r_sq,
        precision,
        device=torch.device("cuda:0"),
        objective=objective,
        h5_store_a_inv=h5_store_a_inv,
        h5_store_b=h5_store_b,
    )
    total_bytes_read = 0

    def load_candidate_to_buffer(c_idx, buf_idx):
        nonlocal total_bytes_read

        t0 = time.perf_counter()
        col_start = ctx["candidate_sequence"][c_idx] * ctx["Nt"]
        col_end = col_start + ctx["Nt"]

        with record_function("POSIX_Lustre_Read"):
            np_Si_pinned_view = ctx["pinned_Si"][buf_idx].numpy()
            np_ii_pinned_view = ctx["pinned_ii"][buf_idx].numpy()
            load_si_column_blocks(
                ctx["h5_dset"],
                col_start,
                col_end,
                ctx["Nt"],
                np_Si_pinned_view,
                ctx["si_read_plan"],
                slab_view=ctx["si_slab_np"],
            )
            load_ii_block(ctx["h5_dset"], col_start, col_end, np_ii_pinned_view)

        total_bytes_read += ctx["bytes_per_candidate"]
        return time.perf_counter() - t0

    loader = PipelinedLoader(load_candidate_to_buffer, cuda_device=ctx["device"])
    loader.load_sync(0, 0)
    torch.cuda.synchronize()

    print(f"\nStarting PyTorch profiler loop for {max_evals} candidates...")
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
        profile_memory=False,
        with_stack=False,
    ) as prof:
        for c in tqdm(range(max_evals)):
            curr_b = c % 2
            next_b = (c + 1) % 2

            with record_function(f"Candidate_Eval_{c}"):
                if c > 0:
                    with record_function("Wait_For_IO"):
                        loader.wait()

                if c + 1 < max_evals:

                    def _sync_next_buffer(event=ctx["gpu_done_events"][next_b]):
                        with record_function("IO_Wait_For_GPU"):
                            event.synchronize()

                    loader.start_async(c + 1, next_b, before_load=_sync_next_buffer)

                with record_function("GPU_Stream_Dispatch"):
                    with torch.cuda.stream(ctx["streams"][curr_b]):
                        cand_idx = int(ctx["candidate_sequence"][c])
                        with record_function("H2D_Transfer"):
                            ctx["K_Si_gpu_raw"][curr_b].copy_(
                                ctx["pinned_Si"][curr_b], non_blocking=True
                            )
                            ctx["K_ii_gpu_raw"][curr_b].copy_(
                                ctx["pinned_ii"][curr_b], non_blocking=True
                            )

                        with record_function("Math_Operations"):
                            if ctx["needs_cast"]:
                                ctx["K_Si_gpu_math"][curr_b].copy_(
                                    ctx["K_Si_gpu_raw"][curr_b], non_blocking=True
                                )
                                ctx["K_ii_gpu_math"][curr_b].copy_(
                                    ctx["K_ii_gpu_raw"][curr_b], non_blocking=True
                                )

                            ctx["K_Si_gpu_math"][curr_b].mul_(ctx["r_sq"])
                            torch.linalg.solve_triangular(
                                ctx["L_S"],
                                ctx["K_Si_gpu_math"][curr_b],
                                upper=False,
                                out=ctx["K_Si_gpu_math"][curr_b],
                            )

                            ctx["K_ii_gpu_math"][curr_b].mul_(ctx["r_sq"]).diagonal().add_(1.0)
                            ctx["K_ii_gpu_math"][curr_b].addmm_(
                                ctx["K_Si_gpu_math"][curr_b].T,
                                ctx["K_Si_gpu_math"][curr_b],
                                alpha=-1.0,
                                beta=1.0,
                            )

                            torch.linalg.cholesky_ex(
                                ctx["K_ii_gpu_math"][curr_b],
                                check_errors=False,
                                out=(
                                    ctx["K_ii_gpu_math"][curr_b],
                                    ctx["dummy_info"][curr_b],
                                ),
                            )

                            if ctx["objective"] == "qoi":
                                fill_h_submatrix_pinned(
                                    ctx["b_np"],
                                    ctx["Nt"],
                                    ctx["mock_S_indices"].tolist(),
                                    cand_idx,
                                    ctx["qoi_bufs"]["pinned_H"][curr_b].numpy(),
                                )
                                _ = score_goal_from_schur_buffers(
                                    curr_b,
                                    ctx["qoi_bufs"],
                                    ctx["L_S"],
                                    ctx["K_Si_gpu_math"][curr_b],
                                    ctx["K_ii_gpu_math"][curr_b],
                                    ctx["b_np"],
                                    ctx["mock_S_indices"].tolist(),
                                    cand_idx,
                                    ctx["a_inv"],
                                    ctx["identity_nq"],
                                    ctx["r_sq"],
                                    len(ctx["mock_S_indices"]),
                                    ctx["Nt"],
                                )

                        ctx["gpu_done_events"][curr_b].record(ctx["streams"][curr_b])

        loader.wait()
        torch.cuda.synchronize()

    ctx["h5_file"].close()
    print("\nExporting Chrome trace...")
    prof.export_chrome_trace(trace_file)
    _print_io_summary(total_bytes_read, loader, trace_file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Profile pipelined I/O overlap (PyTorch trace or wall-clock timeline)"
    )
    parser.add_argument("--h5_path", type=str, required=True)
    parser.add_argument("--Nt", type=int, default=420)
    parser.add_argument("--k", type=int, default=175)
    parser.add_argument("--r_sq", type=float, default=1.0)
    parser.add_argument("--precision", type=str, choices=["single", "double"], default="single")
    parser.add_argument("--max_evals", type=int, default=50, help="Evals to profile")
    parser.add_argument("--trace_file", type=str, default=None)
    parser.add_argument(
        "--timeline",
        action="store_true",
        help="Capture wall-clock overlap timeline (recommended for overlap plots)",
    )
    parser.add_argument(
        "--start_candidate",
        type=int,
        default=0,
        help="First candidate shown by plot_io_trace.py (timeline mode only)",
    )
    parser.add_argument(
        "--num_plot_candidates",
        type=int,
        default=3,
        help="Number of candidate evals shown in overlap plot (timeline mode only)",
    )
    parser.add_argument(
        "--timeline_record_from",
        type=int,
        default=0,
        help="Skip initial candidates and start timeline recording here (warmup mode)",
    )
    parser.add_argument(
        "--focus_candidate",
        type=int,
        default=None,
        help="Deprecated alias for --start_candidate",
    )
    parser.add_argument(
        "--objective",
        type=str,
        choices=["doptimal", "qoi"],
        default="doptimal",
        help="Profile D-optimal or goal-oriented QOI candidate evaluation.",
    )
    parser.add_argument("--h5_store_A_inv", type=str, default=None)
    parser.add_argument("--h5_store_B", type=str, default=None)

    args = parser.parse_args()
    start_candidate = args.start_candidate
    if args.focus_candidate is not None:
        start_candidate = args.focus_candidate
    trace_file = args.trace_file or (
        "io_overlap_timeline.json" if args.timeline else "io_compute_overlap.json"
    )

    if args.timeline:
        run_timeline(
            args.h5_path,
            args.Nt,
            args.k,
            args.max_evals,
            args.r_sq,
            args.precision,
            trace_file,
            start_candidate,
            args.num_plot_candidates,
            args.timeline_record_from,
            objective=args.objective,
            h5_store_a_inv=args.h5_store_A_inv,
            h5_store_b=args.h5_store_B,
        )
    else:
        run_profiler(
            args.h5_path,
            args.Nt,
            args.k,
            args.max_evals,
            args.r_sq,
            args.precision,
            trace_file,
            objective=args.objective,
            h5_store_a_inv=args.h5_store_A_inv,
            h5_store_b=args.h5_store_B,
        )
