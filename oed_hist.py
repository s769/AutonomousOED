import h5py
import torch
import numpy as np
import argparse
import matplotlib.pyplot as plt
import os
from mpi4py import MPI
from tqdm import tqdm
import seaborn as sns

from cuda_device import resolve_local_rank, resolve_torch_device
from qoi_ops import evaluate_config, make_fp64_slogdet_scratch

# --- Standardized Styling ---
sns.set_context("paper", font_scale=1.3)
sns.set_style("whitegrid")
plt.rcParams["font.weight"] = "bold"
plt.rcParams["axes.labelweight"] = "bold"
plt.rcParams["axes.titleweight"] = "bold"

# Embed TrueType (Type 42) instead of Type 3 bitmap fonts for publisher PDFs.
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42


# --- Helper Functions ---

def get_block_from_h5(h5_dset, Nt, block_row_idx, block_col_idx, device, dtype):
    block_start_row, block_start_col = int(block_row_idx * Nt), int(block_col_idx * Nt)
    block_end_row, block_end_col = int(block_start_row + Nt), int(block_start_col + Nt)
    block_numpy = h5_dset[block_start_row:block_end_row, block_start_col:block_end_col]

    if np.isnan(block_numpy).any():
        block_numpy = np.nan_to_num(block_numpy, nan=0.0)

    return torch.from_numpy(block_numpy).to(device=device, dtype=dtype)


def sample_random_config(available_indices, budget, rng):
    """Draw a full random budget-sensor configuration (no sequential repair)."""
    return rng.choice(available_indices, size=budget, replace=False).tolist()


def build_k_submatrix_from_h5(h5_dset, Nt, S_indices, device, r_sq, dtype):
    current_size = len(S_indices) * Nt
    K_S = torch.zeros((current_size, current_size), dtype=dtype, device=device)

    for row_idx, s_row in enumerate(S_indices):
        for col_idx in range(row_idx, len(S_indices)):
            s_col = S_indices[col_idx]
            fetch_row, fetch_col = min(s_row, s_col), max(s_row, s_col)
            block = get_block_from_h5(h5_dset, Nt, fetch_row, fetch_col, device, dtype)
            if s_row > s_col:
                block = block.T
            scaled_block = r_sq * block
            r_start, c_start = row_idx * Nt, col_idx * Nt
            K_S[r_start : r_start + Nt, c_start : c_start + Nt] = scaled_block
            if col_idx > row_idx:
                K_S[c_start : c_start + Nt, r_start : r_start + Nt] = scaled_block.T

    K_S.diagonal().add_(1.0)
    return K_S


def _append_checkpoint_line(path, value):
    with open(path, "a") as f:
        if np.ndim(value) == 0 or (hasattr(value, "__len__") and len(value) == 1):
            np.savetxt(f, [[value]], fmt="%.6e")
        else:
            np.savetxt(f, [value], fmt="%.6e")
        f.flush()
        os.fsync(f.fileno())


class RankCheckpointMerger:
    """Incrementally append new per-rank checkpoint lines into the master file."""

    def __init__(self, checkpoint_path, comm_size):
        self.checkpoint_path = checkpoint_path
        self.offsets = [0] * comm_size

    def _rank_path(self, rank):
        return f"{self.checkpoint_path}.rank{rank}"

    def merge_new(self):
        """Append unmerged per-rank checkpoint lines to the master, then truncate them."""
        for rank in range(len(self.offsets)):
            rank_path = self._rank_path(rank)
            if not os.path.exists(rank_path):
                continue
            file_size = os.path.getsize(rank_path)
            if file_size <= self.offsets[rank]:
                continue
            with open(rank_path, "r") as src, open(self.checkpoint_path, "a") as dst:
                src.seek(self.offsets[rank])
                dst.write(src.read())
                dst.flush()
                os.fsync(dst.fileno())
            open(rank_path, "w").close()
            self.offsets[rank] = 0


def get_truncated_config(filepath, budget):
    data = np.loadtxt(filepath)[:].astype(float)
    indices = data[:, 0].astype(int)
    row = -1 if len(indices) < budget else budget - 1
    if len(indices) < budget:
        print(f"Warning: File {filepath} only has {len(indices)} sensors. Budget is {budget}.")
    config = indices[:budget].tolist() if len(indices) >= budget else indices.tolist()
    return config, data[row, 1], data[row, 2] if data.shape[1] >= 3 else None


def _parse_reg_optimal_file(filepath, budget):
    config, col1, col2 = get_truncated_config(filepath, budget)
    return config, col1, col2


def _parse_goal_optimal_file(filepath, budget):
    config, col1, col2 = get_truncated_config(filepath, budget)
    if col2 is None:
        return config, None, col1
    return config, col1, col2


def _load_qoi_auxiliary(h5_store_a_inv, h5_store_b):
    with h5py.File(h5_store_a_inv, mode="r", rdcc_nbytes=0) as h5_a:
        dset_a = "A_inv" if "A_inv" in h5_a else list(h5_a.keys())[0]
        a_inv_np = h5_a[dset_a][:]
    with h5py.File(h5_store_b, mode="r", rdcc_nbytes=0) as h5_b:
        dset_b = "B" if "B" in h5_b else list(h5_b.keys())[0]
        b_np = h5_b[dset_b][:]
    return a_inv_np, b_np


def resolve_optimal_metrics(
    reg_file, goal_file, budget, device, compute_dtype, r_sq, args
):
    """
    Resolve native and cross optimal objective values at the given budget.

    Greedy checkpoints (2 columns) supply native objectives only; cross values are
    computed when HDF5 stores are available. Cross-evaluated files (3 columns) are
    used directly when present.
    """
    reg_config, reg_opt_reg_obj, reg_opt_goal_obj = _parse_reg_optimal_file(reg_file, budget)
    goal_config, goal_opt_reg_obj, goal_opt_goal_obj = _parse_goal_optimal_file(
        goal_file, budget
    )

    need_cross = reg_opt_goal_obj is None or goal_opt_reg_obj is None
    if need_cross and all([args.h5_store_K, args.h5_store_A_inv, args.h5_store_B]):
        print("Computing cross optimal objective values for plotting...")
        with h5py.File(args.h5_store_K, mode="r", rdcc_nbytes=0) as h5_k_file:
            dset_k = "K_matrix" if "K_matrix" in h5_k_file else list(h5_k_file.keys())[0]
            h5_k = h5_k_file[dset_k]
            nt = h5_k.chunks[0]
            a_inv_np, b_np = _load_qoi_auxiliary(args.h5_store_A_inv, args.h5_store_B)

            if reg_opt_goal_obj is None:
                _, reg_opt_goal_obj, _ = evaluate_config(
                    reg_config,
                    h5_k,
                    b_np,
                    a_inv_np,
                    nt,
                    r_sq,
                    device,
                    compute_dtype,
                    build_k_submatrix_from_h5,
                )
            if goal_opt_reg_obj is None:
                goal_opt_reg_obj, _, _ = evaluate_config(
                    goal_config,
                    h5_k,
                    b_np,
                    a_inv_np,
                    nt,
                    r_sq,
                    device,
                    compute_dtype,
                    build_k_submatrix_from_h5,
                )

    return {
        "reg_opt_reg_obj": reg_opt_reg_obj,
        "reg_opt_goal_obj": reg_opt_goal_obj,
        "goal_opt_reg_obj": goal_opt_reg_obj,
        "goal_opt_goal_obj": goal_opt_goal_obj,
    }


def _add_sigma_brackets(ax, valid_samples, optimal_value, y_max):
    """Add mean/max sigma bracket annotations for an optimal reference line."""
    if optimal_value is None or len(valid_samples) < 2:
        return

    sample_mean = np.mean(valid_samples)
    sample_stdev = np.std(valid_samples, ddof=1)
    if sample_stdev <= 0:
        return

    # Keep both brackets below the upper-left legend (ylim is 1.25 * y_max).
    line_y_mean = y_max * 0.50
    line_y_max = y_max * 0.26
    n_sigma = (optimal_value - sample_mean) / sample_stdev
    sign = "+" if n_sigma >= 0 else ""
    ax.plot(
        [sample_mean, optimal_value],
        [line_y_mean, line_y_mean],
        color="black",
        linestyle=":",
        linewidth=1.5,
        zorder=5,
    )
    ax.plot(
        [sample_mean, sample_mean],
        [0, line_y_mean],
        color="#C0392B",
        linestyle="-",
        linewidth=1.0,
        zorder=5,
    )
    x_mid_mean = 0.5 * (sample_mean + optimal_value)
    ax.text(
        x_mid_mean,
        line_y_mean,
        f"{sign}{n_sigma:.2f}$\\sigma$",
        ha="center",
        va="bottom",
        fontsize=10,
        color="black",
        fontweight="bold",
    )
    ax.annotate(
        "to mean",
        xy=(x_mid_mean, line_y_mean),
        xytext=(0, -4),
        textcoords="offset points",
        ha="center",
        va="top",
        fontsize=8,
        color="black",
    )

    sample_max = np.max(valid_samples)
    if sample_max != optimal_value:
        n_sigma_max = (optimal_value - sample_max) / sample_stdev
        sign_max = "+" if n_sigma_max >= 0 else ""
        ax.plot(
            [sample_max, optimal_value],
            [line_y_max, line_y_max],
            color="black",
            linestyle=":",
            linewidth=1.5,
            zorder=5,
        )
        ax.plot(
            [sample_max, sample_max],
            [0, line_y_max],
            color="#C0392B",
            linestyle="-",
            linewidth=1.0,
            zorder=5,
        )
        x_mid_max = 0.5 * (sample_max + optimal_value)
        ax.text(
            x_mid_max,
            line_y_max,
            f"{sign_max}{n_sigma_max:.2f}$\\sigma$",
            ha="center",
            va="bottom",
            fontsize=10,
            color="black",
            fontweight="bold",
        )
        ax.annotate(
            "to max",
            xy=(x_mid_max, line_y_max),
            xytext=(0, -4),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=8,
            color="black",
        )


HIST_BINS = 100

# Canonical dual-panel QOI histogram legend (order preserved).
QOI_LEGEND_LABELS = (
    "Random Configurations",
    "Standard D-Optimal Configuration",
    "Uniform Configuration",
    "Goal-Oriented Optimal Configuration",
)


def _hist_bin_edges(values, ref_values, n_bins=HIST_BINS):
    """Bin edges spanning sample data and reference lines so bars fill the axis."""
    finite_vals = values[np.isfinite(values)]
    if len(finite_vals) == 0:
        return n_bins

    lo = float(np.min(finite_vals))
    hi = float(np.max(finite_vals))
    for ref in ref_values:
        if ref is not None and np.isfinite(ref):
            lo = min(lo, float(ref))
            hi = max(hi, float(ref))

    if lo == hi:
        lo -= 0.5
        hi += 0.5
    pad = 0.02 * (hi - lo)
    return np.linspace(lo - pad, hi + pad, n_bins + 1)


def _plot_random_hist(ax, values, ref_values, label="Random Configurations"):
    """Histogram with bin edges matched to the visible x-range (data + reference lines)."""
    if len(values) == 0:
        return
    bins = _hist_bin_edges(values, ref_values)
    ax.hist(
        values,
        bins=bins,
        color="silver",
        alpha=0.7,
        edgecolor="black",
        label=label,
        density=True,
    )


def _place_plot_legend(ax, ncol=1):
    """Place legend out of the way of sigma bracket annotations."""
    ax.legend(
        loc="upper left",
        frameon=True,
        shadow=True,
        framealpha=0.95,
        ncol=ncol,
    )


def _figure_legend_below(fig, axes, ncol=2):
    """One shared 2x2 legend below a row of axes, using canonical QOI labels only."""
    label_to_handle = {}
    for ax in axes:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            label_to_handle.setdefault(label, handle)

    handles, labels = [], []
    for label in QOI_LEGEND_LABELS:
        if label in label_to_handle:
            handles.append(label_to_handle[label])
            labels.append(label)

    if not handles:
        return

    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=ncol,
        frameon=True,
        shadow=True,
        framealpha=0.95,
    )
    fig.tight_layout(rect=[0, 0.18, 1, 1])


def plot_qoi_histogram(checkpoint_file, reg_file, goal_file, budget, device, compute_dtype, args):
    print(f"Generating dual-objective histogram plots ({args.plot_mode})...")

    if not os.path.exists(checkpoint_file):
        print(f"Error: {checkpoint_file} not found.")
        return

    rand_data = np.loadtxt(checkpoint_file)
    if rand_data.ndim == 1:
        rand_data = rand_data.reshape(1, -1)
    if rand_data.shape[1] < 2:
        raise ValueError(
            f"QOI checkpoint {checkpoint_file} must have two columns: reg_obj goal_obj"
        )

    rand_reg_vals = rand_data[:, 0]
    rand_goal_vals = rand_data[:, 1]
    valid_reg = rand_reg_vals[~np.isinf(rand_reg_vals)]
    valid_goal = rand_goal_vals[~np.isinf(rand_goal_vals)]

    metrics = resolve_optimal_metrics(
        reg_file, goal_file, budget, device, compute_dtype, args.r_sq, args
    )
    reg_opt_reg_obj = metrics["reg_opt_reg_obj"]
    reg_opt_goal_obj = metrics["reg_opt_goal_obj"]
    goal_opt_reg_obj = metrics["goal_opt_reg_obj"]
    goal_opt_goal_obj = metrics["goal_opt_goal_obj"]

    sns.set_palette("colorblind")
    color_standard_opt = sns.color_palette("colorblind")[0]
    color_goal_opt = sns.color_palette("colorblind")[2]
    color_uniform = sns.color_palette("colorblind")[1]

    if args.plot_mode == "both":
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=300)
        ax1, ax2 = axes
    else:
        fig, ax = plt.subplots(1, 1, figsize=(5, 4), dpi=300)

    if args.plot_mode in ["both", "standard"]:
        curr_ax = ax1 if args.plot_mode == "both" else ax
        reg_refs = [
            reg_opt_reg_obj,
            args.uniform_value,
            goal_opt_reg_obj if args.plot_mode == "both" else None,
        ]
        _plot_random_hist(curr_ax, valid_reg, reg_refs)
        if reg_opt_reg_obj is not None and not np.isinf(reg_opt_reg_obj):
            curr_ax.axvline(
                reg_opt_reg_obj,
                color=color_standard_opt,
                linestyle="dashed",
                linewidth=3,
                label="Standard D-Optimal Configuration",
            )
        if args.uniform_value is not None:
            curr_ax.axvline(
                args.uniform_value,
                color=color_uniform,
                linestyle="dashed",
                linewidth=3,
                label="Uniform Configuration",
            )
        if args.plot_mode == "both" and goal_opt_reg_obj is not None and not np.isinf(goal_opt_reg_obj):
            curr_ax.axvline(
                goal_opt_reg_obj,
                color=color_goal_opt,
                linestyle="dashed",
                linewidth=3,
                label="Goal-Oriented Optimal Configuration",
            )
        curr_ax.set_xlabel("Standard D-Optimal Objective")
        curr_ax.set_ylabel("Probability Density")
        curr_ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
        curr_ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0), useMathText=True)
        y_max1 = curr_ax.get_ylim()[1]
        curr_ax.set_ylim(0, y_max1 * 1.25)
        _add_sigma_brackets(curr_ax, valid_reg, reg_opt_reg_obj, y_max1)
        if args.plot_mode != "both":
            _place_plot_legend(curr_ax)
        curr_ax.grid(True, alpha=0.3)

    if args.plot_mode in ["both", "goal"]:
        curr_ax = ax2 if args.plot_mode == "both" else ax
        goal_refs = [
            goal_opt_goal_obj,
            reg_opt_goal_obj if args.plot_mode == "both" else None,
            args.uniform_goal_value,
        ]
        _plot_random_hist(curr_ax, valid_goal, goal_refs)
        if goal_opt_goal_obj is not None and not np.isinf(goal_opt_goal_obj):
            curr_ax.axvline(
                goal_opt_goal_obj,
                color=color_goal_opt,
                linestyle="dashed",
                linewidth=3,
                label="Goal-Oriented Optimal Configuration",
            )
        if args.plot_mode == "both" and reg_opt_goal_obj is not None and not np.isinf(reg_opt_goal_obj):
            curr_ax.axvline(
                reg_opt_goal_obj,
                color=color_standard_opt,
                linestyle="dashed",
                linewidth=3,
                label="Standard D-Optimal Configuration",
            )
        if args.uniform_goal_value is not None:
            curr_ax.axvline(
                args.uniform_goal_value,
                color=color_uniform,
                linestyle="dashed",
                linewidth=3,
                label="Uniform Configuration",
            )
        curr_ax.set_xlabel("Goal-Oriented Objective")
        curr_ax.set_ylabel("Probability Density")
        curr_ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
        curr_ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0), useMathText=True)
        y_max2 = curr_ax.get_ylim()[1]
        curr_ax.set_ylim(0, y_max2 * 1.25)
        _add_sigma_brackets(curr_ax, valid_goal, goal_opt_goal_obj, y_max2)
        if args.plot_mode != "both":
            _place_plot_legend(curr_ax)
        curr_ax.grid(True, alpha=0.3)

    if args.plot_mode == "both":
        _figure_legend_below(fig, [ax1, ax2])
    else:
        plt.tight_layout()
    plot_path = f"oed_histogram_{args.plot_mode}.pdf"
    plt.savefig(plot_path, dpi=300)
    print(f"Histogram saved to {plot_path}")


def _load_doptimal_checkpoint_values(data):
    """Extract D-optimal objective values from a checkpoint file.

    Supports:
    - 1 column: scalar objective per line
    - 2 columns: reg_obj goal_obj (QOI random-sample checkpoints)
    - 3+ columns: index reg_obj [goal_obj] (greedy / cross-eval checkpoints)
    """
    data = np.asarray(data, dtype=float)
    if data.ndim == 0:
        return np.atleast_1d(data)
    if data.ndim == 1:
        return data
    if data.shape[1] == 1:
        return data[:, 0]
    if data.shape[1] == 2:
        return data[:, 0]
    return data[:, 1]


def _objective_from_file(path, budget):
    """Read an objective value from a results file.

    For a greedy checkpoint (one line per selected sensor) the cumulative
    objective after ``budget`` sensors is returned, or the last line if the
    file is shorter. For a single-value file the value itself is returned.
    """
    data = np.loadtxt(path)
    if data.ndim == 2 and data.shape[1] >= 2 and np.all(data[:, 0] == np.round(data[:, 0])):
        # "index objective [...]" lines, as written by select_sensors.py
        values = data[:, 1]
    else:
        values = np.atleast_1d(_load_doptimal_checkpoint_values(data))
    if values.size == 0:
        raise ValueError(f"No objective values found in {path}")
    if budget is not None and values.size >= budget:
        return float(values[budget - 1])
    return float(values[-1])


def plot_histogram(checkpoint_file, optimal_value, uniform_value, budget, args):
    print("Generating plot...")

    if not os.path.exists(checkpoint_file):
        print(f"Error: {checkpoint_file} not found.")
        return

    rand_data = np.loadtxt(checkpoint_file)
    if rand_data.ndim > 1:
        rand_data = rand_data[:, 0]

    valid_reg = rand_data[~np.isinf(rand_data)]

    sns.set_palette("colorblind")
    color_opt = sns.color_palette("colorblind")[0]
    color_uniform = sns.color_palette("colorblind")[1]

    fig, ax = plt.subplots(figsize=(5, 4), dpi=300)

    _plot_random_hist(
        ax,
        valid_reg,
        [optimal_value, uniform_value],
    )

    if optimal_value is not None:
        ax.axvline(
            optimal_value,
            color=color_opt,
            linestyle="dashed",
            linewidth=3,
            label="Optimal Configuration",
        )
    if uniform_value is not None:
        ax.axvline(
            uniform_value,
            color=color_uniform,
            linestyle="dashed",
            linewidth=3,
            label="Uniform Configuration",
        )
    ax.set_xlabel("D-Optimal Objective Value")
    ax.set_ylabel("Probability Density")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
    ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0), useMathText=True)

    y_max = ax.get_ylim()[1]
    ax.set_ylim(0, y_max * 1.25)
    _add_sigma_brackets(ax, valid_reg, optimal_value, y_max)
    _place_plot_legend(ax)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = "oed_histogram_standard.pdf"
    plt.savefig(plot_path)
    print(f"Histogram saved to {plot_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate Histogram via Direct Random Sensor-Config Sampling"
    )

    parser.add_argument("--h5_store_K", type=str, required=False, help="Path to HDF5 store for K.")
    parser.add_argument("--optimal_value", type=float, required=False, help="Optimal value of the D-optimal objective.")
    parser.add_argument("--budget", type=int, default=175, help="Number of sensors to pick (B). Default is 175.")
    parser.add_argument("--total_samples", type=int, default=100, help="Total random samples to collect.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--r_sq", type=float, default=1.0, help="Scaling factor r^2.")
    parser.add_argument("--precision", type=str, choices=["single", "double"], default="single")
    parser.add_argument("--exclude_indices", type=str, default="", help="Comma-separated sensor indices to exclude.")
    parser.add_argument("--checkpoint_file", type=str, default="random_samples.txt", help="File to append/load results.")
    parser.add_argument("--plot_only", action="store_true", help="Skip computation, just plot existing checkpoint file.")
    parser.add_argument("--no_plot", action="store_true", help="Skip plotting at the end.")
    parser.add_argument("--uniform_value", type=float, required=False, help="Uniform grid value of the D-optimal objective.")
    parser.add_argument("--uniform_goal_value", type=float, required=False, help="Uniform grid value of the goal-oriented (QOI) objective.")
    parser.add_argument(
        "--objective",
        type=str,
        choices=["doptimal", "qoi"],
        default="doptimal",
        help="Sample generation mode: D-optimal only or dual reg/goal objectives.",
    )
    parser.add_argument("--h5_store_A_inv", type=str, default="", help="HDF5 path to A^{-1} (QOI mode).")
    parser.add_argument("--h5_store_B", type=str, default="", help="HDF5 path to B (QOI mode).")
    parser.add_argument("--reg_optimal_file", type=str, default="", help="D-optimal greedy checkpoint (or cross-eval output).")
    parser.add_argument("--goal_optimal_file", type=str, default="", help="QOI greedy checkpoint (or cross-eval output).")
    parser.add_argument(
        "--plot_mode",
        type=str,
        choices=["both", "standard", "goal"],
        default="both",
        help="Which objective histogram to plot in QOI mode.",
    )
    parser.add_argument(
        "--optimal_file",
        type=str,
        default=None,
        help=(
            "Checkpoint written by select_sensors.py (lines of 'index objective'). "
            "The objective after --budget sensors is used as the optimal value."
        ),
    )
    parser.add_argument(
        "--uniform_file",
        type=str,
        default=None,
        help="File written by evaluate_uniform_grid.py; its value is used as the uniform-grid value.",
    )

    args = parser.parse_args()

    if args.optimal_value is None and args.optimal_file:
        args.optimal_value = _objective_from_file(args.optimal_file, args.budget)
    if args.uniform_value is None and args.uniform_file:
        args.uniform_value = _objective_from_file(args.uniform_file, None)

    if args.objective == "qoi" and not args.plot_only:
        if not args.h5_store_A_inv or not args.h5_store_B:
            raise ValueError("QOI mode requires --h5_store_A_inv and --h5_store_B")

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    local_rank = resolve_local_rank(rank)
    device = resolve_torch_device(local_rank=local_rank, mpi_rank=rank)
    if device.type == "cuda":
        torch.cuda.set_device(device)

    torch.set_grad_enabled(False)
    compute_dtype = torch.float64 if args.precision == "double" else torch.float32

    if args.plot_only:
        if rank == 0:
            if args.objective == "qoi":
                if not args.reg_optimal_file or not args.goal_optimal_file:
                    raise ValueError("QOI plot_only requires --reg_optimal_file and --goal_optimal_file")
                plot_qoi_histogram(
                    args.checkpoint_file,
                    args.reg_optimal_file,
                    args.goal_optimal_file,
                    args.budget,
                    device,
                    compute_dtype,
                    args,
                )
            else:
                plot_histogram(
                    args.checkpoint_file, args.optimal_value, args.uniform_value, args.budget, args
                )
        return

    # --- HDF5 POSIX I/O Initialization ---
    try:
        h5_file_K = h5py.File(args.h5_store_K, mode="r", rdcc_nbytes=0)
        dset_name_K = "K_matrix" if "K_matrix" in h5_file_K else list(h5_file_K.keys())[0]
        h5_k = h5_file_K[dset_name_K]

        Nt = h5_k.chunks[0]
        Nd = h5_k.shape[0] // Nt
    except Exception as e:
        if rank == 0:
            print(f"Error opening HDF5 K matrix: {e}")
        comm.Abort()
        return

    exclude = []
    if args.exclude_indices.strip():
        exclude = [int(x) for x in args.exclude_indices.split(",") if x.strip()]
    available_indices = [i for i in range(Nd) if i not in set(exclude)]

    if rank == 0:
        print(f"Total available sensors (Nd): {Nd}")
        print(f"Sampling full random configs of size {args.budget} (no sequential repair).")
        print(f"Device={device}, precision={args.precision}, r_sq={args.r_sq}")

    # Determine how many configurations still need to be generated in total.
    checkpoint_merger = None
    if rank == 0:
        checkpoint_merger = RankCheckpointMerger(args.checkpoint_file, size)
        checkpoint_merger.merge_new()

        existing_samples = 0
        if os.path.exists(args.checkpoint_file):
            try:
                data = np.loadtxt(args.checkpoint_file)
                if data.ndim > 0:
                    existing_samples = len(data) if data.ndim > 1 else len(np.atleast_1d(data))
                print(f"Found {existing_samples} existing valid samples in {args.checkpoint_file}.")
            except Exception:
                print("Could not read checkpoint file. Starting fresh.")

        samples_needed = max(0, args.total_samples - existing_samples)
        print(f"Generating {samples_needed} new configurations (Budget = {args.budget})...")
    else:
        samples_needed = None

    # All ranks need the global target for dynamic work-stealing.
    samples_needed = comm.bcast(samples_needed, root=0)

    local_results = []
    local_failed_retries = 0

    worker_rng = np.random.RandomState(args.seed + rank * 1000)
    rank_checkpoint = f"{args.checkpoint_file}.rank{rank}"

    B_np = None
    A_inv_np = None
    A_inv_dev = None
    identity_nq_dev = None
    fp64_scratch = None
    if args.objective == "qoi" and samples_needed > 0:
        if rank == 0:
            print("Pre-loading B and A_inv to CPU RAM...")
        with h5py.File(args.h5_store_A_inv, mode="r", rdcc_nbytes=0) as h5_a:
            dset_a = "A_inv" if "A_inv" in h5_a else list(h5_a.keys())[0]
            A_inv_np = h5_a[dset_a][:]
        with h5py.File(args.h5_store_B, mode="r", rdcc_nbytes=0) as h5_b:
            dset_b = "B" if "B" in h5_b else list(h5_b.keys())[0]
            B_np = h5_b[dset_b][:]

        # Upload the constant QOI operators to the GPU once, reused across samples.
        A_inv_dev = torch.from_numpy(A_inv_np).to(device=device, dtype=compute_dtype)
        identity_nq_dev = torch.eye(
            A_inv_np.shape[0], device=device, dtype=compute_dtype
        )
        fp64_scratch = make_fp64_slogdet_scratch(A_inv_dev, device=device)

    # Shared atomic work counter (physically resident on rank 0). Each rank claims
    # one sample at a time by atomically decrementing it, so ranks that finish
    # early keep pulling remaining work instead of idling at the final gather.
    int64_size = np.dtype(np.int64).itemsize
    if rank == 0:
        counter_mem = np.array([samples_needed], dtype=np.int64)
        work_win = MPI.Win.Create(counter_mem, disp_unit=int64_size, comm=comm)
    else:
        work_win = MPI.Win.Create(None, disp_unit=int64_size, comm=comm)

    _decrement = np.array([-1], dtype=np.int64)
    _probe = np.array([0], dtype=np.int64)
    _old = np.empty(1, dtype=np.int64)

    def claim_work():
        """Atomically claim one sample; True if one was still available."""
        work_win.Lock(0)
        work_win.Fetch_and_op(_decrement, _old, 0, 0, MPI.SUM)
        work_win.Unlock(0)
        return _old[0] > 0

    def remaining_work():
        """Atomic read of the shared counter (clamped at 0)."""
        work_win.Lock(0)
        work_win.Fetch_and_op(_probe, _old, 0, 0, MPI.SUM)
        work_win.Unlock(0)
        return max(0, int(_old[0]))

    pbar = tqdm(total=samples_needed, desc="Computing (global)") if rank == 0 else None

    try:
        # Work-stealing loop: keep claiming samples until the shared counter drains.
        while claim_work():
            # Direct random configs + one Cholesky (matrix is healthy; no
            # sensor-by-sensor SPD repair needed).
            while True:
                config = sample_random_config(available_indices, args.budget, worker_rng)

                if args.objective == "doptimal":
                    K_S = build_k_submatrix_from_h5(
                        h5_k, Nt, config, device, args.r_sq, compute_dtype
                    )
                    try:
                        L = torch.linalg.cholesky(K_S)
                        reg_obj = 2.0 * torch.sum(torch.log(torch.diag(L))).item()
                        del L, K_S
                    except torch.linalg.LinAlgError:
                        del K_S
                        local_failed_retries += 1
                        continue

                    if not np.isfinite(reg_obj):
                        local_failed_retries += 1
                        continue
                    local_results.append(reg_obj)
                    _append_checkpoint_line(rank_checkpoint, reg_obj)
                    break

                reg_obj, goal_obj, _bad = evaluate_config(
                    config,
                    h5_k,
                    B_np,
                    A_inv_np,
                    Nt,
                    args.r_sq,
                    device,
                    compute_dtype,
                    build_k_submatrix_from_h5,
                    a_inv=A_inv_dev,
                    identity_nq=identity_nq_dev,
                    fp64_scratch=fp64_scratch,
                )
                if not (np.isfinite(reg_obj) and np.isfinite(goal_obj)):
                    local_failed_retries += 1
                    if rank == 0:
                        print(
                            f"[Retry] Rank {rank}: Non-finite objective "
                            f"(reg={reg_obj}, goal={goal_obj}); resampling..."
                        )
                    continue
                local_results.append([reg_obj, goal_obj])
                _append_checkpoint_line(rank_checkpoint, [reg_obj, goal_obj])
                break

            # Rank 0 keeps the master checkpoint current and reports global progress.
            if rank == 0:
                checkpoint_merger.merge_new()
                pbar.n = min(samples_needed - remaining_work(), samples_needed)
                pbar.refresh()

        if rank == 0 and pbar is not None:
            pbar.close()

        all_results = comm.gather(local_results, root=0)
        total_retries = comm.reduce(local_failed_retries, op=MPI.SUM, root=0)
        work_win.Free()

        if rank == 0:
            checkpoint_merger.merge_new()
            flat_results = [item for sublist in all_results for item in sublist]
            if flat_results:
                print("\n" + "=" * 40)
                print("        GENERATION REPORT")
                print("=" * 40)
                print(f"Target Valid Samples: {len(flat_results)}")
                print(f"Total Failed Retries: {total_retries}")
                print(f"Master Checkpoint:    {args.checkpoint_file}")
                print("=" * 40 + "\n")

            if not args.no_plot:
                if args.objective == "qoi":
                    if not args.reg_optimal_file or not args.goal_optimal_file:
                        raise ValueError("QOI plotting requires --reg_optimal_file and --goal_optimal_file")
                    plot_qoi_histogram(
                        args.checkpoint_file,
                        args.reg_optimal_file,
                        args.goal_optimal_file,
                        args.budget,
                        device,
                        compute_dtype,
                        args,
                    )
                else:
                    if args.optimal_value is None:
                        raise ValueError("--optimal_value is required unless --no_plot is set.")
                    plot_histogram(
                        args.checkpoint_file, args.optimal_value, args.uniform_value, args.budget, args
                    )
            
    finally:
        if "h5_file_K" in locals():
            h5_file_K.close()


if __name__ == "__main__":
    main()
