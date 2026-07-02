"""Cross-evaluate standard D-optimal vs goal-oriented QOI sensor lists."""

import argparse

import h5py
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch

from cuda_device import resolve_torch_device
from qoi_ops import evaluate_config

sns.set_context("talk")
sns.set_style("whitegrid")
plt.rcParams["font.weight"] = "bold"
plt.rcParams["axes.labelweight"] = "bold"
plt.rcParams["axes.titleweight"] = "bold"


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
                if np.isnan(block_numpy).any():
                    block_numpy = np.nan_to_num(block_numpy, nan=0.0)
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


class OEDCalculator:
    """Incremental Cholesky maintenance for cross-evaluation."""

    def __init__(self, h5_k, B_np, A_inv_np, Nt, r_sq, device, dtype):
        self.h5_k = h5_k
        self.B_np = B_np
        self.A_inv_np = A_inv_np
        self.Nt = Nt
        self.r_sq = r_sq
        self.device = device
        self.dtype = dtype
        self.S_indices = []
        self.L_S = torch.empty((0, 0), device=device, dtype=dtype)

    def update_cholesky(self, new_sensor_idx):
        col_start = new_sensor_idx * self.Nt
        col_end = col_start + self.Nt
        block_numpy = self.h5_k[col_start:col_end, col_start:col_end]
        if np.isnan(block_numpy).any():
            block_numpy = np.nan_to_num(block_numpy, nan=0.0)
        K_ii = torch.from_numpy(block_numpy).to(device=self.device, dtype=self.dtype)
        K_ii.mul_(self.r_sq).diagonal().add_(1.0)

        if len(self.S_indices) == 0:
            self.L_S = torch.linalg.cholesky(K_ii)
        else:
            k = len(self.S_indices)
            k_nt = k * self.Nt
            pinned_col = torch.empty((k_nt, self.Nt), dtype=K_ii.dtype).pin_memory()
            for row_idx, s_row in enumerate(self.S_indices):
                row_start = s_row * self.Nt
                row_end = row_start + self.Nt
                pinned_col[row_idx * self.Nt : (row_idx + 1) * self.Nt, :] = self.h5_k[
                    row_start:row_end, col_start:col_end
                ]
            K_Si = torch.empty((k_nt, self.Nt), device=self.device, dtype=self.dtype)
            K_Si.copy_(pinned_col)
            K_Si.mul_(self.r_sq)

            L_inv_K_Si = torch.linalg.solve_triangular(self.L_S, K_Si, upper=False)
            M = K_ii - L_inv_K_Si.T @ L_inv_K_Si
            L_M = torch.linalg.cholesky(M)

            new_size = (k + 1) * self.Nt
            new_L = torch.zeros((new_size, new_size), device=self.device, dtype=self.dtype)
            new_L[:k_nt, :k_nt] = self.L_S
            new_L[k_nt:, :k_nt] = L_inv_K_Si.T
            new_L[k_nt:, k_nt:] = L_M
            self.L_S = new_L

        self.S_indices.append(new_sensor_idx)

    def compute_regular_obj(self):
        return 2 * torch.sum(torch.log(torch.diag(self.L_S))).item()

    def compute_goal_obj(self):
        reg_obj, goal_obj, _ = evaluate_config(
            self.S_indices,
            self.h5_k,
            self.B_np,
            self.A_inv_np,
            self.Nt,
            self.r_sq,
            self.device,
            self.dtype,
            build_k_submatrix_from_h5,
        )
        del reg_obj
        return goal_obj


def run_cross_validation(args, device, compute_dtype):
    try:
        reg_data = np.loadtxt(args.reg_sensors_file)
        goal_data = np.loadtxt(args.goal_sensors_file)
    except Exception as e:
        print(f"Error loading sensor files: {e}")
        return None, None

    if reg_data.ndim == 1:
        reg_data = reg_data.reshape(1, -1)
    if goal_data.ndim == 1:
        goal_data = goal_data.reshape(1, -1)

    reg_indices = reg_data[:, 0].astype(int)
    goal_indices = goal_data[:, 0].astype(int)
    reg_orig_vals = reg_data[:, 1]
    goal_orig_vals = goal_data[:, 1]

    limit = min(len(reg_indices), len(goal_indices))
    print(f"Truncating evaluation to {limit} sensors (minimum of both files).")

    reg_indices = reg_indices[:limit]
    goal_indices = goal_indices[:limit]
    reg_orig_vals = reg_orig_vals[:limit]
    goal_orig_vals = goal_orig_vals[:limit]

    print("Opening HDF5 stores...")
    h5_k_file = h5py.File(args.h5_store_K, mode="r", rdcc_nbytes=0)
    try:
        dset_k = "K_matrix" if "K_matrix" in h5_k_file else list(h5_k_file.keys())[0]
        h5_k = h5_k_file[dset_k]
        Nt = h5_k.chunks[0]

        with h5py.File(args.h5_store_A_inv, mode="r", rdcc_nbytes=0) as h5_a:
            dset_a = "A_inv" if "A_inv" in h5_a else list(h5_a.keys())[0]
            A_inv_np = h5_a[dset_a][:]
        with h5py.File(args.h5_store_B, mode="r", rdcc_nbytes=0) as h5_b:
            dset_b = "B" if "B" in h5_b else list(h5_b.keys())[0]
            B_np = h5_b[dset_b][:]

        print("\n--- Regular sensor list: computing goal objective ---")
        calc_reg = OEDCalculator(h5_k, B_np, A_inv_np, Nt, args.r_sq, device, compute_dtype)
        reg_list_goal_objs = []
        for k, s_idx in enumerate(reg_indices):
            calc_reg.update_cholesky(s_idx)
            reg_list_goal_objs.append(calc_reg.compute_goal_obj())
            if (k + 1) % 10 == 0:
                print(f"  Processed {k + 1}/{limit}")

        print("\n--- Goal sensor list: computing regular objective ---")
        calc_goal = OEDCalculator(h5_k, B_np, A_inv_np, Nt, args.r_sq, device, compute_dtype)
        goal_list_reg_objs = []
        for k, s_idx in enumerate(goal_indices):
            calc_goal.update_cholesky(s_idx)
            goal_list_reg_objs.append(calc_goal.compute_regular_obj())
            if (k + 1) % 10 == 0:
                print(f"  Processed {k + 1}/{limit}")
    finally:
        h5_k_file.close()

    out_reg = np.column_stack((reg_indices, reg_orig_vals, reg_list_goal_objs))
    np.savetxt(
        args.out_reg_file,
        out_reg,
        header="Index Reg_Obj Goal_Obj",
        fmt=["%d", "%.6e", "%.6e"],
    )

    out_goal = np.column_stack((goal_indices, goal_list_reg_objs, goal_orig_vals))
    np.savetxt(
        args.out_goal_file,
        out_goal,
        header="Index Reg_Obj Goal_Obj",
        fmt=["%d", "%.6e", "%.6e"],
    )

    print(
        f"\nSaved cross-evaluated files to:\n  {args.out_reg_file}\n  {args.out_goal_file}"
    )
    return args.out_reg_file, args.out_goal_file


def plot_results(reg_file, goal_file):
    print("Generating comparison plots...")

    d_reg = np.loadtxt(reg_file)
    d_goal = np.loadtxt(goal_file)
    if d_reg.ndim == 1:
        d_reg = d_reg.reshape(1, -1)
    if d_goal.ndim == 1:
        d_goal = d_goal.reshape(1, -1)

    n_sensors = np.arange(1, len(d_reg) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    ax1.plot(n_sensors, d_reg[:, 1], "bo-", label="Standard (Optimal)", linewidth=2, markevery=5)
    ax1.plot(n_sensors, d_goal[:, 1], "rs--", label="Goal-Oriented", linewidth=2, markevery=5)
    ax1.set_title("Standard D-Optimal Objective")
    ax1.set_xlabel("Number of Sensors")
    ax1.set_ylabel("Objective Function Value")
    ax1.legend(loc="best")
    ax1.grid(True, alpha=0.3)
    ax1.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)

    ax2.plot(n_sensors, d_goal[:, 2], "ro-", label="Goal-Oriented (Optimal)", linewidth=2, markevery=5)
    ax2.plot(n_sensors, d_reg[:, 2], "bs--", label="Standard", linewidth=2, markevery=5)
    ax2.set_title("Goal-Oriented Objective")
    ax2.set_xlabel("Number of Sensors")
    ax2.set_ylabel("Objective Function Value")
    ax2.legend(loc="best")
    ax2.grid(True, alpha=0.3)
    ax2.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)

    plt.tight_layout()
    plot_path = "oed_comparison_plot.svg"
    plt.savefig(plot_path, dpi=300)
    print(f"Plot saved to {plot_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Cross-evaluate Standard vs Goal-Oriented Sensors (HDF5)"
    )
    parser.add_argument(
        "--reg_sensors_file", type=str, required=True, help="Checkpoint from D-optimal run."
    )
    parser.add_argument(
        "--goal_sensors_file", type=str, required=True, help="Checkpoint from QOI run."
    )
    parser.add_argument("--h5_store_K", type=str, help="Path to HDF5 store for K.")
    parser.add_argument("--h5_store_A_inv", type=str, help="Path to HDF5 store for A_inv.")
    parser.add_argument("--h5_store_B", type=str, help="Path to HDF5 store for B.")
    parser.add_argument("--r_sq", type=float, default=1.0, help="Scaling factor r^2.")
    parser.add_argument(
        "--precision", type=str, choices=["single", "double"], default="single"
    )
    parser.add_argument("--out_reg_file", type=str, default="cross_eval_reg_sensors.txt")
    parser.add_argument("--out_goal_file", type=str, default="cross_eval_goal_sensors.txt")
    parser.add_argument(
        "--plot_only",
        action="store_true",
        help="Skip computation, plot existing 3-column output files.",
    )
    args = parser.parse_args()

    if args.plot_only:
        plot_results(args.reg_sensors_file, args.goal_sensors_file)
        return

    if not all([args.h5_store_K, args.h5_store_A_inv, args.h5_store_B]):
        print("Error: HDF5 stores must be provided for computation mode.")
        return

    device = resolve_torch_device()
    if device.type == "cuda":
        torch.cuda.set_device(device)
    print(f"Using device: {device}")

    compute_dtype = torch.float64 if args.precision == "double" else torch.float32
    torch.set_grad_enabled(False)

    f1, f2 = run_cross_validation(args, device, compute_dtype)
    if f1 and f2:
        plot_results(f1, f2)


if __name__ == "__main__":
    main()
