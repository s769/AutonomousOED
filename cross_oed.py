"""Cross-evaluate sensor lists: standard D vs goal D, or goal D vs goal A."""

import argparse

import h5py
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch

from a_opt_ops import a_score_from_factor
from cuda_device import resolve_torch_device
from qoi_ops import goal_score_from_factor, make_fp64_slogdet_scratch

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

    def __init__(
        self,
        h5_k,
        B_np,
        a_inv,
        identity_nq,
        Nt,
        r_sq,
        device,
        dtype,
        fp64_scratch,
    ):
        self.h5_k = h5_k
        self.B_np = B_np
        self.a_inv = a_inv
        self.identity_nq = identity_nq
        self.fp64_scratch = fp64_scratch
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
            pinned_np = pinned_col.numpy()
            for row_idx, s_row in enumerate(self.S_indices):
                row_start = s_row * self.Nt
                row_end = row_start + self.Nt
                block = np.asarray(self.h5_k[row_start:row_end, col_start:col_end])
                if np.isnan(block).any():
                    block = np.nan_to_num(block, nan=0.0)
                pinned_np[row_idx * self.Nt : (row_idx + 1) * self.Nt, :] = block
            K_Si = torch.empty((k_nt, self.Nt), device=self.device, dtype=self.dtype)
            K_Si.copy_(pinned_col)
            K_Si.mul_(self.r_sq)

            L_inv_K_Si = torch.linalg.solve_triangular(self.L_S, K_Si, upper=False)
            M = K_ii - L_inv_K_Si.T @ L_inv_K_Si
            L_M = torch.linalg.cholesky(M)

            new_size = (k + 1) * self.Nt
            # Drop old L before allocating new to limit peak VRAM (old+new).
            old_L = self.L_S
            self.L_S = None
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            new_L = torch.zeros(
                (new_size, new_size), device=self.device, dtype=self.dtype
            )
            new_L[:k_nt, :k_nt] = old_L
            new_L[k_nt:, :k_nt] = L_inv_K_Si.T
            new_L[k_nt:, k_nt:] = L_M
            del old_L, K_Si, L_inv_K_Si, M, L_M
            self.L_S = new_L

        self.S_indices.append(new_sensor_idx)

    def compute_regular_obj(self):
        return 2 * torch.sum(torch.log(torch.diag(self.L_S))).item()

    def compute_goal_obj(self):
        # Reuse maintained L_S — do not rebuild full K_S each step (OOMs at ~175).
        return goal_score_from_factor(
            self.L_S,
            self.B_np,
            self.S_indices,
            self.Nt,
            self.r_sq,
            self.a_inv,
            self.identity_nq,
            self.device,
            self.dtype,
            fp64_scratch=self.fp64_scratch,
        )

    def compute_a_obj(self):
        """Goal-oriented A: f_A = tr[K_S^{-1} B_S B_S^T]."""
        return a_score_from_factor(
            self.L_S,
            self.B_np,
            self.S_indices,
            self.Nt,
            self.device,
            self.dtype,
        )


def _load_two_cols(path):
    data = np.loadtxt(path)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    return data[:, 0].astype(int), data[:, 1]


def _open_operators(args, device, compute_dtype):
    h5_k_file = h5py.File(args.h5_store_K, mode="r", rdcc_nbytes=0)
    dset_k = "K_matrix" if "K_matrix" in h5_k_file else list(h5_k_file.keys())[0]
    h5_k = h5_k_file[dset_k]
    Nt = h5_k.chunks[0]

    with h5py.File(args.h5_store_B, mode="r", rdcc_nbytes=0) as h5_b:
        dset_b = "B" if "B" in h5_b else list(h5_b.keys())[0]
        B_np = h5_b[dset_b][:]

    a_inv = identity_nq = fp64_scratch = None
    if args.h5_store_A_inv:
        with h5py.File(args.h5_store_A_inv, mode="r", rdcc_nbytes=0) as h5_a:
            dset_a = "A_inv" if "A_inv" in h5_a else list(h5_a.keys())[0]
            A_inv_np = h5_a[dset_a][:]
        a_inv = torch.from_numpy(A_inv_np).to(device=device, dtype=compute_dtype)
        identity_nq = torch.eye(a_inv.shape[0], device=device, dtype=compute_dtype)
        fp64_scratch = make_fp64_slogdet_scratch(a_inv, device=device)
        del A_inv_np

    return h5_k_file, h5_k, Nt, B_np, a_inv, identity_nq, fp64_scratch


def run_cross_validation(args, device, compute_dtype):
    try:
        reg_indices, reg_orig_vals = _load_two_cols(args.reg_sensors_file)
        goal_indices, goal_orig_vals = _load_two_cols(args.goal_sensors_file)
    except Exception as e:
        print(f"Error loading sensor files: {e}")
        return None, None

    limit = min(len(reg_indices), len(goal_indices))
    print(f"Truncating evaluation to {limit} sensors (minimum of both files).")

    reg_indices = reg_indices[:limit]
    goal_indices = goal_indices[:limit]
    reg_orig_vals = reg_orig_vals[:limit]
    goal_orig_vals = goal_orig_vals[:limit]

    print("Opening HDF5 stores...")
    h5_k_file, h5_k, Nt, B_np, a_inv, identity_nq, fp64_scratch = _open_operators(
        args, device, compute_dtype
    )
    try:
        print("\n--- Regular sensor list: computing goal objective ---")
        calc_reg = OEDCalculator(
            h5_k,
            B_np,
            a_inv,
            identity_nq,
            Nt,
            args.r_sq,
            device,
            compute_dtype,
            fp64_scratch,
        )
        reg_list_goal_objs = []
        for k, s_idx in enumerate(reg_indices):
            calc_reg.update_cholesky(int(s_idx))
            reg_list_goal_objs.append(calc_reg.compute_goal_obj())
            if (k + 1) % 10 == 0:
                print(f"  Processed {k + 1}/{limit}")

        del calc_reg
        if device.type == "cuda":
            torch.cuda.empty_cache()

        print("\n--- Goal sensor list: computing regular objective ---")
        calc_goal = OEDCalculator(
            h5_k,
            B_np,
            a_inv,
            identity_nq,
            Nt,
            args.r_sq,
            device,
            compute_dtype,
            fp64_scratch,
        )
        goal_list_reg_objs = []
        for k, s_idx in enumerate(goal_indices):
            calc_goal.update_cholesky(int(s_idx))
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


def run_cross_d_vs_a(args, device, compute_dtype):
    """Cross-eval goal D-opt vs goal A-opt lists on both goal objectives."""
    try:
        d_indices, d_orig = _load_two_cols(args.reg_sensors_file)  # QoI D-opt
        a_indices, a_orig = _load_two_cols(args.goal_sensors_file)  # QoI A-opt
    except Exception as e:
        print(f"Error loading sensor files: {e}")
        return None, None

    limit = min(len(d_indices), len(a_indices))
    print(f"Truncating evaluation to {limit} sensors (minimum of both files).")
    d_indices, d_orig = d_indices[:limit], d_orig[:limit]
    a_indices, a_orig = a_indices[:limit], a_orig[:limit]

    print("Opening HDF5 stores...")
    h5_k_file, h5_k, Nt, B_np, a_inv, identity_nq, fp64_scratch = _open_operators(
        args, device, compute_dtype
    )
    try:
        print("\n--- D-opt list: computing A-optimal objective ---")
        calc_d = OEDCalculator(
            h5_k,
            B_np,
            a_inv,
            identity_nq,
            Nt,
            args.r_sq,
            device,
            compute_dtype,
            fp64_scratch,
        )
        d_list_a_objs = []
        for k, s_idx in enumerate(d_indices):
            calc_d.update_cholesky(int(s_idx))
            d_list_a_objs.append(calc_d.compute_a_obj())
            if (k + 1) % 10 == 0:
                print(f"  Processed {k + 1}/{limit}")

        del calc_d
        if device.type == "cuda":
            torch.cuda.empty_cache()

        print("\n--- A-opt list: computing D-optimal (goal) objective ---")
        calc_a = OEDCalculator(
            h5_k,
            B_np,
            a_inv,
            identity_nq,
            Nt,
            args.r_sq,
            device,
            compute_dtype,
            fp64_scratch,
        )
        a_list_d_objs = []
        for k, s_idx in enumerate(a_indices):
            calc_a.update_cholesky(int(s_idx))
            a_list_d_objs.append(calc_a.compute_goal_obj())
            if (k + 1) % 10 == 0:
                print(f"  Processed {k + 1}/{limit}")
    finally:
        h5_k_file.close()

    out_d = np.column_stack((d_indices, d_orig, d_list_a_objs))
    np.savetxt(
        args.out_reg_file,
        out_d,
        header="Index D_Obj A_Obj",
        fmt=["%d", "%.6e", "%.6e"],
    )

    out_a = np.column_stack((a_indices, a_list_d_objs, a_orig))
    np.savetxt(
        args.out_goal_file,
        out_a,
        header="Index D_Obj A_Obj",
        fmt=["%d", "%.6e", "%.6e"],
    )

    print(
        f"\nSaved cross-evaluated files to:\n  {args.out_reg_file}\n  {args.out_goal_file}"
    )
    return args.out_reg_file, args.out_goal_file


def plot_results(reg_file, goal_file, plot_path="oed_comparison_plot.svg"):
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
    plt.savefig(plot_path, dpi=300)
    if plot_path.endswith(".svg"):
        pdf_path = plot_path[:-4] + ".pdf"
        plt.savefig(pdf_path, dpi=300)
        print(f"Plot saved to {plot_path} and {pdf_path}")
    else:
        print(f"Plot saved to {plot_path}")


def plot_results_d_vs_a(dopt_file, aopt_file, plot_path="oed_comparison_d_vs_a.svg"):
    """Same style as plot_results, labels for goal D-opt vs goal A-opt."""
    print("Generating D-opt vs A-opt comparison plots...")

    d_d = np.loadtxt(dopt_file)
    d_a = np.loadtxt(aopt_file)
    if d_d.ndim == 1:
        d_d = d_d.reshape(1, -1)
    if d_a.ndim == 1:
        d_a = d_a.reshape(1, -1)

    n_sensors = np.arange(1, len(d_d) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    ax1.plot(n_sensors, d_d[:, 1], "bo-", label="D-Optimal (Optimal)", linewidth=2, markevery=5)
    ax1.plot(n_sensors, d_a[:, 1], "rs--", label="A-Optimal", linewidth=2, markevery=5)
    ax1.set_title("Goal-Oriented D-Optimal Objective")
    ax1.set_xlabel("Number of Sensors")
    ax1.set_ylabel("Objective Function Value")
    ax1.legend(loc="best")
    ax1.grid(True, alpha=0.3)
    ax1.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)

    ax2.plot(n_sensors, d_a[:, 2], "ro-", label="A-Optimal (Optimal)", linewidth=2, markevery=5)
    ax2.plot(n_sensors, d_d[:, 2], "bs--", label="D-Optimal", linewidth=2, markevery=5)
    ax2.set_title("Goal-Oriented A-Optimal Objective")
    ax2.set_xlabel("Number of Sensors")
    ax2.set_ylabel("Objective Function Value")
    ax2.legend(loc="best")
    ax2.grid(True, alpha=0.3)
    ax2.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)

    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    if plot_path.endswith(".svg"):
        pdf_path = plot_path[:-4] + ".pdf"
        plt.savefig(pdf_path, dpi=300)
        print(f"Plot saved to {plot_path} and {pdf_path}")
    else:
        print(f"Plot saved to {plot_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Cross-evaluate sensor selections (HDF5)"
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["reg_vs_goal", "d_vs_a"],
        default="reg_vs_goal",
        help="reg_vs_goal: standard D vs goal D; d_vs_a: goal D vs goal A.",
    )
    parser.add_argument(
        "--reg_sensors_file",
        type=str,
        required=True,
        help="First selection file (standard D-opt, or QoI D-opt in d_vs_a).",
    )
    parser.add_argument(
        "--goal_sensors_file",
        type=str,
        required=True,
        help="Second selection file (QoI D-opt, or QoI A-opt in d_vs_a).",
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
    parser.add_argument(
        "--plot_path",
        type=str,
        default="oed_comparison_plot.svg",
        help="Output path for the cross-evaluation comparison plot.",
    )
    args = parser.parse_args()

    plot_fn = plot_results_d_vs_a if args.mode == "d_vs_a" else plot_results

    if args.plot_only:
        plot_fn(args.reg_sensors_file, args.goal_sensors_file, args.plot_path)
        return

    if not args.h5_store_K or not args.h5_store_B:
        print("Error: --h5_store_K and --h5_store_B are required for computation.")
        return
    if not args.h5_store_A_inv:
        print("Error: --h5_store_A_inv is required.")
        return

    device = resolve_torch_device()
    if device.type == "cuda":
        torch.cuda.set_device(device)
    print(f"Using device: {device}")

    compute_dtype = torch.float64 if args.precision == "double" else torch.float32
    torch.set_grad_enabled(False)

    if args.mode == "d_vs_a":
        f1, f2 = run_cross_d_vs_a(args, device, compute_dtype)
    else:
        f1, f2 = run_cross_validation(args, device, compute_dtype)
    if f1 and f2:
        plot_fn(f1, f2, args.plot_path)


if __name__ == "__main__":
    main()
