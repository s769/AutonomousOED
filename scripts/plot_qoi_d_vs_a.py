#!/usr/bin/env python3
"""Compare goal-oriented D-opt vs A-opt selections + plot A-opt objective curve.

Produces:
  - side-by-side selection animation (mp4) and final stills (pdf/svg)
  - A-opt f_A vs number of sensors (pdf/svg/png)

Example:

  python scripts/plot_qoi_d_vs_a.py \\
    --dopt designs/rebuilt_175/qoi_dopt_175.txt \\
    --aopt designs/rebuilt_175/qoi_aopt_175.txt \\
    --out_dir figures/local
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import aoed_paths  # noqa: E402  (data locations; AOED_DATA_ROOT redirects them)

sns.set_context("talk")
sns.set_style("whitegrid")
plt.rcParams["font.weight"] = "bold"
plt.rcParams["axes.labelweight"] = "bold"
plt.rcParams["axes.titleweight"] = "bold"
plt.switch_backend("Agg")


def _load_selection(path: str):
    a = np.loadtxt(path)
    if a.ndim == 1:
        a = a.reshape(1, -1)
    ids = a[:, 0].astype(int)
    obj = a[:, 1].astype(float) if a.shape[1] > 1 else None
    return ids, obj


def plot_aopt_curve(aopt_path: str, out_dir: str, stem: str = "qoi_aopt_objective") -> list[str]:
    ids, obj = _load_selection(aopt_path)
    if obj is None:
        raise SystemExit(f"no objective column in {aopt_path}")
    k = np.arange(1, len(obj) + 1)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(k, obj, color="#2a9d8f", lw=2.5)
    ax.set_xlabel("Number of sensors")
    ax.set_ylabel(r"$f_A(S)=\mathrm{tr}[K_S^{-1} W_S W_S^*]$")
    ax.set_title("Goal-oriented A-optimal objective")
    ax.set_xlim(1, len(obj))
    fig.tight_layout()
    paths = []
    for ext in ("pdf", "svg", "png"):
        p = os.path.join(out_dir, f"{stem}.{ext}")
        fig.savefig(p, dpi=300 if ext != "svg" else None, bbox_inches="tight")
        paths.append(p)
        print("Wrote", p)
    plt.close(fig)
    return paths


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--sensors_file",
        default=aoed_paths.MESH + "/mw-mesh-300m-sens-12x50-latlon.csv",
    )
    ap.add_argument(
        "--qoi_locations_file",
        default=aoed_paths.MESH + "/mw-mesh-300m-qoi-21-latlon.csv",
    )
    ap.add_argument("--dopt", required=True, help="QoI D-opt selection file")
    ap.add_argument("--aopt", required=True, help="QoI A-opt selection file")
    ap.add_argument("--out_dir", default="figures/local")
    ap.add_argument("--stem", default="sensor_selection_qoi_d_vs_a")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--skip_video", action="store_true")
    ap.add_argument(
        "--also_copy",
        default="",
        help="Optional extra directory to mirror plot outputs into (e.g. designs/rebuilt_175).",
    )
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    written = plot_aopt_curve(args.aopt, args.out_dir)

    if not args.skip_video:
        repo = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        anim = os.path.join(repo, "scripts", "animate_sensor_select.py")
        cmd = [
            sys.executable,
            anim,
            "--sensors_file",
            args.sensors_file,
            "--reg_file",
            args.dopt,
            "--goal_file",
            args.aopt,
            "--qoi_locations_file",
            args.qoi_locations_file,
            "--out_dir",
            args.out_dir,
            "--stem",
            args.stem,
            "--fps",
            str(args.fps),
            "--reg_title",
            "Goal-Oriented D-Optimal",
            "--goal_title",
            "Goal-Oriented A-Optimal",
            "--qoi_on_both",
        ]
        print("Running:", " ".join(cmd))
        subprocess.check_call(cmd, cwd=repo)
        for ext in (".mp4", "_final.pdf", "_final.svg"):
            written.append(os.path.join(args.out_dir, f"{args.stem}{ext}"))

    if args.also_copy:
        import shutil

        os.makedirs(args.also_copy, exist_ok=True)
        for p in written:
            if os.path.isfile(p):
                dest = os.path.join(args.also_copy, os.path.basename(p))
                shutil.copy2(p, dest)
                print("Copied to", dest)


if __name__ == "__main__":
    main()
