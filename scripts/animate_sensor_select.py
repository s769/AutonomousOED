#!/usr/bin/env python3
"""Animate greedy sensor selection for standard and goal-oriented designs side-by-side.

Produces an MP4 like ``sensor_selection_both.mp4``: left panel = regular D-optimal
order, right panel = QoI order. Gold QoI location stars appear on the
goal-oriented panel by default (or both panels with ``--qoi_on_both``).
Also writes the final frame as PDF and SVG.

Example:

  python scripts/animate_sensor_select.py \\
    --sensors_file ../mesh_generation/mw-mesh-300m-sens-12x50-latlon.csv \\
    --reg_file /path/to/oed175_rebuilt_select_single_n4.txt \\
    --goal_file /path/to/oed175_qoi_rebuilt_single_n4.txt \\
    --qoi_locations_file ../mesh_generation/mw-mesh-300m-qoi-21-latlon.csv \\
    --out_dir figures/local
"""

from __future__ import annotations

import argparse
import os

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from tqdm import tqdm

try:
    import imageio_ffmpeg

    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:
    pass

plt.switch_backend("Agg")
sns.set_context("talk")
sns.set_style("whitegrid")
plt.rcParams["font.weight"] = "bold"
plt.rcParams["axes.labelweight"] = "bold"
plt.rcParams["axes.titleweight"] = "bold"


def _load_order(path: str) -> list[int]:
    data = np.loadtxt(path)
    if data.ndim == 1:
        return [int(data[0])] if data.size == 1 else data.astype(int).tolist()
    return data[:, 0].astype(int).tolist()


def _setup_map(ax, df_all, df_qoi, title: str):
    """df_qoi stars only drawn when provided (goal panel)."""
    ax.scatter(
        df_all["lon"],
        df_all["lat"],
        c="lightgray",
        s=20,
        zorder=1,
        label="All Sensors",
    )
    scat = ax.scatter([], [], c="red", s=40, zorder=3, label="Selected Sensors")
    if df_qoi is not None and len(df_qoi):
        ax.scatter(
            df_qoi["lon"],
            df_qoi["lat"],
            c="gold",
            marker="*",
            s=150,
            zorder=4,
            label="QOI Locations",
            edgecolors="black",
        )
    text = ax.text(
        0.95,
        0.95,
        "",
        transform=ax.transAxes,
        ha="right",
        va="top",
        bbox=dict(
            facecolor="white", alpha=0.8, edgecolor="none", boxstyle="round,pad=0.3"
        ),
    )
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.legend(loc="lower left")
    ax.grid(True, linestyle="--", alpha=0.6)
    return scat, text


def _stem_paths(out_dir: str, stem: str):
    return {
        "mp4": os.path.join(out_dir, f"{stem}.mp4"),
        "pdf": os.path.join(out_dir, f"{stem}_final.pdf"),
        "svg": os.path.join(out_dir, f"{stem}_final.svg"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensors_file", type=str, required=True)
    parser.add_argument("--reg_file", type=str, required=True, help="Ordered D-opt selection")
    parser.add_argument("--goal_file", type=str, required=True, help="Ordered QoI selection")
    parser.add_argument(
        "--qoi_locations_file",
        type=str,
        default="",
        help="Optional QoI lat/lon CSV (gold stars on goal panel; both with --qoi_on_both).",
    )
    parser.add_argument(
        "--qoi_on_both",
        action="store_true",
        help="Draw QoI location stars on both panels (for goal-vs-goal comparisons).",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="figures/local",
        help="Output directory for mp4/pdf/svg (default: figures/local).",
    )
    parser.add_argument(
        "--stem",
        type=str,
        default="sensor_selection_both",
        help="Basename for outputs (mp4 + _final.pdf/.svg).",
    )
    parser.add_argument("--out_vid", type=str, default="", help="Override mp4 path.")
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument(
        "--reg_title",
        type=str,
        default="Standard D-Optimal Selection",
    )
    parser.add_argument(
        "--goal_title",
        type=str,
        default="Goal-Oriented D-Optimal Selection",
    )
    args = parser.parse_args()

    df_all = pd.read_csv(args.sensors_file)
    reg_order = _load_order(args.reg_file)
    goal_order = _load_order(args.goal_file)
    n_all = len(df_all)
    reg_order = [i for i in reg_order if 0 <= i < n_all]
    goal_order = [i for i in goal_order if 0 <= i < n_all]
    df_reg = df_all.loc[reg_order].copy()
    df_goal = df_all.loc[goal_order].copy()

    df_qoi = None
    if args.qoi_locations_file:
        df_qoi = pd.read_csv(args.qoi_locations_file)

    os.makedirs(args.out_dir, exist_ok=True)
    paths = _stem_paths(args.out_dir, args.stem)
    if args.out_vid:
        paths["mp4"] = args.out_vid
        os.makedirs(os.path.dirname(os.path.abspath(paths["mp4"])) or ".", exist_ok=True)

    # Frame 0 = empty selection; then one sensor per frame through full designs.
    n_select = max(len(reg_order), len(goal_order))
    anim_frames = n_select + 1
    print(
        f"Animating {anim_frames} frames "
        f"(reg={len(reg_order)}, goal={len(goal_order)}; frame 0 empty) → {paths['mp4']}"
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8), sharex=True, sharey=True)
    # QoI stars on right panel by default; both panels when --qoi_on_both.
    df_qoi_left = df_qoi if args.qoi_on_both else None
    scat_reg, text_reg = _setup_map(ax1, df_all, df_qoi_left, args.reg_title)
    scat_goal, text_goal = _setup_map(ax2, df_all, df_qoi, args.goal_title)
    plt.setp(ax2.get_yticklabels(), visible=False)
    ax2.set_ylabel("")
    fig.tight_layout(rect=[0, 0.02, 1, 0.98])

    def init():
        scat_reg.set_offsets(np.empty((0, 2)))
        scat_goal.set_offsets(np.empty((0, 2)))
        text_reg.set_text(f"Sensors: 0/{len(df_reg)}")
        text_goal.set_text(f"Sensors: 0/{len(df_goal)}")
        return [scat_reg, scat_goal, text_reg, text_goal]

    def update(frame):
        # frame 0: no sensors; frame k: first k sensors
        n_r = min(frame, len(df_reg))
        n_g = min(frame, len(df_goal))
        if n_r == 0:
            scat_reg.set_offsets(np.empty((0, 2)))
        else:
            scat_reg.set_offsets(df_reg.iloc[:n_r][["lon", "lat"]].to_numpy())
        if n_g == 0:
            scat_goal.set_offsets(np.empty((0, 2)))
        else:
            scat_goal.set_offsets(df_goal.iloc[:n_g][["lon", "lat"]].to_numpy())
        text_reg.set_text(f"Sensors: {n_r}/{len(df_reg)}")
        text_goal.set_text(f"Sensors: {n_g}/{len(df_goal)}")
        return [scat_reg, scat_goal, text_reg, text_goal]

    ani = animation.FuncAnimation(
        fig, update, frames=anim_frames, init_func=init, blit=False
    )

    with tqdm(total=anim_frames, desc="Writing Video", unit="frame") as pbar:
        writer = animation.FFMpegWriter(
            fps=args.fps,
            codec="libx264",
            extra_args=["-pix_fmt", "yuv420p"],
        )
        ani.save(
            paths["mp4"],
            writer=writer,
            dpi=args.dpi,
            progress_callback=lambda *_: pbar.update(1),
        )
    print(f"Animation saved to {paths['mp4']}")

    # Final frame stills (full selections).
    update(anim_frames - 1)
    fig.savefig(paths["pdf"], dpi=300, bbox_inches="tight")
    fig.savefig(paths["svg"], dpi=300, bbox_inches="tight")
    print(f"Final frame saved to {paths['pdf']} and {paths['svg']}")
    plt.close(fig)


if __name__ == "__main__":
    main()
