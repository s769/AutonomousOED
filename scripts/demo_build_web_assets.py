#!/usr/bin/env python3
"""Build lightweight web assets for the Cascadia OED live-demo UI.

Heavy I/O stays on pscratch. HOME only gets a tiny symlink/README pointer.

Writes under --out_dir (default /pscratch/sd/s/srvenkat/oed_demo/data):
  sensors.json, reference.json, scenarios/*.json, frames/ref_*.png
"""

from __future__ import annotations

import argparse
import json
import os

import h5py
import numpy as np
import pandas as pd


def _load_order(path: str) -> list[int]:
    a = np.loadtxt(path)
    if a.ndim == 1:
        return [int(a[0])] if a.size else []
    return a[:, 0].astype(int).tolist()


def _rasterize_frame(
    lon: np.ndarray,
    lat: np.ndarray,
    values: np.ndarray,
    lon_edges: np.ndarray,
    lat_edges: np.ndarray,
) -> np.ndarray:
    """Mean-aggregate scattered mesh values onto a lon/lat grid."""
    nlon, nlat = len(lon_edges) - 1, len(lat_edges) - 1
    acc = np.zeros((nlat, nlon), dtype=np.float64)
    cnt = np.zeros((nlat, nlon), dtype=np.int32)
    i = np.clip(np.searchsorted(lon_edges, lon, side="right") - 1, 0, nlon - 1)
    j = np.clip(np.searchsorted(lat_edges, lat, side="right") - 1, 0, nlat - 1)
    np.add.at(acc, (j, i), values)
    np.add.at(cnt, (j, i), 1)
    out = np.full((nlat, nlon), np.nan, dtype=np.float32)
    m = cnt > 0
    out[m] = (acc[m] / cnt[m]).astype(np.float32)
    return out


def _save_png(path: str, grid: np.ndarray, vmin: float, vmax: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rgba = np.zeros(grid.shape + (4,), dtype=np.float32)
    norm = np.clip((grid - vmin) / max(vmax - vmin, 1e-12), 0, 1)
    cmap = plt.get_cmap("viridis")
    colored = cmap(np.nan_to_num(norm, nan=0.0))
    rgba[...] = colored
    rgba[~np.isfinite(grid), 3] = 0.0
    plt.imsave(path, rgba, origin="lower")


def _bbox_polygon(df: pd.DataFrame, pad: float = 0.15) -> list[list[float]]:
    lo, hi = float(df["lon"].min()) - pad, float(df["lon"].max()) + pad
    la, hb = float(df["lat"].min()) - pad, float(df["lat"].max()) + pad
    return [[lo, la], [hi, la], [hi, hb], [lo, hb], [lo, la]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out_dir",
        default="/pscratch/sd/s/srvenkat/oed_demo/data",
    )
    ap.add_argument(
        "--sensors_csv",
        default="/global/homes/s/srvenkat/mesh_generation/mw-mesh-300m-sens-12x50-latlon.csv",
    )
    ap.add_argument(
        "--selection",
        default="/global/homes/s/srvenkat/testing/certificates/oed175_rebuilt_select_single_n4.txt",
    )
    ap.add_argument(
        "--uq_h5",
        default="/pscratch/sd/s/srvenkat/oed_disp_uq/oed175_rebuilt_disp_uq_anim.h5",
    )
    ap.add_argument("--nlon", type=int, default=180)
    ap.add_argument("--nlat", type=int, default=220)
    ap.add_argument(
        "--frame_ks",
        type=str,
        default="0,10,25,50,75,100,125,150,175",
        help="Comma-separated prefix lengths to rasterize",
    )
    ap.add_argument("--mesh_stride", type=int, default=8, help="Subsample mesh points")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "frames"), exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "scenarios"), exist_ok=True)

    df = pd.read_csv(args.sensors_csv)
    sensors = [
        {"id": int(i), "lon": float(r.lon), "lat": float(r.lat), "z": float(r.height)}
        for i, r in df.iterrows()
    ]
    with open(os.path.join(args.out_dir, "sensors.json"), "w") as f:
        json.dump({"sensors": sensors}, f)

    order = _load_order(args.selection)
    with open(os.path.join(args.out_dir, "reference.json"), "w") as f:
        json.dump(
            {
                "name": "reference_dopt_rebuilt",
                "selection_file": args.selection,
                "order": order,
                "budget": len(order),
                "objective": "doptimal",
                "r_sq": 1e4,
            },
            f,
            indent=2,
        )

    # Two illustrative cable-branch exclusion zones intersecting the design.
    sel_df = df.iloc[order].copy()
    sel_df["sid"] = order
    # Southern offshore branch: south + west-ish selected sensors
    south = sel_df[(sel_df["lat"] < 44.2) & (sel_df["lon"] < -125.5)]
    # Northern nearshore branch: north + east-ish
    north = sel_df[(sel_df["lat"] > 47.5) & (sel_df["lon"] > -126.0)]
    # Grow to ~12–20 sites by nearest candidates in the same bbox among ALL sensors
    def expand_branch(seed_df: pd.DataFrame, name: str, blurb: str) -> dict:
        if len(seed_df) == 0:
            raise SystemExit(f"empty seed for {name}")
        poly = _bbox_polygon(seed_df)
        lo = min(p[0] for p in poly)
        hi = max(p[0] for p in poly)
        la = min(p[1] for p in poly)
        hb = max(p[1] for p in poly)
        inside = df[(df["lon"] >= lo) & (df["lon"] <= hi) & (df["lat"] >= la) & (df["lat"] <= hb)]
        excl = sorted(int(i) for i in inside.index.tolist())
        hit = [s for s in order if s in set(excl)]
        return {
            "id": name,
            "title": blurb,
            "story": (
                "Survey finds the planned cable corridor unsuitable "
                "(rocky/steep seabed). Sites served only by that branch "
                "are deferred for this deployment phase."
            ),
            "polygon": poly,
            "exclude": excl,
            "reference_hit": hit,
            "n_exclude": len(excl),
            "n_reference_lost": len(hit),
        }

    scenarios = [
        expand_branch(
            south,
            "branch_south",
            "Drop southern cable branch",
        ),
        expand_branch(
            north,
            "branch_north",
            "Drop northern nearshore branch",
        ),
    ]
    for sc in scenarios:
        path = os.path.join(args.out_dir, "scenarios", f"{sc['id']}.json")
        with open(path, "w") as f:
            json.dump(sc, f, indent=2)
        excl_path = os.path.join(args.out_dir, "scenarios", f"{sc['id']}_exclude.txt")
        np.savetxt(excl_path, np.array(sc["exclude"], dtype=int), fmt="%d")
        print(
            f"{sc['id']}: exclude {sc['n_exclude']} candidates, "
            f"removes {sc['n_reference_lost']} reference sensors"
        )

    # Rasterize UQ frames (fixed color scale across ks)
    frame_ks = [int(x) for x in args.frame_ks.split(",") if x.strip() != ""]
    with h5py.File(args.uq_h5, "r") as h5f:
        pts = h5f["mesh/points"][:: args.mesh_stride]
        lon, lat = pts[:, 0], pts[:, 1]
        lon_edges = np.linspace(lon.min(), lon.max(), args.nlon + 1)
        lat_edges = np.linspace(lat.min(), lat.max(), args.nlat + 1)
        # Color scale from empty vs full
        v0 = h5f["data/std_dev_sequence"][0, :: args.mesh_stride]
        v1 = h5f["data/std_dev_sequence"][min(175, h5f["data/std_dev_sequence"].shape[0] - 1), :: args.mesh_stride]
        vmin = float(np.nanpercentile(v1, 2))
        vmax = float(np.nanpercentile(v0, 98))
        meta = {
            "vmin": vmin,
            "vmax": vmax,
            "nlon": args.nlon,
            "nlat": args.nlat,
            "lon_min": float(lon_edges[0]),
            "lon_max": float(lon_edges[-1]),
            "lat_min": float(lat_edges[0]),
            "lat_max": float(lat_edges[-1]),
            "mesh_stride": args.mesh_stride,
            "frames": [],
        }
        for k in frame_ks:
            k = min(k, h5f["data/std_dev_sequence"].shape[0] - 1)
            vals = h5f["data/std_dev_sequence"][k, :: args.mesh_stride]
            grid = _rasterize_frame(lon, lat, vals, lon_edges, lat_edges)
            png = os.path.join(args.out_dir, "frames", f"ref_{k:03d}.png")
            _save_png(png, grid, vmin, vmax)
            mean_std = float(np.nanmean(vals))
            meta["frames"].append({"k": k, "png": f"frames/ref_{k:03d}.png", "mean_std": mean_std})
            print(f"frame k={k} mean_std={mean_std:.4f} -> {png}")

    with open(os.path.join(args.out_dir, "frames_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    manifest = {
        "sensors": "sensors.json",
        "reference": "reference.json",
        "frames_meta": "frames_meta.json",
        "scenarios": [f"scenarios/{s['id']}.json" for s in scenarios],
    }
    with open(os.path.join(args.out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print("Wrote", args.out_dir)


if __name__ == "__main__":
    main()
