#!/usr/bin/env python3
"""Rasterize one posterior-std frame from a reduction HDF5 using the demo color scale."""

import argparse
import json
import os

import h5py
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reduction", required=True)
    ap.add_argument(
        "--prior",
        default="/pscratch/sd/s/skw/CDS_SHARED/mw-mesh-420s/files/disp_prior_4_UQ.h5",
    )
    ap.add_argument(
        "--mapping",
        default="/global/homes/s/srvenkat/mesh_generation/param_idx_out.h5",
    )
    ap.add_argument(
        "--mesh_h5",
        default="/pscratch/sd/s/srvenkat/oed_disp_uq/oed175_rebuilt_disp_uq_anim.h5",
    )
    ap.add_argument("--data", default="/pscratch/sd/s/srvenkat/oed_demo/data")
    ap.add_argument("--png", required=True)
    ap.add_argument("--r_sq", type=float, default=1e4)
    ap.add_argument("--unit_scale", type=float, default=0.2526)
    args = ap.parse_args()

    meta = json.load(open(os.path.join(args.data, "frames_meta.json")))
    vmin, vmax = meta["vmin"], meta["vmax"]
    stride = int(meta.get("mesh_stride", 8))

    with h5py.File(args.reduction, "r") as f:
        red = f["vec"][-1, :]
    with h5py.File(args.prior, "r") as f:
        prior = f["vec"][:]
    with h5py.File(args.mapping, "r") as f:
        param_idx_out = np.array(f["vec"][:], dtype=np.int32)
    inv = np.empty_like(param_idx_out)
    inv[param_idx_out] = np.arange(len(param_idx_out))
    prior_mesh = prior[inv]
    red_mesh = red[inv]
    var = np.maximum(prior_mesh - args.r_sq * red_mesh, 0.0)
    std = np.sqrt(var * args.unit_scale).astype(np.float32)

    with h5py.File(args.mesh_h5, "r") as f:
        pts = f["mesh/points"][::stride]
    lon, lat = pts[:, 0], pts[:, 1]
    vals = std[::stride]
    lon_edges = np.linspace(meta["lon_min"], meta["lon_max"], meta["nlon"] + 1)
    lat_edges = np.linspace(meta["lat_min"], meta["lat_max"], meta["nlat"] + 1)

    import sys

    sys.path.insert(0, os.path.dirname(__file__))
    from demo_build_web_assets import _rasterize_frame, _save_png

    grid = _rasterize_frame(lon, lat, vals, lon_edges, lat_edges)
    os.makedirs(os.path.dirname(os.path.abspath(args.png)), exist_ok=True)
    _save_png(args.png, grid, vmin, vmax)
    print(
        "wrote",
        args.png,
        "mean_std",
        float(np.nanmean(vals)),
        "n_red",
        int(red.shape[0]) if False else "last_row",
    )


if __name__ == "__main__":
    main()
