#!/usr/bin/env python
"""Noisy data with the same noise realisation for Eulerian and Lagrangian pressure (paired-noise run).

    python frontier/tools/make_paired_noise.py --out $AOED_RESULTS/paired_noise/data

The standard files carry independent realisations: e_eul = Fm_true_600_sensors_noisy - Fm_true and
e_lag = Fm_true_lagrangian_600_sensors_noisy - Fm_true_lagrangian_600_sensors (correlation ~0).  This writes

    Fm_true_lagrangian_600_sensors_noisy_eulnoise.h5 = Fm_true_lagrangian_600_sensors + e_eul

(same "vec" dataset and attributes as the Lagrangian noisy file), so that Eulerian and Lagrangian runs see the
same pressure noise vector.  The noise is absolute (add_noise.py, std = 2e-5 |d|), and |d_lag| ~ |d_eul|, so the
relative level stays ~1.00 %.  Velocity: pass the same velocity file to both pressure types
(eval_sets.py / run_study.py --v-noisy <file>): at alpha = 1 the standard files already share
aug_obs_vec_noisy.h5; at alpha = 0.0154 use vel_noise/data/aug_obs_vec_noisy_eul_a0.0154.h5 for both.
"""
import argparse
import os
import sys

import h5py
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import aoed_paths  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    D = aoed_paths.FILES + "/acoustic-elastic-coupled-mw"

    def read(n):
        with h5py.File(f"{D}/{n}", "r") as h:
            return h["vec"][:], dict(h["vec"].attrs), dict(h.attrs)

    en, _, _ = read("Fm_true_600_sensors_noisy.h5")
    ec, _, _ = read("Fm_true.h5")
    lc, attrs, fattrs = read("Fm_true_lagrangian_600_sensors.h5")
    _, nattrs, _ = read("Fm_true_lagrangian_600_sensors_noisy.h5")
    e = en - ec
    os.makedirs(a.out, exist_ok=True)
    p = f"{a.out}/Fm_true_lagrangian_600_sensors_noisy_eulnoise.h5"
    with h5py.File(p + ".tmp", "w") as h:
        d = h.create_dataset("vec", data=lc + e)
        for k, v in nattrs.items():
            d.attrs[k] = v
        for k, v in fattrs.items():
            h.attrs[k] = v
        h.attrs["paired_noise"] = "Fm_true_lagrangian_600_sensors + (Fm_true_600_sensors_noisy - Fm_true)"
    os.replace(p + ".tmp", p)
    print(p, f"relative noise {np.linalg.norm(e) / np.linalg.norm(lc):.5f} (Eulerian {np.linalg.norm(e) / np.linalg.norm(ec):.5f})")


if __name__ == "__main__":
    main()
