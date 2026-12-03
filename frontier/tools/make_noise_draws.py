#!/usr/bin/env python
"""Independent noise realisations of the Cascadia data (noise-realisation ensemble, frontier/08_noise_ensemble.sbatch).

    python frontier/tools/make_noise_draws.py --out $AOED_RESULTS/noise_ensemble/draws [--n 200] [--base-seed S]
    python frontier/tools/make_noise_draws.py --out DIR --export I --export-dir D2   (draw I as noisy data files)

Recipe (as add_noise.py made the existing noisy files: iid Gaussian, constant std = 2e-5 x the l2 norm of the
clean 600 x 420 block, i.e. about 1 % relative l2):

    draw i: rng = numpy.random.default_rng(base_seed + i)
            e_p,i = rng.normal(0, std_p, 252000),  std_p = 2e-5 |Fm_true.h5|          (Eulerian clean pressure)
            e_v,i = rng.normal(0, std_v, 252000),  std_v = 2e-5 |aug_obs_vec.h5|      (clean velocity)

e_p,i is added to the clean Eulerian AND to the clean Lagrangian pressure (paired noise); e_v,i to the clean
velocity for both pressure types and both velocity weights alpha (alpha only weights the inversion).  Draw i
depends only on base_seed + i, so the first m draws of any run are draws 0..m-1.

Output: noise_p.npy, noise_v.npy ((n, 252000) fp64, row i = draw i) and draws.json (seeds, stds, norms, the
measured noise of the existing noisy files for comparison).  The files are written through temporary names;
an existing complete set is left alone (same base seed and n required).
--export I writes p_noisy_draw<I>_{eul,lag}.h5 and v_noisy_draw<I>.h5 ("vec" datasets like the data files)
for eval_sets.py --p-noisy D2/p_noisy_draw<I>_{p}.h5 --v-noisy D2/v_noisy_draw<I>.h5 (check of the ensemble
columns against the two-column mode).
"""
import argparse
import json
import os
import sys

import h5py
import numpy as np

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "mixed_obs"))
import channel_ops as co  # noqa: E402

REL = 2e-5
BASE_SEED = 20261203
NVEC = 600 * 420


def read(path):
    with h5py.File(path, "r") as h:
        return h["vec"][:], dict(h["vec"].attrs)


def draw(base_seed, i, std_p, std_v, n=NVEC):
    rng = np.random.default_rng(int(base_seed) + int(i))
    return rng.normal(0.0, std_p, n), rng.normal(0.0, std_v, n)


def make(out, n, base_seed):
    pe, _ = read(co.MAIN + "/Fm_true.h5")
    pl, _ = read(co.MAIN + "/Fm_true_lagrangian_600_sensors.h5")
    vc, _ = read(co.VEL_CLEAN)
    std_p, std_v = REL * float(np.linalg.norm(pe)), REL * float(np.linalg.norm(vc))
    meta_path = f"{out}/{co.NOISE_META}"
    if os.path.exists(meta_path):
        m = json.load(open(meta_path))
        if m["base_seed"] == base_seed and m["n_draws"] == n:
            print(f"{out}: complete ({n} draws, base seed {base_seed}); nothing to do")
            return m
        sys.exit(f"{out} holds {m['n_draws']} draws with base seed {m['base_seed']}: use another --out")
    os.makedirs(out, exist_ok=True)
    tmp = {k: f"{out}/{f}.tmp.npy" for k, f in (("p", co.NOISE_P), ("v", co.NOISE_V))}
    P = np.lib.format.open_memmap(tmp["p"], mode="w+", dtype=np.float64, shape=(n, NVEC))
    V = np.lib.format.open_memmap(tmp["v"], mode="w+", dtype=np.float64, shape=(n, NVEC))
    sp, sv = np.empty(n), np.empty(n)
    for i in range(n):
        P[i], V[i] = draw(base_seed, i, std_p, std_v)
        sp[i], sv[i] = P[i].std(), V[i].std()
    P.flush()
    V.flush()
    del P, V
    # the noise in the existing files, for comparison (vel_noise/README.md section 1)
    existing = {}
    for name, noisy, clean in (("pressure_eul", "Fm_true_600_sensors_noisy.h5", pe),
                               ("pressure_lag", "Fm_true_lagrangian_600_sensors_noisy.h5", pl),
                               ("velocity", "aug_obs_vec_noisy.h5", vc)):
        d, attrs = read(f"{co.MAIN}/{noisy}")
        e = d - clean
        existing[name] = {"file": noisy, "noise_std": float(e.std()), "noise_cov_attr": float(attrs.get("noise_cov", np.nan)),
                          "rel_l2": float(np.linalg.norm(e) / np.linalg.norm(clean))}
    meta = {
        "n_draws": n, "base_seed": base_seed, "seeds": [base_seed + i for i in range(n)],
        "generator": "numpy.random.default_rng(base_seed + i); e_p = rng.normal(0, std_p, 252000) first, "
                     "then e_v = rng.normal(0, std_v, 252000)",
        "numpy_version": np.__version__,
        "std_p": std_p, "std_v": std_v, "ratio_var_v_over_p": std_v ** 2 / std_p ** 2,
        "rule": "std = 2e-5 x l2 norm of the clean 600 x 420 block (add_noise.py)",
        "norm_clean_p_eul": float(np.linalg.norm(pe)), "norm_clean_p_lag": float(np.linalg.norm(pl)),
        "norm_clean_v": float(np.linalg.norm(vc)),
        "pressure_noise_added_to": ["Fm_true.h5 (Eulerian)", "Fm_true_lagrangian_600_sensors.h5 (Lagrangian)"],
        "velocity_noise_added_to": "aug_obs_vec.h5 (both pressure types, both alpha)",
        "sample_std_p": {"min": float(sp.min()), "max": float(sp.max()), "mean": float(sp.mean())},
        "sample_std_v": {"min": float(sv.min()), "max": float(sv.max()), "mean": float(sv.mean())},
        "existing_noisy_files": existing,
        "layout": "noise_p.npy / noise_v.npy: (n_draws, 252000) fp64, row i = draw i, vector layout of the data files "
                  "(sensor-major, 420 steps); draws 0..49 are the first-50 subset",
        "data_root": co.FILES,
    }
    os.replace(tmp["p"], f"{out}/{co.NOISE_P}")
    os.replace(tmp["v"], f"{out}/{co.NOISE_V}")
    with open(meta_path + ".tmp", "w") as f:
        json.dump(meta, f, indent=1)
    os.replace(meta_path + ".tmp", meta_path)
    print(f"{out}: {n} draws, base seed {base_seed}; std_p {std_p:.6e} (existing Eulerian file "
          f"{existing['pressure_eul']['noise_std']:.6e}), std_v {std_v:.6e} (existing {existing['velocity']['noise_std']:.6e}), "
          f"variance ratio {meta['ratio_var_v_over_p']:.6f}")
    return meta


def export(out, i, dest):
    ep, ev, meta = co.load_noise_draws(out)
    os.makedirs(dest, exist_ok=True)
    jobs = [(f"{dest}/p_noisy_draw{i:03d}_eul.h5", co.MAIN + "/Fm_true.h5", ep[i]),
            (f"{dest}/p_noisy_draw{i:03d}_lag.h5", co.MAIN + "/Fm_true_lagrangian_600_sensors.h5", ep[i]),
            (f"{dest}/v_noisy_draw{i:03d}.h5", co.VEL_CLEAN, ev[i])]
    for path, clean, e in jobs:
        c, attrs = read(clean)
        with h5py.File(path + ".tmp", "w") as h:
            d = h.create_dataset("vec", data=c + np.asarray(e))
            for k, v in attrs.items():
                d.attrs[k] = v
            h.attrs["noise_draw"] = f"{os.path.basename(clean)} + draw {i} of {out} (seed {meta['base_seed'] + i})"
        os.replace(path + ".tmp", path)
        print(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--base-seed", type=int, default=BASE_SEED)
    ap.add_argument("--export", type=int, default=None)
    ap.add_argument("--export-dir", default=None)
    a = ap.parse_args()
    if a.export is not None:
        export(a.out, a.export, a.export_dir or a.out + "/export")
    else:
        make(a.out, a.n, a.base_seed)


if __name__ == "__main__":
    main()
