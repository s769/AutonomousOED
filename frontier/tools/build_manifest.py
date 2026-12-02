#!/usr/bin/env python
"""Build the Perlmutter -> Frontier transfer manifest (run on a Perlmutter login node, CPU only).

    python frontier/tools/build_manifest.py --out /pscratch/sd/s/srvenkat/frontier_transfer [--no-sha]

Writes into --out:
    manifest_phase1.tsv, manifest_phase2.tsv   phase, studies, source, destination, bytes, readable
    globus_phase1.batch, globus_phase2.batch   `globus transfer --batch` input: "SRC" "DST" per line (absolute)
    checksums_phase1.tsv                       sha256 of every file < --sha-max bytes, size of the rest
    totals.json                                bytes and file counts per phase and per study

Every input is derived from the code paths (aoed_paths / lagr_common / channel_ops / select_velocity /
cross_eval_gpu / param_error and the study specs); see frontier/README.md, section "What is transferred".
Missing files are reported (and the script exits non-zero) rather than silently skipped.
"""
import argparse
import hashlib
import json
import os
import stat
import sys

PM_ROOT = "/pscratch/sd/s/skw/CDS_SHARED/mw-mesh-420s"   # .../files lives below it
MESH_SRC = "/global/homes/s/srvenkat/mesh_generation"
DEST = "/lustre/orion/geo165/proj-shared/cascadia_oed"
F = PM_ROOT + "/files"
O = F + "/lagr_oed"
D = F + "/acoustic-elastic-coupled-mw"

TAGS2D = ("lag_nt420", "eul_nt256", "lag_nt256")  # eul_nt420 uses files/K_prior_4_2d_rebuilt.h5 + GFqs_prior_4_2d.h5
SETUPS = ("eul_nt420", "lag_nt420", "eul_nt256", "lag_nt256")

# (path, studies, phase); a path ending in "/" is a directory taken whole (recursively, minus EXCLUDE)
S_ALL = "0,1,2,3,4,5,6"
ITEMS = [
    # --- flat AutInv operators (block greedy: eval_sets / run_study / velocity_all600; fp64) -------------------
    (F + "/K_prior_4.h5", "0,1,2,3", 1),
    (F + "/K_prior_4_lagrangian.h5", "0,1,2,3", 1),
    (F + "/GFqs_prior_4.h5", "0,1,2,3", 1),
    # --- 2-D chunked operators (select_velocity / cross_eval_gpu / certify_*) ----------------------------------
    (F + "/K_prior_4_2d_rebuilt.h5", "0,1,4,5,6", 1),
    (F + "/GFqs_prior_4_2d.h5", "0,1,4,5,6", 1),
    *[(f"{O}/K_{t}_2d.h5", "0,1,4,5,6", 1) for t in TAGS2D],
    *[(f"{O}/B_{t}.h5", "0,1,4,5,6", 1) for t in TAGS2D],
    *[(f"{O}/M_{t}_2d.h5", "2,4,5", 1) for t in ("eul_nt420",) + TAGS2D],
    *[(f"{O}/M_{w}_{t}_2d.h5", "4,6", 1) for w in ("disp", "hist") for t in SETUPS],
    # --- small shared inputs -------------------------------------------------------------------------------------
    (F + "/Kq_prior_4.h5", S_ALL, 1),
    (F + "/Kq_inv_prior4_1e4_2d.h5", "0", 1),
    (F + "/a_tensor_600_sensors.npz", S_ALL, 1),
    (F + "/disp_prior_4_UQ.h5", "4,6", 1),
    (O + "/gamma_red_600_sensors.npz", S_ALL, 1),
    (O + "/aq_tensor_600_sensors.npz", S_ALL, 1),
    (O + "/a2_tensor_600_sensors.npz", "2,4,5,6", 1),
    (O + "/gamma2_red_600_sensors.npz", "2,4,5,6", 1),
    (O + "/control_600_sensors.npz", "0", 1),
    (O + "/README.md", S_ALL, 1),
    # --- data (noisy / clean, true QoI) ----------------------------------------------------------------------------
    *[(f"{D}/{n}", "0,1,2,3", 1) for n in (
        "Fm_true.h5", "Fm_true_600_sensors_noisy.h5", "Fm_true_lagrangian_600_sensors.h5",
        "Fm_true_lagrangian_600_sensors_noisy.h5", "aug_obs_vec.h5", "aug_obs_vec_noisy.h5", "F_qm_true.h5")],
    (O + "/vel_noise/data/", "0,1,2,3", 1),
    (O + "/vel_noise/README.md", "2,3", 1),
    # --- designs, specs, index files, existing results used for seeding / comparison / validation -------------
    (O + "/designs/", S_ALL, 1),
    (O + "/alpha0154/designs/", "0,1,4,5,6", 1),
    (O + "/alpha0154/xeval/", "0,4", 1),
    (O + "/alpha0154/README.md", "4,5", 1),
    (O + "/alpha0154/STATUS.md", "4,5", 1),
    (O + "/alpha0154/alpha_compare.json", "4", 1),
    (O + "/alpha0154/certificates/", "5", 1),
    (O + "/vel_noise/designs/", "1,4", 1),
    (O + "/xeval/", "0,4", 1),
    (O + "/sweeps/", "0,2", 1),
    (O + "/mixed_obs/", "0,3", 1),
    (O + "/mixed_obs_a0154/", "3", 1),
    (O + "/certificates/", "5", 1),
    (O + "/verification/check3_precision/", "1", 1),
    (O + "/verification/README.md", "1", 1),
    (O + "/disp_goal/summary.json", "6", 1),
    (O + "/disp_goal/summary.txt", "6", 1),
    (O + "/disp_goal/xeval_vnr0.0154/", "6", 1),
    (O + "/disp_goal/xeval_vnr1_check/", "6", 1),
    (O + "/disp_goal/jobs/", "6", 1),
    # --- owner's home: sensor / QoI index and coordinate files (lagr_common, make_specs, compare_alpha) --------
    *[(f"{MESH_SRC}/{n}", S_ALL, 1) for n in (
        "casc_600_sensors_param_idx.txt", "casc_175_sensors_param_idx.txt", "subsample_idx_175.csv",
        "mw-mesh-300m-sens-12x50-latlon.csv", "mw-mesh-300m-qoi-21-latlon.csv")],
    # --- phase 2 (optional): time-integrated parameter error (mixed_obs/param_error.py) ------------------------
    (F + "/p2o_prior_4_reindex/", "param_error", 2),
    (D + "/m_true_reindex.h5", "param_error", 2),
    (O + "/gamma_rstar_600_sensors.h5", "param_error", 2),
]
# files of the --out directory itself, appended to the phase-1 batch (not in the checksum list)
META = ("validation_reference.json", "checksums_phase1.tsv", "manifest_phase1.tsv", "manifest_phase2.tsv",
        "totals.json", "TRANSFER.md")
# not transferred from the directories above (large intermediate or scratch content)
EXCLUDE = ("/sweeps/tmp/", "/mixed_obs/tables_tmp/", "/certificates/smoke/", "/.chain/")


def dest_of(src):
    if src.startswith(MESH_SRC + "/"):
        return DEST + "/mesh_generation/" + src[len(MESH_SRC) + 1:]
    assert src.startswith(PM_ROOT + "/"), src
    return DEST + "/" + src[len(PM_ROOT) + 1:]


def expand(path):
    if not path.endswith("/"):
        return [path]
    out = []
    for root, dirs, files in os.walk(path):
        dirs.sort()
        for n in sorted(files):
            p = os.path.join(root, n)
            if not any(x in p for x in EXCLUDE):
                out.append(p)
    return out


def sha256(p, bs=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(bs), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-sha", action="store_true")
    ap.add_argument("--sha-max", type=float, default=2e9, help="sha256 only below this size (bytes)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows, missing = [], []
    for path, studies, phase in ITEMS:
        files = expand(path)
        if not files:
            missing.append(path)
        for p in files:
            try:
                st = os.stat(p)
            except OSError:
                missing.append(p)
                continue
            readable = bool(st.st_mode & stat.S_IRGRP) or bool(st.st_mode & stat.S_IROTH)
            rows.append(dict(phase=phase, studies=studies, src=p, dst=dest_of(p), bytes=st.st_size,
                             owner_readable=bool(st.st_mode & stat.S_IRUSR), group_readable=readable,
                             uid=st.st_uid, gid=st.st_gid))
    seen = {}
    for r in rows:  # a file listed twice (directory + explicit) is transferred once
        seen.setdefault(r["src"], r)
    rows = list(seen.values())
    totals = {}
    for ph in (1, 2):
        R = [r for r in rows if r["phase"] == ph]
        with open(f"{a.out}/manifest_phase{ph}.tsv", "w") as f:
            f.write("phase\tstudies\tbytes\tgroup_readable\tsrc\tdst\n")
            for r in R:
                f.write(f"{ph}\t{r['studies']}\t{r['bytes']}\t{int(r['group_readable'])}\t{r['src']}\t{r['dst']}\n")
        with open(f"{a.out}/globus_phase{ph}.batch", "w") as f:
            f.write(f"# globus transfer --batch input, phase {ph}: absolute source (NERSC) and destination (OLCF) paths\n")
            for r in R:
                f.write(f"\"{r['src']}\" \"{r['dst']}\"\n")
            if ph == 1:  # this directory's own files (reference values, checksums, manifests) -> <dest>/frontier_transfer/
                for n in META:
                    f.write(f"\"{os.path.abspath(a.out)}/{n}\" \"{DEST}/frontier_transfer/{n}\"\n")
        tb = sum(r["bytes"] for r in R)
        totals[f"phase{ph}"] = {"files": len(R), "bytes": tb, "TB": round(tb / 1e12, 4), "TiB": round(tb / 2 ** 40, 4),
                                "largest": sorted(((r["bytes"], r["src"]) for r in R), reverse=True)[:5],
                                "not_group_readable": [r["src"] for r in R if not r["group_readable"]]}
    by_study = {}
    for r in rows:
        if r["phase"] == 1:
            for s in r["studies"].split(","):
                by_study[s] = by_study.get(s, 0) + r["bytes"]
    totals["phase1_bytes_by_study"] = {k: round(v / 1e12, 4) for k, v in sorted(by_study.items())}
    totals["missing"] = missing
    json.dump(totals, open(f"{a.out}/totals.json", "w"), indent=1)
    if not a.no_sha:
        with open(f"{a.out}/checksums_phase1.tsv", "w") as f:
            f.write("kind\tvalue\tbytes\tdst_relative\n")
            for r in rows:
                if r["phase"] != 1:
                    continue
                rel = r["dst"][len(DEST) + 1:]
                if r["bytes"] < a.sha_max:
                    f.write(f"sha256\t{sha256(r['src'])}\t{r['bytes']}\t{rel}\n")
                else:
                    f.write(f"size\t-\t{r['bytes']}\t{rel}\n")
    print(json.dumps({k: v for k, v in totals.items() if k.startswith("phase") and k != "phase1_bytes_by_study"}
                     | {"missing": missing}, indent=1))
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
