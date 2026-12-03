# Running the Cascadia OED studies on OLCF Frontier

This directory moves the remaining Python/PyTorch studies of the Cascadia sensor-placement work from NERSC
Perlmutter to OLCF Frontier (AMD MI250X, ROCm). The Frontier side needs three things:

1. one Globus transfer, which the owner starts;
2. a clone of this repository (branch `frontier`) and a one-time environment build;
3. the numbered job scripts, run in order.

Anything that needs the AutonomousInversion C++/CUDA binaries (`compute_map_mp`, `form_K_inv_mp`: MAP
inversions, UQ) stays on Perlmutter. Frontier produces the design files, the tables, and the data-space
solutions `y = K^-1 d`. The parameter errors are computed from those solutions later.

Items marked **UNVERIFIED** come from the OLCF/NERSC documentation (or are inferred from it) and have not been
run on Frontier. `00_validate.sbatch` is the gate: no other result counts until it passes.

## Contents

| file | what it does |
|---|---|
| `env.sh` | Sourced by every script. Sets modules, the conda env, paths (`AOED_DATA_ROOT`, `AOED_RESULTS`), the `aoed_srun` launcher and done markers. |
| `setup_env.sh` | One-time conda environment build on a login node: ROCm torch, mpi4py against cray-mpich, h5py. |
| `launch.py` | Wrapper for every Python entry point. It imports mpi4py before torch, as the OLCF PyTorch guide requires. |
| `validate.py` | GPU self-test (synthetic, no data). Also builds the validation specs and compares the results with the Perlmutter reference values. |
| `00_validate.sbatch` | Transfer check, self-test and reproduction of the known values (gate). |
| `01_fp64_reselect.sbatch` | Study 1: double-precision greedy re-selection. |
| `02_sweeps.sbatch` | Study 2: full sweeps at alpha = 0.0154 and 1, leave-one-out, standard A of the random designs, paired noise. |
| `03_mixed.sbatch` | Study 3: mixed pressure/velocity study at both alpha. |
| `04_xeval.sbatch` | Study 4: cross-evaluation at every k, all objectives, both alpha. |
| `05_certificates.sbatch` | Study 5: U(S) at every prefix; relaxation lower bounds and U-descent at alpha = 0.0154. |
| `06_disp_goal.sbatch` | Study 6: displacement-targeted design selections. |
| `99_collect_and_return.sh` | Collects all tables and writes the return-transfer batch file. |
| `tools/build_manifest.py` | (Perlmutter) Transfer manifest, Globus batch files, checksums. |
| `tools/make_references.py` | (Perlmutter) Reference values for `00_validate`. The output goes to the transfer directory, never to the repo. |
| `tools/verify_transfer.py` | Checks the transferred tree against `checksums_phase1.tsv`. |
| `tools/fp64_reselect.py`, `seed_results.py`, `random_design_files.py`, `make_paired_noise.py` | Helpers for studies 1 to 3. |

## Where the paths come from (`aoed_paths.py`)

Every hard-coded Perlmutter location in the code now comes from `aoed_paths.py` at the repository root. With
nothing set, the values are the old Perlmutter paths. One variable moves all of them:

    export AOED_DATA_ROOT=/lustre/orion/geo165/proj-shared/cascadia_oed

| constant | Perlmutter default | with `AOED_DATA_ROOT=R` |
|---|---|---|
| `FILES` | `/pscratch/sd/s/skw/CDS_SHARED/mw-mesh-420s/files` | `R/files` |
| `OUT` | `FILES/lagr_oed` | `R/files/lagr_oed` |
| `CFS` (fallback copy) | `/global/cfs/cdirs/m5080/cascadia/mw-mesh-420s/files` | `R/files` (same files) |
| `MESH` (index / coordinate CSVs) | the owner's `~/mesh_generation` | `R/mesh_generation` |

Finer overrides: `AOED_FILES`, `AOED_OUT`, `AOED_CFS`, `AOED_MESH`. You can also put the same keys in a JSON file
named by `AOED_PATHS_FILE`. `oed_run.py` also reads `AOED_CONDA_PREFIX`. Tests:
`tests/test_frontier_prep.py`.

## 1. Transfer (Perlmutter to Frontier; the owner runs this)

The transfer directory on Perlmutter is `/pscratch/sd/s/srvenkat/frontier_transfer/`. It contains:

| file | content |
|---|---|
| `globus_phase1.batch` | Everything the studies need except the adjoint tree. One `"SRC" "DST"` line per file, with absolute paths. The last lines carry the transfer directory itself to `<dest>/frontier_transfer/`. |
| `globus_phase2.batch` | Optional: the adjoint tree `p2o_prior_4_reindex` (600 files), `m_true_reindex.h5` and `gamma_rstar_600_sensors.h5`. Only `mixed_obs/param_error.py` (time-integrated parameter error) needs these. |
| `manifest_phase{1,2}.tsv` | One line per file: studies that need it, bytes, group-readable flag, source, destination. |
| `checksums_phase1.tsv` | sha256 of every file under 2 GB, and the size of each larger file. `00_validate` checks these. |
| `totals.json` | Bytes and file counts per phase and per study. |
| `validation_reference.json` | The Perlmutter values that `00_validate` must reproduce. These are unpublished, so they stay out of the repo. |
| `TRANSFER.md` | Exact commands, totals, and the decisions the owner has to make. |

The paths keep their layout relative to `/pscratch/sd/s/skw/CDS_SHARED/mw-mesh-420s/` under the destination
root `/lustre/orion/geo165/proj-shared/cascadia_oed/`. The owner's `~/mesh_generation/*.csv|txt` files go to
`<root>/mesh_generation/`. Totals, file selection and commands are in `TRANSFER.md` and below.

**Collections.** The OLCF documentation names **"OLCF DTN (Globus 5)"** (Orion, User/Project Home). The NERSC
documentation recommends **"NERSC DTN"** for all transfers; it serves CFS, homes, common and Perlmutter scratch.
**"NERSC Perlmutter"** is the documented fallback. Neither documentation page prints the UUIDs. Look them up as
shown below. Do not copy UUIDs from anywhere else.

```bash
# on a Perlmutter login node
module load globus-tools            # NERSC module with the Globus CLI (installed: globus-cli 3.39)
globus login                        # browser flow; link the NERSC and OLCF identities when asked
globus endpoint search "NERSC DTN"            # take the id of the NERSC-owned "NERSC DTN" collection
globus endpoint search "OLCF DTN (Globus 5)"  # take the id of the OLCF-owned collection
NERSC=<uuid>; OLCF=<uuid>
globus ls "$OLCF:/lustre/orion/geo165/proj-shared/"          # activates/authenticates OLCF (OLCF user + PIN + RSA passcode)
globus mkdir "$OLCF:/lustre/orion/geo165/proj-shared/cascadia_oed"
T=/pscratch/sd/s/srvenkat/frontier_transfer
globus transfer "$NERSC" "$OLCF" --batch $T/globus_phase1.batch --sync-level checksum \
    --label "cascadia oed phase 1" --notify on
# optional, only for the time-integrated parameter errors on Frontier:
globus transfer "$NERSC" "$OLCF" --batch $T/globus_phase2.batch --sync-level checksum \
    --label "cascadia oed phase 2" --notify on
globus task show <task id>          # progress; a re-run with --sync-level checksum copies only what differs
```

**Web app alternative** (app.globus.org, "File Manager", two panels):

* Left panel: collection "NERSC DTN". Right panel: "OLCF DTN (Globus 5)", path
  `/lustre/orion/geo165/proj-shared/cascadia_oed/`.
* Select only the files of `manifest_phase1.tsv`. Copying whole directories would carry ~2.7 TB of unneeded
  files from `files/` and several TB of inversion outputs from `lagr_oed/`.
  * The large operators: the `files/` entries of the manifest, plus `files/lagr_oed/{K,B,M,M_disp,M_hist}_*`.
  * The small directories `lagr_oed/{designs,alpha0154,sweeps,mixed_obs,mixed_obs_a0154,certificates,xeval,vel_noise/data,vel_noise/designs,verification/check3_precision,disp_goal}`.
  * The data files of `files/acoustic-elastic-coupled-mw/`.
  * `~/mesh_generation/` and `frontier_transfer/`.
* Under "Transfer & Sync Options", tick "sync - only transfer new or changed files" (checksum) and "verify file
  integrity after transfer". The batch file through the CLI is the less error-prone route.

**Before you start.**

* **Wait for the running jobs to finish.** At the time of writing, a job was still writing into
  `lagr_oed/mixed_obs_a0154/` and two more were queued (`squeue -u srvenkat`). After they finish, rebuild the
  manifest and checksums so that the file list and sizes match what is transferred:

      python frontier/tools/build_manifest.py --out /pscratch/sd/s/srvenkat/frontier_transfer

  Run it with the Perlmutter env from the AOED README. It takes about 10 minutes on a login node.
* **Purge risk.** Perlmutter scratch deletes files that have not been accessed for 8 weeks, and parts of this
  tree have already been purged once. Most phase-1 operators have no CFS copy (Lagrangian, 256 s and Gram files).
  Transfer soon, and re-run `build_manifest.py` first: it fails, listing what is missing, if anything has gone.
  Orion also purges `proj-shared` files after 90 days (OLCF user guide). Finish the studies and the return
  transfer within that window.
* **Readability.** Every file in the manifest is group `m5080` and group-readable (`manifest_*.tsv`, column
  `group_readable`). A transfer under the owner's own NERSC identity (the files' owner) reads them in any case.

## 2. Frontier setup (once)

The `frontier` branch has to be on GitHub first. It was committed on Perlmutter but not pushed; the owner
has merged it into `main` and pushed it.

```bash
cd /ccs/proj/geo165/$USER   # or anywhere; the clone is small
git clone https://github.com/s769/AutonomousOED.git && cd AutonomousOED
bash frontier/setup_env.sh  # login node (needs internet); builds /ccs/proj/geo165/$USER/envs/aoed-frontier
source frontier/env.sh      # check: AOED_DATA_ROOT points at the transferred tree
python -m pytest -q tests   # CPU unit tests (~20 min on a Perlmutter login node), optional
```

**UNVERIFIED:** the module versions in `env.sh` / `setup_env.sh` are the OLCF documentation's current recipe
(PrgEnv-gnu/8.7.0, cpe/26.03, rocm/7.1.1, miniforge3/23.11.0-0, torch 2.10.0 from the ROCm 7.1 wheel index).
If a module is gone, use the current ones from `module avail` and keep the torch wheel's ROCm version equal to
the `rocm` module. Set `AOED_MODULES` to override the module list.

## 3. Running

Submit every script from the repository root.

* Batch jobs of 91 nodes or fewer are limited to 2 h (OLCF scheduling policy). Every script is restartable:
  finished designs, branches and k values are skipped. Resubmit until its log says it is complete.
* Logs go to `%x-%j.out` in the submit directory and to `$AOED_RESULTS/logs/`.
* Results go to `$AOED_RESULTS/<study>/` in the layout of the corresponding `lagr_oed/<study>/` on Perlmutter.

| order | command | gate / notes |
|---|---|---|
| 0 | `sbatch frontier/00_validate.sbatch` | Must print `VALIDATION PASS` and create `$AOED_RESULTS/.done/validate`. Scripts 01, 05 and 06 refuse to start without it. |
| 1 | `sbatch frontier/01_fp64_reselect.sbatch`, then `sbatch --export=ALL,STAGE=vp frontier/01_fp64_reselect.sbatch` | Study 1, highest priority. |
| 2 | `sbatch frontier/06_disp_goal.sbatch` | The Perlmutter inversions are waiting for these design files. |
| 3 | `bash frontier/02_sweeps.sbatch prep`, then `sbatch frontier/02_sweeps.sbatch` (repeat), `bash frontier/02_sweeps.sbatch loo2`, `sbatch frontier/02_sweeps.sbatch` (repeat), `sbatch --export=ALL,STAGE=stdA ...`, `sbatch --export=ALL,STAGE=paired ...` | Study 2. |
| 4 | `sbatch frontier/04_xeval.sbatch` (repeat), `sbatch --export=ALL,ALPHA=1 frontier/04_xeval.sbatch` (repeat) | Study 4. |
| 5 | `sbatch frontier/05_certificates.sbatch`, `sbatch --export=ALL,STAGE=tighten frontier/05_certificates.sbatch` | Study 5. |
| 6 | `bash frontier/03_mixed.sbatch prep`, `sbatch frontier/03_mixed.sbatch` (repeat), `sbatch -N 16 --export=ALL,STAGE=a600 frontier/03_mixed.sbatch` (repeat), `sbatch -N 1 --export=ALL,STAGE=b0 frontier/03_mixed.sbatch` | Study 3, the largest. |
| 7 | `bash frontier/99_collect_and_return.sh` | Tables and the return batch. |

Up to 4 jobs per user are eligible to run at a time in `batch`, and 100 can be queued. Independent studies can be
queued together.

## 4. The studies

Throughout: prior scale `s = r_sq = 1e4`; alpha = sigma_v^2 / sigma_p^2 is 1 ("equal") or 0.0154
("data-consistent"); designs have 175 sensors unless stated.

### Study 1: double-precision greedy re-selection (`01_fp64_reselect.sbatch`)

The stored pressure-only goal designs (`qoi_*`, `aqoi_*`, from `select_sensors.py`) were selected in fp32
arithmetic. The study re-selects them in fp64:

* `qoi_{eul,lag}_nt{420,256}`;
* `aqoi_{eul,lag}_nt420` and `aqoi_eul_nt256`;
* `doptimal_eul_nt420` (the other D designs and `aqoi_lag_nt256` were re-run on Perlmutter).

`tools/fp64_reselect.py compare` then reports, for each design and each k:

* the sensors changed against the stored order;
* the first k at which the orders differ;
* both objectives in fp64. The stored order's fp64 value is the eval_sets value in `sweeps/error_vs_k.csv`; the
  fp32 column 2 of the design files is not used.

**Which route fits Frontier memory (64 GB HBM per GCD; PyTorch sees ~64 GiB = 68.7 GB).**

* **`select_sensors.py --precision double`** at 420 s, goal objectives: ~5 GB + 2.5 x the 43.2 GB factor =
  **~113 GB per GPU**. It does not fit on a GCD.
* **`select_velocity.py --velocity none --precision double`** at 420 s, goal D, using the `oed_run.py` memory
  model (`oed_run.py:302-330`). The terms are: the packed factor (73,500 x 73,501 x 8 B = 43.2 GB), scratch
  (11.6 GB), `Bt` and `E0` (2 x 5.2 GB) and 1.5 GB, for **~66.7 GB per GCD**. That is 97 % of the device, so it
  is not a dependable route. It is kept only as the optional `STAGE=sv420` (8 nodes), which is expected to run
  out of memory. At 256 s the same model gives ~30 GB per GCD, which fits.
  * Also, three of the four 2-D K files (`K_lag_nt420_2d.h5`, `K_{eul,lag}_nt256_2d.h5`) are **stored in
    fp32**. On them a "double" run is fp64 arithmetic on fp32-rounded covariances. Only
    `K_prior_4_2d_rebuilt.h5` (Eulerian 420 s) is fp64.
* **Chosen: the distributed fp64 block greedy** (`mixed_obs/block_greedy.py` through `run_study.py`, one group
  `F64_<obj>` per design).
  * It reads the fp64 flat AutInv operators `K_prior_4[_lagrangian].h5` and `GFqs_prior_4.h5`, and takes the
    256 s window as the leading 256 steps of each block, as AutInv does.
  * Its retained `W = L_S^-1 K_{S,V}` is distributed by columns: 175 x 420 x 252,000 x 8 B = 148 GB at 420 s.
    On 2 Frontier nodes (16 GCDs) that is ~9 GB per GCD, plus ~1 GB for `Rres`.
  * It is exact for any order and was validated against dense brute force (`tests/test_block_greedy.py`).

**Velocity spot checks** (`STAGE=vp`): `select_velocity.py --velocity paired --precision double` for
`qoi_{eul,lag}_nt256_VP` at alpha = 1 and 0.0154 (~30 GB per GCD). The block greedy cannot select sensor
*pairs* (see "Not prepared").

### Study 2: sweeps (`02_sweeps.sbatch`)

`mixed_obs/sweep_specs.py` now takes these options; the defaults reproduce the original spec files byte for byte:

* `--objs aqoi,doptimal,qoi,aoptimal`: more bases for sensor loss and more networks in the window sweep;
* `--loo`: leave-one-out designs of the ad hoc set;
* `--loo-results`: the ad hoc top-r removals, ranked by the leave-one-out loss of `--loo-metric`.

`prep` writes the specs and checks that the index files (`random_subsets.txt`, `loss_draws.txt`) are
byte-identical to Perlmutter's. It then seeds the results directories with the Perlmutter results
(`tools/seed_results.py`): the full alpha = 0.0154 set, and for alpha = 1 the pressure-only rows only.
eval_sets therefore computes only what is missing:

* random designs to N = 200 in all 8 setups (same subsets);
* sensor loss with draws 0 to 19 and bases `qoi` and `aoptimal`;
* leave-one-out of the ad hoc set, then its top-r removals;
* the window sweep for the `qoi` and `aoptimal` networks;
* every velocity part again at alpha = 1.

The other stages:

* `stdA`: standard A of the random designs (`cross_eval_gpu.py`).
* `paired`: the 32 greedy designs at every k, with the Lagrangian data carrying the Eulerian noise vector
  (`tools/make_paired_noise.py`; new options `eval_sets.py` / `run_study.py --p-noisy/--v-noisy`).
* Realised QoI error and the expected values at every k come from the `k_*` specs (`record: all`). Standard A
  along k is in study 4.
* `m_int` (time-integrated parameter error) needs phase 2. The `y` files (`runs/*/y/`) are kept for it.

### Study 3: mixed pressure / velocity (`03_mixed.sbatch`)

`mixed_obs/make_specs.py` takes new options; the defaults reproduce the original spec:

* `--base-objs doptimal,aqoi,qoi,aoptimal`;
* `--goal-d-all`: the goal-D rule for every base;
* `--b600-budget 600 --n-random-600 3 --suffix-600 _n600`: the 600-sensor base to n = 600 with three random
  orders. The new branch names never collide with the 300-channel Perlmutter branches.

Both alpha values are seeded from `lagr_oed/mixed_obs` (alpha = 1) and `mixed_obs_a0154`.

* Velocity only (`B0`): `velocity_all600.py --vel-noise-ratio` (new option).
* `A_full600` to 600 channels holds `W` of (1200 x 420)^2 x 8 B = 2.0 TB at the end. Run it on 16 nodes
  (~16 GB per GCD).

### Study 4: cross-evaluation at every k (`04_xeval.sbatch`)

`cross_eval_gpu.py --ks 1..175 --shard designs`:

* objectives D, goal D, goal A, standard A, `adisp`, `ahist`;
* the 8 setups at alpha = 0.0154 (pressure-only setups once), and the 4 velocity setups at alpha = 1;
* designs: all of `lagr_oed/designs`, the `_VP_vnr0.0154` displacement designs, and the alpha = 0.0154
  re-selections (`a0154_*`).

Every pass first merges the previous pass's part files. A `--shard designs` pass rewrites its `part<rank>.json`
from scratch, so values would otherwise be lost when a pass is resubmitted.

### Study 5: certificates (`05_certificates.sbatch`)

* `prefix`: the standard-D submodular bound U(S) at every prefix (`--stride 1`) of the 420 s D designs, at
  alpha = 1 and for the alpha = 0.0154 re-selections.
* `tighten`: `certify_relax_lower.py` and `certify_udescent.py` at alpha = 0.0154. Both scripts now take
  `--vel-noise-ratio`; before, they hard-coded 1.

### Study 6: displacement-targeted designs (`06_disp_goal.sbatch`)

13 selections, two lanes of 2 nodes:

* `ahist_lag_nt420`;
* `ahist_*_VP` at alpha = 1 and 0.0154;
* `adisp_*_VP` at alpha = 1.

The inversions and UQ of these designs stay on Perlmutter. The cross-evaluation under `adisp`/`ahist` is study 4.

### Not prepared (needs new method code; flagged, not implemented)

* **Paired selection in the block greedy.** This is needed to continue the `_VP` designs beyond 175 sensors
  in fp64 on the flat operators. A candidate would be the 2-block pair (p_i, v_i), with joint residual
  [[Dres_p, X], [X^T, Dres_v]], X = K_{p_i v_i} - W_p^T W_v, at one nt x nt GEMM per candidate. `select_velocity.py`
  does select pairs, but its continuation runs from the 2-D files: fp32 storage, and memory limits at 420 s.
* **The trapezoid-weight variant of `ahist`.** It needs a new `TimeWeight` in `select_velocity.py`, matching
  `M_trap_*` Gram files (~1.4 TB, `lagrangian/build_m_weighted.py`), and a check in `tests/test_disp_goal.py`.
* **Time-integrated parameter errors on Frontier.** These need phase 2. Otherwise move the `y` files back and run
  `mixed_obs/param_error.py` on Perlmutter. On Frontier, pass `--threads 7` (its default of 24 assumes 32 cores
  per rank).

## 5. Node-hour estimates (ESTIMATES)

How these were computed:

* Perlmutter A100-seconds come from the study logs and timing files on Perlmutter:
  * `designs/*.timing.json`;
  * `sweeps/logs/*.log`, per-design seconds x group size;
  * `certificates/runs/*.json` (`seconds`, 16 ranks);
  * `mixed_obs_a0154/logs/study_*.log`;
  * `sweeps/logs/A5_continue_*.log` for the block greedy.
* One MI250X GCD is counted as one A100 (UNVERIFIED). FP64 peak per GCD is higher, but many steps here are
  bound by I/O and latency.
* A Frontier node is 8 GCDs (64 GB each), against 4 A100s (40/80 GB) on a Perlmutter node. Frontier charges
  whole nodes x elapsed time (OLCF user guide).
* Queue waits and failed attempts are not included. Use about 1.5x.

| # | study | basis | estimate (node-h) |
|---|---|---|---|
| 0 | validate | 1 node, under 1 h | 0.5 to 1 |
| 1 | fp64 block greedy (8 designs) | 125 continuation picks at k = 175 to 300 took 72 s on 32 A100s; a from-scratch 175-pick run is roughly 1 to 2 A100-hours per design (goal D x2) | 2 to 4 |
| 1 | VP spot checks (4 runs, fp64) | `qoi_*_nt256_VP` fp32: 635 s on 16 A100s; fp64 about 2x | 3 to 6 |
| 1 | optional sv420 | 8 nodes, likely runs out of memory early | 0 to 16 |
| 2 | sweeps eval, alpha = 0.0154 (missing designs) | per design: 420 s 210 A100-s, 256 s 100 A100-s, window 79 A100-s; designs counted from the extended specs minus those done | ~33 |
| 2 | sweeps eval, alpha = 1 (all velocity designs) | same basis | ~30 |
| 2 | standard A of the random designs | about 7 min (420 s) and 3 min (256 s) per design and setup on one GPU; 8 + 4 setups x 200 | 25 to 40 |
| 2 | paired noise, leave-one-out top-r | 16 designs per alpha at every k, plus about 100 small designs | ~3 |
| 3 | mixed, both alpha | Perlmutter alpha = 0.0154 rerun: 16 nodes, over 4.4 h for the original specs. Extension: bases 5 to 9, goal-D rule, full-600 to 600 channels (cost x2.4) with 7 branches instead of 4. A_full600 dominates. | 150 to 250 |
| 4 | xeval at every k | about 5,000 (design, setup, objective) evaluations at about 8 GPU-min each | 50 to 120 |
| 5 | certificates | stride 5 took 300 to 700 s on 16 A100s per 420 s D design; stride 1 is 5x; 6 runs; tighten is small | 10 to 20 |
| 6 | displacement designs (13) | `adisp_*_VP` at 420 s: 3,615 s on 16 A100s; 256 s about 1,500 s; `ahist` 420 s without velocity: 1,795 s | 15 to 25 |
| | **total** | | **about 300 to 550** (out of the ~18k allocation) |

Run order: 0, then 1. Next 6, because the Perlmutter inversions need its designs. Then 2, 4, 5 and 3, then 99.

## 6. OLCF facts used (from the OLCF user guide, December 2026)

From the Frontier user guide (https://docs.olcf.ornl.gov/systems/frontier_user_guide.html):

* **Account and partitions.** `-A geo165`; the account string format `ABC123` is shown, and lower case is
  UNVERIFIED but used in the paths.
  * `-p batch` is the default partition. The batch walltime limit is 2 h for 1 to 91 nodes, 6 h for 92 to 183,
    and 12 h above.
  * `-q debug`: one job per user, at most 2 h, and not for production.
  * `-p extended`: up to 24 h and 64 nodes, with 1 running job.
* **Charging.** Whole nodes x elapsed time. Above 100 % of the allocation, priority is lowered.
* **Binding.** `srun -N n -n 8n -c 7 --gpus-per-task=1 --gpu-bind=closest`. Each rank sees one GCD, renumbered
  from 0 (`ROCR_VISIBLE_DEVICES`). Core 0 of each L3 region is reserved (`-S 8` by default).
  * Do not use `--threads-per-core=2` with `-c 7` (known issue OLCFDEV-1837).
  * That each rank sees exactly one device as `cuda:0` in torch is an inference from the HIP renumbering; the
    self-test prints it.
* **Filesystems.** Orion `proj-shared` is 50 TB and purged after 90 days. `/ccs/proj/<proj>` is 50 GB, not
  purged, and readable from compute nodes. Compute nodes have no internet.
* **Globus.** "OLCF DTN (Globus 5)" serves Orion and NFS. Authentication is OLCF username + PIN + RSA passcode.
  Each user can have 3 active transfers.

From the PyTorch on Frontier page (https://docs.olcf.ornl.gov/software/analytics/pytorch_frontier.html):

* the modules, ROCm wheel, MIOpen cache variables and `srun` flags above;
* "import mpi4py before torch";
* environments on NFS start more slowly ("NVMe > Orion >> NFS").

From the mpi4py / h5py page (https://docs.olcf.ornl.gov/software/python/parallel_h5py.html):

* `MPICC="cc -shared" pip install --no-binary=mpi4py mpi4py`, with ROCm unloaded during the build.

UNVERIFIED (not stated in the documentation, or not run):

* the module combination;
* `PYTORCH_HIP_ALLOC_CONF=expandable_segments` on ROCm 7.1;
* the GCD-to-A100 speed ratio;
* whether `cray-python` exists;
* the Globus collection UUIDs;
* whether `-A` is case-sensitive.

## 7. Portability review (ROCm / Frontier)

Fixed on this branch:

* **Hard-coded paths now come from `aoed_paths`.** The changed lines are:
  * `lagrangian/lagr_common.py:30-37`
  * `mixed_obs/channel_ops.py:186-188`
  * `select_velocity.py:70-71`
  * `lagrangian/cross_eval_gpu.py:31-32`, and line 177: `OUT + "/../a_tensor..."` became `FILES + ...`, so it
    no longer breaks when `AOED_OUT` is set alone
  * `oed_run.py:79,107,115` (the conda prefix now comes from `AOED_CONDA_PREFIX`)
  * `mixed_obs/sweep_specs.py:34`, `sweep_collect.py:24`, `make_specs.py:32-33`
  * `lagrangian/make_report.py:20`, `compare_alpha.py:71`
  * `scripts/plot_qoi_d_vs_a.py:73,77`
* **`cuda_device.py:49`:** single-device detection now also reads `HIP_VISIBLE_DEVICES` / `ROCR_VISIBLE_DEVICES`
  and tolerates UUID lists.
* **mpi4py import order** (OLCF): every entry point is started through `frontier/launch.py`.
* **ROCm GPU linear algebra failures:** `rocm_compat.py`, installed by `frontier/launch.py` (see below).
* **New options:**
  * `--vel-noise-ratio` in `certify_relax_lower.py`, `certify_udescent.py` and `velocity_all600.py`;
  * `--p-noisy` / `--v-noisy` in `eval_sets.py` and `run_study.py`;
  * extended spec options in `sweep_specs.py` and `make_specs.py`.

Flagged; these work as configured in `frontier/*.sbatch`:

* **`mixed_obs/eval_sets.py:196`, `run_study.py:70`, `param_error.py:136`** use `torch.device("cuda", 0)`. They
  assume one visible device per rank. That holds with `--gpus-per-task=1 --gpu-bind=closest`, which
  `aoed_srun` uses. With `--gpu-bind=none`, all ranks of a node would share GCD 0. On Perlmutter,
  `demo/select_wrapper.sh` set `CUDA_VISIBLE_DEVICES`.
* **`cuda:{SLURM_LOCALID % ngpu}`** in these files: `lagrangian/cross_eval_gpu.py:60`, `certify_designs.py:103`,
  `certify_relax.py:96`, `certify_relax_lower.py:61`, `certify_udescent.py:53`, `certify_oracle.py:90`,
  `certify_spread.py:95`, and `build_gram.py:348`. This gives `cuda:0` with one visible GCD and the right GCD
  with all 8 visible, so both bindings work.
* **Allocator setting.** `select_velocity.py:53`, `select_sensors.py:5` and `cuda_device.py:8` set
  `PYTORCH_CUDA_ALLOC_CONF` (expandable segments). ROCm builds read `PYTORCH_HIP_ALLOC_CONF`, which `env.sh`
  sets. Whether ROCm honours expandable segments is UNVERIFIED; if not, PyTorch only warns.
* **Pinned host memory.** Used at `select_velocity.py:234` (inside try/except), `select_sensors.py:284,298,435,765,768,1108,1656,1686`,
  `qoi_ops.py:305` and `build_gram.py:119`. ROCm supports pinned memory.
  * With `--kt_host`, a paired 420 s fp32 run pins 21.6 GB per rank. At 8 ranks per node that is 173 GB, of
    the 512 GB DDR on a Frontier node.
* **CUDA streams and events.** `torch.cuda.Stream/Event` (`select_sensors.py:826-827`, `build_gram.py:135`) and
  `torch.cuda.mem_get_info` (`select_sensors.py:919`) map to HIP.
* **GPU-memory constants sized for 40/80 GB A100s** are Perlmutter-only:
  * comments at `select_sensors.py:751,807,915`;
  * the constraint choice `gpu` / `gpu&hbm80g` at `oed_run.py:318,332`, used only by
    `oed_run.py --emit/--submit` (Perlmutter sbatch).
  * The `frontier/` scripts do not use `oed_run.py` to launch. On a 64 GB GCD, everything with an estimate
    under ~60 GB fits; see study 1 for the one case that does not.
* **fp64 linear algebra used:** `cholesky`, `cholesky_ex` (batched), `solve_triangular`, `slogdet`,
  `lu_factor` / `lu_solve`, `linalg.solve`, `cholesky_solve`, `cholesky_inverse`, `eigvalsh`, and
  `torch.fft.rfft` / `irfft`. With torch 2.10.0+rocm7.1, `solve_triangular` (hipBLAS trsm, also inside
  `lu_solve` / `linalg.solve`), batched LU, and potrs (`cholesky_solve` / `cholesky_inverse`) with more than
  ~2 GiB of right-hand side per matrix fail on the GPU beyond small sizes. `rocm_compat.py` replaces them
  (blocked trsm from GEMMs and inverted 128 x 128 diagonal blocks; LU solves from that trsm; potrs on column
  chunks); `launch.py` and the self-test install it, `AOED_ROCM_COMPAT=0` disables it. `00_validate`'s
  self-test checks every routine against the CPU at block-row and production sizes.
* **GEMM layout (select_velocity.py).** rocBLAS fp64 GEMM runs a transposed 2048-row panel against the nt
  right-hand-side columns at ~5 TF/s on the MI210, against ~22 TF/s for the column-panel form. `env.sh` sets
  `AOED_SV_COL_PANELS=1`, so `solve_lower_` (right-looking) and `symm_upper_mm` read the stored triangles in
  column panels: the per-candidate score of `ahist` at nt = 420, k = 100 drops from 0.41 s to 0.26 s. Only the
  fp64 summation order changes. The factor stored in fp32, the bordering in `append` and `E0` keep the
  original order. Unset elsewhere, which keeps the original code path. The inverted diagonal blocks of the
  shim's trsm are cached per greedy step (`GreedyState._tri`); the arithmetic is the same, bit for bit.
* **Not used** by the study code: cupy, pynvml, `torch.backends.cuda.*`, TF32, `torch.compile`, GPU-aware
  MPI. Every MPI buffer is host numpy (`block_greedy.py:155-168`), and no file is opened with `driver="mpio"`,
  so serial h5py is enough.
* **Thread counts.**
  * `AOED_IO_THREADS` (`channel_ops.py:298`) was 48 on Perlmutter (32 cores per rank). `env.sh` sets 16; it is
    latency-bound, so tune it.
  * `param_error.py --threads` defaults to 24; use 7 to 14 on Frontier.
* **Not used on Frontier:**
  * Perlmutter launchers: `demo/select_wrapper.sh`, `demo/launch_*.sh`, `job_files/*.job`, and the Slurm
    defaults in `oed_run.py:115-123`.
  * Presentation tooling with Perlmutter paths: `scripts/demo_*.py`, `demo/*.py`.

## 8. Return transfer (Frontier to Perlmutter)

`bash frontier/99_collect_and_return.sh` writes `$AOED_RESULTS/return_transfer.batch`. It has one
`--recursive "SRC/" "DST/"` line per study directory, with destination
`/pscratch/sd/s/skw/CDS_SHARED/mw-mesh-420s/files/lagr_oed/frontier_results/<study>/` (override with `DEST_PM`).
It also writes `return_transfer.sizes`.

```bash
globus transfer "$OLCF" "$NERSC" --batch $AOED_RESULTS/return_transfer.batch --sync-level checksum \
    --label "cascadia frontier results" --notify on
```

On Perlmutter, the existing page generators and collectors read the study directories as they are:

* `sweep_collect.py --dir .../frontier_results/sweeps_a1`;
* `mixed_obs/collect.py --runs .../mixed_obs_a1/runs`;
* `compare_alpha.py`;
* the `xeval_*.json` files.

The `y` files in `sweeps_*/runs/*/y/` and `mixed_obs_*/runs/*/*.npz` feed `param_error.py` there.
