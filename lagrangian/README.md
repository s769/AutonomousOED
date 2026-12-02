# Lagrangian pressure, sparse velocity channels, and short observation windows

Utilities and math notes for running AutonomousOED (regular and goal-oriented D-optimal) on
**Lagrangian** pressure operators, with optional **fixed velocity channels** and an
**observation window shorter than the QoI window**. Cascadia `mw-mesh-420s`, prior 4,
`r_sq = 1e4` throughout. Written 2026-11-29.

All large inputs/outputs live in
`/pscratch/sd/s/skw/CDS_SHARED/mw-mesh-420s/files/lagr_oed/` (`$O` below).

## Conventions (each checked numerically against existing files)

- Layout is sensor-major: row = `sensor * Nt + t`. AutInv "flat" files hold `mat` (N²,); OED
  "2d" files hold `K_matrix` (N, N) chunked `(Nt, Nt)` and `B` (N, Nq).
- Stored matrices are noise-free covariances. Solvers use `K = I + s C` with `s = r_sq` =
  AutInv prior scale (identity noise on every channel). MAP: `m = s G* K⁻¹ d`, `q = s Bᵀ K⁻¹ d`.
- `A_inv = (s Γ_q)⁻¹` (`Kq_inv_prior4_1e4_2d.h5` × `Kq_prior_4.h5` = I/1e4 to 1e-11), so the
  goal objective `f = −logdet(I − A⁻¹ Hᵀ K⁻¹ H)`, `H = s B`, equals
  `logdet Γ_q − logdet Γ_q,post` (twice the expected information gain on the QoI).
- Lagrangian pressure: `d_L(i,t) = d_E(i,t) − ρ g Δt Σ_{τ≤t} m(x_i, τ)`, `ρ g = 1025·9.80665e-6`.
- **Which K.** Eulerian OED must use `K_prior_4_2d_rebuilt.h5`; `oed_run.py` refuses
  `K_prior_4_2d.h5`. A full block comparison (`compare_k_2d.py`, 2026-11-30) shows the old 2-D file
  differs from the rebuilt one in the row strips of 11 sensors (8, 105, 128, 275, 318, 405, 421,
  430, 437, 489, 511; 6380 of 360000 blocks, differences up to 21 on a scale of 44) and is
  bit-identical elsewhere. Lagrangian inputs here are built from the AutInv flat
  `K_prior_4_lagrangian.h5`. `check_k_consistency.py` on 8 random row strips plus those 11: the flat
  `K_prior_4.h5` equals the rebuilt file to 6e-14, and `K_prior_4_lagrangian.h5` satisfies
  `C_L = C_E − ρg Σ_{σ≤s} a[i,j,t−σ] − ρg Σ_{τ≤t} a[j,i,s−τ] + (ρg)² Γ[i,j](min(t,s)+1)` against the
  rebuilt `C_E` to 6e-13.
- **Noise realisations.** `eval_design.py` takes noisy pressure from the 600-sensor file, AutInv 175
  runs and `velocity_sweep.py` from the separate 175-sensor file. The same design, the ad hoc
  175-sensor set (the owner's pre-existing hand-picked network `subsample_idx_175.csv`, not an OED
  result and not a regular grid; files and cases keep the name `uniform175`), gives
  0.451 vs 0.496 (420 s) and 0.497 vs 0.507 (256 s), so noisy `qerr` differences of a few hundredths
  are within noise; compare designs on the clean error, `qvar` and `f_goal`.
- "Velocity channel j" = parameter time series at sensor j's mesh index (AutInv augmented obs).
- The prior is white in time, so `cov(v_j(t), v_j'(t')) = Γ_red[j,j'] δ_tt'`.
- `a[i,j,ℓ] = cov(p_i(t'+ℓ), v_j(t'))`, zero for ℓ<0 (`a_tensor_*.npz`);
  `a_L = a_E − ρ g Δt Γ_red[i,j]` for every lag (max abs deviation 0 on the 175 set).
- `aq[q,j,ℓ] = cov(q_q(t'+ℓ), v_j(t'))` — new file `$O/aq_tensor_600_sensors.npz`, read from the
  `p2q_prior_4_reindex` tree at the sensor mesh indices (`build_aq_tensor.py`).

## 1. Lagrangian cross-covariance B without a new GFqs run

`B_L = F_L Γ F_q*` differs from the Eulerian `GFqs_prior_4_2d.h5` by a term that only needs `aq`:

    B_L[(i,t),(q,s)] = B_E[(i,t),(q,s)] − ρ g Δt Σ_{τ ≤ min(t,s)} aq[q, i, s−τ]

(`lagr_common.lagrangian_b_correction`). Check: with this B and the Lagrangian K, the CPU
evaluator reproduces AutInv `compute_map_mp` QoI errors at scale 1e4 on the 175 set:
pressure-only 0.49638 / 0.46518 (noisy / clean; AutInv 0.4964 / 0.4652), all 175 velocity
channels 0.16089 / 0.15753 (AutInv 0.1609 / 0.1575).

## 2. Observation window shorter than the QoI window

Observing only `t < Nt_obs` is a row selection `P` of the data: `C_trunc = P C Pᵀ`,
`B_trunc = P B`. So the truncated operators are the leading `Nt_obs × Nt_obs` sub-block of every
sensor block of K and the leading `Nt_obs` rows of every sensor block of B; the QoI side
(`B` columns, `Γ_q`, `A_inv`) is untouched and keeps `Nt_q = 420`. Nothing in `select_sensors.py`
ties the sensor block size to the QoI size (Nt comes from the K chunk shape, Nq from `A_inv`),
so no code change is needed — only truncated files:

    python build_oed_inputs.py --tag lag_nt256 --nt-obs 256     # K_lag_nt256_2d.h5, B_lag_nt256.h5
    AutInv: python src/util/truncate_time.py {k,obs,b,p2o} IN OUT --nt-obs 256

`subsample_k.py` does **not** do this (sensors only). For AutInv MAP, truncating the prior p2o
tree's lag axis the same way gives an `m_map` with `Nt_obs` steps that `compute_map_mp` zero-pads
to the p2q block size; that is the exact MAP for `t ≥ Nt_obs` (causal F, time-white prior).

`truncate_time.py` was checked on real data (`$O/jobs/test_truncate*.sbatch`, outputs in
`$O/test_trunc/`): `k` (flat 175-sensor Lagrangian K → 2-D, 256 s) equals direct indexing exactly and
equals `K_lag_nt256_2d.h5` restricted to the 175 sensors to 4.5e-13; `obs` and `b` (2-D and flat)
are exact. Note the flat AutInv `GFqs_prior_4.h5` is **QoI-major** (`mat[q·N + sensor·Nt + t]`),
the transpose of `GFqs_prior_4_2d.h5`.

End-to-end AutInv check (2026-11-30, `$O/jobs/{trunc_autinv_nt256,map_nt256}.sbatch`): `p2o`, `k` and
`obs` truncation of the 175-sensor Lagrangian inputs to 256 steps (`$O/autinv_nt256/`), then
`compute_map_mp` with the untruncated `p2q_reindex` (QoI window 420): QoI error 0.5071683 noisy /
0.4829905 clean, identical to the CPU prediction of `velocity_sweep.py --nt-obs 256` to 7 digits.
24 nodes of 40 GB GPUs, 7.5 min for both runs.

## 3. Velocity channels without the 4× memory blow-up

Naively giving every candidate a pressure and a velocity block doubles the block size, so the
retained Cholesky factor grows from `(k Nt)²` to `(2 k Nt)²`. Instead, treat a **small fixed set V
of velocity channels as always on** and select pressure sensors conditionally. Because everything
is Gaussian, conditioning on the velocity data is a Schur complement of the joint Hessian:

    Lv Lvᵀ = I + s C_vv(V)                 (C_vv = Γ_red[V,V] ⊗ I, so Lv = chol(I + s Γ_VV) ⊗ I)
    U  = √s C_pv Lv⁻ᵀ                      (N_p × |V| Nt)
    Wt = √s Lv⁻¹ B_v                       (|V| Nt × Nq)
    C^V = C_pp − U Uᵀ        B^V = B_p − U Wt        A^V = s (Γ_q − Wtᵀ Wt)

and `logdet K_joint(S ∪ V) = logdet K_vv + logdet(I + s C^V_SS)`, likewise for the goal objective
with `(B^V, A^V)`. Running the unmodified `select_sensors.py` on `(C^V, B^V, (A^V)⁻¹)` with
`r_sq = s` is therefore exactly greedy pressure selection given the velocity data, at the memory
cost of a pressure-only run. `build_oed_inputs.py --vel-set ...` writes those files (the baked
`r_sq` is recorded as attr `r_sq_baked`; the files are only valid for that `r_sq`).

The mirror problem — choosing *which* velocity channels to add to a fixed pressure network — is
done in `velocity_sweep.py` by factorising the pressure block once and working with
`M = I + s C_vv − Zᵀ Z` (velocity given pressure), so each velocity subset costs a `(|V| Nt)²` solve.

For AutInv MAP with a velocity subset, `AutonomousInversion/src/util/make_sparse_aug_inputs.py`
builds `K_aug` with `n_obs = 175 + |V|` (instead of 350), the matching `gamma_rstar` columns,
aug obs and index file for `compute_map_mp -aobs/-agamma/-aidx`.

## 3b. A velocity channel at every selected sensor, and exact standard A (`../select_velocity.py`)

When every selected sensor carries its own velocity channel the velocity set grows with the design,
so the fixed-set files of section 3 do not apply. `select_velocity.py` keeps the same conditioned
(Schur) operators as *retained state* instead: `Kt = I + s C^S_SS` and its factor (pressure-sized),
the small lag tensors `u`, `wq`, and scores a candidate as one bordered block of `2 nt` rows
`[pressure; whitened velocity]`. Derivation, formulas and what was checked: `VELOCITY_SCHUR.md`.

    select_velocity.py K_<tag>_2d.h5 BUDGET --r_sq 1e4 --velocity {paired,none} [--lagrangian]
        --objective {doptimal,qoi,aqoi,aoptimal} [--h5_store_B B_<tag>.h5] [--h5_store_M M_<tag>_2d.h5]
        [--checkpoint_file F] [--restart_from F] [--exclude_file F] [--precision double] [--kt_host]

* inputs are the **pressure-only** files (no `*_VP` files); the velocity terms come from
  `a_tensor_600_sensors.npz`, `gamma_red_600_sensors.npz`, `aq_tensor_600_sensors.npz` (and
  `a2_tensor_600_sensors.npz`, `gamma2_red_600_sensors.npz` for standard A). `--lagrangian` applies
  `a - rho g Gamma_red` (it must match the K file; the file attributes are checked).
* objectives: `doptimal` = log det of the paired Hessian; `qoi` = `logdet Gamma_q - logdet Gamma_q,post`
  (uses `Kq_prior_4.h5` itself, no stored inverse, so any `r_sq` works); `aqoi` = `tr(Gamma_q -
  Gamma_q,post)/s` (= `tr[K^-1 B B^T]` of the block formulation); `aoptimal` = `tr(K^-1 M)`, `M = G G^*`
  (exact standard A; `--h5_store_M`, with or without velocity).
* `--velocity none` runs the same code on `nt`-row blocks and gives the `select_sensors.py`
  objectives (`doptimal`, `qoi`, `aqoi`) -- several times faster for the goal objectives because no
  solve with all 8820 QoI columns is done per candidate.
* launch exactly like `select_sensors.py` (MPI over candidates, one GPU per rank, checkpoint in the
  same two-column format, `<checkpoint>.timing.json` with per-step time and GPU peak). `oed_run.py`
  uses it for `velocity.paired: true` and for `criterion: A, goal_oriented: false`.

## Files

| File | Purpose |
|---|---|
| `lagr_common.py` | conventions, Toeplitz block builders, Lagrangian B correction, readers |
| `build_aq_tensor.py` | QoI/velocity cross tensor from the prior p2q tree |
| `build_oed_inputs.py` | OED-format K / B / A_inv: Lagrangian, `--nt-obs`, `--vel-set` |
| `velocity_sweep.py` | sparse-velocity study on the 175 set (singles, greedy, geographic, random) |
| `eval_design.py` | fp64 evaluation of any design: logdet, goal objective, QoI variance, QoI MAP error |
| `VELOCITY_SCHUR.md` | math of the paired-velocity / standard-A selection in `../select_velocity.py`, validation, cost |
| `$O/jobs/run_select.sh` | selection launcher (`h5torch-mpi-cu13` env, auto-resume) |
| `build_gram.py` | exact `M = G G^*` (and `K = F G^*` blocks) from adjoint-vector trees on GPUs; `validate` / `create` / `run` / `assemble-velocity` / `check`; jobs `$O/jobs/gram_*.sbatch` |
| `build_m_inputs.py` | derived M files: `--nt-obs`, `--lagrangian` (a -> a2, Gamma_red -> gamma2); `--check-k` re-verifies the relation on K |
| `build_m_weighted.py` | time-weighted `M^disp = G D D^* G^*` / `M^hist = G C^* C G^*` for the displacement objectives `adisp` / `ahist` (`DISP_GOAL.md`), derived in one pass from the fp64 `M_eul_nt420_2d.h5` for both pressure types and windows; `create` / `run` (multi-node) / `verify` |
| `collect_inversion_tables.py` | `results.csv` / `uq_results.csv`-style tables of chosen AutonomousInversion design cases, written to new files |
| `reduced_prior.py --full-output --gram-output` | full prior columns `Gamma e_x` at the 600 sensors and `gamma2 = rstar^T rstar` |
| `check_rstar.py` | rstar(600) vs rstar(175), gamma2, Gamma_red cross-checks |

`M[(i,t),(j,t')] = sum_{tau<=min(t,t')} <g_i(t-tau), g_j(t'-tau)>`, `g_i(a) = vec_i[n*420 + a]` over mesh nodes n (no time
reversal); verified by reproducing 16 blocks of `K_prior_4_2d_rebuilt.h5` (F = `p2o_reindex`, G = `p2o_prior_4_reindex`)
to 4.4e-14 relative.

## Results (2026-11-29, `r_sq` = scale = 1e4, noisy data unless stated)

Metrics: `qerr` = ‖q_true − q_map‖/‖q_true‖ (one truth, one noise realisation — a noisy design
metric), `qvar` = tr(Γ_q,post)/tr(Γ_q) (data independent), `f_goal` = goal-oriented D objective,
`logdet` = regular D objective (joint, including velocity channels when present).

### Sparse velocity under Lagrangian pressure (ad hoc 175 sensors, 420 s)

| velocity channels | placement | qerr | qvar | AutInv qerr | AutInv displacement err |
|---|---|---|---|---|---|
| 0 | – | 0.496 | 0.316 | 0.4964 | 0.621 |
| 1 | best of 175 (oracle) / median / worst | 0.456 / 0.484 / 0.546 | | | |
| 1 | goal-greedy | 0.485 | 0.284 | 0.4850 | 0.617 |
| 5 | goal-greedy / D-greedy / geographic / random mean | 0.437 / 0.450 / 0.487 / 0.442 | 0.201 / 0.255 / 0.260 / 0.259 | 0.4366 | 0.596 |
| 10 | goal-greedy / D-greedy / geographic / random mean | 0.360 / 0.390 / 0.436 / 0.415 | 0.127 / 0.229 / 0.213 / 0.214 | 0.3603 | 0.521 |
| 20 | goal-greedy / D-greedy / geographic / random mean | 0.184 / 0.378 / 0.385 / 0.383 | 0.030 / 0.199 / 0.155 / 0.163 | 0.1837 | 0.449 |
| 40 | goal-greedy / D-greedy / geographic / random mean | 0.172 / 0.362 / 0.319 / 0.328 | 0.019 / 0.135 / 0.081 / 0.105 | | |
| 175 | all | 0.161 | 0.015 | 0.1609 | 0.330 |
| (Eulerian pressure, no velocity) | | | | 0.2217 | 0.361 |

"goal-greedy" = greedy minimisation of QoI posterior variance given the 175 pressure sensors
(data independent). Oracle greedy on the realised error reaches 0.280 at 10 and 0.197 at 20
channels. One channel never helps much; about 20 goal-placed channels (11 % of the sites) recover
the QoI quality of all 175, while D-optimal, geographic and random placement plateau near 0.38.
Displacement error improves more slowly because the placement targets the QoI.
Goal-greedy order (positions in the 175 list): `$O/vel_set_goalA20.txt`; full data
`$O/velocity_sweep_1e4_nt420.json`. AutInv runs: `outdir-lagrangian_sparse_velocity/` (36 nodes of
40 GB GPUs, 6.5 min per run; previously 128 nodes).

### Sparse velocity with a 256 s observation window (ad hoc 175 sensors, QoI window 420 s)

| velocity channels | goal-greedy qerr / qvar | D-greedy | geographic | random mean | oracle qerr |
|---|---|---|---|---|---|
| 0 | 0.507 / 0.537 | | | | |
| 1 | 0.505 / 0.511 | 0.512 / 0.526 | 0.510 / 0.531 | 0.503 / 0.527 | 0.474 |
| 5 | 0.480 / 0.440 | 0.472 / 0.486 | 0.509 / 0.495 | 0.477 / 0.491 | 0.373 |
| 10 | 0.387 / 0.366 | 0.480 / 0.461 | 0.544 / 0.457 | 0.470 / 0.452 | 0.318 |
| 20 | 0.376 / 0.274 | 0.455 / 0.428 | 0.520 / 0.397 | 0.446 / 0.401 | 0.277 |
| 40 | 0.325 / 0.244 | 0.420 / 0.354 | 0.443 / 0.306 | 0.417 / 0.333 | |
| 175 | 0.284 / 0.222 | | | | |

Noisy data from the 175-sensor file (the 0-channel row is the case reproduced by AutInv). With only
256 s of data the velocity channels buy less: all 175 give 0.284 (0.161 at 420 s) and 20 goal-placed
channels 0.376 (0.184 at 420 s), so the "20 channels ≈ all channels" result does not carry over to the
short window; goal-oriented placement still beats D-optimal, geographic and random placement at every
size from 10 up. Data: `$O/velocity_sweep_1e4_nt256.json`.

### OED on Lagrangian operators (600 candidates, budget 175)

| window | velocity at evaluation | design | logdet | f_goal | qvar | qerr noisy / clean |
|---|---|---|---|---|---|---|
| 420 s | – | ad hoc 175 | 534018 | 23918 | 0.316 | 0.451 / 0.465 |
| 420 s | – | D-opt (Lagrangian, 420 s) | 573709 | 16644 | 0.346 | 0.606 / 0.592 |
| 420 s | – | D-opt (Eulerian, rebuilt-K design) | 573698 | 16638 | 0.346 | 0.608 / 0.594 |
| 420 s | – | goal D (Eulerian, rebuilt-K design) | 521881 | 26867 | 0.290 | 0.578 / 0.547 |
| 420 s | – | goal A (Eulerian, rebuilt-K design) | 525102 | 26614 | 0.267 | 0.539 / 0.495 |
| 420 s | – | D-opt (Eulerian, pre-rebuild `oed/checkpoint-175.txt`) | 573604 | 16640 | 0.345 | 0.610 / 0.595 |
| 420 s | – | goal D (Eulerian, pre-rebuild `oed/checkpoint_goal-175.txt`) | 521275 | 26856 | 0.289 | 0.572 / 0.536 |
| 420 s | – | goal (Lagrangian, 420 s) | 520338 | 26872 | 0.292 | 0.600 / 0.559 |
| 420 s | – | goal (Lagrangian, 256 s design) | 522014 | 26874 | 0.293 | 0.591 / 0.563 |
| 420 s | V10 | ad hoc 175 | 542779 | 28448 | 0.127 | 0.356 / 0.356 |
| 420 s | V10 | D-opt (Lagrangian, 420 s) | 584738 | 22838 | 0.184 | 0.443 / 0.435 |
| 420 s | V10 | D-opt conditioned on V10 (Schur) | 585117 | 22555 | 0.195 | 0.460 / 0.456 |
| 420 s | V20 | ad hoc 175 | 551532 | 33005 | 0.030 | 0.182 / 0.176 |
| 420 s | V20 | goal (Lagrangian, 420 s; pressure-only selection) | 535348 | 34314 | 0.029 | 0.171 / 0.165 |
| 420 s | V20 | D-opt (Eulerian, rebuilt-K design) | 595222 | 28459 | 0.077 | 0.354 / 0.345 |
| 420 s | V20 | goal D (Eulerian, rebuilt-K design) | 536878 | 34328 | 0.028 | 0.175 / 0.171 |
| 420 s | V20 | goal A (Eulerian, rebuilt-K design) | 540170 | 34121 | 0.027 | 0.189 / 0.181 |
| 256 s | – | ad hoc 175 | 310923 | 15948 | 0.537 | 0.497 / 0.483 |
| 256 s | – | D-opt (Lagrangian, 256 s) | 333805 | 10571 | 0.536 | 0.628 / 0.626 |
| 256 s | – | goal (Lagrangian, 256 s obs / 420 s QoI) | 302784 | 17975 | 0.513 | 0.549 / 0.536 |
| 256 s | – | D-opt (Eulerian, rebuilt-K design) | 333554 | 10733 | 0.535 | 0.609 / 0.609 |
| 256 s | – | goal D (Eulerian, rebuilt-K design) | 302711 | 17937 | 0.508 | 0.565 / 0.555 |
| 256 s | – | goal A (Eulerian, rebuilt-K design) | 305128 | 17732 | 0.488 | 0.502 / 0.475 |
| 256 s | – | goal D (Eulerian, pre-rebuild design) | 302423 | 17929 | 0.509 | 0.574 / 0.555 |
| 256 s | – | goal A-opt (Lagrangian, 256 s obs / 420 s QoI) | 312030 | 16408 | 0.458 | 0.643 / 0.620 |
| 256 s | V10 | ad hoc 175 | 316004 | 18741 | 0.379 | 0.441 / 0.420 |
| 256 s | V10 | goal (pressure-only selection) | 307086 | 20288 | 0.364 | 0.381 / 0.354 |
| 256 s | V10 | goal conditioned on V10 (Schur) | 308073 | 20351 | 0.361 | 0.377 / 0.346 |
| 256 s | V10 | D-opt (pressure-only selection) | 340642 | 14672 | 0.396 | 0.499 / 0.492 |
| 256 s | V10 | D-opt conditioned on V10 (Schur) | 340748 | 14605 | 0.397 | 0.502 / 0.493 |
| 256 s | V20 | ad hoc 175 | 321164 | 21636 | 0.271 | 0.337 / 0.336 |
| 256 s | V20 | goal (pressure-only selection) | 311466 | 22623 | 0.263 | 0.279 / 0.277 |
| 256 s | V20 | goal conditioned on V20 (Schur) | 313221 | 22685 | 0.262 | 0.284 / 0.290 |
| 256 s | V20 | D-opt (pressure-only selection) | 347053 | 18358 | 0.286 | 0.455 / 0.459 |
| 256 s | V20 | D-opt conditioned on V20 (Schur) | 347814 | 17871 | 0.292 | 0.412 / 0.409 |
| 256 s | V20 | goal A-opt (pressure-only selection) | 321636 | 21680 | 0.258 | 0.390 / 0.376 |
| 256 s | V20 | D-opt (Eulerian, rebuilt-K design) | 346692 | 18448 | 0.285 | 0.448 / 0.455 |
| 256 s | V20 | goal D (Eulerian, rebuilt-K design) | 311385 | 22580 | 0.263 | 0.311 / 0.313 |
| 256 s | V20 | goal A (Eulerian, rebuilt-K design) | 313855 | 22400 | 0.259 | 0.369 / 0.358 |

V10 / V20 = first 10 / 20 goal-greedy velocity channels. Consistency checks: selection objectives
(fp32) agree with the independent fp64 evaluation — D-opt 256 s 333808 vs 333805; goal 256 s 17986
vs 17975; goal 420 s 26867 vs 26872; Schur identity for the V10-conditioned D-opt run: joint logdet 340747.8 − logdet K_vv
11128.2 = 329619.6 vs the conditioned selection's 329621.3.

Observations: (i) each objective is improved by its own design (logdet +7 %, f_goal +12 % at both 256 s and 420 s),
and D-optimal designs are poor for the QoI; (ii) the realised QoI error of this single rupture
scenario does not track `f_goal` for pressure-only designs — the ad hoc 175 set happens to do well —
so compare designs on `qvar` / `f_goal` or over several scenarios; (iii) once velocity channels are
present the goal D-optimal design has the best `f_goal` and the lowest realised QoI error at both
windows (0.28 vs 0.34 ad hoc 175 at 256 s + V20; 0.171 vs 0.182 at 420 s + V20). (iv) The goal design selected with 256 s of data is as good at 420 s
(`f_goal` 26874) as the design selected at 420 s (26872), so the cheaper short-window selection
loses nothing here. (v) Conditioning the pressure selection on the velocity channels (Schur) changes
each objective by < 1 % relative to pressure-only selection. (vi) Goal A-optimal gives the lowest
`qvar` (0.458 vs 0.513 goal-D, 0.537 ad hoc 175 at 256 s) but not the lowest realised error.

Cost notes: goal selection at 420 s needs 80 GB GPUs beyond ~130 sensors (GPU peak 46 GB at 131,
67 GB at 175); the last 45 sensors took 91 min on 8 `hbm80g` nodes (the first 130: 43 min on 16
plain nodes). The 256 s goal selections run to 175 in ~80 min on 8 plain nodes.

"Rebuilt-K design" = `designs/rebuilt_175/{regular_dopt,qoi_dopt,qoi_aopt}_175.txt`. The pre-rebuild
checkpoints in `files/oed/` share 172 (D) and 147 (goal) of 175 sensors with them. (vii) Designs
selected on **Eulerian** operators are nearly as good on the Lagrangian problem as designs selected on
Lagrangian operators (`f_goal` 26867 vs 26872 at 420 s; 34328 vs 34314 with V20), so the pressure
type matters far less for *where* to put sensors than for how well they then work. (viii) The Eulerian
goal A-optimal design has the lowest clean error of the pressure-only designs on the Lagrangian problem.

### Eulerian operators and agreement with earlier AutInv runs (420 s, `eval_design.py --eulerian`)

| design | logdet | f_goal | qvar | qerr noisy / clean | earlier AutInv run (clean) |
|---|---|---|---|---|---|
| ad hoc 175 | 534115 | 24149 | 0.023 | 0.2217 / 0.2157 | 0.2217415 / 0.2157049 (`outdir-Fm_true_175_sensors{_noisy,}`) |
| D-opt, rebuilt K | 573381 | 16757 | 0.092 | 0.337 / 0.319 | |
| D-opt, pre-rebuild | 573304 | 16759 | 0.092 | 0.336 / 0.3189 | 0.3188688 (`outdir-Fm_true_oed`) |
| goal D, rebuilt K | 521763 | 27104 | 0.018 | 0.199 / 0.195 | |
| goal D, pre-rebuild | 521195 | 27094 | 0.018 | 0.196 / 0.1908 | 0.1908278 (`outdir-Fm_true_oed_qoi`) |
| goal A, rebuilt K | 525030 | 26850 | 0.017 | 0.199 / 0.196 | |

The Eulerian evaluator reproduces three earlier AutInv runs to the printed digits (noisy numbers for
the OED designs differ because those runs used their own noisy data files). Under Eulerian pressure
the goal designs do beat the ad hoc 175 set on the realised QoI error (0.195 vs 0.216 clean), unlike
under Lagrangian pressure without velocity. Other cross-checks from the earlier logs (scale 1e4):
Lagrangian 175 0.4963795 / 0.4651847 and Lagrangian 175 + 175 velocity 0.1608888 / 0.1575279 are
reproduced by `velocity_sweep.py`; the 600-sensor runs (Eulerian 0.1857762 / 0.1818549, Lagrangian
0.4056815 / 0.3693532) are too large for the CPU evaluator and serve as AutInv regression targets.

## Running an experiment from a config

`python ../oed_run.py ../configs/<name>.yaml [--emit | --submit | --run STAGE]` resolves one config
(criterion A/D, goal-oriented or standard, Eulerian/Lagrangian pressure, observation window, velocity
channels and whether the selection is conditioned on them) into the build / select / evaluate stages
used above; see `../configs/README.md`. Driver check (2026-11-30, 4 interactive `gpu&hbm80g` nodes,
first 25 sensors on the rebuilt K): standard D reproduces `regular_dopt_175.txt` exactly; goal D
matches `qoi_dopt_175.txt` for 13 sensors and then takes the other side of the step-14 near-tie
(414 before 106), which is the better step in fp64 (`f_goal` 10792 vs 10771; 15692 vs 15579 at 25).
