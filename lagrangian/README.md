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
the transpose of `GFqs_prior_4_2d.h5`. The `p2o` subcommand has not been run on a real tree.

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

## Files

| File | Purpose |
|---|---|
| `lagr_common.py` | conventions, Toeplitz block builders, Lagrangian B correction, readers |
| `build_aq_tensor.py` | QoI/velocity cross tensor from the prior p2q tree |
| `build_oed_inputs.py` | OED-format K / B / A_inv: Lagrangian, `--nt-obs`, `--vel-set` |
| `velocity_sweep.py` | sparse-velocity study on the 175 set (singles, greedy, geographic, random) |
| `eval_design.py` | fp64 evaluation of any design: logdet, goal objective, QoI variance, QoI MAP error |
| `$O/jobs/run_select.sh` | selection launcher (`h5torch-mpi-cu13` env, auto-resume) |

## Results (2026-11-29, `r_sq` = scale = 1e4, noisy data unless stated)

Metrics: `qerr` = ‖q_true − q_map‖/‖q_true‖ (one truth, one noise realisation — a noisy design
metric), `qvar` = tr(Γ_q,post)/tr(Γ_q) (data independent), `f_goal` = goal-oriented D objective,
`logdet` = regular D objective (joint, including velocity channels when present).

### Sparse velocity under Lagrangian pressure (uniform 175 sensors, 420 s)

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

### OED on Lagrangian operators (600 candidates, budget 175)

| window | velocity at evaluation | design | logdet | f_goal | qvar | qerr noisy / clean |
|---|---|---|---|---|---|---|
| 420 s | – | uniform 175 | 534018 | 23918 | 0.316 | 0.451 / 0.465 |
| 420 s | – | D-opt (Lagrangian, 420 s) | 573709 | 16644 | 0.346 | 0.606 / 0.592 |
| 420 s | – | D-opt (Eulerian, 2025 design) | 573604 | 16640 | 0.345 | 0.610 / 0.595 |
| 420 s | – | goal (Eulerian, 2025 design) | 521275 | 26856 | 0.289 | 0.572 / 0.536 |
| 420 s | – | goal (Lagrangian, 420 s) | 520338 | 26872 | 0.292 | 0.600 / 0.559 |
| 420 s | – | goal (Lagrangian, 256 s design) | 522014 | 26874 | 0.293 | 0.591 / 0.563 |
| 420 s | V10 | uniform 175 | 542779 | 28448 | 0.127 | 0.356 / 0.356 |
| 420 s | V10 | D-opt (Lagrangian, 420 s) | 584738 | 22838 | 0.184 | 0.443 / 0.435 |
| 420 s | V10 | D-opt conditioned on V10 (Schur) | 585117 | 22555 | 0.195 | 0.460 / 0.456 |
| 420 s | V20 | uniform 175 | 551532 | 33005 | 0.030 | 0.182 / 0.176 |
| 420 s | V20 | goal (Lagrangian, 420 s; pressure-only selection) | 535348 | 34314 | 0.029 | 0.171 / 0.165 |
| 256 s | – | uniform 175 | 310923 | 15948 | 0.537 | 0.497 / 0.483 |
| 256 s | – | D-opt (Lagrangian, 256 s) | 333805 | 10571 | 0.536 | 0.628 / 0.626 |
| 256 s | – | goal (Lagrangian, 256 s obs / 420 s QoI) | 302784 | 17975 | 0.513 | 0.549 / 0.536 |
| 256 s | – | goal (Eulerian, 2025 design) | 302423 | 17929 | 0.509 | 0.574 / 0.555 |
| 256 s | – | goal A-opt (Lagrangian, 256 s obs / 420 s QoI) | 312030 | 16408 | 0.458 | 0.643 / 0.620 |
| 256 s | V10 | uniform 175 | 316004 | 18741 | 0.379 | 0.441 / 0.420 |
| 256 s | V10 | goal (pressure-only selection) | 307086 | 20288 | 0.364 | 0.381 / 0.354 |
| 256 s | V10 | goal conditioned on V10 (Schur) | 308073 | 20351 | 0.361 | 0.377 / 0.346 |
| 256 s | V10 | D-opt (pressure-only selection) | 340642 | 14672 | 0.396 | 0.499 / 0.492 |
| 256 s | V10 | D-opt conditioned on V10 (Schur) | 340748 | 14605 | 0.397 | 0.502 / 0.493 |
| 256 s | V20 | uniform 175 | 321164 | 21636 | 0.271 | 0.337 / 0.336 |
| 256 s | V20 | goal (pressure-only selection) | 311466 | 22623 | 0.263 | 0.279 / 0.277 |
| 256 s | V20 | goal conditioned on V20 (Schur) | 313221 | 22685 | 0.262 | 0.284 / 0.290 |
| 256 s | V20 | D-opt (pressure-only selection) | 347053 | 18358 | 0.286 | 0.455 / 0.459 |
| 256 s | V20 | D-opt conditioned on V20 (Schur) | 347814 | 17871 | 0.292 | 0.412 / 0.409 |
| 256 s | V20 | goal A-opt (pressure-only selection) | 321636 | 21680 | 0.258 | 0.390 / 0.376 |

V10 / V20 = first 10 / 20 goal-greedy velocity channels. Consistency checks: selection objectives
(fp32) agree with the independent fp64 evaluation — D-opt 256 s 333808 vs 333805; goal 256 s 17986
vs 17975; goal 420 s 26867 vs 26872; Schur identity for the V10-conditioned D-opt run: joint logdet 340747.8 − logdet K_vv
11128.2 = 329619.6 vs the conditioned selection's 329621.3.

Observations: (i) each objective is improved by its own design (logdet +7 %, f_goal +12 % at both 256 s and 420 s),
and D-optimal designs are poor for the QoI; (ii) the realised QoI error of this single rupture
scenario does not track `f_goal` for pressure-only designs — the uniform grid happens to do well —
so compare designs on `qvar` / `f_goal` or over several scenarios; (iii) once velocity channels are
present the goal D-optimal design has the best `f_goal` and the lowest realised QoI error at both
windows (0.28 vs 0.34 uniform at 256 s + V20; 0.171 vs 0.182 at 420 s + V20). (iv) The goal design selected with 256 s of data is as good at 420 s
(`f_goal` 26874) as the design selected at 420 s (26872), so the cheaper short-window selection
loses nothing here. (v) Conditioning the pressure selection on the velocity channels (Schur) changes
each objective by < 1 % relative to pressure-only selection. (vi) Goal A-optimal gives the lowest
`qvar` (0.458 vs 0.513 goal-D, 0.537 uniform at 256 s) but not the lowest realised error.

Cost notes: goal selection at 420 s needs 80 GB GPUs beyond ~130 sensors (GPU peak 46 GB at 131,
67 GB at 175); the last 45 sensors took 91 min on 8 `hbm80g` nodes (the first 130: 43 min on 16
plain nodes). The 256 s goal selections run to 175 in ~80 min on 8 plain nodes.
