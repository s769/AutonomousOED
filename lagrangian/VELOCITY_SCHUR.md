# Velocity channels at every sensor without 4x blocks

Goal: greedy selection where every selected sensor contributes a pressure channel **and** a
velocity channel, with the memory footprint of a pressure-only run. Treating a sensor as one
`2*nt`-row block (`build_oed_inputs.py --paired`) is exact but makes every dense factor 4x larger;
it is kept only as a validation reference.

## Why it is possible

The velocity channel at sensor `j` observes the parameter itself, `v_j(t) = m(x_j, t)`, and the
prior is white in time with spatial covariance `Gamma`. So for any sensor set `T` (size `k`)

    K_vv(T) = (I_k + s Gamma_TT) (x) I_nt  =: A_T (x) I_nt,      A_T = Lam Lam^T  (k x k Cholesky)

and conditioning on the velocity data of `T` is a rank-`k` update of the *spatial* prior that leaves
it white in time. Everything pressure-related then keeps its pressure-only size; only its entries
change. This is the gamma R^* idea of the augmented MAP in AutonomousInversion applied to OED.

## Conventions (same as `lagr_common.py`)

* `s = r_sq`; stored matrices are noise-free covariances `C`, and `K = I + s C`.
* Rows are sensor-major, `(i, t)`, `t < nt` (observation window); QoI columns `(q, t'')`, `t'' < 420`.
* `a[i, j, lag] = cov(p_i(t'+lag), v_j(t'))`, zero for `lag < 0` (Eulerian `a_tensor`; Lagrangian
  pressure uses `a - rho g Gamma_red[i, j]` for `lag >= 0`).
* `aq[q, j, lag] = cov(qoi_q(t'+lag), v_j(t'))`; `Gamma_red[i, j] = cov(v_i(t), v_j(t))`.
* "Toeplitz block" of a lag vector `x`: `T(x)[t, tau] = x[t - tau]` for `t >= tau`, else 0.
* For lag vectors `x, y` define the `nt_r x nt_c` block

      P(x, y)[t, t'] = sum_{tau = 0}^{min(t, t')} x[t - tau] y[t' - tau]      (= T(x) T(y)^T)

  It satisfies `P[t, t'] = P[t-1, t'-1] + x[t] y[t']`, i.e. it is the cumulative sum of the outer
  product `x y^T` along diagonals: `O(nt^2)` per block, no `nt^3` product.

## Conditioned operators for a velocity set T

With `Lam` the Cholesky factor of `A_T` (sensors in selection order, so appending a sensor appends a
row to `Lam`):

    u[i, m, lag]  = sqrt(s) * sum_j a[i, T_j, lag] * (Lam^-1)[m, j]        i = all 600 candidates, m < k
    wq[m, q, lag] = sqrt(s) * sum_j (Lam^-1)[m, j] * aq[q, T_j, lag]

    C^T[(i,.),(i',.)]   = C[(i,.),(i',.)]  - sum_m P(u[i,m], u[i',m])
    B^T[(i,.),(q,.)]    = B[(i,.),(q,.)]   - sum_m P(u[i,m], wq[m,q])
    Gq^T[(q,.),(q',.)]  = Gq[(q,.),(q',.)] - sum_m P_v(wq[m,q], wq[m,q'])

`P_v` is the same sum restricted to observed velocity times `tau < nt`
(`P_v[t'', t'''] = sum_{tau <= min(t'', t''', nt-1)} ...`). These are exactly `C^V`, `B^V`, `A^V / s`
of `build_oed_inputs.py --vel-set` (there `U = T(u)`, `Wt = T(wq)`), now for a set that grows.

Appending sensor `c` to `T`: `lam = Lam^-1 (s Gamma_red[T, c])`, `lam_cc = sqrt(1 + s Gamma_red[c,c] - lam.lam)`,

    u_c[i, lag]  = (sqrt(s) a[i, c, lag]  - sum_m lam_m u[i, m, lag])  / lam_cc
    wq_c[q, lag] = (sqrt(s) aq[q, c, lag] - sum_m lam_m wq[m, q, lag]) / lam_cc

so `C^{T+c} = C^T - P(u_c, u_c)` blocks, `B^{T+c} = B^T - P(u_c, wq_c)`, `Gq^{T+c} = Gq^T - P_v(wq_c, wq_c)`:
one new slice, i.e. a rank-`nt` change of each pressure-sized matrix.

## Objectives for a paired design S (velocity set T = S)

Let `Kt = I + s C^S_SS` (`k nt` square, pressure-sized), `Bt = B^S_S`, `Gt = Gq^S`.

    D            log det K_paired(S)  = 2 nt sum_m log Lam_mm + log det Kt
    goal D       log det Gq - log det Gq_post,     Gq_post = Gt - s Bt^T Kt^-1 Bt
    goal A       tr(Gq - Gq_post) / s  = tr(Gq - Gt)/s + tr(Kt^-1 Bt Bt^T)
    standard A   tr(K_paired^-1 M_paired) = nt tr(A_S^-1 Gamma2_SS) + tr(Kt^-1 Mt)

They reduce to the pressure-only objectives of `select_sensors.py` when there is no velocity
(`f_goal = -log det(I - A_inv H^T K^-1 H)`, `H = s B`, `A_inv = (s Gq)^-1`; `f_A = tr[K^-1 B B^T]`).

Standard A uses `M = G G^*` (parameter-space, `F Gamma^2 F^T` for pressure rows) and its velocity
analogues `a2[i, j, lag] = (Gamma^2 F^T e_i)(x_j, lag)`, `Gamma2 = (Gamma^2)` at the sensor nodes
(Lagrangian: `a2 - rho g Gamma2[i, j]`). With `u2[i, m, lag] = sum_j a2[i, S_j, lag] (Lam^-1)[m, j]`
and `G2 = Lam^-1 Gamma2_SS Lam^-T`:

    Mt[(i,.),(i',.)] = M[(i,.),(i',.)] - sqrt(s) sum_m ( P(u[i,m], u2[i',m]) + P(u2[i,m], u[i',m]) )
                       + s sum_{m,m'} G2[m,m'] P(u[i,m], u[i',m'])

## Scoring a candidate c (retained set S, factor Lt Lt^T = Kt)

All conditioned quantities for `S + c` differ from those for `S` by the slice `u_c`, `wq_c`:

    Khat  = I + s C^S restricted to S + c          (bordered: Y = Lt^-1 (s C^S_{S,c}), Schur block Sc)
    uh    = rows S + c of T(u_c)                    ((k+1) nt x nt)
    K_new = Khat - s uh uh^T
    log det K_new = log det Khat + log det(I - s V^T V),   V = Lhat^-1 uh

so the D gain is `2 nt log lam_cc + log det Sc + log det(I - s V^T V)`. For the goal objectives,
with `E0 = Lt^-1 (s B^S_S)` and `E0^T E0` computed once per step, `Om = T(wq_c)` (`nt x nq`):

    E = Lhat^-1 (s B^{S+c}_{S+c}) = [ E0 - s V_S Om ;  Lc^-1 (s B^S_c - Y^T E0) - s V_c Om ]
    H^T K_new^-1 H = E^T E + (V^T E)^T (I/s - V^T V)^-1 (V^T E)
    Gq_post = Gt - P_v(wq_c, wq_c) - (1/s) H^T K_new^-1 H

Per candidate this costs two triangular solves with `nt` right-hand sides plus GEMMs of size
`k nt x nt x nq` (no solve with `nq` right-hand sides per candidate). After the best candidate is chosen:
append to `Lam`, `u`, `wq`; `Kt <- Kt - s uh_S uh_S^T` bordered with the new block; refactor (or
block-downdate) `Lt`.

Memory: `Kt` and `Lt` (`(k nt)^2` each); `Bt` and `E0` (`k nt x nq` each) and, for goal D, `Gt` and the
factor of `Gq_post(S)` (`nq x nq`, fp64) for the goal objectives; `Mt` and `Q` (`(k nt)^2` each) for
standard A; and the tensors `u`, `u2` (`600 x k x nt`), `wq` (`k x nq x 420`). Nothing of size
`(2 k nt)^2`.

### Standard A for a candidate

With `Q = Lt^-1 Mt Lt^-T` (recomputed when `Lt` is refactored) and `tr(Kt^-1 Mt) = tr(Q)`:

    M_hat = conditioned-on-S matrix M^S restricted to S + c        (bordered, like Khat)
    M_new = M_hat + uh z^T + z uh^T,    z = rows S + c of T(z_c),
            z_c[i] = -sqrt(s) u2_c[i] + (s g_cc / 2) u_c[i] + s sum_m g_mc u[i, m]
    (g_mc, g_cc: the new column of G2 = Lam^-1 Gamma2 Lam^-T;  u2_c = (a2[., c, .] - sum_m lam_m u2[., m, .]) / lam_cc)
    tr(K_new^-1 M_new) = tr(Qhat) + 2 tr(V^T Zt) + tr( (I/s - V^T V)^-1 V^T (Qhat + Zt V^T + V Zt^T) V ),   Zt = Lhat^-1 z
    tr(Qhat) = tr(Q) + tr(Lc^-1 R_c Lc^-T),   R_c = M^S_cc - Y^T Pc - Pc^T Y + Y^T Q Y,   Pc = Lt^-1 M^S_{S,c}

The objective of `S + c` is this trace **plus the velocity term** `nt tr(G2_new) = nt (tr G2 + g_cc)`
(the first term of the standard A objective above; easy to drop, since `tr(K_new^-1 M_new)` alone is
not the objective). Without velocity this reduces to `gain(c) = tr(Lc^-1 R_c Lc^-T)`.

Every formula above was checked literally (dense numpy, fp64) against brute force on the synthetic
problem of `tests/test_select_velocity.py`; they are correct as written.

## What `select_velocity.py` computes: one bordered block of 2 nt rows

The Woodbury expressions above are algebraically the same as bordering the paired factor
`[[Lam (x) I, 0], [sqrt(s) U_S, Lt]]` (rows ordered velocity-then-pressure) with the `2 nt` new rows
`[p_c ; v~_c]`, `v~_c` = velocity at `c` whitened against the velocity data of `S`
(`v~_c = (v_c - lam . v~_S) / lam_cc`). The code uses this form because every small matrix is then
symmetric positive definite and is factored in fp64, and the three objectives share one solve:

    R  = [ s C^S_{S,c} ,  sqrt(s) T(u_c[S]) ]            (k nt x 2 nt)      F = Lt^-1 R
    K0 = [[ I + s C^S_cc , sqrt(s) T(u_c[c]) ], [ . , I ]]
    H0 = [ s B^S_c ; sqrt(s) Om ]                         (2 nt x nq)        Om = T(wq_c)

    Kc = K0 - F^T F      residual Hessian of the new rows given all data of S   (= Lkc Lkc^T, fp64)
    Hc = H0 - F^T E0     their residual cross-covariance with the QoI;  Jc = Lkc^-1 Hc

    D        gain = 2 nt log lam_cc + log det Kc
    goal A   gain = |Jc|_F^2 / s^2                        (Gq_post(S + c) = Gq_post(S) - Jc^T Jc / s)
    goal D   gain = - log det( I_{2nt} - Jc Gq_post(S)^-1 Jc^T / s )

`Gq_post(S) = Gt - E0^T E0 / s` is formed and factored once per greedy step (fp64), so goal D costs one
`nq x 2nt` fp64 triangular solve per candidate instead of an `nq x nq` determinant. For standard A, with
`w2[i, m] = -sqrt(s) u2[i, m] + (s/2) sum_m' G2[m, m'] u[i, m']` (so that
`M^S[(i,.),(i',.)] = M + diag_cumsum(u[i]^T w2[i'] + w2[i]^T u[i'])`) and
`y_c[i] = u2_c[i] - sqrt(s) sum_m g_mc u[i, m]` (`z_c = -sqrt(s) y_c + (s g_cc / 2) u_c`):

    N  = Lt^-1 [ M^S_{S,c} , T(y_c[S]) ]                  M0 = [[ M^S_cc , T(y_c[c]) ], [ . , g_cc I ]]
    Rc = M0 - F^T N - N^T F + F^T Q F                     gain = tr(Kc^-1 Rc)      (velocity term included)

The conditioned strips are never stored for the 600 candidates: `sum_m P(x_m, y_m)` is the diagonal
cumulative sum of `X^T Y`, so `C^S_{S,c} = C_{S,c} - diag_cumsum(U~_S u[c])` with `U~_S` the `k nt x k`
matrix of `u[S]`: `O(k^2 nt^2)` per candidate, against `O(k^2 nt^3)` for the triangular solve. Each rank
keeps the raw strips `C[S, c]` (and `M[S, c]`) of its own candidates in host memory and reads one
row block per selected sensor. After a pick: `Kt <- Kt - s uh uh^T` bordered with the new column,
`Bt <- Bt - uh Om`, `Mt <- Mt + uh z^T + z uh^T`, `Gt <- Gt - Om^T Om`, then one Cholesky of `Kt`,
`E0 = Lt^-1 (s Bt)` and `Q = Lt^-1 Mt Lt^-T`.

`--velocity none` is the same code with the `nt` rows `[p_c]` only (no `u`, `Lam`, `wq`).

Precision: `u`, `wq`, `Lam`, the conditioned strips and all `2nt x 2nt` / `nq x nq` matrices are fp64; `Kt`,
`Lt`, `Bt`, `E0`, `Mt`, `Q` and the triangular solves are fp32 (`--precision double` makes everything fp64).
Two things turned out to matter in single precision (found on the real operators, not in the tests):

* **The factorisation of `Kt` must use double-precision arithmetic.** `Kt = I + s C` has eigenvalues from
  1 (the noise floor) to ~1e5, and cuSOLVER `spotrf` has a backward error of ~3e-7 `|K|`, i.e. a few
  percent of the noise floor: at 14 sensors `E0` was wrong by 2e-3, the goal A value by 5e-4 and single
  goal A gains by up to 2e-3; at 100 sensors (420 s) standard A gains were wrong by 3e-3 (paired) and
  1.6e-2 (pressure only). `cholesky_fp64_arith` builds the factor block column by block column,
  accumulating the products of the stored single-precision columns in double precision: backward error
  3e-8 `|K|` (the rounding of the stored `Kt`), as good as a double factorisation of the stored matrix,
  no extra `n^2` memory, about 2.5x the time of `spotrf` (a small part of a step).
  `--factor_arith single` restores `spotrf`.
* **Reported objective values are sums of per-step gains**, not functions of the retained factor; the
  objective recomputed from the state is printed with `--verbose` as a consistency check.

## Where M comes from

`M = G G^*` has the same lag structure as `K = F G^*`:
`M[(i,t),(j,t')] = sum_{tau <= min(t,t')} <g_i(t - tau), g_j(t' - tau)>`, the diagonal cumulative sum of
the lag Gram matrix of the two prior-smoothed adjoint vectors. `build_gram.py` computes it from the
`p2o_prior_4_reindex` tree (one GEMM per sensor pair) instead of 252,000 matvec pairs, and is checked
by reproducing `K` from the `p2o` and `p2o_prior` trees.

## Validation (2026-11-30, `r_sq = 1e4`, 16 A100 GPUs unless stated; outputs in `$O/velsel_test/`)

**Unit tests** (`tests/test_select_velocity.py`, CPU, fp64): a synthetic causal problem (12 candidates,
20 mesh nodes, 8 QoI steps, 2 QoIs; full window, truncated window `nt = 6`, and Lagrangian pressure)
where every operator is derived from one random forward map. Brute force stacks the pressure and
velocity rows of a design into one dense matrix and never uses the lag structure. For the 4 objectives
x {none, paired} x 3 variants: objective of arbitrary sets and every candidate score to 1e-9, greedy
sequence and values equal to a brute-force greedy, restart, and the command line on HDF5 files.

**Reference A, naive `2 nt` blocks** (`select_sensors.py` on `K_<tag>_VP_2d.h5`, fp32) and
**reference B, fp64 evaluator** (`eval_design.py --paired`), 256 s window, budget 15:

| objective, pressure | sensors | naive value | Schur fp32 | Schur fp64 | fp64 evaluator |
|---|---|---|---|---|---|
| D, Lagrangian | identical sequence | 45437.96265 | 45437.94675 | 45437.94659 | 45437.94732 |
| goal D, Lagrangian | same set, order differs from step 8 | 14153.36230 | 14152.77603 | 14152.77212 | 14152.77243 |
| goal A, Lagrangian | identical sequence | 7.885938976e-5 | 7.885949090e-5 | 7.885946033e-5 | 7.885943981e-5 |
| D, Eulerian | identical sequence | 45437.56567 | 45437.55357 | 45437.55340 | 45437.55553 |
| goal D, Eulerian | same set, steps 10 / 11 swapped | 14173.66602 | 14172.83191 | 14172.83110 | 14172.83275 |
| goal A, Eulerian | identical sequence | 7.958018978e-5 | 7.958027713e-5 | 7.958027027e-5 | 7.958035290e-5 |

The fp32 and fp64 Schur runs pick the same sequence in all six cases. Where the naive goal D order
differs, the fp64 evaluator sides with the Schur pick: Lagrangian step 8, `f_goal` 8297.5701 (Schur, sensor
224) against 8297.5162 (naive, sensor 377); Eulerian step 10, 10036.0131 (114) against 10035.2633 (377).
The naive goal D values are off by 4-6e-5 because `select_sensors.py` forms `H^T K^-1 H` in fp32; the
Schur values agree with the evaluator to 3e-7 or better.

**Reference C, pressure only** (`--velocity none` against the existing `select_sensors.py` designs,
Lagrangian 256 s): the first 20 picks are identical for D, goal D and goal A. Values at 20 sensors
(`select_sensors` / `--velocity none` / fp64 evaluator): D 44290.5984 / 44290.5840 / 44290.5856; goal D
9605.7109 / 9605.6424 / 9605.6234; goal A 4.370491e-5 / 4.370476e-5 / 4.370477e-5.

**Standard A on the real operators** (`M = G G^*` files, `a2`, `Gamma2`): Eulerian 420 s, budget 8, fp64
run against a dense fp64 brute force that assembles the (paired) `K` and `M` of the design directly
(`velsel_test/ref_stdA.py`): pressure only 131.06025897608 (131.06025897608), paired 218.13291355891
(218.13291355891); a brute-force *greedy* over all 600 candidates reproduces the first picks and values
(pressure only 410, 403; paired 358, 443, 432). The derived files agree in the same way (budget 8, fp64
run / dense brute force): Lagrangian 256 s paired 130.519881910 / 130.519881910, pressure only
80.1500781152 / 80.1500781152; Eulerian 256 s paired 130.538683867 / 130.538683867; Lagrangian 420 s
paired 218.103776316 / 218.103776316. At 8 sensors the single-precision runs pick the same sequences and
agree with these values to 1e-7.

**At scale, single precision** (Lagrangian 256 s, paired, budget 175, against `eval_design.py --paired`
on the selected design): D 426568.398 (fp64 426568.272, 3e-7); goal D 24303.6065 (24303.5630, 2e-6);
goal A 1.0468181e-4 (1.0468113e-4, 6e-6). For comparison the existing pressure-only `select_sensors.py`
designs at 175 sensors are off by 8e-6 (D) and 6e-4 (goal D) at 256 s.

**fp32 against fp64 at 100 sensors, 420 s** (same 100-sensor prefix, next two picks): identical picks in
every case; relative error of the fp32 gains:

| | Lagrangian | Eulerian |
|---|---|---|
| paired D | 2e-7 | 5e-7 |
| paired goal D | 3e-5 | 6e-6 |
| paired standard A | 6e-5 | 1e-4 |
| pressure-only standard A | 1e-3 (state value off by 0.5 %) | **1-4 %** (state value off by 1 %) |

The last row is the ill-conditioning of `tr(K^-1 M)` without the velocity conditioning (Eulerian `K`:
condition number ~1e8; `M`: dynamic range ~1e11) in the fp32 triangular solves; `oed_run.py` therefore
runs standard A in double precision (`precision_standard_a: double`), which costs ~15 % time and twice
the GPU memory.

## Cost (16 A100 GPUs = 4 nodes, single precision, final code)

Per greedy step: one fp64-arithmetic factorisation of `Kt` plus `E0` (and `Q`) on every rank, and for
each of the rank's ~38 candidates one triangular solve with `2 nt` right-hand sides (`4 nt` for
standard A). Both grow like `k^2`-`k^2.3`; scoring and the per-step update take about equal time.

| run (paired) | 25 | 50 | 100 | 150 | 175 | total | GPU peak at the end |
|---|---|---|---|---|---|---|---|
| 256 s, D, s/step | 0.4 | 0.6 | 1.9 | 4.3 | 6.0 | 368 s for 175 | 19.3 GB |
| 256 s, goal D | 1.0 | 1.6 | 3.6 | 6.8 | 8.8 | 632 s for 175 | 23.0 GB |
| 256 s, goal A | 0.6 | 1.2 | 3.1 | 6.3 | 8.3 | 547 s for 175 | 21.6 GB |
| 420 s, D | 0.7 | 2.1 | 7.6 | 18.6 | 27 | 259 s for 100; ~26 min for 175 (projected) | 18 GB at 100, 48.8 GB at 175 |
| 420 s, goal D | 1.9 | 3.8 | 11 | 24.5 | 34 | 441 s for 100; ~37 min for 175 (projected) | 22 GB at 100, 53.0 GB at 175 |
| 420 s, standard A (fp64) | | | 29 | | | ~20 min for 100 (projected) | 63 GB at 100 |

(420 s rows beyond 100 sensors are two-step samples restarted from a 50 / 100 / 150 / 173-sensor prefix;
rebuilding the state for 173 sensors takes ~2 min.) So a budget-175 paired run costs 0.4-0.7 node-hours
at 256 s on 40 GB GPUs and 1.8-2.5 node-hours at 420 s, where the last ~25-35 sensors need 80 GB GPUs
(40 GB GPUs hold D up to ~150 and the goal objectives up to ~140 sensors). The naive `2 nt` blocks need
4x the factor memory (86 GB at 175 x 420 for the factor alone) and, for the goal objectives, a solve
with all 8820 QoI columns per candidate: 146 s against 14 s for the first 15 sensors at 256 s.
Standard A keeps four `(k nt)^2` matrices: 100 sensors at 420 s fit an 80 GB GPU in double precision,
175 sensors at 420 s do not fit (91 GB in single precision); `Mt` would have to move to host memory.
