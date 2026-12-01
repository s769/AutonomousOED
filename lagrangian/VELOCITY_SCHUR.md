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

## Velocity noise level (`--vel_noise_ratio`)

`K = I + s C` puts the same noise variance on pressure and velocity rows (both in solver units:
pressure in units of `p0 = 1 GPa`, velocity in km/s; `prior_scale = r^2 = alpha_prior^2 / gamma^2`
absorbs the common noise variance `gamma^2`). For a velocity noise variance `alpha` times the
pressure noise variance,

    K = blockdiag(I_p, alpha I_v) + s C = W^-1 (I + s W C W) W^-1,     W = blockdiag(I_p, alpha^-1/2 I_v),

so the problem is the standard one after whitening the velocity rows: velocity data `* alpha^-1/2`,
pressure-velocity and QoI-velocity covariances (`a`, `aq`, and `a2` for standard A) `* alpha^-1/2`,
velocity-velocity covariances (`Gamma_red`, `Gamma2`) `* 1/alpha`. `Problem.set_velocity_tensors(...,
noise_ratio=alpha)` does exactly this once at load (after the Lagrangian correction, which is a
pressure-side change), so nothing else in the selection changes and nothing is stored twice. The
objectives are those of the whitened problem: D is the expected information gain (log det of the
whitened Hessian, i.e. `log det K - n_v nt log alpha`), the goal A and standard A values are the
expected reductions of the QoI / parameter variance and keep their meaning across `alpha`
(tests: `test_velocity_noise_ratio_*`, dense brute force with `blockdiag(I, alpha I)`; `alpha -> inf`
reproduces the pressure-only values). Entry points: `select_velocity.py --vel_noise_ratio`,
`oed_run.py` key `velocity.noise_ratio`, `lagrangian/cross_eval_gpu.py --vel-noise-ratio`,
`lagrangian/eval_design.py --vel-noise-ratio`; the inversions use
`AutonomousInversion/src/util/make_sparse_aug_inputs.py --vel-noise-ratio` (same whitening of `K_aug`,
`Gamma R^*` and the velocity data).

For the Cascadia data the noise actually added (1 % relative l2 error per block, `add_noise.py`) is
`sigma_p = 2.78e-6` (pressure, 600 x 420 entries) and `sigma_v = 3.45e-7` (velocity), i.e.
`alpha = sigma_v^2 / sigma_p^2 = 0.0154`; runs with `alpha = 1` (the default, and every design and
inversion made before 2026-12-01) give the velocity data 1/65 of the weight that noise level implies.
Matching the prior-predictive signal-to-noise ratio of the two blocks instead (mean diagonal of
`Gamma_red` over that of the pressure `C`) gives `alpha = 7.59e-3 / 3.43 = 2.2e-3`.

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

Memory: `Kt` and `Lt` (one triangle each, see "Memory layout" below); `Bt` and `E0` (`k nt x nq` each)
and, for goal D, `Gt` and the factor of `Gq_post(S)` (`nq x nq`, fp64) for the goal objectives; `Mt`
(one triangle) for standard A; and the tensors `u`, `u2` (`600 x k x nt`), `wq` (`k x nq x 420`).
Nothing of size `(2 k nt)^2`.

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
problem of `tests/test_select_velocity.py`; they are correct as written. The code does **not** use
`Q`: see the residual-Gram form in the next section, which needs neither `Q` nor its `2 n^3`
recomputation per step and is far better behaved in single precision.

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

    Mc = [ M^S_{S,c} , T(y_c[S]) ]   (k nt x 2 nt)        M0 = [[ M^S_cc , T(y_c[c]) ], [ . , g_cc I ]]
    X  = Lt^-T F = Kt^-1 R                                Z  = [ -X ; I ]
    Rc = Z^T M_hat Z = M0 - X^T Mc - Mc^T X + X^T Mt X    gain = tr(Kc^-1 Rc)      (velocity term included)

`Rc` is the Gram matrix (in the `G G^*` inner product) of the new rows minus their `K`-regression on the
rows of `S`; `M_hat = [[Mt, Mc], [Mc^T, M0]]`. It equals `M0 - F^T N - N^T F + F^T Q F` with
`N = Lt^-1 Mc`, `Q = Lt^-1 Mt Lt^-T` (the form used until 2026-11-30), but only `Mt` itself is kept:
per candidate one forward and one backward solve with `2 nt` right-hand sides and one symmetric product
`Mt X`, no `Q`, and nothing of order `n^3` per step besides the factorisation of `Kt`.

The conditioned strips are never stored for the 600 candidates: `sum_m P(x_m, y_m)` is the diagonal
cumulative sum of `X^T Y`, so `C^S_{S,c} = C_{S,c} - diag_cumsum(U~_S u[c])` with `U~_S` the `k nt x k`
matrix of `u[S]`: `O(k^2 nt^2)` per candidate, against `O(k^2 nt^3)` for the triangular solve. Each rank
keeps the raw strips `C[S, c]` (and `M[S, c]`) of its own candidates in host memory and reads one
row block per selected sensor. After a pick: `Kt <- Kt - s uh uh^T` bordered with the new column,
`Bt <- Bt - uh Om`, `Mt <- Mt + uh z^T + z uh^T`, `Gt <- Gt - Om^T Om`, then one Cholesky of `Kt` and
`E0 = Lt^-1 (s Bt)`.

`--velocity none` is the same code with the `nt` rows `[p_c]` only (no `u`, `Lam`, `wq`). `Kt` then
only gains a border when a sensor is added, so `Lt` is bordered in place (`Y = Lt^-1 (s C_{S,c})`,
`Lc Lc^T = I + s C_cc - Y^T Y`, fp64 arithmetic) and `Kt` is never stored.

### Memory layout

`Lt` is lower triangular and `Kt`, `Mt` are symmetric, so each needs one triangle. `PackedStore` is one
`n x (n + 1)` array (`n = budget * nt`, allocated once, never copied when the design grows) in which
entry `(i, j)` of a lower triangle lives in column `j` and entry `(i, j)` of an upper triangle in
column `j + 1`; every kernel (panel triangular solves, the left-looking Cholesky, the symmetric
product, rank updates, borders) reads and writes only the triangle it owns.

| run | GPU arrays of `n^2` entries | contents |
|---|---|---|
| D, goal D, goal A (paired) | 1 | `Lt` (lower), `Kt` (upper) |
| D, goal D, goal A, standard A (no velocity) | 1 | `Lt` (lower), `Mt` (upper, standard A) |
| standard A, paired | 2 | `Lt`, `Kt`; `Mt` |
| standard A, paired, `--kt_host` | 1 | `Lt` (lower), `Mt` (upper); `Kt` in host memory |

`Kt` is walked once per greedy step, in row panels: the rank-`nt` downdate and then the left-looking
factorisation (block column `j` of the factor needs row panel `j` of the upper triangle). With
`--kt_host` it therefore lives in pinned host memory (`HostUpper`); the downdate is queued and applied
to each panel as the factorisation reads it (one host -> GPU -> host pass per step). Before this layout
standard A kept four arrays (`Kt`, `Lt`, `Mt`, `Q`), the other objectives two.

Precision: `u`, `wq`, `Lam`, the conditioned strips and all `2nt x 2nt` / `nq x nq` matrices are fp64; `Kt`,
`Lt`, `Bt`, `E0`, `Mt`, `Q` and the triangular solves are fp32 (`--precision double` makes everything fp64).
Two things turned out to matter in single precision (found on the real operators, not in the tests):

* **Standard A must not go through `Q = Lt^-1 Mt Lt^-T` in single precision.** With the fp64-arithmetic
  factor but fp32 two-sided solves for `Q` and `N`, pressure-only standard A gains were wrong by 1-4 %
  (Eulerian) and 1e-3 (Lagrangian) at 100 sensors, 420 s: `Lt^-1` applied to `Mt` (dynamic range 1e11)
  loses the small part that `tr(K^-1 M)` is made of. In the residual-Gram form `Rc = Z^T M_hat Z` the
  regression coefficients `X = Kt^-1 R` are O(1) and `Mt` enters only through one product; the same
  gains are then right to 5e-5 even in pure fp32 arithmetic and to 1e-5 with the default
  `--stda_arith double`, which does the two solves and `Mt X` in fp64 arithmetic on the fp32-stored
  factor and `Mt` (products of stored entries are exact in fp64; 5-8 % more time per candidate).
* **The factorisation of `Kt` must use double-precision arithmetic.** `Kt = I + s C` has eigenvalues from
  1 (the noise floor) to ~1e5, and cuSOLVER `spotrf` has a backward error of ~3e-7 `|K|`, i.e. a few
  percent of the noise floor: at 14 sensors `E0` was wrong by 2e-3, the goal A value by 5e-4 and single
  goal A gains by up to 2e-3; at 100 sensors (420 s) standard A gains were wrong by 3e-3 (paired) and
  1.6e-2 (pressure only). `cholesky_packed_` builds the factor block column by block column,
  accumulating the products of the stored single-precision columns in double precision: backward error
  3e-8 `|K|` (the rounding of the stored `Kt`), as good as a double factorisation of the stored matrix,
  no extra `n^2` memory, about 2.5x the time of `spotrf` (a small part of a step).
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

The last row is the `Q`-form of standard A (four `n^2` arrays, fp32 two-sided solves) that was in use
when this table was measured. **With the residual-Gram form and the packed fp32 storage** the same test
(same prefixes, next two picks, against the fp64 gains of the old path) gives identical picks and

| standard A, fp32 storage | Lagrangian | Eulerian | GPU peak at 102 x 420 |
|---|---|---|---|
| pressure only, `--stda_arith double` (default) | 2e-8, 2e-8 | 2e-6, 5e-6 | 9.4 GB (fp64 `Q`-form: 60 GB) |
| pressure only, `--stda_arith single` | 9e-6, 3e-6 | 5e-5, 5e-6 | 8.5 GB |
| paired, default | 6e-6, 3e-6 | 1e-5, 2e-6 | 20.5 GB (fp64 `Q`-form: 63 GB) |
| paired, `--kt_host` | 6e-6, 3e-6 | 1e-5, 2e-6 | 13.1 GB |

so `oed_run.py` runs standard A with single-precision storage again (`precision_standard_a: single`).
Full standard A runs in this mode were checked at the end: the final design was rebuilt in double
precision and `tr(K^-1 M)` recomputed from that state (`--precision double --recompute_objective`),
against the sum of the fp32 run's gains:

| full run (Lagrangian) | sum of fp32 gains | fp64 `tr(K^-1 M)` of the design | rel. diff. |
|---|---|---|---|
| 256 s, 175 sensors, pressure only | 362.20325373 | 362.20325373 | < 1e-10 |
| 256 s, 175 sensors, paired | 414.30105371 | 414.30016229 | 2e-6 |
| 420 s, 100 sensors, pressure only | 520.30137086 | 520.30137077 | 2e-10 |
| 420 s, 100 sensors, paired (`--kt_host`) | 633.91535362 | 633.91547886 | 2e-7 |

The D and goal objectives were re-verified on the packed storage: the six budget-15 paired runs and the
three pressure-only 20-pick runs give the same sequences as before and values within 1e-6 of the fp64
evaluator; the paired 175-sensor runs at 256 s select the same 175 sensors (D 426568.422 against
426568.272 fp64, goal D 24303.586 against 24303.563); at 100 sensors, 420 s the next two gains agree
with fp64 to 2e-7 (D) and 2e-5 (goal D), Lagrangian and Eulerian.

## Cost (16 A100 GPUs with 40 GB = 4 nodes, single-precision storage, packed layout)

Per greedy step: one fp64-arithmetic factorisation of `Kt` (paired runs; a border solve without
velocity) plus `E0` for the goal objectives on every rank, and for each of the rank's ~38 candidates
one triangular solve with `2 nt` right-hand sides (standard A: a forward and a backward solve in fp64
arithmetic and one product with `Mt`). Seconds per step at `k` sensors, and GPU peak:

| run | 25 | 50 | 100 | 150 | 175 | total | GPU peak |
|---|---|---|---|---|---|---|---|
| 256 s, paired D | 0.3 | 0.7 | 1.8 | 3.9 | 5.3 | 338 s for 175 | 11.3 GB |
| 256 s, paired goal D | 1.0 | 1.6 | 3.3 | 6.3 | 8.1 | 598 s for 175 | 14.9 GB |
| 256 s, standard A, pressure only | 0.6 | 1.2 | 3.1 | 5.7 | 7.0 | 516 s for 175 | 9.9 GB |
| 256 s, standard A, paired | 0.8 | 1.8 | 5.1 | 10.5 | 13.9 | 903 s for 175 | 20.6 GB |
| 420 s, paired D | | 2.0 | 6.5 | 15.8 | 21.3 | ~20 min for 175 (projected) | 27.2 GB at 175 |
| 420 s, paired goal D | | 3.9 | 9.7 | 21.5 | 27.7 | ~30 min for 175 (projected) | 32.0 GB at 175 |
| 420 s, standard A, pressure only | 1.3 | 3.3 | 10.2 | 21.5 | 27.1 | 402 s for 100; ~31 min for 175 (projected) | 9.0 GB at 100, 25.1 GB at 175 |
| 420 s, standard A, paired | | 5.9 | 20 | 44 | | | 20.5 GB at 102, 40.2 GB at 152 |
| 420 s, standard A, paired, `--kt_host` | 2.0 | 6.0 | 20.4 | 46 | 57.7 | 760 s for 100; ~58 min for 175 (projected) | 12.8 GB at 100, 30.0 GB at 175 |

(256 s rows and the 420 s budget-100 standard A rows are full runs; the other 420 s entries are two-step
samples restarted from a 50 / 100 / 150 / 173-sensor prefix with the store sized for that budget. The
peak hardly changes during a run because the store is allocated for the budget at the start.
Rebuilding the state for a restart at 173 sensors takes 1.5-2 min.)

GPU peak in GB (decimal) is well described by `a n (n+1) 4e-9 + 1 + 6.5e-5 n` with `n = budget * nt` and
`a` = 1 or 2 arrays, plus `7.1e-5 n + 1.5` for the goal objectives (`Bt`, `E0`, `Gq` factors) and 2.5 for
paired standard A; this is the estimate in `oed_run.py`. Largest budget by that model (a 40 GB A100
holds 42.9 GB, an 80 GB one 85.9 GB; 600 candidates; **bold** = run at that size or within 2 sensors):

| objective | 40 GB, 420 s | 40 GB, 256 s | 80 GB, 420 s | 80 GB, 256 s | 196 GB (GB200), 420 s |
|---|---|---|---|---|---|
| paired D; standard A pressure only | ~215 (**175**: 27 / 25 GB) | ~350 (**175**) | ~310 | ~510 | ~490 |
| paired goal D / goal A | ~190 (**175**: 32 GB) | ~315 (**175**) | ~290 | ~480 | ~470 |
| standard A, paired | ~150 (**152**: 40.2 GB) | ~250 (**175**: 20.6 GB) | ~220 | ~365 | ~350 |
| standard A, paired, `--kt_host` | ~210 (**175**: 30.0 GB) | ~345 | ~305 | ~500 | ~485 |

So every objective reaches 175 sensors at 420 s on 40 GB GPUs (paired standard A with `--kt_host`, which
`oed_run.py` switches on by itself), and on 80 GB or 196 GB GPUs also with everything stored in double
precision where wanted (`--precision double` doubles the array term: paired standard A at 175 x 420
is ~100 GB, i.e. GB200 only). Paired standard A at 175 x 420 without `--kt_host` is ~52 GB by the
model (80 GB GPUs); it was run up to 152 sensors only. Beyond the bold entries the numbers are the model, not runs; host memory
(raw `K` / `M` strips of a rank's candidates, `Kt` with `--kt_host`: 22 + 9 GB per rank at 175 x 420)
is not the limit on 256 GB nodes with 4 ranks.

For reference, before the packed layout (two / four arrays): paired D 48.8 GB and goal D 53.0 GB at
175 x 420 (80 GB GPUs for the last ~30 sensors), standard A 63 GB at 100 x 420 in double precision and
no fit at 175. The naive `2 nt` blocks need 4x the factor memory (86 GB at 175 x 420 for the factor
alone) and, for the goal objectives, a solve with all 8820 QoI columns per candidate: 146 s against
14 s for the first 15 sensors at 256 s.
