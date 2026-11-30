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

Memory: `Kt` and `Lt` (`(k nt)^2` each), `E0` (`k nt x nq`) for goal objectives, `Mt` for standard A,
and the tensors `u` (`600 x k x nt`), `wq` (`k x nq x 420`). Nothing of size `(2 k nt)^2`.

### Standard A for a candidate

With `Q = Lt^-1 Mt Lt^-T` (recomputed when `Lt` is refactored) and `tr(Kt^-1 Mt) = tr(Q)`:

    M_hat = conditioned-on-S matrix M^S restricted to S + c        (bordered, like Khat)
    M_new = M_hat + uh z^T + z uh^T,    z = rows S + c of T(z_c),
            z_c[i] = -sqrt(s) u2_c[i] + (s g_cc / 2) u_c[i] + s sum_m g_mc u[i, m]
    (g_mc, g_cc: the new column of G2 = Lam^-1 Gamma2 Lam^-T;  u2_c = (a2[., c, .] - sum_m lam_m u2[., m, .]) / lam_cc)
    tr(K_new^-1 M_new) = tr(Qhat) + 2 tr(V^T Zt) + tr( (I/s - V^T V)^-1 V^T (Qhat + Zt V^T + V Zt^T) V ),   Zt = Lhat^-1 z
    tr(Qhat) = tr(Q) + tr(Lc^-1 R_c Lc^-T),   R_c = M^S_cc - Y^T Pc - Pc^T Y + Y^T Q Y,   Pc = Lt^-1 M^S_{S,c}

Without velocity this reduces to `gain(c) = tr(Lc^-1 R_c Lc^-T)`. The fp64 brute-force test in
`tests/test_select_velocity.py` is the arbiter for these formulas.

## Where M comes from

`M = G G^*` has the same lag structure as `K = F G^*`:
`M[(i,t),(j,t')] = sum_{tau <= min(t,t')} <g_i(t - tau), g_j(t' - tau)>`, the diagonal cumulative sum of
the lag Gram matrix of the two prior-smoothed adjoint vectors. `build_gram.py` computes it from the
`p2o_prior_4_reindex` tree (one GEMM per sensor pair) instead of 252,000 matvec pairs, and is checked
by reproducing `K` from the `p2o` and `p2o_prior` trees.
