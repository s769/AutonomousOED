# Sensor placement for the time-integrated parameter (seafloor displacement)

Objectives `adisp` (final displacement) and `ahist` (displacement history) of `select_velocity.py`;
the M files are built by `build_m_weighted.py`. Notation and normalisation as in `VELOCITY_SCHUR.md`:
`s = r_sq`, prior `s (I_t (x) Gamma)` (white in time, `Nt = 420` parameter steps), unit noise,
`K = I + s C`, observation window `nt <= Nt`.

## The objectives

The parameter `m(x, tau)` is the seafloor velocity. With

    D^* m = sum_{tau < Nt} m(., tau)                 final displacement  u_T
    (C m)(t'') = sum_{tau <= t''} m(., tau)          displacement history u(t''), t'' < Nt

the posterior covariance `Gamma_post = s Gt - s^2 Gt F^* K^-1 F Gt` (`Gt = I (x) Gamma`) gives, for any
time operator `T` (`T = I`, `D^*`, `C`),

    tr(T Gamma_post T^*) = s tr(T Gt T^*) - s^2 tr(K^-1 M^T),    M^T = F Gt T^* T Gt F^* = V V^T,  V = F Gt T^*.

So every one of them is the code's standard-A form `f(S) = tr(K_S^-1 M_S)` with a different `M`:
`f` is the expected reduction of the posterior trace divided by `s^2`. The temporal weight
`W = T^* T` (on the parameter steps) is

| objective | target | `W[tau, tau']` | prior trace `tr(T Gt T^*)` |
|---|---|---|---|
| `aoptimal` | space-time parameter | `delta` (identity) | `Nt tr Gamma` |
| `adisp` | final displacement | `1` (`1 1^T`) | `Nt tr Gamma` = sum of `disp_prior_4_UQ.h5` |
| `ahist` | displacement history | `Nt - max(tau, tau')` (`C^T C`) | `tr Gamma Nt (Nt + 1) / 2` |

`dvar = 1 - s f / prior trace` (cross_eval_gpu.py) is the expected posterior / prior variance ratio.
`adisp` is exactly the quantity of AutonomousInversion `design_uq.py`: there `V = D^* G~^*` restricted
to the observations and `disp_UQ_1e4.h5 = diag(V^T K~^-1 V)`, so `f_adisp(S) = sum(disp_UQ_1e4.h5)` of
the design's inversion (used as an end-to-end check below). `ahist` uses the plain cumulative sum,
like `D^*`; the owner's `time_integrated_error.py` uses `cumulative_trapezoid(initial=0)`, i.e.
`C_trap = C - (1/2) 1 e_0^T - (1/2) I`, which differs by half of the first and the current step
(O(1/t'') relative per output time); it is not implemented.

## Pressure rows: the M blocks

Pressure sensor `i`, time `t`: `Gt F^* e_(i,t)` is the space-time field `g_i(., t - tau)` for
`tau <= t` (zero after), `g_i(l)` the prior-smoothed adjoint vector at lag `l` (`p2o_prior_4_reindex`;
Lagrangian pressure: `g_i(l) - rho g Gamma e_{x_i}` for every `l >= 0`). With the raw lag Gram
`R_ij[a, b] = <g_i(a), g_j(b)>` and `c_i(t) = sum_{l <= t} g_i(l)`:

    M      [t, t'] = sum_{tau <= min(t, t')} R[t - tau, t' - tau]               (build_gram.py)
    M^disp [t, t'] = sum_{a <= t, b <= t'} R[a, b] = <c_i(t), c_j(t')>
    M^hist [t, t'] = sum_{t'' < Nt} <c_i(t) - c_i(t - t'' - 1), c_j(t') - c_j(t' - t'' - 1)>     (c(<0) = 0)

(`(C Gt F^* e_(i,t))(t'') = c_i(t) - c_i(t - min(t, t'') - 1)`). `V` row `(i, t)` of `adisp` is `c_i(t)`:
the cumulative time sum over lags `<= t` of the prior-solved adjoint vector, as in `design_uq.py`.

**Derivation from M without re-reading the trees** (`build_m_weighted.py`): the rectangle
`[0, t] x [0, t']` of `R` is the disjoint union of the diagonals that end on its last row or last
column, and `M` at the end point of a diagonal is the sum of `R` along it, so

    M^disp[t, t'] = sum_{b <= t'} M[t, b] + sum_{a < t} M[a, t']
    M^hist[t, t'] = Nt Q[t, t'] - sum_{b < t'} Q[t, b] - sum_{a < t} Q[a, t'] + sum_{d=1}^{min(t,t')} Q[t-d, t'-d],   Q = M^disp

(sums of stored entries only; no differencing). Both use indices `<= (t, t')` only, so the 256 s
window is the leading `256 x 256` part of every block (`Nt` stays 420), and the Lagrangian files come
from the Lagrangian `M` = `M_eul - lagrangian_correction(a2, gamma2)` (the correction of
`build_m_inputs.py`), all in fp64 from the fp64 primary `M_eul_nt420_2d.h5`, stored fp32 with
attribute `time_weight` (`ones` / `hist`); `select_velocity.py` refuses an M file whose weight does
not match the objective.

## Velocity rows (paired designs) and the conditioned form

A velocity row `(j, t)` observes `m(x_j, t)`: `Gt F_v^* e_(j,t) = gamma_j (x) e_t` with
`gamma_j = Gamma e_{x_j}` (a column of `Gamma R^*`). Hence `T Gt F_v^* e_(j,t)` is `gamma_j` for
`adisp`, **the same for every t** (as in `design_uq.py`), and in general

    M_pv[(i,t),(j,t')] = (T(a2_ij) W)[t, t'],     M_vv[(i,t),(j,t')] = Gamma2_ij W[t, t'],

`a2[i, j, l] = <g_i(l), gamma_j>`, `Gamma2 = <gamma_i, gamma_j>`, `T(x)` the lower Toeplitz block of a lag
vector (Lagrangian: `a2 - rho g Gamma2`, as for standard A). Standard A is `W = I`. Everything in the
Schur (velocity-conditioned) form of `VELOCITY_SCHUR.md` that involves M is bilinear in pairs of lag
vectors through `P(x, y) = T(x) T(y)^T`, `T(y)` and `Gamma2 (x) I`; for a general `W` it becomes

    P(x, y) -> P_W(x, y) = T(x) W T(y)^T,   T(y) -> T(y) W,   g I -> g W,   nt tr(G2) -> tr(W) tr(G2)

with the same coefficients (`u`, `u2`, `w2`, `y_c`, `z_c`, `G2`): the conditioned matrix is
`M^S = M^W + sum_m (P_W(u_m, w2_m) + P_W(w2_m, u_m))`, its update on appending `c` is
`M^{S+c} = M^S + uh W zh^T + zh W uh^T`, the candidate blocks are `Mc = [M^S_{S,c}, T(y_c[S]) W]`,
`M0 = [[M^S_cc, T(y_c[c]) W], [., g_cc W]]`, and the objective is
`tr(A_S^-1 Gamma2_SS) tr(W) + tr(Kt^-1 Mt)`. The velocity-only term is unchanged for `adisp`
(`tr(1 1^T) = nt = tr I`). All of these are O(nt^2) per pair (`TimeWeight` in `select_velocity.py`):

    W = 1 1^T:   P_W(x, y) = cx cy^T,  T(y) W = cy 1^T                          (cx = cumsum x)
    W = C^T C:   P_W(x, y) = Nt cx cy^T - cx Ey^T - Ex cy^T + P(cx, cy) shifted by (1, 1),  Ex[t] = sum_{b<t} cx[b]
                 (T(y) W)[t, t'] = (Nt - t') cy[t] - sum_{b <= t - 1 - t'} cy[b]

The 256 s window restricts `W` to `tau, tau' < nt`; the pressure-only `M^W` file is the windowed one.

**Velocity noise ratio** `alpha = sigma_v^2 / sigma_p^2` (project convention 0.0154): the problem is
whitened as for every objective (`Problem.set_velocity_tensors`: `a2 * alpha^-1/2`,
`Gamma2 * 1/alpha`); the pressure-only `M^W` files need no change because the whitening only touches
velocity rows. Tested against brute force with noise `blockdiag(I, alpha I)`.

## Validation

* `tests/test_disp_goal.py` (dense fp64 brute force on the synthetic causal problem of
  `test_select_velocity.py`; full and truncated window, Eulerian and Lagrangian, pressure only and
  paired): objective of arbitrary sets and candidate scores to 1e-9, `s^2 f` equal to the reduction of
  `tr(T Gamma_post T^*)` computed from the dense posterior covariance, greedy sequence and values equal
  to a brute-force greedy, restart, `kt_host`, fp32, velocity noise ratio, the `TimeWeight` algebra
  against explicit Toeplitz products, the M derivation (Eulerian full-window M + Lagrangian
  correction -> `M^disp`, `M^hist` of each window and pressure type) against the dense operators, and
  the command line including the `time_weight` attribute check.
* On the Cascadia operators (2026-12-01): `f_adisp` of the 32 knob-study designs and the ad hoc 175
  set from the GPU evaluator (`cross_eval_gpu.py`, fp32 `M_disp_*` files) against `sum(disp_UQ_1e4.h5)`
  of their AutonomousInversion UQ runs (explicit `K~^-1` of the design, `V` built from the adjoint
  trees: an independent route) and, at k = 25, 50, 100, against `disp_UQ_by_count_1e4.h5`: agreement to
  5e-6 relative or better for all 20 pressure-only cases (both pressure types and windows) and to 7e-6
  for the 12 paired cases (velocity noise ratio 1, the ratio of those UQ runs), i.e. the velocity-
  conditioned `W = 1 1^T` path is checked on the real operators too; the four paired `adisp` designs
  selected at velocity noise ratio 0.0154 agree with the UQ of their own inversions (whitened `K_aug`,
  `run_design_inversion.sh` with `VEL_NOISE_RATIO=0.0154`) to 4e-6.  The written `M_disp` / `M_hist`
  blocks equal an fp64 recomputation from `M_eul_nt420_2d.h5` (+ Lagrangian correction) to fp32
  rounding (6e-8) on sampled row strips.
