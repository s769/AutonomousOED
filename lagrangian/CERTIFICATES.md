# A posteriori optimality certificates for greedy designs

Code: `certificates.py` (bounds, QoI oracle), `select_velocity.GreedyState.score` with `want_grad`
(relaxation gradient of a candidate), drivers `lagrangian/certify_designs.py` (gains and gradients
along the prefixes of a design) and `lagrangian/certify_oracle.py` (QoI-sufficient bounds of one setup).
Tests: `tests/test_certificates.py` (dense fp64 brute force, optimum by enumeration).

Everything below is a statement about exact arithmetic.  The production numbers are computed with the
fp32-stored factors of `select_velocity.py` (fp64 small matrices); they are floating-point estimates of
the bounds, not interval enclosures.

## 1. Setting

Parameter `m ~ N(0, s Gamma)` (space-time, white in time), sensor `i` observes
`y_i = F_i m + e_i`, `e_i ~ N(0, I)` independent across sensors, where `F_i` stacks the pressure rows of
sensor `i` (Eulerian or Lagrangian pressure, observation window `nt`) and, with velocity, its velocity rows
`v_i(t) = m(x_i, t)`.  QoI `q = P m`.  Per unit `s`: `C = F Gamma F^T`, `B = F Gamma P^T`,
`Gq = P Gamma P^T`, `M = F Gamma^2 F^T`.  For a design `S` (`K_S = I + s C_SS`):

| objective | value `f(S)` | in parameter space (`H_S = Gamma^-1 + s F_S^T F_S`) |
|---|---|---|
| `doptimal` | `log det K_S` | `log det(Gamma H_S)` = 2 I(m; y_S) |
| `qoi` (goal D) | `log det Gq - log det(Gq - s B_S^T K_S^-1 B_S)` | `log det Gq - log det(P H_S^-1 P^T)` = 2 I(q; y_S) |
| `aqoi` (goal A) | `tr(B_S^T K_S^-1 B_S)` | `[tr Gq - tr(P H_S^-1 P^T)] / s` |
| `aoptimal` (std A) | `tr(K_S^-1 M_SS)` | `[tr Gamma - tr H_S^-1] / s` |

(The last two columns follow from Woodbury: `H_S^-1 = Gamma - s Gamma F_S^T K_S^-1 F_S Gamma`.)
With a velocity channel the identities hold with `F_i` = [pressure rows; velocity rows]; the
conditioned/Schur formulation of `VELOCITY_SCHUR.md` is an exact rewriting, not a different model.
A velocity noise ratio `alpha != 1` is a row scaling of `F_i` (whitening) and changes nothing below.

**Relaxation.**  Sensor weights `w in [0, 1]^n` scale the noise precision of every row of sensor `i`:
`H(w) = Gamma^-1 + s sum_i w_i F_i^T F_i` (affine in `w`), and `f(w)` is the expression above with
`H(w)`; `f(1_S) = f(S)`.  `P_k = {w : 0 <= w <= 1, sum w <= k}` contains every design of size `<= k`,
so `OPT_k := max_{|S| <= k} f(S) <= max_{w in P_k} f(w)`.

## 2. Facts used

**(F1) All four `f(w)` are concave and nondecreasing on `w >= 0`.**
`H(w)` is affine and nondecreasing (Loewner order) in `w`.
* D: `log det` is concave and monotone on PD matrices.
* std A, goal A: `H -> H^-1` is operator convex and operator decreasing, so `tr H^-1` and
  `tr(P H^-1 P^T)` are convex and nonincreasing in `H`; the objectives are constants minus these.
* goal D (the D_A criterion): choose any invertible `T` whose first rows are `P` (`T = [P; N]`) and
  write `H' = T^-T H T^-1` (affine in `H`); then `P H^-1 P^T = ((H')^-1)_{11} = (H'/H'_{22})^-1`, so
  `-log det(P H^-1 P^T) = log det(H'_{11} - H'_{12} H'_{22}^-1 H'_{21})`.  The Schur complement is
  operator concave in `H'` (because `(X, Y) -> X^T Y^-1 X` is jointly operator convex) and operator
  monotone, and `log det` is concave and monotone, so the composition is concave and nondecreasing.
  (Equivalently: Pukelsheim, *Optimal Design of Experiments*, Thm. 3.13, concavity of the information
  matrix mapping `C_P(H)`, composed with the concave, isotonic `log det`.)

**(F2) Gradients** (`Gamma_post = H^-1`), for every candidate `i`, at any `w`:

    D        d f / d w_i = s tr(F_i Gamma_post F_i^T)                       = s tr C^post_ii
    goal D   d f / d w_i = s tr[(P Gamma_post P^T)^-1 X_i^T X_i],            X_i = F_i Gamma_post P^T
    goal A   d f / d w_i = ||F_i Gamma_post P^T||_F^2
    std A    d f / d w_i = ||F_i Gamma_post||_F^2

In data space at `w = 1_S`, for `i` outside `S` these are the derivatives of the candidate score at zero
weight: with the Schur complement `Kc = I + s C^post_ii` and the conditioned cross term
`H' = s X_i` that `score()` forms anyway, `D: tr Kc - dim`, `goal A: ||H'||^2 / s^2`,
`goal D: tr(H' Gq_post^-1 H'^T) / s`, `std A: tr Rc`.  With velocity the candidate's velocity rows are
innovations scaled by `1 / lam_cc`, i.e. `Kc = T (I + s C^post) T` with `T = diag(I, I / lam_cc)`; the
gradient undoes `T` (`t2` in `score`).  For `i` in `S` (pressure only):
`D: tr(I - K^-1)_ii`, `goal A: ||(K^-1 B_S)_i||^2`, `goal D: s tr(Gq_post^-1 (K^-1 B_S)_i^T (K^-1 B_S)_i)`,
`std A: tr(K^-1 M K^-1)_ii` (`certificates.selected_gradients`).  All gradients are `>= 0` (F1).
Tested against finite differences of the dense weighted objective, with and without velocity, Eulerian and
Lagrangian, truncated window.

**(F3) Concavity along a coordinate:** `Delta_i(S) = f(S + i) - f(S) <= d f / d w_i (1_S)`, for every
objective (used as a valid replacement when a candidate's Schur block fails to factor in fp32).

## 3. Standard D: submodular bound (rigorous)

`f_D(S) = log det(I + s sum_{i in S} A_i)` with `A_i = Gamma^{1/2} F_i^T F_i Gamma^{1/2} >= 0`
(= 2 I(m; y_S)) is **monotone submodular**: the gain of `i` at `S` is
`log det(I + s A_i^{1/2} (I + s A_S)^-1 A_i^{1/2})`, which decreases as `S` grows because
`(I + s A_S)^-1` does.  Equivalently, mutual information `I(m; y_S)` is submodular whenever the `y_i` are
conditionally independent given `m` (Krause & Guestrin 2005).  The only assumption is that the noise is
independent **between sensors**; within a sensor any correlation is allowed.  A sensor with a velocity
channel is one ground-set element whose block `F_i` has pressure and velocity rows; its two channels may
be correlated in the prior and in `F` and that changes nothing: `A_i` is still a PSD summand.  Lagrangian
pressure and a shorter window only change `F_i`.  (What would break it: noise correlated between
different sensors, or selecting pressure and velocity channels of a sensor as separate elements is still
fine, since each channel is then its own PSD summand.)

For monotone submodular `f` and any set `S` (Nemhauser, Wolsey & Fisher 1978; Minoux 1978):

    OPT_k <= U(S) := f(S) + sum of the k largest Delta_i(S), i not in S

(`f(O) <= f(S + O) <= f(S) + sum_{o in O \ S} Delta_o(S)`).  Any `S` gives a valid bound (also with
`|S| > k`, which `certify_oracle.py --greedy-max` uses), so
`U_best = min` over the checkpoints, and the certified ratio is `f(S_greedy) / U_best`.  Note the sum is
over `k`, not `k - |S|`.  Failed candidates may not be dropped (that can make `U` too small): they get
their singleton gain (diminishing returns) or, for any objective, their gradient (F3).

## 4. Non-submodular objectives: what is and is not proven

The goal D, goal A and standard A objectives are **not** submodular in general (they are D_A and A
criteria; diminishing returns fails through "explaining away": sensor `j` can make sensor `i` more useful
by removing a nuisance component that masks `i`'s information about the target).  The test suite exhibits
violations on the synthetic problem; `certify_designs.py` counts them on the real trajectories.  The
quantity `f(S) + top-k Delta(S)` (`U_marg`, what `scripts/certify_qoi_optimality.py` reports) is therefore
**not** a proven bound for them; it is reported as a heuristic only.  Rigorous bounds:

**(B1) Concave relaxation / Frank-Wolfe gap.**  By (F1), for any `w in P_k`,

    OPT_k <= max_{P_k} f <= f(w) + max_{w' in P_k} grad f(w) . (w' - w)
                         =  f(w) + (sum of the k largest grad entries) - grad f(w) . w.

At `w = 1_S` this needs the gradients of all candidates (`FW_full`); dropping the selected sensors'
gradients (they are `>= 0`) gives the weaker `FW_unsel = f(S) + top-k unselected gradients`, which is what
is available for the velocity setups.  The bound is tight only near the maximiser of the relaxation, and
`max_{P_k} f` itself can exceed `OPT_k` (fractional designs spread the budget over more sensors).  At an
integer point the gradient of a candidate exceeds its gain by roughly the factor
`s lambda(C^post) / log(1 + s lambda(C^post))` (D) or `1 + s lambda(C^post)` (A): at `s = 1e4` expect it to
be loose.  The relaxation also gives `OPT_k <= f(all sensors)` (monotone) and, at `w = 1_V`,
`OPT_k <= f(V) - sum of all but the k largest gradients at 1_V`, which is never weaker.

**(B2) Prior saturation (goal A).**  `f_goalA(S) <= tr(Gq) / s` (no more than all QoI variance can be
removed).  Same for standard A with `tr(Gamma) / s`, which needs the trace of the space-time prior.

**(B3) QoI-sufficient oracle (goal D and goal A).**  Write `m = Gamma P^T Gq^-1 q + m_perp`; `m_perp` is
independent of `q`.  Revealing `m_perp` to the experimenter can only help:
`I(q; y_S) <= I(q; y_S, m_perp)` and `Cov(q | y_S, m_perp) <= Cov(q | y_S)`.  Given `m_perp`, sensor `i`
observes `B_i Gq^-1 q + e_i` (its rows of `F Gamma P^T Gq^-1 q`), so with `Gq = Lq Lq^T`,
`Z_i = B_i Lq^-T` and `H_S = I + s sum_{i in S} Z_i^T Z_i` (nqt x nqt):

    goal D(S) <= g_D(S) = log det H_S                      (monotone submodular: section 3 applies)
    goal A(S) <= g_A(S) = [tr Gq - tr(Lq H_S^-1 Lq^T)] / s  (concave relaxation: (B1) applies)

so `OPT_goalD <= min_S [g_D(S) + top-k Delta g_D(S)]` and `OPT_goalA <= FW bound of g_A`.  With velocity,
`B_i` gets the velocity rows `cov(v_i(t'), q(t'')) = aq[q, i, t'' - t']`.  Everything lives in the
`nqt`-dimensional QoI space (8820), so the greedy on `g_D` and a Frank-Wolfe solve of the `g_A`
relaxation (exact line search, best gap over the iterates) are cheap.  How tight it is depends on how
much of the difficulty is the nuisance `m_perp`; nothing guarantees tightness.

**(B4) Data processing (goal D).**  `I(q; y_S) <= I(m; y_S)`, i.e. `goal D(S) <= D(S)`, so the D bound
`U_best` of the same setup bounds the goal D optimum.  Valid, usually very loose (the parameter carries far
more information than the QoI).

**(B5) Submodularity ratio.**  With a lower bound `gamma` on the submodularity ratio
(Das & Kempe 2011), `OPT_k <= f(S) + (1 / gamma) top-k Delta(S)`.  The spectral lower bounds available for
Bayesian A-optimality (Bian, Buhmann, Krause & Tschiatschek 2017; stated there for unweighted A-optimality
with rank-one observations, prior `beta^2 I`) are of order `1 / (x (1 + x))` with
`x >= s max_i lambda_max(C_ii)`.  `certify_oracle.py` records `s max_i lambda_max(C_ii)` for each setup;
when `x >~ 1e3` this route is vacuous (and dominated by B1: any valid `gamma` must satisfy
`gamma <= min_i Delta_i / grad_i`-type ratios that B1 uses directly), so it is not pursued further.

## 4b. Can the relaxation improve a certificate at all?

The relaxation bound can never go below `max_{P_k} f`.  Any feasible fractional point gives a lower bound
on that maximum, so if `f(w) >` (best rigorous bound already known) for some `w in P_k`, no Frank-Wolfe /
ascent effort can improve the certificate of that (objective, setup), and the question is settled without
solving the relaxation.  Cheap feasible points: equal weights `w = (k/m) 1_T` on a support `T`, `|T| = m >= k`.
Scaling every sensor's noise precision by `t = k/m` is the same as scaling the prior by `t`, so

    D, goal D:            f(t 1_T) = f_{t s}(T)
    goal A, standard A:   f(t 1_T) = t f_{t s}(T)

(the objective of `T` evaluated by the ordinary code at `r_sq = t s`; `lagrangian/certify_relax_lower.py`,
test `test_equal_weight_point_is_rescaled_objective`).  Conversely `max_{P_k} f <= f(V)` (monotone in
`w`), so the relaxation can improve on the saturation bound `f(V)` by at most `f(V) - max_m f(t 1_{T_m})`.

## 4c. Further bounds

* **U(S) off the greedy path (D).**  Section 3 holds for every `S`, including prefixes of other designs,
  arbitrary sets and sets larger than `k`; `lagrangian/certify_udescent.py` searches for small `U(S)` by
  local moves (add / drop one sensor).
* **Saturation.**  `OPT_k <= f(V)` for every monotone objective (`V` = all candidates).  For standard A
  with a velocity channel at every sensor, `f(V)` is evaluated by `lagrangian/stda_vel_full600.py` in the
  Schur form of `VELOCITY_SCHUR.md` (`nt tr(G2) + tr(Kt^-1 Mt)`; explicit `Kt^-1` from AutInv
  `form_K_inv_mp` of `make_schur_k.py`'s `K_schur.h5`).  Both `Kt` and `Mt` depend on the velocity noise
  ratio: pass the same `--vel-noise-ratio` as the designs were certified with, and a `K_schur.h5` built
  with that ratio (its attributes are checked).
* **Curvature (a priori, D).**  Total curvature `c = 1 - min_i [f(V) - f(V \ i)] / f({i})`; greedy satisfies
  `f(S_greedy) >= (1 - e^{-c}) / c * OPT_k` (Conforti & Cornuejols 1984).  For D,
  `f(V) - f(V \ i) = -log det (K_V^{-1})_ii` (Schur complement), so `c` needs only the diagonal sensor
  blocks of `K_V^{-1}` and `f({i}) = log det K_ii`.  It is an a priori guarantee, usually weaker than the
  a posteriori `U(S)`.

## 5. What is not proven

* Floating point: all production numbers are fp32-factor computations; no interval arithmetic.
* `U_marg` for goal D / goal A / standard A is a heuristic (section 4).
* The Frank-Wolfe and oracle bounds are upper bounds on relaxations; their gap to the true optimum is
  unknown, so a low certified ratio does not mean the design is poor.
* Model assumptions of section 1 (Gaussian linear model, white noise independent across sensors, the
  stored covariances are the model).  The certificates bound the optimum of the model objective, nothing
  about the inversions.

## References

* G. L. Nemhauser, L. A. Wolsey, M. L. Fisher, An analysis of approximations for maximizing submodular set
  functions I, Math. Programming 14 (1978).  (Also: M. Minoux, Accelerated greedy algorithms, 1978.)
* A. Krause, C. Guestrin, Near-optimal nonmyopic value of information in graphical models, UAI 2005.
* A. Krause, D. Golovin, Submodular function maximization, in *Tractability* (2014).
* A. Das, D. Kempe, Submodular meets spectral, ICML 2011.
* A. A. Bian, J. M. Buhmann, A. Krause, S. Tschiatschek, Guarantees for greedy maximization of
  non-submodular functions with applications, ICML 2017.
* F. Pukelsheim, *Optimal Design of Experiments*, Wiley 1993 (SIAM Classics 2006), Ch. 3.
* M. Jaggi, Revisiting Frank-Wolfe, ICML 2013 (duality-gap certificate).
* M. Conforti, G. Cornuejols, Submodular set functions, matroids and the greedy algorithm: tight
  worst-case bounds, Discrete Appl. Math. 7 (1984).
