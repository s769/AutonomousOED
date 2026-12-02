# Mixed pressure / velocity observation designs

Code for designs in which pressure and seafloor-velocity channels are chosen separately, on a fixed
base network of sensor sites:

* **A**: every base sensor measures pressure; velocity at a subset of `n_v` base sensors.
* **B** (the flip): every base sensor measures velocity; pressure at a subset of `n_p` base sensors.

The subset is chosen greedily within the base (conditioned on the data already in the design), or
by simple orders (the base design's greedy order, geographic farthest-point, random).

## Method

Channels are blocks of `nt` rows: pressure at candidate `i` (id `i`), velocity at candidate `j`
(id `600 + j`). For a selection sequence `S`, `K_S = I + s C_SS` (prior scale `s`, noise-free
covariances `C`, sensor-major rows), `B_S` the covariance with the QoI, `Gq` the prior QoI
covariance.

`block_greedy.py` keeps a block-pivoted Cholesky of `K` against a fixed column set `V` (the forced
channels plus the candidates), distributed by columns over MPI ranks:

    W = L_S^-1 K_{S,V},   Dres_c = K_cc - W_c^T W_c,   Rres_c = B_c - W_c^T L_S^-1 B_S,
    dres_c = d_c - W_c^T L_S^-1 d_S,   Gpost = Gq - s (L_S^-1 B_S)^T (L_S^-1 B_S).

Appending a channel `c` needs one block row of `K` (pressure-pressure from the AutInv flat K,
pressure-velocity from the lag tensor `a`, velocity-velocity `(I + s Gamma_red) (x) I`) and one GEMM;
candidate gains are `log det Dres_c` (D), `|chol(Dres_c)^-1 Rres_c|_F^2` (goal A) and
`-log det(I - s J Gpost^-1 J^T)` (goal D). The QoI MAP `s B_S^T K_S^-1 d_S` is accumulated along
the sequence, and `K_S^-1 d_S` for any prefix is a distributed block back substitution
(`L_S^T = W[:, S]`). Everything is fp64. Because the recursion is exact for any order, the
conditioned problems are just orderings: force the base pressure channels, then pick velocity
(A), or force the velocity channels, then pick pressure (B).

`velocity_cond.py` eliminates a fixed velocity set exactly (velocity data are pointwise
observations of the parameter, white in time under the prior; `lagrangian/VELOCITY_SCHUR.md`), so
"velocity at all 600 sites + a pressure subset" is a pressure-sized problem: conditioned `C`, `B`,
`Gq` and data, plus the velocity-only values as offsets.

`param_error.py` evaluates the parameter MAP `m = s Gamma G^* K^-1 d` of many designs in one pass
over the prior-smoothed adjoint tree (`p2o_prior_4_reindex`): pressure rows by a lag correlation
with the tree vectors (FFT, batched per frequency), the Lagrangian correction and velocity rows
through `Gamma R^*` columns. It reports the time-integrated error (cumulative trapezoid in time, l2
over all steps and nodes, as AutonomousInversion `time_integrated_error.py`) and the space-time error.

Velocity noise: `--vel-noise-ratio alpha` (run_study.py, eval_sets.py; `CascadiaOps(vel_noise_ratio=)`)
sets the noise covariance to blockdiag(I, alpha I): velocity data, pressure-velocity and QoI-velocity
covariances are scaled by alpha^-1/2 and the velocity-velocity covariance by 1/alpha (whitened rows),
the noisy velocity data come from the file matching alpha (`velocity_noisy_path`), and
`param_error.py` scales the velocity rows of `G^* y` by alpha^-1/2 (`vel_noise_ratio` in the branch
JSON). alpha = 1 (default) leaves every tensor untouched.

## Files

| file | purpose |
|---|---|
| `block_greedy.py` | state, append, scores, greedy/forced sequences, snapshot/restore, prefix solves |
| `channel_ops.py` | operator providers: dense (tests), structured blocks, Cascadia flat files |
| `velocity_cond.py` | provider conditioned exactly on a fixed velocity set |
| `velocity_all600.py` | velocity at all 600 sites, no pressure (spatial closed forms) |
| `make_specs.py` | the study's groups and branches per setup |
| `run_study.py` | MPI driver: groups, branches, per-branch JSON / npz outputs |
| `param_error.py` | time-integrated and space-time parameter errors of many designs |
| `collect.py` | results table, design files, plot-ready curves |
| `eval_sets.py` | many fixed designs per job (rank groups, shards, restartable): values, realised QoI errors split at the end of the window, `K^-1 d` for `param_error.py` |
| `sweep_specs.py`, `sweep_collect.py` | the four sweep studies (observation window, error vs number of sensors, random designs, sensor loss): design lists, index files, tables |

Tests: `tests/test_block_greedy.py` (dense fp64 brute force on the synthetic problem of
`tests/test_select_velocity.py`: block rows, values and QoI MAP of arbitrary mixed sequences,
`K^-1 d` of prefixes, greedy picks for every objective with joint, conditioned and velocity-first
candidate sets, snapshot/restore, the velocity-conditioned provider, spatial velocity-only formulas);
`tests/test_sweeps.py` (fixed-design evaluator, window split, velocity noise ratio against dense brute
force, alpha = 1 bit-identity, coalesced / cached flat-file reads, design lists and seeds).
