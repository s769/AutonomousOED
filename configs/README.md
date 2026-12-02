# OED configs

One file per experiment, consumed by `python oed_run.py <config>` (see its docstring).

| key | values | meaning |
|---|---|---|
| `criterion` | `D`, `A` | D-optimal or A-optimal |
| `goal_oriented` | `true`, `false` | QoI-targeted (`qoi` / `aqoi`) or standard parameter-space (`doptimal` / `aoptimal`) |
| `pressure` | `eulerian`, `lagrangian` | pressure observation type |
| `obs_window_steps` | `null`, `N` | `N < 420`: observe N steps and predict the full 420-step QoI window (forward prediction) |
| `velocity.paired` | `true`, `false` | every sensor carries a velocity channel as well as its pressure channel (selection and evaluation) |
| `velocity.paired_method` | `schur`, `blocks` | `schur` (default): `select_velocity.py` on the pressure-only files, with pressure-sized factors (`lagrangian/VELOCITY_SCHUR.md`); `blocks`: candidates are blocks of `2 * nt` rows in `*_VP` files run through `select_sensors.py` (4x the memory; validation reference) |
| `velocity.channels` | `0`, `N`, list | velocity channels (first N of `velocity.order_file`, or explicit positions in the 175 list) |
| `velocity.noise_ratio` | `1.0`, `alpha > 0` | paired (`schur`) runs: velocity noise variance over pressure noise variance in solver units, noise covariance `blockdiag(I, alpha I)` (default 1 = the same level, as before). Implemented by scaling the velocity tensors at load (`lagrangian/VELOCITY_SCHUR.md`, "Velocity noise level"); passed to `select_velocity.py --vel_noise_ratio` and `eval_design.py --vel-noise-ratio`; a ratio != 1 appends `_vnr<alpha>` to the design name. For the Cascadia data with 1 % relative noise per block, `alpha = 0.0154` |
| `paths.designs` | dir | where the design (checkpoint) files go; default `<paths.out>/designs` |
| `velocity.condition_selection` | `true`, `false` | select pressure sensors on the Schur complement given the channels, or only add them at evaluation |
| `paths.m` | file | standard A-optimal (`criterion: A`, `goal_oriented: false`): `M = G G^*`, default `<paths.out>/M_<tag>_2d.h5` |
| `budget`, `r_sq`, `precision` | | selection settings (`r_sq = 1e4` for Cascadia) |
| `precision_standard_a` | `single`, `double` | storage precision of standard A-optimal runs. Default `single`: `select_velocity.py` does the sensitive per-candidate solves in fp64 arithmetic on fp32-stored arrays and reproduces the double-precision gains to 1e-5 (100 sensors, 420 s); `double` doubles the GPU memory |
| `velocity.kt_host` | `auto`, `true`, `false` | paired runs: keep `Kt` in host memory and stream it through the GPU once per step. `auto` turns it on for paired standard A when that keeps the run on a smaller GPU class (175 sensors at 420 s then fit 40 GB GPUs) |
| `slurm.cpu_constraint` | `cpu`, `gpu` | where the CPU-only build / evaluate stages run (`gpu` = a GPU node's CPUs, charged to `slurm.account_cpu`) |

Eulerian full-window runs read `K_prior_4_2d_rebuilt.h5` directly (`K_prior_4_2d.h5` is corrupted and is
rejected). Everything else is built by `lagrangian/build_oed_inputs.py` into `paths.out`.

The select stage is skipped when its checkpoint already holds `budget` sensors; B is built only for the
goal-oriented objectives and M only for standard A-optimal.

Which selector runs:

| config | selector | inputs |
|---|---|---|
| pressure only, `D` / goal `D` / goal `A` | `select_sensors.py` | `K_<tag>_2d.h5`, `B_<tag>.h5`, `Kq_inv_prior4_1e4_2d.h5` |
| `velocity.paired` (`schur`) | `select_velocity.py --velocity paired` | the same pressure-only `K` / `B`, `Kq_prior_4.h5`, and the lag tensors `a_tensor`, `gamma_red`, `aq_tensor` (`a2_tensor`, `gamma2_red` for standard A) |
| standard `A` (with or without velocity) | `select_velocity.py --objective aoptimal` | `K`, `M_<tag>_2d.h5` |
| `velocity.paired`, `paired_method: blocks` | `select_sensors.py` | `K_<tag>_VP_2d.h5`, `B_<tag>_VP.h5` |

Design files are `<paths.out>/designs/<objective>_<tag>[_VP].txt` in every case (`_VP` = paired velocity).

Standard A-optimality is exact: `tr(K^-1 M)` with `M = G G^*`. `lagrangian/build_gram.py` writes the
primary `M_eul_nt420_2d.h5` (a multi-GPU job, not started by the driver) and the build stage derives the
other windows and the Lagrangian files from it with `lagrangian/build_m_inputs.py`. The earlier
control-point quadrature (`W_<tag>.h5`, `standard_a.*`) is gone from the driver: it is not converged in the
number of control nodes (two designs swapped rank between 128 and 256 nodes). `build_oed_inputs.py --w`
and the `f_A` / `param_var_frac` numbers of `eval_design.py` remain only as labelled approximations; the
driver evaluates with `--no-w`.

## The 2^5 knob study

`python configs/make_matrix32.py` writes the 32 configs in `matrix32/`: criterion (A, D) x goal-oriented
(yes, no) x pressure (Eulerian, Lagrangian) x observation window (420 s, 256 s) x velocity (none, paired),
all with budget 175 (paired velocity no longer needs a smaller budget: its factors are pressure-sized).
File names read `<A|D>_<goal|std>_<eul|lag>_nt<420|256>_<noV|VP>.yaml`; the designs land in
`<paths.out>/designs/<objective>_<tag>.txt`. `lagrangian/compare_designs.py` compares the resulting sensor
sets and `lagrangian/cross_eval_gpu.py` evaluates every design under every observation setup and objective
(one process per GPU; `--shard designs` deals single designs to the GPUs, then `--merge`). Files named
`uniform*.txt` in the designs directory are evaluated as baselines at their full size (`uniform175.txt` is
the ad hoc 175-sensor set: the owner's pre-existing hand-picked network `subsample_idx_175.csv`, not an
OED result and not a regular grid). `lagrangian/make_report.py`
turns the comparison into an HTML page.
