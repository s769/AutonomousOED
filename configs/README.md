# OED configs

One file per experiment, consumed by `python oed_run.py <config>` (see its docstring).

| key | values | meaning |
|---|---|---|
| `criterion` | `D`, `A` | D-optimal or A-optimal |
| `goal_oriented` | `true`, `false` | QoI-targeted (`qoi` / `aqoi`) or standard parameter-space (`doptimal` / `aoptimal`) |
| `pressure` | `eulerian`, `lagrangian` | pressure observation type |
| `obs_window_steps` | `null`, `N` | `N < 420`: observe N steps and predict the full 420-step QoI window (forward prediction) |
| `velocity.paired` | `true`, `false` | every sensor carries a velocity channel as well as its pressure channel (selection and evaluation); a candidate is then a block of `2 * nt` rows |
| `velocity.channels` | `0`, `N`, list | velocity channels (first N of `velocity.order_file`, or explicit positions in the 175 list) |
| `velocity.condition_selection` | `true`, `false` | select pressure sensors on the Schur complement given the channels, or only add them at evaluation |
| `standard_a.n_control`, `standard_a.tau_stride` | `128`, `4` | standard A-optimal (`criterion: A`, `goal_oriented: false`): tr(Γ_post) by quadrature over area-uniform control nodes and every `tau_stride`-th parameter time |
| `budget`, `r_sq`, `precision` | | selection settings (`r_sq = 1e4` for Cascadia) |
| `slurm.cpu_constraint` | `cpu`, `gpu` | where the CPU-only build / evaluate stages run (`gpu` = a GPU node's CPUs, charged to `slurm.account_cpu`) |

Eulerian full-window runs read `K_prior_4_2d_rebuilt.h5` directly (`K_prior_4_2d.h5` is corrupted and is
rejected). Everything else is built by `lagrangian/build_oed_inputs.py` into `paths.out`.

The select stage is skipped when its checkpoint already holds `budget` sensors; B is built only for the
goal-oriented objectives and W only for standard A-optimal.

## The 2^5 knob study

`python configs/make_matrix32.py` writes the 32 configs in `matrix32/`: criterion (A, D) x goal-oriented
(yes, no) x pressure (Eulerian, Lagrangian) x observation window (420 s, 256 s) x velocity (none, paired).
File names read `<A|D>_<goal|std>_<eul|lag>_nt<420|256>_<noV|VP>.yaml`; the designs land in
`<paths.out>/designs/<objective>_<tag>.txt`. `lagrangian/compare_designs.py` compares the resulting sensor
sets and `lagrangian/cross_eval.py` evaluates every design under every observation setup.
