# OED configs

One file per experiment, consumed by `python oed_run.py <config>` (see its docstring).

| key | values | meaning |
|---|---|---|
| `criterion` | `D`, `A` | D-optimal or A-optimal |
| `goal_oriented` | `true`, `false` | QoI-targeted (`qoi` / `aqoi`) or standard parameter-space (`doptimal` / `aoptimal`) |
| `pressure` | `eulerian`, `lagrangian` | pressure observation type |
| `obs_window_steps` | `null`, `N` | `N < 420`: observe N steps and predict the full 420-step QoI window (forward prediction) |
| `velocity.channels` | `0`, `N`, list | velocity channels (first N of `velocity.order_file`, or explicit positions in the 175 list) |
| `velocity.condition_selection` | `true`, `false` | select pressure sensors on the Schur complement given the channels, or only add them at evaluation |
| `budget`, `r_sq`, `precision` | | selection settings (`r_sq = 1e4` for Cascadia) |

Eulerian full-window runs read `K_prior_4_2d_rebuilt.h5` directly (`K_prior_4_2d.h5` is corrupted and is
rejected). Everything else is built by `lagrangian/build_oed_inputs.py` into `paths.out`.
