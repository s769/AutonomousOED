# Rebuilt‑K designs (budget 175)

Sensor lists, cross-evaluations, and comparison plots for the corrected
(`K_prior_4_2d_rebuilt.h5`) Cascadia runs.

| File | Description |
|------|-------------|
| `regular_dopt_175.txt` | Regular D-optimal greedy (`--objective doptimal`); matches `testing/certificates/oed175_rebuilt_select_single_n4.txt` |
| `qoi_dopt_175.txt` | Goal-oriented D-optimal (`--objective qoi`, no tiebreak); matches `oed175_qoi_rebuilt_single_n4.txt` |
| `qoi_aopt_175.txt` | Goal-oriented A-optimal (`--objective aqoi`); filled when run completes |
| `cross_eval_reg_rebuilt.txt` | Cross-eval of the **regular D-opt** order (same sensor IDs as `regular_dopt_175.txt`) |
| `cross_eval_goal_rebuilt.txt` | Cross-eval of the **QoI D-opt** order (same sensor IDs as `qoi_dopt_175.txt`) |
| `oed_comparison_cross_rebuilt.{pdf,svg}` | Regular D vs QoI D cross-eval figure |
| `cross_eval_qoi_dopt_rebuilt.txt` | Cross-eval of **QoI D-opt** (`Index D_Obj A_Obj`; IDs match `qoi_dopt_175.txt`) |
| `cross_eval_qoi_aopt_rebuilt.txt` | Cross-eval of **QoI A-opt** (`Index D_Obj A_Obj`; IDs match `qoi_aopt_175.txt`) |
| `oed_comparison_qoi_d_vs_a.{pdf,svg}` | Goal D-opt vs goal A-opt cross-eval figure |
| `sensor_selection_qoi_d_vs_a.{mp4,_final.pdf,_final.svg}` | Side-by-side QoI D-opt vs QoI A-opt (after A-opt finishes) |
| `qoi_aopt_objective.{pdf,svg,png}` | A-opt objective \(f_A\) vs number of sensors |

Format for selection files: `sensor_id  cumulative_objective` (one sensor per line, selection order).

`*_fp64.txt` (sensor ids only, selection order) are the double-precision greedy re-selections of the same objectives; they are the canonical designs.
The earlier `regular_dopt_175.txt`, `qoi_dopt_175.txt` and `qoi_aopt_175.txt` (single-precision selection) are kept unchanged.

Cross-eval format: `# Index Reg_Obj Goal_Obj` then one row per selected sensor in the same order as the matching design file.

Copies of the D-vs-A plots also land in `figures/local/`.
