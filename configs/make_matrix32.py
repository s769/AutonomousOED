#!/usr/bin/env python
"""Write the 32 configs of the 2^5 design-knob study into configs/matrix32/.

Knobs: criterion (A | D) x goal_oriented x pressure (eulerian | lagrangian) x observation
window (420 | 256 steps) x velocity (none | paired with every pressure sensor).
Budgets are capped where the Cholesky factor of the selected set would not fit on a GPU:
paired velocity at 420 s has 840 rows per sensor.
"""
import itertools, os

HERE = os.path.dirname(os.path.abspath(__file__))
BUDGET = 100
BUDGET_PAIRED_420 = 64  # factor (64*840)^2 fp32 = 11.6 GB: the most that fits a 40 GB GPU

for crit, goal, press, nt, paired in itertools.product("DA", (False, True), ("eulerian", "lagrangian"), (420, 256), (False, True)):
    name = f"{crit}_{'goal' if goal else 'std'}_{press[:3]}_nt{nt}_{'VP' if paired else 'noV'}"
    budget = BUDGET_PAIRED_420 if (paired and nt == 420) else BUDGET
    lines = [f"# {name}: {crit}-optimal, {'goal-oriented' if goal else 'standard'}, {press} pressure, "
             f"{nt} s observation window, {'pressure + velocity at every sensor' if paired else 'pressure only'}",
             f"criterion: {crit}", f"goal_oriented: {'true' if goal else 'false'}", f"pressure: {press}",
             f"obs_window_steps: {nt if nt != 420 else 'null'}",
             "velocity:", f"  paired: {'true' if paired else 'false'}",
             f"budget: {budget}", "r_sq: 1.0e4"]
    with open(f"{HERE}/matrix32/{name}.yaml", "w") as f:
        f.write("\n".join(lines) + "\n")
print("wrote 32 configs to", f"{HERE}/matrix32")
