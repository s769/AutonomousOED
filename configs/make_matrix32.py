#!/usr/bin/env python
"""Write the 32 configs of the 2^5 design-knob study into configs/matrix32/.

Knobs: criterion (A | D) x goal_oriented x pressure (eulerian | lagrangian) x observation
window (420 | 256 steps) x velocity (none | paired with every pressure sensor).
One budget for all 32: paired velocity runs through select_velocity.py (velocity.paired_method: schur),
whose retained factors have the pressure-only size (nt rows per sensor), so the 420 s paired runs no
longer need a smaller budget.
"""
import itertools, os

HERE = os.path.dirname(os.path.abspath(__file__))
BUDGET = 100

for crit, goal, press, nt, paired in itertools.product("DA", (False, True), ("eulerian", "lagrangian"), (420, 256), (False, True)):
    name = f"{crit}_{'goal' if goal else 'std'}_{press[:3]}_nt{nt}_{'VP' if paired else 'noV'}"
    lines = [f"# {name}: {crit}-optimal, {'goal-oriented' if goal else 'standard'}, {press} pressure, "
             f"{nt} s observation window, {'pressure + velocity at every sensor' if paired else 'pressure only'}",
             f"criterion: {crit}", f"goal_oriented: {'true' if goal else 'false'}", f"pressure: {press}",
             f"obs_window_steps: {nt if nt != 420 else 'null'}",
             "velocity:", f"  paired: {'true' if paired else 'false'}",
             f"budget: {BUDGET}", "r_sq: 1.0e4"]
    with open(f"{HERE}/matrix32/{name}.yaml", "w") as f:
        f.write("\n".join(lines) + "\n")
print("wrote 32 configs to", f"{HERE}/matrix32")
