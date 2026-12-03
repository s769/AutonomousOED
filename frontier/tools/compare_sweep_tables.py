#!/usr/bin/env python
"""Check that the round-1 rows of merged sweep tables (sweep_collect.py --base-dir) equal a round-1 table set.

    python frontier/tools/compare_sweep_tables.py OLD_DIR NEW_DIR [--ignore-refs]

For each of window_sweep, error_vs_k, random_designs, sensor_loss, random_placement (.csv): the NEW rows whose
precision is not fp64, restricted to the OLD columns, must equal the OLD rows as strings and in the same order.
--ignore-refs leaves out the ref_* columns (filled since the reference fix where the old tables had none).
Prints one line per table; exit status 1 if any table differs.
"""
import csv
import sys

TABLES = ("window_sweep", "error_vs_k", "random_designs", "sensor_loss", "random_placement")


def compare(old_dir, new_dir, ignore_refs=False):
    ok = True
    for t in TABLES:
        old = list(csv.DictReader(open(f"{old_dir}/{t}.csv")))
        new = [r for r in csv.DictReader(open(f"{new_dir}/{t}.csv")) if r.get("precision") != "fp64"]
        nf = sum(1 for r in csv.DictReader(open(f"{new_dir}/{t}.csv")) if r.get("precision") == "fp64")
        cols = [c for c in (old[0] if old else {}) if not (ignore_refs and c.startswith("ref_"))]
        bad = [i for i, (a, b) in enumerate(zip(old, new)) if any(a[c] != b.get(c) for c in cols)]
        same = len(old) == len(new) and not bad
        ok &= same
        extra = sorted(set(new[0]) - set(old[0])) if old and new else []
        msg = "equal" if same else (f"DIFFER: {len(old)} vs {len(new)} rows, {len(bad)} rows differ"
                                    + (f" (first {bad[0]}: " + ", ".join(
                                        f"{c} {old[bad[0]][c]!r} != {new[bad[0]].get(c)!r}" for c in cols
                                        if old[bad[0]][c] != new[bad[0]].get(c))[:300] + ")" if bad else ""))
        print(f"{t}: {len(old)} round-1 rows, {len(cols)} columns compared: {msg}; fp64 rows {nf}; new columns {extra}")
    return ok


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    if len(a) != 2:
        sys.exit(__doc__)
    sys.exit(0 if compare(a[0], a[1], "--ignore-refs" in sys.argv) else 1)
