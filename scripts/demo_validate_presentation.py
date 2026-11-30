#!/usr/bin/env python3
"""Validate SC26 demo sensor sets, counts, and monotone information gain."""

import json
import os
import sys

DATA = "/pscratch/sd/s/srvenkat/oed_demo/data"


def load(path):
    with open(os.path.join(DATA, path)) as f:
        return json.load(f)


def main():
    errors = []
    sensors = load("sensors.json")["sensors"]
    n_cand = len(sensors)
    ids_ok = {s["id"] for s in sensors} == set(range(n_cand))
    if not ids_ok:
        errors.append("sensors.json ids are not 0..N-1")

    ref = load("reference.json")["order"]
    if len(ref) != 175 or len(set(ref)) != 175:
        errors.append(f"reference order {len(ref)} unique {len(set(ref))}")
    if any(i not in range(n_cand) for i in ref):
        errors.append("reference contains invalid sensor id")

    pres = load("presentation.json")
    orig_f = pres["reference"]["information_gain_f"]

    for sc in ("branch_north", "branch_south"):
        scenario = load(f"scenarios/{sc}.json")
        repair = load(f"repairs/{sc}.json")
        blob = pres["scenarios"][sc]
        exclude = set(scenario["exclude"])
        lost = set(scenario["reference_hit"])
        retained = repair["retained_ids"]
        replaced = repair["replacement_ids"]
        order = repair["order"]

        feasible = [i for i in ref if i not in exclude]
        if retained != feasible:
            errors.append(f"{sc}: retained != feasible subset of reference")
        if lost != set(ref) - set(feasible):
            errors.append(f"{sc}: lost set mismatch")
        if len(order) != 175 or len(set(order)) != 175:
            errors.append(f"{sc}: repair {len(order)} unique {len(set(order))}")
        if set(order) != set(retained) | set(replaced):
            errors.append(f"{sc}: order != retained ∪ replacements")
        if set(retained) & set(replaced):
            errors.append(f"{sc}: replacements overlap retained")
        if set(order) & exclude:
            errors.append(f"{sc}: selected sensor in forbidden set")
        if any(i not in range(n_cand) for i in order):
            errors.append(f"{sc}: invalid sensor id in repair")
        if repair["n_retained"] != len(retained) or repair["n_new"] != len(replaced):
            errors.append(f"{sc}: n_retained/n_new disagree with lists")
        if blob["n_retained"] != len(retained) or blob["n_new"] != len(replaced):
            errors.append(f"{sc}: presentation counts disagree")
        if scenario["n_reference_lost"] != len(lost):
            errors.append(f"{sc}: n_reference_lost mismatch")

        ig = repair.get("information_gain_f") or blob["information_gain_f"]
        if abs(ig["original"] - orig_f) > 1.0:
            errors.append(f"{sc}: original f disagrees with reference")
        if ig["repaired"] + 1.0 < ig["remainder"]:
            errors.append(
                f"{sc}: repaired f decreased vs remainder "
                f"{ig['repaired']} < {ig['remainder']}"
            )
        rel = ig["relative_to_original"]["repaired"]
        if rel > 1.0:
            print(f"NOTE {sc}: repaired exceeds original greedy ({rel:.6f})")

        print(
            f"{sc}: retained {len(retained)}  replaced {len(replaced)}  "
            f"repair {len(order)}  lost {len(lost)}  exclude {len(exclude)}  "
            f"f_rem={ig['remainder']:.4f} f_rep={ig['repaired']:.4f} "
            f"rel={rel:.4f} dF={ig['recovered_by_replacements']:.4f} "
            f"monotone={ig['monotone_ok']}"
        )

    frames = load("frames_meta.json")["frames"]
    print(f"UQ frames: {len(frames)} k={[f['k'] for f in frames]}")
    uq = pres["uncertainty"]
    if "feasible_remainder" in uq.get("available_views", []):
        errors.append("UQ claims remainder view but rasters were not generated")
    repaired_frames = uq.get("repaired_frames") or {}
    for sc in ("branch_north", "branch_south"):
        blob = repaired_frames.get(sc)
        if not blob:
            continue
        png = os.path.join(DATA, blob["png"])
        if not os.path.isfile(png):
            errors.append("%s repaired UQ png missing: %s" % (sc, png))
        repair = load("repairs/%s.json" % sc)
        if not repair.get("uq_available") or repair.get("frame_png") != blob["png"]:
            errors.append("%s repair JSON UQ fields disagree with presentation" % sc)

    if errors:
        print("FAIL")
        for e in errors:
            print(" -", e)
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
