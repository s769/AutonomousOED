"""Round 2 of the fp64 re-selection (frontier/09_fp64_reselect2.sbatch); subcommands of fp64_reselect.py.

    casejson   metadata of one case (inputs, storage labels, command), written by the sbatch before each run
    bgdesign   design file (sensor id, fp64 objective) from a block-greedy branch json
    evaljobs   jobs for fp64_eval_orders.py: the stored and the fp64 order of every finished case whose order differs
    compare2   per design and k: sensors changed, first differing k, fp64 objective of both orders, the gain gap at
               the first differing step; writes compare2/, manifest.json and README.md

Gain gap: with the common prefix P (the first k* - 1 sensors, identical in both orders) fixed, the fp64 marginal gain
of the fp64 pick a and of the stored pick b, f(P + a) - f(P) and f(P + b) - f(P), both from the same evaluator
(fp64_eval_orders.py: select_velocity.GreedyState in fp64 storage on the case's own inputs).  f(P + a) and f(P + b) are
the values of the two orders at k*, f(P) the value at k* - 1, so the every-k evaluation of both orders gives them.
"""
import csv
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aoed_paths  # noqa: E402
import design_provenance as dp  # noqa: E402

O = aoed_paths.OUT
FILES = aoed_paths.FILES
BUDGET = 175
MANIFEST_KEYS = ("name", "stored", "file", "setup", "objective", "velocity", "alpha", "differs", "first_diff_k",
                 "k_storage", "route", "machine", "m_storage", "superseded")
M_OBJECTIVES = ("aoptimal", "adisp", "ahist")  # objectives that read an M file
R1_BG = [("qoi", s) for s in ("eul_nt420", "lag_nt420", "eul_nt256", "lag_nt256")] + \
        [("aqoi", "eul_nt420"), ("aqoi", "lag_nt420"), ("aqoi", "eul_nt256"), ("doptimal", "eul_nt420")]


def add_parsers(sub):
    s = sub.add_parser("casejson")
    for k in ("--case", "--route", "--nodes", "--out", "--k-storage", "--m-file", "--m-storage", "--stored", "--job",
              "--col-panels"):
        s.add_argument(k, required=True)
    s.add_argument("command", nargs="*")
    s = sub.add_parser("bgdesign")
    s.add_argument("--case", required=True)
    s.add_argument("--json", required=True)
    s.add_argument("--out", required=True)
    s = sub.add_parser("evaljobs")
    s.add_argument("--r2", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--all", action="store_true", help="also cases whose order is identical (not needed)")
    s = sub.add_parser("compare2")
    s.add_argument("--r2", required=True)
    s.add_argument("--case-table", default=None, help="CASE ROUTE NODES GROUP rows (the table of the sbatch)")
    s.add_argument("--results", default=None, help="$AOED_RESULTS (default: the parent of --r2)")


def run(a):
    {"casejson": casejson, "bgdesign": bgdesign, "evaljobs": evaljobs, "compare2": compare2}[a.cmd](a)


def dump_atomic(obj, path, **kw):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, **kw)
    os.replace(tmp, path)


def case_info(case):
    """setup / objective / velocity / alpha of a case (= stored design name)."""
    info = dp.parse_name(case, 1.0)
    if info is None:
        raise SystemExit(f"cannot parse case name {case}")
    return info


def read_ids(path):
    return dp.read_ids(path)


def read_vals(path):
    a = np.loadtxt(path, ndmin=2, comments="#")
    return [float(x) for x in a[:, 1]] if a.size and a.shape[1] > 1 else []


# ---------------------------------------------------------------------------------------------------------------
def casejson(a):
    info = case_info(a.case)
    cmd = list(a.command)
    k_file = cmd[1] if cmd and cmd[0].endswith("select_velocity.py") else None
    b_file = cmd[cmd.index("--h5_store_B") + 1] if "--h5_store_B" in cmd else None
    prev = json.load(open(a.out)) if os.path.exists(a.out) else {}
    labels = []
    if a.k_storage == "fp32-stored":
        labels.append("fp64 arithmetic on fp32-stored K")
    if a.m_storage == "fp32-stored":
        labels.append(f"fp64 arithmetic on fp32-stored {os.path.basename(a.m_file)}")
    meta = dict(name=f"f64_{a.case}", stored=a.case, stored_file=a.stored, setup=info["setup"],
                objective=info["objective"], velocity=info["velocity"],
                alpha=info["alpha"] if info["velocity"] == "paired" else None, route=a.route,
                k_storage=a.k_storage, k_file=k_file if a.route == "select_velocity" else "flat fp64 K (AutInv)",
                b_file=b_file, m_file=None if a.m_file == "-" else a.m_file,
                m_storage=None if a.m_storage == "-" else a.m_storage, precision="double",
                precision_label="; ".join(labels) or "fp64 storage and arithmetic", machine="frontier",
                nodes=int(a.nodes), aoed_sv_col_panels=a.col_panels, command=cmd,
                jobs=prev.get("jobs", []) + [a.job])
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    dump_atomic(meta, a.out, indent=1)


def bgdesign(a):
    js = json.load(open(a.json))
    o = case_info(a.case)["objective"]
    steps = [r for r in js["steps"] if r.get("phase") == "branch"]
    tmp = a.out + ".tmp"
    np.savetxt(tmp, np.array([[int(r["channel"]), float(r[o])] for r in steps]), fmt=["%d", "%.18e"])
    os.replace(tmp, a.out)
    cj = a.out[:-4] + ".case.json"
    if os.path.exists(cj):
        meta = json.load(open(cj))
        meta["seconds"] = js.get("seconds")
        dump_atomic(meta, cj, indent=1)
    print(f"{a.out}: {len(steps)} sensors")


def first_diff(a, b):
    return next((k + 1 for k, (x, y) in enumerate(zip(a, b)) if x != y), None)


def r2_cases(r2):
    """Finished round-2 cases: (case, design file, case.json dict)."""
    out = []
    for cj in sorted(glob.glob(f"{r2}/designs/f64_*.case.json")):
        f = cj[: -len(".case.json")] + ".txt"
        if os.path.exists(f) and len(read_ids(f)) >= BUDGET:
            meta = json.load(open(cj))
            out.append((meta["stored"], f, meta))
    return out


def fp64_inputs(setup, objective, r2):
    """K, B, M of a setup in fp64 storage where a verified fp64 file exists (the inputs of STAGE=select with
    K_STORAGE=fp64), else the stored fp32 file: (K, B, M, label)."""
    t = setup.split("_VP")[0]
    if t == "eul_nt420":
        K, B = f"{FILES}/K_prior_4_2d_rebuilt.h5", f"{FILES}/GFqs_prior_4_2d.h5"
    else:
        K, B = f"{r2}/K64/K_{t}_2d.h5", f"{O}/B_{t}.h5"
    M, label = None, []
    if not os.path.exists(K + ".VERIFIED") and t != "eul_nt420":
        K, label = f"{O}/K_{t}_2d.h5", ["fp32-stored K"]
    if objective == "aoptimal":
        M = f"{O}/M_eul_nt420_2d.h5" if t == "eul_nt420" else f"{r2}/M64/M_{t}_2d.h5"
        if t != "eul_nt420" and not os.path.exists(M + ".VERIFIED"):
            M = f"{O}/M_{t}_2d.h5"
            label.append("fp32-stored M")
    elif objective in ("adisp", "ahist"):
        name = f"M_{'disp' if objective == 'adisp' else 'hist'}_{t}_2d.h5"
        M = f"{r2}/M64/{name}"
        if not os.path.exists(M + ".VERIFIED"):
            M = f"{O}/{name}"
            label.append(f"fp32-stored {name}")
    return K, B, M, "; ".join(label) or "fp64"


def entry_key(e):
    return f"{e['machine']}.{e['route']}.{e['k_storage']}"


def evaljobs(a):
    """Every fp64 design of the manifest whose order differs from the stored one: the stored order at every k and the
    fp64 order from the step before the first difference, both on the fp64 inputs of the setup (fp64_inputs)."""
    res = os.path.dirname(a.r2.rstrip("/"))
    jobs, seen = [], set()
    for e in manifest_entries(a.r2, res):
        k1 = e["first_diff_k"]
        if k1 is None and not a.all:
            continue
        K, B, M, label = fp64_inputs(e["setup"], e["objective"], a.r2)
        base = dict(objective=e["objective"], velocity=e["velocity"], alpha=e["alpha"] or 1.0,
                    lagrangian=e["setup"].startswith("lag"), K=K, B=B, M=M, inputs_label=label)
        kk = list(range(1, BUDGET + 1))
        if e["stored"] not in seen:
            seen.add(e["stored"])
            jobs.append(dict(base, name=f"stored__{e['stored']}", design=e["_stored_file"], ks=kk))
        jobs.append(dict(base, name=f"f64__{entry_key(e)}__{e['stored']}", design=e["file"],
                         ks=[k for k in kk if k >= max(1, (k1 or 1) - 1)]))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    dump_atomic(jobs, a.out, indent=1)
    print(f"{a.out}: {len(jobs)} evaluation jobs")


# ---------------------------------------------------------------------------------------------------------------
def stored_path(name):
    """Stored design file of a canonical name (alpha = 0.0154 designs: lagr_oed/alpha0154/designs without suffix)."""
    res = os.environ.get("AOED_RESULTS", dp.RES)
    cands = [f"{O}/designs/{name}.txt", f"{res}/disp_goal/designs/{name}.txt"]
    if name.endswith("_vnr0.0154"):
        cands.append(f"{O}/alpha0154/designs/{name[: -len('_vnr0.0154')]}.txt")
    cands.append(f"{O}/vel_noise/designs/{name}.txt")
    return next((c for c in cands if os.path.exists(c)), None)


def manifest_entries(r2, res):
    """Every fp64 design on Orion: Perlmutter check3, round 1 (block greedy, vp), round 2.  Later entries of the same
    name supersede earlier ones (round 2 on fp64-stored K over round 1 on fp32-stored K)."""
    ent = []

    def add(stored, f, route, kst, machine, meta=None):
        sf = (meta or {}).get("stored_file") or stored_path(stored)
        if not sf or not os.path.exists(f):
            return
        s64, sst = read_ids(f), read_ids(sf)
        if len(s64) < BUDGET:
            return
        info = dp.parse_name(stored, 1.0)
        mst = (meta or {}).get("m_storage")
        if info["objective"] not in M_OBJECTIVES:
            mst = None
        elif not meta:  # no fp64 design of an M objective predates round 2; label conservatively
            mst = "fp32-stored"
        ent.append(dict(m_storage=mst, superseded=False, name=f"f64_{stored}", stored=stored, file=f, setup=info["setup"], objective=info["objective"],
                        velocity=info["velocity"], alpha=info["alpha"] if info["velocity"] == "paired" else None,
                        differs=set(s64[:BUDGET]) != set(sst[:BUDGET]), first_diff_k=first_diff(s64, sst),
                        k_storage=kst, route=route, machine=machine,
                        _stored_file=sf, _meta=meta or {}))

    c3 = f"{O}/verification/check3_precision/greedy64"
    for f in sorted(glob.glob(f"{c3}/*_fp64.txt")):
        st = os.path.basename(f)[: -len("_fp64.txt")]
        add(st, f, "select_velocity" if "_VP" in st else "select_sensors", "fp32-stored", "perlmutter")
    r1 = f"{res}/fp64_reselect"
    for o, s in R1_BG:
        add(f"{o}_{s}", f"{r1}/compare/{o}_{s}_fp64.txt", "block_greedy", "fp64", "frontier")
    for f in sorted(glob.glob(f"{r1}/vp/*_fp64.txt")):
        add(os.path.basename(f)[: -len("_fp64.txt")], f, "select_velocity", "fp32-stored", "frontier")
    for case, f, meta in r2_cases(r2):
        add(case, f, meta["route"], meta["k_storage"], "frontier", meta)
    last = {e["name"]: n for n, e in enumerate(ent)}  # later entries of a name supersede the earlier ones
    for n, e in enumerate(ent):
        e["superseded"] = last[e["name"]] != n
    return ent


def eval_values(r2, e):
    """Evaluator values {k: f} of the stored and of the fp64 order of a manifest entry, and the input label (the fp64
    order is filled from the stored order below the first differing step, where both are the same prefix)."""
    def load(n):
        p = f"{r2}/eval/{n}.json"
        if not os.path.exists(p):
            return {}, None
        js = json.load(open(p))
        return {int(k): v for k, v in js["values"].items()}, js.get("job", {}).get("inputs_label")
    (fst, lab), (f64, _) = load(f"stored__{e['stored']}"), load(f"f64__{entry_key(e)}__{e['stored']}")
    return fst, f64, lab


def compare2(a):
    r2 = a.r2
    res = a.results or os.path.dirname(r2.rstrip("/"))
    out = f"{r2}/compare2"
    os.makedirs(out, exist_ok=True)
    ent = manifest_entries(r2, res)
    rows, summary = [], {}
    for e in ent:
        s64, sst = read_ids(e["file"]), read_ids(e["_stored_file"])
        own = read_vals(e["file"])
        key = f"{e['name']}|{e['machine']}|{e['route']}|{e['k_storage']}"
        k1 = e["first_diff_k"]
        fst, f64, elab = eval_values(r2, e)
        for k in range(1, BUDGET + 1):
            if k < (k1 or BUDGET + 1) - 1 and k in fst:
                f64.setdefault(k, fst[k])
            rows.append(dict(design=e["name"], machine=e["machine"], route=e["route"], k_storage=e["k_storage"],
                             k=k, sensors_changed=len(set(s64[:k]) - set(sst[:k])),
                             f_fp64_order_eval=f64.get(k, float("nan")), f_stored_order_eval=fst.get(k, float("nan")),
                             f_fp64_order_own=own[k - 1] if len(own) >= k else float("nan")))
        gap = None
        if k1:
            a_pick, b_pick = s64[k1 - 1], sst[k1 - 1]
            fp, fa, fb = fst.get(k1 - 1, 0.0 if k1 == 1 else None), f64.get(k1), fst.get(k1)
            own_gain = (own[k1 - 1] - (own[k1 - 2] if k1 > 1 else 0.0)) if len(own) >= k1 else None
            gap = dict(k=k1, fp64_pick=a_pick, stored_pick=b_pick, own_logged_gain_fp64_pick=own_gain,
                       evaluator="fp64_eval_orders.py (select_velocity.GreedyState, fp64 storage)",
                       evaluator_inputs=elab)
            if None not in (fp, fa, fb):
                ga, gb = fa - fp, fb - fp
                gap.update(gain_fp64_pick=ga, gain_stored_pick=gb, gap=ga - gb,
                           rel_gap=(ga - gb) / abs(ga) if ga else float("nan"))
            else:
                gap["note"] = "not evaluated (run STAGE=eval)"
        last = [r for r in rows if r["design"] == e["name"] and r["machine"] == e["machine"]
                and r["route"] == e["route"] and r["k_storage"] == e["k_storage"]]
        summary[key] = dict(stored=e["stored"], file=e["file"], stored_file=e["_stored_file"], differs=e["differs"],
                            first_diff_k=k1, sensors_changed_at_175=last[-1]["sensors_changed"],
                            max_sensors_changed=max(r["sensors_changed"] for r in last),
                            k_with_prefix_diff=sum(r["sensors_changed"] > 0 for r in last), gain_gap=gap,
                            precision_label=e["_meta"].get("precision_label",
                                                           "fp64 arithmetic on fp32-stored K" if e["k_storage"] ==
                                                           "fp32-stored" else "fp64 storage and arithmetic"))
    if rows:
        with open(f"{out}/fp64_vs_stored.csv.tmp", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        os.replace(f"{out}/fp64_vs_stored.csv.tmp", f"{out}/fp64_vs_stored.csv")
    dump_atomic(summary, f"{out}/summary.json", indent=1)
    man = [{k: e[k] for k in MANIFEST_KEYS} for e in ent]
    dump_atomic(man, f"{r2}/manifest.json", indent=1)
    write_readme(r2, ent, summary, a.case_table)
    print(f"{r2}/manifest.json: {len(man)} fp64 designs; {out}/summary.json")


# ---------------------------------------------------------------------------------------------------------------
def probe_results(r2):
    """Memory probes: per (case, mode) the largest 'GPU Peak' and whether the run ran out of memory."""
    out = {}
    for f in sorted(glob.glob(f"{r2}/probe/*.log")):
        m = re.match(r"(.+)_(scratch|restart)\.(r\d+\.[^.]+)\.log$", os.path.basename(f))
        if not m:
            continue
        txt = open(f, errors="replace").read()
        peaks = [float(x) for x in re.findall(r"GPU Peak: ([0-9.]+)GB", txt)]
        iters = [int(x) for x in re.findall(r"Iter (\d+):", txt)]
        oom = bool(re.search(r"OutOfMemory|out of memory|HIP out of memory|Cannot allocate|MemoryError|oom-kill", txt,
                             re.I))
        out[(m.group(1), m.group(2), m.group(3))] = dict(peak_gb=max(peaks) if peaks else None,
                                                        last_iter=max(iters) if iters else None, oom=oom, log=f)
    return out


def input_dtypes(r2):
    """Storage dtype of every input file a selection reads (metadata only)."""
    import h5py
    import zipfile

    out = []
    files = sorted(glob.glob(f"{O}/K_*_2d.h5") + glob.glob(f"{O}/B_*.h5") + glob.glob(f"{O}/M_*_2d.h5") +
                   glob.glob(f"{r2}/K64/*.h5") + glob.glob(f"{r2}/M64/*.h5")) + \
        [f"{FILES}/K_prior_4_2d_rebuilt.h5", f"{FILES}/GFqs_prior_4_2d.h5", f"{FILES}/Kq_prior_4.h5"]
    for f in files:
        if not os.path.exists(f):
            continue
        with h5py.File(f, "r") as h:
            k = next(iter(h.keys()))
            ver = "" if not f.startswith(r2) else (" (VERIFIED)" if os.path.exists(f + ".VERIFIED") else " (not verified)")
            out.append((f, f"{k}: {h[k].dtype}{ver}"))
    for f in [f"{FILES}/a_tensor_600_sensors.npz"] + sorted(glob.glob(f"{O}/*_600_sensors.npz")):
        if not os.path.exists(f):
            continue
        parts = []
        with zipfile.ZipFile(f) as z:
            for n in z.namelist():
                with z.open(n) as fh:
                    v = np.lib.format.read_magic(fh)
                    rd = np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0
                    shape, _, dt = rd(fh)
                    parts.append(f"{n[:-4]} {dt}")
        out.append((f, ", ".join(parts)))
    return out


def write_readme(r2, ent, summary, case_table):
    table = []
    if case_table and os.path.exists(case_table):
        table = [ln.split() for ln in open(case_table) if ln.strip() and not ln.startswith("#")]
    done = {e["stored"]: e for e in ent if e["_meta"]}
    L = ["# fp64 re-selection, round 2 (Frontier)", "",
         "Generated by `frontier/tools/fp64_reselect.py compare2` (`STAGE=compare` of "
         "`frontier/09_fp64_reselect2.sbatch`). Unpublished results: keep out of the public repository.", "",
         "## What was run", "",
         "`select_velocity.py --precision double` (route `select_velocity`) with the options of the stored selection, or "
         "the fp64 block greedy on the flat AutInv operators (route `block_greedy`, pressure-only doptimal / qoi / aqoi). "
         "Inputs: K from `K64/` (fp64 copies of the fp32-stored 2-D K, built by `frontier/tools/build_2d_fp64.py` from "
         "the fp64 sources and verified: `K64/*.verify.json`) or `K_prior_4_2d_rebuilt.h5` (Eulerian 420 s, fp64); "
         "M for standard A from `M64/` (fp64, build_m_inputs.py arithmetic) or `M_eul_nt420_2d.h5` (fp64); "
         "M_disp / M_hist from `M64/` (fp64, `lagrangian/build_m_weighted.py --dtype float64`, verified as the "
         "others); B files, Kq and the velocity tensors are fp64 as stored. A case run on an fp32-stored file "
         "carries the label \"fp64 arithmetic on fp32-stored <file>\" (column precision label; `m_storage` in "
         "manifest.json and the case json). `superseded` = true marks an earlier fp64 design of the same name "
         "(round 1 on fp32-stored K, redone in round 2).", "",
         "| case | route | inputs | precision label | machine | first differing k | set differs | gain gap at k* |",
         "|---|---|---|---|---|---|---|---|"]
    for key, s in sorted(summary.items()):
        name, machine, route, kst = key.split("|")
        e = next(x for x in ent if x["name"] == name and x["machine"] == machine and x["route"] == route
                 and x["k_storage"] == kst)
        m = e["_meta"]
        inputs = ", ".join(os.path.basename(x) for x in (m.get("k_file"), m.get("b_file"), m.get("m_file")) if x) \
            if m else ("flat fp64 K" if route == "block_greedy" else f"K {kst}")
        g = s["gain_gap"]
        gtxt = "-" if not g else (f"{g['gap']:.3e} (rel {g['rel_gap']:.2e})" if "gap" in g else g.get("note", "?"))
        L.append(f"| {name} | {route} | {inputs} | {s['precision_label']} | {machine} | {s['first_diff_k'] or 'none'} "
                 f"| {s['differs']} | {gtxt} |")
    L += ["", "Objective values along k (both orders): `compare2/fp64_vs_stored.csv`. Columns `*_eval` come from one "
          "evaluator for both orders (`frontier/tools/fp64_eval_orders.py`: select_velocity.GreedyState with fp64 "
          "storage on the case's own inputs); `f_fp64_order_own` is the fp64 run's own column 2. Gain gap = "
          "f(P + fp64 pick) - f(P + stored pick) with P the common prefix (relative to the fp64 pick's gain).", "",
          "## Memory probes (420 s, one GCD = 64 GB)", ""]
    pr = probe_results(r2)
    if pr:
        L += ["Probe nodes x ranks per node in the log name (r8 = 8 GCDs per node); restart = rebuilt from the stored "
              "design's first 173 sensors and selected to 175 (the factor is allocated for 175 sensors from the start); "
              "out of memory = GPU or host (pinned Kt of --kt_host). A probe without iterations hit its time limit.", "",
              "| case | mode | ranks/node | largest GPU Peak (GB) | last iteration | out of memory | log |",
              "|---|---|---|---|---|---|---|"]
        for (c, mode, job), p in sorted(pr.items()):
            L.append(f"| {c} | {mode} | {job.split('.')[0][1:]} | {p['peak_gb']} | {p['last_iter']} | {p['oom']} "
                     f"| {os.path.basename(p['log'])} |")
    else:
        L.append("(no probe logs in probe/)")
    pm = [row[0] for row in table if len(row) > 2 and row[2] == "PM"]
    if pm:
        L += ["", "Cases that do not fit a 64 GB GCD (NODES = PM in the case table); their Perlmutter (80 GB A100) "
              "command lines, including the fp64 K / M builds there, are in `perlmutter_commands.sh`:", ""]
        L += [f"* `{c}`" for c in pm]
    L += ["", "## Storage dtype of the inputs", ""]
    try:
        L += [f"* `{os.path.relpath(f, os.path.dirname(FILES))}`: {d}" for f, d in input_dtypes(r2)]
    except Exception as exc:  # noqa: BLE001 - the README must still be written
        L.append(f"(not listed: {exc})")
    L += ["", "## Not run / not finished", ""]
    for row in table:
        c = row[0]
        if c not in done:
            L.append(f"* `{c}` ({row[1]}, group {row[3]}): no complete fp64 design in `designs/`.")
    L += ["* `doptimal_lag_nt256_V10`, `doptimal_lag_nt256_V20`, `doptimal_lag_nt420_V10`, `qoi_lag_nt256_V10`, "
          "`qoi_lag_nt256_V20` (pressure selection conditioned on fixed velocity channels): their conditioned inputs "
          "(`K_lag_nt*_V*_2d.h5`, `B_*`, `Ainv_*`) are not on Orion; not re-selected.",
          "* `uniform175` (the ad hoc 175): not a greedy design.", ""]
    dump_atomic_text("\n".join(L) + "\n", f"{r2}/README.md")


def dump_atomic_text(txt, path):
    tmp = f"{path}.tmp{os.getpid()}"
    open(tmp, "w").write(txt)
    os.replace(tmp, path)
