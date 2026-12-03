#!/usr/bin/env python
"""Round 2 plumbing for the fp64 re-selected designs in studies 3 (mixed), 4 (cross-evaluation) and
5 (certificates): manifest handling, what is new, staging of design files, result READMEs.

The manifest (default $AOED_FP64_MANIFEST, else $AOED_RESULTS/fp64_reselect2/manifest.json) is a json list of
entries {name (f64_<stored name>), stored (design file path or bare name), file (one sensor id per line, column 1,
selection order), setup, objective, velocity ("none" | "paired"), alpha (1, 0.0154 or null), differs,
first_diff_k, k_storage, m_storage, route, machine, superseded}.  Entries with superseded true are skipped; of
several entries with one name the last one is used.

    python frontier/tools/fp64_round2.py standin --out MANIFEST     stand-in from round 1 (fp64_reselect/compare, vp)
    python frontier/tools/fp64_round2.py check-mixed --spec SPEC --runs RUNS/<setup>
                                     refuse when a finished branch of a group was run on another base order
    python frontier/tools/fp64_round2.py xeval-plan --manifest M --alpha A --xeval1 DIR1 --out-dir DIR2
                                     copies the new designs to DIR2/designs, prints NAME=PATH per new design
    python frontier/tools/fp64_round2.py cert-plan --manifest M --root RESULTS
                                     copies the fp64 counterparts of the round-1 certified designs to
                                     certificates2_a<alpha>/designs/<stored name>.txt, prints "<task> <alpha> <design>"
    python frontier/tools/fp64_round2.py readme-mixed | readme-xeval | readme-cert ...   (collect / merge steps)

Round-1 certificate tasks (frontier/05_certificates.sbatch) and therefore those of the fp64 counterparts:
    prefix   U(S) at every prefix (certify_designs.py --stride 1 --full-stride 25): doptimal_{eul,lag}_nt420[_VP]
             at alpha 1 (lagr_oed/designs) and doptimal_{eul,lag}_nt420_VP at 0.0154 (lagr_oed/alpha0154/designs)
    stride5  certify_designs.py --stride 5 at 0.0154: the input of relax / udescent (round 1 used the Perlmutter
             runs in lagr_oed/alpha0154/certificates/runs)
    relax    certify_relax_lower.py at 0.0154: {doptimal,aqoi,qoi}_{eul,lag}_nt{256,420}_VP (alpha0154/designs)
    udescent certify_udescent.py at 0.0154: doptimal_{eul,lag}_nt{256,420}_VP (alpha0154/designs)
"""
import argparse
import csv
import glob
import json
import os
import shutil
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import aoed_paths  # noqa: E402

O = aoed_paths.OUT
N = 600
TAGS_P = ["eul_nt420", "lag_nt420", "eul_nt256", "lag_nt256"]
TAGS_V = [t + "_VP" for t in TAGS_P]
XOBJS = ["doptimal", "qoi", "aqoi", "aoptimal", "adisp", "ahist"]
PREFIX = {"1": [f"doptimal_{p}_nt420{v}" for p in ("eul", "lag") for v in ("", "_VP")],
          "0.0154": [f"doptimal_{p}_nt420_VP" for p in ("eul", "lag")]}
RELAX = [f"{o}_{p}_nt{nt}_VP" for o in ("doptimal", "aqoi", "qoi") for p in ("eul", "lag") for nt in (256, 420)]
UDESCENT = [f"doptimal_{p}_nt{nt}_VP" for p in ("eul", "lag") for nt in (256, 420)]


def default_manifest():
    return os.environ.get("AOED_FP64_MANIFEST") or os.path.join(
        os.environ.get("AOED_RESULTS", aoed_paths.FILES + "/../results"), "fp64_reselect2", "manifest.json")


def load_manifest(path):
    if not os.path.exists(path):
        raise SystemExit(f"manifest {path} does not exist (set AOED_FP64_MANIFEST)")
    man = json.load(open(path))
    if not isinstance(man, list):
        raise SystemExit(f"{path}: expected a json list")
    return dedupe(man)


def dedupe(man):
    """One entry per name: a later entry supersedes an earlier one of the same name (the manifest lists every fp64
    design on Orion, e.g. a round-2 re-selection on fp64-stored K after the round-1 one; fp64_reselect2.py)."""
    man = [e for e in man if not e.get("superseded")]  # superseded entries are skipped (manifest key)
    last = {e["name"]: i for i, e in enumerate(man)}
    return [e for i, e in enumerate(man) if last[e["name"]] == i]


def read_order(path):
    return [int(x) for x in np.loadtxt(path, ndmin=2)[:, 0]]


def stored_name(e):
    st = str(e["stored"])
    return os.path.basename(st)[:-4] if st.endswith(".txt") else st


def cert_name(e):
    """Stored name without the _vnr0.0154 suffix that alpha = 0.0154 re-selections carry in the manifest (the files
    in lagr_oed/alpha0154/designs and the certificate drivers use the plain name)."""
    sn = stored_name(e)
    return sn[: -len("_vnr0.0154")] if sn.endswith("_vnr0.0154") else sn


def stored_alpha_dir(e):
    """'1' (lagr_oed/designs: pressure-only and alpha = 1 _VP designs), '0.0154' (lagr_oed/alpha0154/designs)
    or None (another directory)."""
    sn, st = cert_name(e), str(e["stored"])
    if st.endswith(".txt"):
        rp = os.path.realpath(st)
        if rp == os.path.realpath(f"{O}/designs/{sn}.txt"):
            return "1"
        if rp == os.path.realpath(f"{O}/alpha0154/designs/{sn}.txt"):
            return "0.0154"
        return None
    if e.get("velocity", "none") == "none" or e.get("alpha") in (None, 1, 1.0):
        return "1"
    return "0.0154" if abs(float(e["alpha"]) - 0.0154) < 1e-12 else None


def atomic_write(path, text):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as fh:
        fh.write(text)
    os.replace(tmp, path)


def stage_copy(src, dst):
    """Copy a design file to dst (frozen copy).  Returns 'new', 'same' or 'changed' (dst kept, not replaced)."""
    if os.path.exists(dst):
        return "same" if read_order(dst) == read_order(src) else "changed"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst + f".tmp{os.getpid()}")
    os.replace(dst + f".tmp{os.getpid()}", dst)
    return "new"


# ---------------------------------------------------------------------------------------------------- standin
def cmd_standin(a):
    R = os.environ["AOED_RESULTS"]
    F = f"{R}/fp64_reselect"
    summ = json.load(open(f"{F}/compare/summary.json"))
    out = []
    for f in sorted(glob.glob(f"{F}/compare/*_fp64.txt")):
        sn = os.path.basename(f)[: -len("_fp64.txt")]
        s = summ.get(sn, {})
        obj, tag = sn.split("_", 1)
        fd = s.get("first_order_difference_k")
        out.append(dict(name=f"f64_{sn}", stored=f"{O}/designs/{sn}.txt", file=f, setup=tag, objective=obj,
                        velocity="none", alpha=None, differs=fd is not None, first_diff_k=fd, k_storage="fp64",
                        route="block_greedy", machine="frontier"))
    for f in sorted(glob.glob(f"{F}/vp/*_fp64.txt")):
        key = os.path.basename(f)[: -len("_fp64.txt")]
        s = summ.get(key, {})
        sn = key.split("_vnr")[0]
        obj, tag = sn.split("_", 1)
        alpha = float(key.split("_vnr")[1]) if "_vnr" in key else 1
        stored = s.get("compared_with") or (f"{O}/designs/{sn}.txt" if alpha == 1 else f"{O}/alpha0154/designs/{sn}.txt")
        fd = s.get("first_order_difference_k")
        out.append(dict(name=f"f64_{key}", stored=stored, file=f, setup=tag, objective=obj, velocity="paired",
                        alpha=alpha, differs=fd is not None, first_diff_k=fd, k_storage="fp32",
                        route="select_velocity", machine="frontier"))
    atomic_write(a.out, json.dumps(out, indent=1) + "\n")
    print(f"{a.out}: {len(out)} entries, {sum(e['differs'] for e in out)} differ")


# ---------------------------------------------------------------------------------------------------- mixed
def cmd_check_mixed(a):
    """A finished branch of a group must have been run with the spec's forced sequence and branch; a changed
    manifest file (same name, other order) would otherwise be skipped as done."""
    sp = json.load(open(a.spec))
    bad = []
    for g in sp["groups"]:
        for br in g["branches"]:
            p = f"{a.runs}/{g['name']}__{br['name']}.json"
            if not os.path.exists(p):
                continue
            js = json.load(open(p))
            forced = [r["channel"] for r in js["steps"] if r.get("phase") == "forced"]
            if forced != g["forced"] or js["branch"] != br:
                bad.append(p)
    for p in bad:
        print(f"STALE: {p} was run on another base order or branch definition", file=sys.stderr)
    if bad:
        raise SystemExit(f"{len(bad)} stale branch files: move them away (the manifest design changed)")
    print(f"{a.spec}: {len(sp['groups'])} groups consistent with {a.runs}")


def mixed_counts(spec_dir, runs_dir):
    """{setup: (groups, branches, branches done)} of the round-2 specs."""
    out = {}
    for f in sorted(glob.glob(f"{spec_dir}/study_*.json")):
        sp = json.load(open(f))
        t = sp["setup"]
        nb = sum(len(g["branches"]) for g in sp["groups"])
        nd = sum(os.path.exists(f"{runs_dir}/{t}/{g['name']}__{b['name']}.json") for g in sp["groups"]
                 for b in g["branches"])
        out[t] = (len(sp["groups"]), nb, nd, sorted({g["base"] for g in sp["groups"]}))
    return out


def cmd_readme_mixed(a):
    man = load_manifest(a.manifest)
    M2 = a.dir
    cnt = mixed_counts(f"{M2}/specs", f"{M2}/runs")
    rows = list(csv.DictReader(open(f"{M2}/mixed_obs_results.csv")))
    new_groups = set()
    for f in glob.glob(f"{M2}/specs/study_*.json"):
        new_groups |= {g["name"] for g in json.load(open(f))["groups"]}
    n2 = sum(1 for r in rows if r["group"] in new_groups)
    n1 = len(rows) - n2
    used = sorted({b for v in cnt.values() for b in v[3]})
    L = [f"# Mixed pressure / velocity study, round 2 (alpha = {a.alpha})", "",
         "Round 1 (`../mixed_obs_a%s/`, read only) plus base groups built on the fp64 re-selections of the stored "
         "greedy designs (added, not replacing).  Produced by `frontier/13_mixed_fp64.sbatch`." % a.alpha, "",
         f"Manifest: `{a.manifest}` ({len(man)} entries, {sum(bool(e.get('differs')) for e in man)} with "
         "`differs` true).", "",
         "## Added", "",
         "For every manifest entry with `differs` true whose stored design is a round-1 base "
         "(`lagr_oed/designs/<obj>_<tag>[_VP].txt`, obj in doptimal, aqoi, qoi, aoptimal), the groups "
         "`A_<name>` (pressure at every base sensor, velocity subset) and `B_<name>` (velocity at every base sensor, "
         "pressure subset) with the branch set of the stored counterpart (gV_/gP_ doptimal, aqoi, qoi; first; geo; "
         "rand0..2).  Base names are the manifest names (`f64_<stored name>`); they cannot collide with round-1 "
         "names.", "",
         "| setup | fp64 bases | groups | branches | branches finished |", "|---|---|---|---|---|"]
    for t, (ng, nb, nd, bases) in cnt.items():
        L.append(f"| {t} | {', '.join(bases) or '-'} | {ng} | {nb} | {nd} |")
    disp = sorted({g for g in new_groups if g.split("_", 1)[1].startswith(("adisp_", "ahist_", "f64_adisp_",
                                                                             "f64_ahist_"))})
    if disp:
        L += ["", f"Displacement-design bases (switch DISP=1): {len(disp)} groups ({', '.join(disp)}): the stored "
              "adisp / ahist designs (pressure-only ones at both alphas; paired ones selected at this alpha, "
              "`_VP` at alpha 1, `_VP_vnr0.0154` at 0.0154) and their fp64 re-selections, same branch set."]
    if "V_full600" in new_groups:
        L += ["", "Velocity only (switch VONLY=1): group `V_full600`, velocity channels only, no pressure "
              "(greedy D / goal A / goal D, geo, rand0..2), Eulerian setups only: without pressure the designs do "
              "not depend on the pressure type; the n_v = 600 end point is B0 (round 1)."]
    L += ["", "Velocity designs re-selected at alpha = 0.0154 (stored in `lagr_oed/alpha0154/designs`) are not "
          "bases here: round 1 used the alpha = 1 `_VP` designs as bases at both alpha values.", "",
          "## Tables", "",
          f"* `mixed_obs_results.csv`: {len(rows)} rows = {n1} round-1 rows (identical to "
          f"`../mixed_obs_a{a.alpha}/mixed_obs_results.csv` in their columns) + {n2} new rows.  Extra columns: "
          "`precision` (`fp64` = base re-selected in fp64, `fp32-selected` = stored greedy base, `n/a` = ad hoc 175, "
          "full 600 network, velocity only), `k_storage` (storage precision of K in the fp64 re-selection, from "
          "the manifest), `counterpart` (the other design of an fp64 / stored pair).",
          "* `summary.md`: the round-1 tables with a precision column, then each fp64 base next to its stored "
          "counterpart.",
          "* `curves_<setup>.json`, `designs/`: as round 1, round-1 and new branches.",
          "* `m_int_rel_err_*`: time-integrated parameter error (`mixed_obs/param_error.py`); new rows from "
          "`param_errors_f*.json` here, round-1 rows from `../mixed_obs_a%s/param_errors*.json`." % a.alpha, "",
          "## Not run", ""]
    notrun = []
    for e in man:
        if not e.get("differs"):
            continue
        if not any(b == e["name"] for b in used):
            notrun.append(f"* `{e['name']}` (stored `{stored_name(e)}`): not a round-1 base of this study")
    missing = [r["config"] for r in rows if r["group"] in new_groups and r["m_int_rel_err_noisy"] in ("", None)]
    L += notrun or ["* every differing manifest design that is a round-1 base was added"]
    unfinished = sum(v[1] - v[2] for v in cnt.values())
    if unfinished:
        L.append(f"* {unfinished} branches of the new groups are not finished yet")
    if missing:
        L.append(f"* {len(missing)} new rows have no time-integrated parameter error yet")
    L += ["* no new full-600, ad hoc 175 or velocity-only groups (these do not depend on a stored design)"]
    atomic_write(f"{M2}/README.md", "\n".join(L) + "\n")
    print(f"wrote {M2}/README.md")


# ---------------------------------------------------------------------------------------------------- xeval
def xeval_pass(alpha):
    return (TAGS_P + TAGS_V) if alpha == "0.0154" else TAGS_V


def round1_xeval_names(x1, tags, objs):
    """{name: {k}} common to every (tag, objective) of the round-1 pass (main files)."""
    common = None
    for t in tags:
        for o in objs:
            p = f"{x1}/xeval_{t}_{o}.json"
            vals = json.load(open(p))["values"] if os.path.exists(p) else {}
            cur = {n: {int(k) for k in d} for n, d in vals.items()}
            common = cur if common is None else {n: common[n] & cur[n] for n in common if n in cur}
    return common or {}


def xeval_new(man, alpha, x1, r1_files, tags, objs):
    """[(entry, status)]: status 'round1' (cross-evaluated in round 1 with the same order at every k) or 'new'."""
    done = round1_xeval_names(x1, tags, objs)
    out = []
    for e in man:
        S = read_order(e["file"])
        r1 = r1_files.get(e["name"])
        same = r1 is not None and os.path.exists(r1) and read_order(r1) == S
        ks = done.get(e["name"], set())
        out.append((e, "round1" if same and set(range(1, len(S) + 1)) <= ks else "new"))
    return out


def round1_fp64_files():
    """The f64_ designs of frontier/04_xeval.sbatch: fp64_reselect/compare/<x>_fp64.txt as f64_<x>."""
    R = os.environ.get("AOED_RESULTS", "")
    return {f"f64_{os.path.basename(f)[:-len('_fp64.txt')]}": f
            for f in glob.glob(f"{R}/fp64_reselect/compare/*_fp64.txt")}


def cmd_xeval_plan(a):
    man = load_manifest(a.manifest)
    tags = a.tags or xeval_pass(a.alpha)
    plan = xeval_new(man, a.alpha, a.xeval1, round1_fp64_files(), xeval_pass(a.alpha), XOBJS)
    bad = []
    for e, st in plan:
        if st != "new" or (a.only and e["name"] not in a.only):
            continue
        dst = f"{a.out_dir}/designs/{e['name']}.txt"
        if stage_copy(e["file"], dst) == "changed":
            bad.append(dst)
            continue
        print(f"{e['name']}={dst}")
    if bad:
        raise SystemExit("design changed in the manifest since its cross-evaluation started: " + ", ".join(bad)
                         + " (move the copy and the xeval files of that design away to redo it)")
    print(f"alpha {a.alpha}: {sum(s == 'new' for _, s in plan)} new designs, "
          f"{sum(s == 'round1' for _, s in plan)} cross-evaluated in round 1; tags {' '.join(tags)}", file=sys.stderr)


def cmd_readme_xeval(a):
    man = load_manifest(a.manifest)
    tags = xeval_pass(a.alpha)
    plan = xeval_new(man, a.alpha, a.xeval1, round1_fp64_files(), tags, XOBJS)
    new = [e["name"] for e, s in plan if s == "new"]
    have = {}
    for t in tags:
        for o in XOBJS:
            p = f"{a.dir}/xeval_{t}_{o}.json"
            vals = json.load(open(p))["values"] if os.path.exists(p) else {}
            for n in new:
                have.setdefault(n, []).append(len(vals.get(n, {})))
    L = [f"# Cross-evaluation of the new fp64 designs (alpha = {a.alpha})", "",
         "Produced by `frontier/15_xeval_fp64.sbatch` with the options of round 1 (`frontier/04_xeval.sbatch`): "
         f"`lagrangian/cross_eval_gpu.py --ks 1..175 --shard designs`, objectives {', '.join(XOBJS)}, setups "
         f"{', '.join(tags)}.  Same file format as `../xeval_a{a.alpha}/`; it holds only the designs below.", "",
         f"Manifest: `{a.manifest}` ({len(man)} entries).  Design files as evaluated: `designs/`.", "",
         "| design | stored | velocity | alpha (selection) | differs | k values per (setup, objective) |",
         "|---|---|---|---|---|---|"]
    for e, s in plan:
        if s != "new":
            continue
        h = have.get(e["name"], [])
        cell = f"{min(h)}..{max(h)} of {len(read_order(e['file']))}" if h else "-"
        L.append(f"| {e['name']} | {stored_name(e)} | {e.get('velocity')} | {e.get('alpha')} | {e.get('differs')} "
                 f"| {cell} |")
    L += ["", "## Not run here", ""]
    r1 = [e["name"] for e, s in plan if s == "round1"]
    L.append(f"* cross-evaluated in round 1 with the same sensor order (values in `../xeval_a{a.alpha}/`): "
             + (", ".join(r1) if r1 else "none"))
    inc = [n for n, h in have.items() if not h or min(h) < len(read_order(next(e for e in man if e["name"] == n)["file"]))]
    if inc:
        L.append(f"* incomplete (resubmit the run stage, then merge): {', '.join(inc)}")
    L += ["", "Options and environment of every pass: `run_env_<job>.txt` (`XEVAL_EXTRA_ARGS`; the default "
          "`--e0-double` solves the goal objectives in fp64 arithmetic on the fp32 storage, which round 1 "
          f"(`../xeval_a{a.alpha}/`) did not: compare goal-objective values across the two directories with care)."]
    atomic_write(f"{a.dir}/README.md", "\n".join(L) + "\n")
    print(f"wrote {a.dir}/README.md")


# ---------------------------------------------------------------------------------------------------- certificates
def cert_tasks(man):
    """[(task, alpha, stored name, entry)] for the differing manifest designs (module doc)."""
    out = []
    for e in man:
        if not e.get("differs"):
            continue
        sn, ad = cert_name(e), stored_alpha_dir(e)
        if ad is None:
            continue
        if sn in PREFIX.get(ad, []):
            out.append(("prefix", ad, sn, e))
        if ad == "0.0154" and (sn in RELAX or sn in UDESCENT):
            out.append(("stride5", ad, sn, e))
            if sn in RELAX:
                out.append(("relax", ad, sn, e))
            if sn in UDESCENT:
                out.append(("udescent", ad, sn, e))
    return out


def cmd_cert_plan(a):
    man = load_manifest(a.manifest)
    bad = []
    for task, ad, sn, e in cert_tasks(man):
        dst = f"{a.root}/certificates2_a{ad}/designs/{sn}.txt"
        if stage_copy(e["file"], dst) == "changed":
            bad.append(dst)
            continue
        print(task, ad, sn)
    if bad:
        raise SystemExit("design changed in the manifest since its certificate started: " + ", ".join(bad))


def _j(p):
    return json.load(open(p)) if os.path.exists(p) else None


def cmd_readme_cert(a):
    """certificates2_a<alpha>/fp64_vs_stored.csv and README.md.  Bounds on OPT_k do not depend on the design
    they were computed from, so the pooled bound is the smaller of the two; each design's ratio uses it."""
    man = load_manifest(a.manifest)
    R = a.root
    O1 = {"1": f"{a.round1}/certificates_a1", "0.0154": f"{a.round1}/certificates_a0.0154"}
    pm = {"1": f"{O}/certificates/runs", "0.0154": f"{O}/alpha0154/certificates/runs"}
    tasks = cert_tasks(man)
    for alpha in ("1", "0.0154"):
        C2 = f"{R}/certificates2_a{alpha}"
        mine = [t for t in tasks if t[1] == alpha]
        if not mine and not os.path.isdir(C2):
            continue
        rows = []
        for task, ad, sn, e in mine:
            row = dict(fp64_design=e["name"], stored=sn, task=task, alpha=alpha, first_diff_k=e.get("first_diff_k"),
                       k_storage=e.get("k_storage"))
            if task in ("prefix", "stride5"):
                sub = "runs_stride1" if task == "prefix" else "runs"
                new = _j(f"{C2}/{sub}/{sn}.json")
                old = _j(f"{O1[alpha]}/runs_stride1/{sn}.json") if task == "prefix" else _j(f"{pm[alpha]}/{sn}.json")
                row.update(status="done" if new else "not run")
                for lab, d in (("fp64", new), ("stored", old)):
                    row[f"f_{lab}"] = d and d["f_final"]
                    row[f"U_marg_best_{lab}"] = d and d["U_marg_best"]
                    row[f"U_marg_best_size_{lab}"] = d and d["U_marg_best_size"]
                    row[f"FW_best_{lab}"] = d and d["FW_best"]
                if new and old:
                    key = "U_marg_best" if sn.startswith("doptimal_") else "FW_best"  # rigorous kind (CERTIFICATES.md)
                    pooled = min(new[key], old[key])
                    row.update(pooled_bound_kind=key, pooled_bound=pooled, ratio_fp64=new["f_final"] / pooled,
                               ratio_stored=old["f_final"] / pooled)
            elif task == "relax":
                new = sorted(glob.glob(f"{C2}/relax_lower/relax_lower_{sn}.m*.json"))
                old = sorted(glob.glob(f"{O1[alpha]}/relax_lower/relax_lower_{sn}.m*.json"))
                row.update(status="done" if new else "not run",
                           relax_lower_fp64=max((json.load(open(p))["f_w"] for p in new), default=None),
                           relax_lower_stored=max((json.load(open(p))["f_w"] for p in old), default=None))
            elif task == "udescent":
                new = _j(f"{C2}/udescent/udescent_{sn}.json")
                old = _j(f"{O1[alpha]}/udescent/udescent_{sn}.json")
                row.update(status="done" if new else "not run", U_best_fp64=new and new["U_best"],
                           U_best_stored=old and old["U_best"])
            rows.append(row)
        keys = []
        for r in rows:
            keys += [k for k in r if k not in keys]
        if rows:
            buf = [",".join(keys)] + [",".join("" if r.get(k) is None else str(r.get(k)) for k in keys) for r in rows]
            atomic_write(f"{C2}/fp64_vs_stored.csv", "\n".join(buf) + "\n")
        differ = [e for e in man if e.get("differs")]
        got = {t[3]["name"] for t in tasks}
        L = [f"# Certificates of the fp64 re-selected designs (alpha = {alpha})", "",
             "Produced by `frontier/14_certificates_fp64.sbatch`: the certificates round 1 computed for a stored "
             "design (`frontier/05_certificates.sbatch`), for its fp64 counterpart, same drivers and options "
             "(fp32 factors as round 1, `--precision single`).  File names are the stored names: everything in this "
             "directory belongs to the fp64 design of that name (`designs/<stored name>.txt` = the manifest file).",
             "", f"Manifest: `{a.manifest}`.", "",
             "| fp64 design | stored | task | status |", "|---|---|---|---|"]
        L += [f"| {r['fp64_design']} | {r['stored']} | {r['task']} | {r['status']} |" for r in rows] or ["| - | - | - | - |"]
        L += ["", "Tasks: `prefix` = standard-D submodular bound U(S) at every prefix (`runs_stride1/`, rigorous for D "
              "only; also the Frank-Wolfe bounds FW_unsel / FW_full); `stride5` = `certify_designs.py --stride 5` "
              "(`runs/`, input of relax / udescent as the Perlmutter runs were in round 1); `relax` = feasible points "
              "of the concave relaxation (`relax_lower/`); `udescent` = local search for U(S) (`udescent/`).", "",
              "`fp64_vs_stored.csv`: per task, the values of the fp64 design and of the stored design (round 1: "
              f"`../certificates_a{alpha}/`, for stride5 the Perlmutter runs).  A bound on OPT_k does not depend on "
              "the design it was computed from, so `pooled_bound` is the smaller of the two and both ratios use it "
              "(`U_marg_best` for D, rigorous; `FW_best` otherwise).", "", "## Not run", ""]
        L += [f"* `{e['name']}` (stored `{stored_name(e)}`): round 1 computed no certificate for its stored design "
              "(round-1 certificates: D designs at 420 s, and the alpha = 0.0154 `_VP` re-selections); its bounds on "
              "OPT (oracle, saturation, Frank-Wolfe of other designs) are design independent, so its certified ratio "
              "is its objective value (cross-evaluation, k = 175) over the round-1 / Perlmutter best bound."
              for e in differ if e["name"] not in got and (stored_alpha_dir(e) or "1") == alpha]
        L += [f"* {r['fp64_design']} {r['task']}: not finished" for r in rows if r["status"] != "done"]
        if os.path.isdir(C2) or rows:
            atomic_write(f"{C2}/README.md", "\n".join(L) + "\n")
            print(f"wrote {C2}/README.md ({len(rows)} rows)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("standin")
    p.add_argument("--out", required=True)
    p = sub.add_parser("check-mixed")
    p.add_argument("--spec", required=True)
    p.add_argument("--runs", required=True, help="runs directory of the setup")
    for nm in ("readme-mixed", "xeval-plan", "readme-xeval", "cert-plan", "readme-cert"):
        p = sub.add_parser(nm)
        p.add_argument("--manifest", default=default_manifest())
        if nm in ("readme-mixed", "xeval-plan", "readme-xeval"):
            p.add_argument("--alpha", required=True)
        if nm in ("readme-mixed", "readme-xeval"):
            p.add_argument("--dir", required=True)
        if nm in ("xeval-plan", "readme-xeval"):
            p.add_argument("--xeval1", required=True, help="round-1 xeval_a<alpha> directory")
        if nm == "xeval-plan":
            p.add_argument("--out-dir", required=True)
            p.add_argument("--tags", nargs="*", default=None)
            p.add_argument("--only", nargs="*", default=None, help="restrict to these names (tests)")
        if nm in ("cert-plan", "readme-cert"):
            p.add_argument("--root", required=True, help="results root holding certificates2_a<alpha>/")
        if nm == "readme-cert":
            p.add_argument("--round1", default=os.environ.get("AOED_RESULTS"), help="root of certificates_a<alpha>/")
    a = ap.parse_args()
    {"standin": cmd_standin, "check-mixed": cmd_check_mixed, "readme-mixed": cmd_readme_mixed,
     "xeval-plan": cmd_xeval_plan, "readme-xeval": cmd_readme_xeval, "cert-plan": cmd_cert_plan,
     "readme-cert": cmd_readme_cert}[a.cmd](a)


if __name__ == "__main__":
    main()
