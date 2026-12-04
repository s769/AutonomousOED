#!/usr/bin/env python
"""Tables of the noise-realisation ensemble (frontier/08_noise_ensemble.sbatch, study R1).

    python frontier/tools/ensemble_collect.py [--root $AOED_RESULTS] [--alphas 1,0.0154]

Reads the catalogue <root>/noise_ensemble/designs.json (ensemble_specs.py), the eval_sets rows
(<dir>/runs/results_g*.jsonl) and the parameter errors (<dir>/param_errors*.json) of
<root>/noise_ensemble/pressure_only (the 4 pressure-only setups, independent of alpha) and
<root>/noise_ensemble_a<alpha> (the 4 _VP setups), and writes per alpha into <root>/noise_ensemble_a<alpha>/:

  ensemble_stats.csv            per design, evaluation setup, k and metric (qerr = QoI relative error, qerr_fc =
                                its part after the observation window (256 s setups), m_int_rel_err): mean, std,
                                5/50/95 percentiles over all draws and over the first 50 (columns *_50), and the
                                values of the clean data and of the original noisy files (orig)
  ensemble_stats_m_rel_err.csv  the same for m_rel_err (space-time parameter error; never mixed with m_int)
  ensemble_paired.csv           paired by draw within an evaluation setup and alpha: design minus ad hoc 175
                                (k = 175), fp64 re-selection minus the stored design it re-selects, Eulerian minus
                                Lagrangian design (same objective, window, velocity mode, precision); mean, std,
                                percentiles of the difference and the fraction of draws whose difference has the
                                sign of the mean
  ensemble_paired_m_rel_err.csv the same for m_rel_err
  README.md                     what was run (sample size, seeds, designs, coverage) and what was not

Velocity-only designs (<root>/noise_ensemble_a<alpha>/velonly: catalogue designs.json, runs, param_errors*.json;
ensemble_specs.py): rows with eval_tag vel_only_nt<T> (design <branch>_nt<T>, branch gV_doptimal / gV_aqoi /
gV_qoi / geo, velocity at the design's k sensors and no pressure channel, under the alpha the design was selected
at, sel_alpha).  Their paired rows (eval_tag = that of the velocity-only design, minus_eval_tag = that of the
design subtracted; same draw index, same k in sensors):
  velonly_minus_VP          gV_<obj>_nt<T> minus the fp64 greedy p+v design <obj>_eul_nt<T>_VP of the same alpha,
                            evaluated in eul_nt<T>_VP at this alpha
  velonly_minus_VP_fp32     the same against the stored (fp32-selected) p+v design
  velonly_minus_P           gV_<obj>_nt<T> minus the fp64 greedy pressure-only design <obj>_eul_nt<T> (eul_nt<T>)
  velonly_minus_P_fp32      the same against the stored pressure-only design
  velonly_minus_geo         gV_<obj>_nt<T> minus the geographic velocity-only order geo_nt<T>
(the draws share their seed: draw i is one generator stream giving the pressure noise and then the velocity
noise, so a velocity-only and a p+v design share the velocity noise of draw i; against a pressure-only design the
two noise vectors of draw i are independent).

Every table has an alpha column; pressure-only rows are the same in both alpha tables (computed once).
Designs that are aliases (same sensor order as an evaluated design, designs.json) get that design's values.
"""
import argparse
import csv
import datetime
import glob
import json
import os
import re

import numpy as np

METRICS = ("qerr", "qerr_fc", "m_int_rel_err")
SEP_METRICS = ("m_rel_err",)
STAT_COLS = ["n", "mean", "std", "p05", "p50", "p95"]
N50 = 50


def read_rows(d):
    rows = {}
    for f in sorted(glob.glob(f"{d}/runs/results_g*.jsonl")):
        for line in open(f):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("meta", {}).get("study") == "noise_ensemble":
                rows.setdefault(r["name"], r)  # the first finished copy (restarts never change a value)
    return rows


def read_perr(d):
    out = {}
    for f in sorted(glob.glob(f"{d}/param_errors*.json")):
        try:
            out.update(json.load(open(f))["errors"])
        except (ValueError, KeyError):
            pass
    return out


def columns(names):
    draws = sorted((n for n in names if re.fullmatch(r"noisy_\d{3}", n)), key=lambda n: int(n[6:]))
    return draws


def values(row, perr):
    """{(k, metric): {col: value}} of one result row (k in sensors)."""
    names = row.get("rhs_names") or ["noisy", "clean"]
    cps = int(row["meta"].get("channels_per_sensor", 1))
    out = {}
    for rec in row["records"]:
        kc = int(rec["k_channels"])
        k = kc // cps  # sensors
        for m, key in (("qerr", "qerr_{}"), ("qerr_fc", "qerr_fc_{}")):
            v = {c: rec[key.format(c)] for c in names if key.format(c) in rec}
            if v:
                out[(k, m)] = v
        pe = perr.get(f"{row['setup']}/ens/{row['name']}/{kc}")
        if pe:
            for m in ("m_int_rel_err", "m_rel_err"):
                v = {c: pe[f"{m}_{c}"] for c in names if f"{m}_{c}" in pe}
                if v:
                    out[(k, m)] = v
    return out


def stats(x):
    x = np.asarray(x, dtype=np.float64)
    if not len(x):
        return [0, "", "", "", "", ""]
    p = np.percentile(x, [5, 50, 95])
    return [len(x), x.mean(), x.std(ddof=1) if len(x) > 1 else 0.0, p[0], p[1], p[2]]


def sign_frac(x):
    x = np.asarray(x, dtype=np.float64)
    if not len(x):
        return ""
    return float(np.mean(np.sign(x) == np.sign(x.mean())))


def fmt(v):
    return f"{v:.10g}" if isinstance(v, (float, np.floating)) else v


def velonly_catalogue(root, alpha):
    """<root>/noise_ensemble_a<alpha>/velonly/designs.json (ensemble_specs.py), or an empty catalogue."""
    f = f"{root}/noise_ensemble_a{alpha}/velonly/designs.json"
    return json.load(open(f)) if os.path.exists(f) else {"designs": [], "skipped": []}


def _pick(cands, prefer):
    """The candidate whose name comes first in `prefer`, else the first by name ('' if none)."""
    names = {c["name"] for c in cands}
    for p in prefer:
        if p in names:
            return p
    return sorted(names)[0] if names else ""


def velonly_pairs(cat, vo_cat, alpha):
    """(kind, design, eval tag, minus design, minus eval tag) of the velocity-only paired differences."""
    al = float(alpha)
    out = []
    geo = {it["sel_tag"]: it["name"] for it in vo_cat["designs"] if it["objective"] == "geo"}
    for it in vo_cat["designs"]:
        obj, tag = it["objective"], it["sel_tag"]
        if not it["name"].startswith("gV_"):
            continue
        nt = int(tag.rsplit("_nt", 1)[1])
        vp_tag, p_tag = f"eul_nt{nt}_VP", f"eul_nt{nt}"

        def cands(sel_tag, prec, vp):
            return [c for c in cat["designs"] if c.get("objective") == obj and c.get("sel_tag") == sel_tag
                    and c.get("precision") == prec and (not vp or (c.get("sel_alpha") is not None
                                                                     and abs(float(c["sel_alpha"]) - al) <= 1e-9 * al))]

        sfx = "" if al == 1.0 else f"_vnr{alpha}"
        b = _pick(cands(vp_tag, "fp64", True), [f"f64_{obj}_{vp_tag}{sfx}"])
        if b:
            out.append(("velonly_minus_VP", it["name"], tag, b, vp_tag))
        b = _pick(cands(vp_tag, "fp32-selected", True),
                  [f"{obj}_{vp_tag}" if al == 1.0 else f"a0154_{obj}_{vp_tag}", f"{obj}_{vp_tag}{sfx}"])
        if b:
            out.append(("velonly_minus_VP_fp32", it["name"], tag, b, vp_tag))
        b = _pick(cands(p_tag, "fp64", False), [f"f64_{obj}_{p_tag}", f"f64pm_{obj}_{p_tag}"])
        if b:
            out.append(("velonly_minus_P", it["name"], tag, b, p_tag))
        b = _pick(cands(p_tag, "fp32-selected", False), [f"{obj}_{p_tag}"])
        if b:
            out.append(("velonly_minus_P_fp32", it["name"], tag, b, p_tag))
        if tag in geo:
            out.append(("velonly_minus_geo", it["name"], tag, geo[tag], tag))
    return out


def diff2(data, a, ta, b, tb, k, m):
    """Paired-by-draw difference of design a (evaluation tag ta) minus design b (tag tb) at k sensors."""
    va, vb = data.get((ta, a), {}).get((k, m)), data.get((tb, b), {}).get((k, m))
    if not va or not vb:
        return None
    dc = [c for c in columns(va) if c in vb]
    x = np.array([va[c] - vb[c] for c in dc])
    ex = [va[c] - vb[c] if (c in va and c in vb) else "" for c in ("clean", "orig")]
    return stats(x) + [sign_frac(x)] + stats(x[:N50]) + [sign_frac(x[:N50])] + ex


def collect(root, alpha, cat, out_dir):
    E = f"{root}/noise_ensemble"
    srcs = {"pressure_only": f"{E}/pressure_only", "alpha": f"{root}/noise_ensemble_a{alpha}"}
    data, info, nrows = {}, {}, {}
    for key, d in srcs.items():
        rows, perr = read_rows(d), read_perr(d)
        nrows[key] = (len(rows), sum(1 for r in rows.values() for rec in r["records"]
                                     if f"{r['setup']}/ens/{r['name']}/{rec['k_channels']}" in perr))
        for r in rows.values():
            m = r["meta"]
            data[(m["eval_tag"], m["design"])] = values(r, perr)
            info[(m["eval_tag"], m["design"])] = r
    vo_cat = velonly_catalogue(root, alpha)
    vo_d = f"{root}/noise_ensemble_a{alpha}/velonly"
    if os.path.isdir(vo_d):
        rows, perr = read_rows(vo_d), read_perr(vo_d)
        nrows["velonly"] = (len(rows), sum(1 for r in rows.values() for rec in r["records"]
                                           if f"{r['setup']}/ens/{r['name']}/{rec['k_channels']}" in perr))
        for r in rows.values():
            m = r["meta"]
            data[(m["eval_tag"], m["design"])] = values(r, perr)
            info[(m["eval_tag"], m["design"])] = r
    items = {it["name"]: it for it in cat["designs"]}
    vo_items = {it["name"]: it for it in vo_cat["designs"]}
    items.update(vo_items)
    items["all600"] = {"name": "all600", "precision": "", "objective": "all600", "sel_tag": None, "sel_alpha": None,
                       "alias_of": None, "stored": None}
    # aliases: the values of the evaluated design
    for it in cat["designs"]:
        if it["alias_of"]:
            for (tag, dn), v in list(data.items()):
                if dn == it["alias_of"]:
                    data[(tag, it["name"])] = v
    tags = sorted({t for t, _ in data})
    stat_rows = {m: [] for m in METRICS + SEP_METRICS}
    header = (["alpha", "eval_tag", "design", "precision", "objective", "sel_tag", "sel_alpha", "alias_of", "k", "metric"]
              + STAT_COLS + [c + "_50" for c in STAT_COLS] + ["clean", "orig"])
    for (tag, dn), vals in sorted(data.items()):
        it = items.get(dn, {"precision": "", "objective": "", "sel_tag": "", "sel_alpha": "", "alias_of": ""})
        for (k, m), v in sorted(vals.items()):
            dc = columns(v)
            x = [v[c] for c in dc]
            row = [alpha, tag, dn, it["precision"], it["objective"], it["sel_tag"] or "", it["sel_alpha"] or "",
                   it["alias_of"] or "", k, m] + stats(x) + stats(x[:N50]) + [v.get("clean", ""), v.get("orig", "")]
            stat_rows[m].append(row)

    def diff(a, b, tag, k, m):
        va, vb = data.get((tag, a), {}).get((k, m)), data.get((tag, b), {}).get((k, m))
        if not va or not vb:
            return None
        dc = [c for c in columns(va) if c in vb]
        x = np.array([va[c] - vb[c] for c in dc])
        ex = [va[c] - vb[c] if (c in va and c in vb) else "" for c in ("clean", "orig")]
        return stats(x) + [sign_frac(x)] + stats(x[:N50]) + [sign_frac(x[:N50])] + ex

    pair_header = (["alpha", "eval_tag", "kind", "design", "minus", "precision", "k", "metric"] + STAT_COLS
                   + ["frac_sign_of_mean"] + [c + "_50" for c in STAT_COLS] + ["frac_sign_of_mean_50", "clean", "orig",
                                                                                  "minus_eval_tag"])
    pair_rows = {m: [] for m in METRICS + SEP_METRICS}
    pairs = []
    for dn, it in items.items():
        if dn in vo_items:
            continue
        if dn not in ("adhoc175", "all600"):
            pairs.append(("minus_adhoc175", dn, "adhoc175", [175]))
        if it.get("precision") == "fp64" and it.get("stored") in items:
            pairs.append(("fp64_minus_fp32", dn, it["stored"], None))
        mm = re.search(r"_eul_nt\d+", dn)
        if mm:
            other = dn[: mm.start()] + "_lag_nt" + dn[mm.start() + len("_eul_nt"):]
            if other in items:
                pairs.append(("eul_minus_lag", dn, other, None))
    for tag in tags:
        for kind, a, b, ks in pairs:
            ka = {k for (k, _m) in data.get((tag, a), {})}
            for k in sorted(ka if ks is None else set(ks) & ka):
                for m in METRICS + SEP_METRICS:
                    r = diff(a, b, tag, k, m)
                    if r is not None:
                        pair_rows[m].append([alpha, tag, kind, a, b, items[a].get("precision", ""), k, m] + r + [tag])
    vo_pairs = velonly_pairs(cat, vo_cat, alpha)
    for kind, a, ta, b, tb in vo_pairs:
        ka = {k for (k, _m) in data.get((ta, a), {})}
        for k in sorted(ka):
            for m in METRICS + SEP_METRICS:
                r = diff2(data, a, ta, b, tb, k, m)
                if r is not None:
                    pair_rows[m].append([alpha, ta, kind, a, b, items[a].get("precision", ""), k, m] + r + [tb])
    os.makedirs(out_dir, exist_ok=True)

    def write(path, hdr, rows):
        with open(path + ".tmp", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(hdr)
            for r in rows:
                w.writerow([fmt(v) for v in r])
        os.replace(path + ".tmp", path)

    write(f"{out_dir}/ensemble_stats.csv", header, sum((stat_rows[m] for m in METRICS), []))
    write(f"{out_dir}/ensemble_stats_m_rel_err.csv", header, stat_rows["m_rel_err"])
    write(f"{out_dir}/ensemble_paired.csv", pair_header, sum((pair_rows[m] for m in METRICS), []))
    write(f"{out_dir}/ensemble_paired_m_rel_err.csv", pair_header, pair_rows["m_rel_err"])
    return dict(data=data, info=info, nrows=nrows, tags=tags, nstat=sum(len(v) for v in stat_rows.values()),
                npair=sum(len(v) for v in pair_rows.values()), vo_cat=vo_cat, vo_pairs=vo_pairs)


def expected(root, alpha):
    """Spec design names per evaluation tag (what should exist)."""
    E = f"{root}/noise_ensemble"
    out = {}
    for f in sorted(glob.glob(f"{E}/pressure_only/specs/ens_*.json")) + \
            sorted(glob.glob(f"{root}/noise_ensemble_a{alpha}/specs/ens_*.json")):
        for d in json.load(open(f))["designs"]:
            out.setdefault(d["meta"]["eval_tag"], []).append(d)
    return out


def readme(root, alpha, cat, res, out_dir, draws):
    exp = expected(root, alpha)
    lines = [f"# Noise-realisation ensemble, alpha = {alpha}", "",
             f"Written by frontier/tools/ensemble_collect.py on {datetime.datetime.now().isoformat(timespec='seconds')}.",
             "", "## What was run", ""]
    if draws:
        lines += [f"* Noise draws: {draws['n_draws']} independent realisations ({root}/noise_ensemble/draws, "
                  f"make_noise_draws.py). Draw i uses numpy default_rng(base_seed + i), base seed {draws['base_seed']} "
                  f"(seeds {draws['seeds'][0]} .. {draws['seeds'][-1]}); per draw first the pressure noise, then the "
                  "velocity noise (iid Gaussian).",
                  f"* Noise std: pressure {draws['std_p']:.6e} (= 2e-5 x |Eulerian clean pressure|), velocity "
                  f"{draws['std_v']:.6e} (= 2e-5 x |clean velocity|), variance ratio {draws['ratio_var_v_over_p']:.6f}; "
                  "the same pressure noise vector is added to the Eulerian and to the Lagrangian clean pressure; the "
                  "same velocity noise for both pressure types and both alpha (alpha only weights the inversion).",
                  f"* Columns per design: noisy_000 .. noisy_{draws['n_draws'] - 1:03d}, clean, and (if computed) "
                  "orig = the round-1 noisy files (standard pressure files, velocity file of this alpha). The first-50 "
                  "statistics (*_50 columns) use draws 0..49."]
    lines += ["* One factorization per design and evaluation setup (mixed_obs/eval_sets.py --noise-draws, block greedy "
              "fp64), all columns solved together; k = 25, 50, 100, 175 sensors (_VP setups: pressure and velocity "
              "of each sensor, 2k channels); the ad hoc 175 at 175 only; all-600 baselines at 600 (_VP: velocity at "
              "all 600 sensors eliminated exactly, as round 1's window all600).",
              "* Cross-evaluation as frontier/04_xeval.sbatch: every design in every setup; a design selected under "
              "one alpha is evaluated under both weights. Pressure-only setups do not depend on alpha: computed once "
              f"({root}/noise_ensemble/pressure_only), the same rows appear in both alpha tables.",
              "* m_int_rel_err (time-integrated parameter error) and m_rel_err from mixed_obs/param_error.py, one "
              "column per draw; kept in separate tables.",
              "* precision: fp32-selected = the stored designs (select_sensors.py in fp32, or select_velocity.py with "
              "fp32 storage); fp64 = the re-selections in fp64 (f64_ Frontier round 1, f64pm_ Perlmutter check 3, "
              "manifest entries).",
              ""]
    vo = res.get("vo_cat", {}).get("designs", [])
    lines += ["## Velocity-only designs", ""]
    if vo:
        lines += ["* Evaluation tags vel_only_nt256 / vel_only_nt420 (kept apart from the 8 setups): the designs of "
                  f"{root}/vel_only_a{alpha}/designs (frontier/19_vel_only.sbatch; greedy on the 600 velocity channels "
                  "alone, fp64 block greedy, selected at this alpha), velocity at the first k design sensors and **no "
                  "pressure channel**, k = 25, 50, 100, 175, inverted with this alpha only (the weight the design was "
                  "selected with; there is no cross-alpha evaluation of these designs), each in its own window only. "
                  "Eulerian setup names: without pressure channels the result does not depend on the pressure type. "
                  "Same draws as every other design (the velocity part of draw i), plus clean and orig (orig = the "
                  "noisy velocity file of this alpha, the data the designs were selected and evaluated with in "
                  f"vel_only_a{alpha}). Runs and parameter errors: {root}/noise_ensemble_a{alpha}/velonly/.",
                  "* Designs: " + ", ".join(f"{it['name']} ({it.get('rule', '')})" for it in vo) + ".",
                  "* Paired rows (ensemble_paired*.csv, kind velonly_*; column minus_eval_tag = evaluation setup of the "
                  "subtracted design; same draw index, same k in sensors, so a velocity-only design at k has k "
                  "channels and a p+v design 2k): velonly_minus_VP (fp64 p+v greedy, same objective, window, alpha, "
                  "Eulerian), velonly_minus_VP_fp32 (the stored fp32-selected p+v design), velonly_minus_P (fp64 "
                  "pressure-only greedy, same objective and window, Eulerian), velonly_minus_P_fp32 (stored), "
                  "velonly_minus_geo (the geographic velocity-only order). A velocity-only and a p+v design share the "
                  "velocity noise of a draw; against a pressure-only design the noise vectors of a draw are "
                  "independent (one generator stream: pressure noise, then velocity noise), the pairing then only "
                  "fixes the order.",
                  "", "| kind | design | minus | minus evaluated in |", "|---|---|---|---|"]
        lines += [f"| {k} | {a} | {b} | {tb} |" for k, a, _ta, b, tb in res.get("vo_pairs", [])]
        lines += [""]
    else:
        lines += [f"* none ({root}/noise_ensemble_a{alpha}/velonly/designs.json not found)", ""]
    lines += ["## Coverage", "", "| evaluation setup | designs in spec | evaluated | with m_int at every k |",
              "|---|---|---|---|"]
    missing = []
    for tag, ds in sorted(exp.items()):
        got = [d for d in ds if (tag, d["meta"]["design"]) in res["info"]]
        withm = 0
        for d in got:
            v = res["data"][(tag, d["meta"]["design"])]
            ks = {k for k, m in v if m == "qerr"}
            if all((k, "m_int_rel_err") in v for k in ks):
                withm += 1
        lines.append(f"| {tag} | {len(ds)} | {len(got)} | {withm} |")
        missing += [f"{d['name']}" for d in ds if (tag, d["meta"]["design"]) not in res["info"]]
    na = sum(1 for it in cat["designs"] if it["alias_of"])
    lines += ["", f"Designs: {len(cat['designs'])} in the catalogue ({root}/noise_ensemble/designs.json), {na} of them "
              "aliases (same sensor order as an evaluated design; their rows copy that design's values).",
              f"fp64 manifest: {cat.get('manifest')} ({'found' if cat.get('manifest_found') else 'not found when the specs were written'}).",
              "", "## Not run", ""]
    if missing:
        lines.append(f"* Not (yet) evaluated: {len(missing)} spec entries" + (": " + ", ".join(missing[:40]) if missing else "")
                     + (" ..." if len(missing) > 40 else ""))
    lines += ["* Designs outside the 8 setups (e.g. the *_V10 / *_V20 fixed-velocity-station designs) are not in the "
              "ensemble, except the velocity-only designs above (vel_only_nt<T>; their random orders rand0..2 are "
              "not included).",
              "* The mixed study's A_full600 base (block greedy to 1200 channels) is not used as the all-600 baseline; "
              "the all-600 baseline is the window-sweep form (all 600 pressure channels; with velocity eliminated).",
              ]
    dup = [s for s in cat.get("skipped", []) if s["why"].startswith("same file as")]
    for s in cat.get("skipped", []):
        if s not in dup:
            lines.append(f"* Skipped design file {s['file']}: {s['why']}")
    if dup:
        lines.append(f"* {len(dup)} catalogue entries (e.g. manifest entries) name a file already catalogued under "
                     "another name; listed once (designs.json, 'skipped').")
    lines += ["", "## Files", "", "ensemble_stats.csv, ensemble_stats_m_rel_err.csv, ensemble_paired.csv, "
              "ensemble_paired_m_rel_err.csv (see the docstring of frontier/tools/ensemble_collect.py; paired tables: "
              "minus_eval_tag = evaluation setup of the subtracted design, equal to eval_tag except for the "
              "velonly_* kinds).", ""]
    with open(f"{out_dir}/README.md.tmp", "w") as f:
        f.write("\n".join(lines))
    os.replace(f"{out_dir}/README.md.tmp", f"{out_dir}/README.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("AOED_RESULTS"))
    ap.add_argument("--alphas", default="1,0.0154")
    a = ap.parse_args()
    cat = json.load(open(f"{a.root}/noise_ensemble/designs.json"))
    dpath = f"{a.root}/noise_ensemble/draws/draws.json"
    draws = json.load(open(dpath)) if os.path.exists(dpath) else None
    for al in a.alphas.split(","):
        out = f"{a.root}/noise_ensemble_a{al}"
        res = collect(a.root, al, cat, out)
        readme(a.root, al, cat, res, out, draws)
        print(f"alpha {al}: {res['nstat']} stat rows, {res['npair']} paired rows; result rows / with m_int "
              f"{res['nrows']} -> {out}")


if __name__ == "__main__":
    main()
