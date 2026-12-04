#!/usr/bin/env python
"""eval_sets.py specs of the noise-realisation ensemble (frontier/08_noise_ensemble.sbatch, study R1).

    python frontier/tools/ensemble_specs.py [--root $AOED_RESULTS] [--manifest FILE] [--ks 25,50,100,175]

Every 175-sensor design is evaluated in every one of the 8 setups (cross-evaluation, as frontier/04_xeval.sbatch:
a pressure-only design in a _VP setup gets velocity at its sensors, a _VP design in a pressure-only setup its
pressure channels only), recorded and solved (y for param_error.py) at the first k sensors for k in --ks
(_VP setups: pressure and velocity of a sensor are consecutive channels, prefix 2k; the ad hoc 175 set, whose
order carries no meaning, at 175 only).  Designs (catalogue order = the order of the specs):

  stored     <designs>/<obj>_<tag>.txt for obj in qoi aqoi doptimal aoptimal adisp ahist and the 8 tags; the
             <designs>/*_VP_vnr*.txt files; lagr_oed/alpha0154/designs/*_VP.txt (prefix a0154_); the Frontier
             displacement designs results/disp_goal/designs/*.txt (complete ones only); the ad hoc 175
             (uniform175.txt, name adhoc175)
  fp64       results/fp64_reselect/compare/*_fp64.txt and vp/*_fp64.txt (prefix f64_), Perlmutter's
             lagr_oed/verification/check3_precision/greedy64/*_fp64.txt (prefix f64pm_), and every entry of
             --manifest (default results/fp64_reselect2/manifest.json, if it exists)

A design whose first 175 sensors are in the same order as an earlier one is not evaluated again: it is listed as
an alias (designs.json) and the collector copies the values.  Names are stable, so re-running this script after
new designs appear (e.g. the manifest) and then eval_sets / param_error computes only the new ones.

Output:
  <root>/noise_ensemble/designs.json                 catalogue (name, file, source, selection tag, objective,
                                                     precision, selection alpha, stored design re-selected, alias)
  <root>/noise_ensemble/pressure_only/specs/ens_<tag>.json, ens_all600.json     (4 pressure-only setups, any alpha)
  <root>/noise_ensemble_a<alpha>/specs/ens_<tag>_VP.json, ens_all600_VP.json    (4 _VP setups, per alpha)
Design names in the specs: ne_<design>__<evaluation tag>; all-600 baselines ne_all600__<tag>.

Velocity-only designs (round 2, results/vel_only_a<alpha>/designs/<branch>_eul_nt<T>.txt, frontier/19_vel_only.sbatch;
branches gV_doptimal, gV_aqoi, gV_qoi = greedy on the 600 velocity channels alone, and geo = the geographic order):
kept apart from the 8 setups.  Each is evaluated only under the alpha it was selected at and in its own window, as
a velocity-only channel sequence (channel 600 + j = velocity at site j, no pressure channel; Eulerian setup
eul_nt<T>, which without pressure channels does not depend on the pressure type), at the same k and with the same
noise draws.  Evaluation tag vel_only_nt<T>, design names <branch>_nt<T>:
  <root>/noise_ensemble_a<alpha>/specs/ens_velonly_nt<T>.json     spec (eval_sets.py --spec)
  <root>/noise_ensemble_a<alpha>/velonly/designs.json             catalogue of these designs (same fields as above)
Their runs and parameter errors go to <root>/noise_ensemble_a<alpha>/velonly/ (08_noise_ensemble.sbatch WHAT=VO).
--only velonly writes these files only (designs.json and the other specs untouched).
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import aoed_paths  # noqa: E402

N = 600
BUDGET = 175
OBJS = ("qoi", "aqoi", "doptimal", "aoptimal", "adisp", "ahist")
TAGS = [f"{p}_nt{nt}{v}" for p in ("eul", "lag") for nt in (420, 256) for v in ("", "_VP")]
P_TAGS = [t for t in TAGS if not t.endswith("_VP")]
VP_TAGS = [t for t in TAGS if t.endswith("_VP")]
ALPHAS = ("1", "0.0154")
TAG_RE = re.compile(r"(eul|lag)_nt(\d+)(_VP)?")


def read_order(path):
    """Sensor ids (first column, '#' comments skipped), in order."""
    a = np.loadtxt(path, usecols=0, ndmin=1, comments="#")
    return [int(x) for x in a]


def parse_name(base):
    """'qoi_lag_nt256_VP_vnr0.0154' -> (objective, selection tag, selection alpha or None)."""
    m = TAG_RE.search(base)
    if not m:
        return None, None, None
    obj = base[: m.start()].rstrip("_").split("_")[-1] if m.start() else None
    tag = m.group(0)
    alpha = None
    if tag.endswith("_VP"):
        alpha = 0.0154 if ("_vnr0.0154" in base or base.startswith("a0154_")) else 1.0
    return obj, tag, alpha


class Catalogue:
    def __init__(self):
        self.items, self.by_name, self.by_seq, self.by_path = [], {}, {}, {}
        self.skipped = []

    def add(self, name, path, source, precision="fp32-selected", stored=None, sel_tag=None, objective=None, sel_alpha="parse",
            full_only=False, extra=None):
        if not os.path.exists(path):
            self.skipped.append((name, path, "missing"))
            return None
        same = self.by_path.get(os.path.realpath(path))
        if same is not None:  # e.g. a manifest entry for a file already catalogued: one name per file
            self.skipped.append((name, path, f"same file as {same['name']}"))
            return same
        try:
            S = read_order(path)
        except Exception as e:  # noqa: BLE001
            self.skipped.append((name, path, f"unreadable: {e!r}"))
            return None
        if len(S) < BUDGET:
            self.skipped.append((name, path, f"{len(S)} sensors (< {BUDGET})"))
            return None
        S = S[:BUDGET]
        if len(set(S)) != BUDGET or min(S) < 0 or max(S) >= N:
            self.skipped.append((name, path, "not 175 distinct ids in 0..599"))
            return None
        base = os.path.basename(path)[:-4]
        o, t, al = parse_name(base if not name.startswith("a0154_") else name)
        it = {"name": name, "file": os.path.abspath(path), "source": source, "precision": precision,
              "objective": objective or o, "sel_tag": sel_tag or t,
              "sel_alpha": (al if sel_alpha == "parse" else sel_alpha), "stored": stored, "full_only": full_only,
              "alias_of": None, "seq": S}
        if extra:
            it.update(extra)
        if name in self.by_name:
            prev = self.by_name[name]
            if prev["seq"] == S:
                return prev
            name = it["name"] = name + "_r2"
            assert name not in self.by_name, name
        key = (tuple(S), full_only)
        if key in self.by_seq:  # same order as an earlier design: values are copied, not recomputed
            it["alias_of"] = self.by_seq[key]["name"]
        else:
            self.by_seq[key] = it
        self.items.append(it)
        self.by_name[name] = it
        self.by_path[os.path.realpath(path)] = it
        return it

    def canonical(self):
        return [it for it in self.items if it["alias_of"] is None]


def build_catalogue(designs, out, results, manifest=None):
    cat = Catalogue()
    for o in OBJS:
        for t in TAGS:
            f = f"{designs}/{o}_{t}.txt"
            if os.path.exists(f):
                cat.add(f"{o}_{t}", f, "lagr_oed/designs")
    for f in sorted(glob.glob(f"{designs}/*_VP_vnr*.txt")):
        cat.add(os.path.basename(f)[:-4], f, "lagr_oed/designs")
    for f in sorted(glob.glob(f"{out}/alpha0154/designs/*_VP.txt")):
        cat.add("a0154_" + os.path.basename(f)[:-4], f, "lagr_oed/alpha0154/designs", sel_alpha=0.0154)
    for f in sorted(glob.glob(f"{results}/disp_goal/designs/*.txt")):
        cat.add(os.path.basename(f)[:-4], f, "results/disp_goal/designs")
    cat.add("adhoc175", f"{designs}/uniform175.txt", "lagr_oed/designs (uniform175.txt, ad hoc 175)",
            objective="adhoc", sel_tag=None, sel_alpha=None, full_only=True)

    def stored_of(base):
        """Name of the stored (fp32-selected) design an fp64 re-selection '<base>' re-selects."""
        if base.endswith("_vnr0.0154"):
            b = base[: -len("_vnr0.0154")]
            for cand in ("a0154_" + b, base):
                if cand in cat.by_name:
                    return cand
            return "a0154_" + b
        return base

    for f in sorted(glob.glob(f"{results}/fp64_reselect/compare/*_fp64.txt")) + \
            sorted(glob.glob(f"{results}/fp64_reselect/vp/*_fp64.txt")):
        base = os.path.basename(f)[: -len("_fp64.txt")]
        cat.add("f64_" + base, f, "results/fp64_reselect", precision="fp64", stored=stored_of(base))
    for f in sorted(glob.glob(f"{out}/verification/check3_precision/greedy64/*_fp64.txt")):
        base = os.path.basename(f)[: -len("_fp64.txt")]
        cat.add("f64pm_" + base, f, "lagr_oed/verification/check3_precision/greedy64 (Perlmutter)",
                precision="fp64", stored=stored_of(base))
    if manifest and os.path.exists(manifest):
        mdir = os.path.dirname(os.path.abspath(manifest))
        for e in json.load(open(manifest)):
            path = e["file"] if os.path.isabs(e["file"]) else os.path.join(mdir, e["file"])
            setup = e.get("setup") or ""
            vel = e.get("velocity", "none")
            tag = setup if (setup.endswith("_VP") or vel != "paired") else setup + "_VP"
            al = e.get("alpha")
            al = None if (al is None or not tag.endswith("_VP")) else float(al)
            st = e.get("stored")
            if st:
                if os.sep in str(st) or str(st).endswith(".txt"):
                    sp = st if os.path.isabs(st) else os.path.join(mdir, st)
                    hit = cat.by_path.get(os.path.realpath(sp))
                    st = hit["name"] if hit else os.path.basename(st)[:-4]
                elif st not in cat.by_name and al == 0.0154 and ("a0154_" + st) in cat.by_name:
                    st = "a0154_" + st
            else:
                st = (f"a0154_{e.get('objective')}_{tag}" if al == 0.0154 else f"{e.get('objective')}_{tag}")
            cat.add(e["name"], path, f"manifest {manifest}", precision="fp64", stored=st, sel_tag=tag or None,
                    objective=e.get("objective"), sel_alpha=al,
                    extra={"manifest": {k: e.get(k) for k in ("differs", "k_storage", "velocity", "alpha", "setup")}})
    return cat


def pairs(S):
    return [c for i in S for c in (int(i), N + int(i))]


def spec_designs(cat, tag, ks):
    vp = tag.endswith("_VP")
    setup = tag[:-3] if vp else tag
    out = []
    for it in cat.canonical():
        kk = [BUDGET] if it["full_only"] else sorted(k for k in ks if 0 < k <= BUDGET)
        S = it["seq"]
        rec = [2 * k for k in kk] if vp else kk
        out.append({"name": f"ne_{it['name']}__{tag}", "group": "ens", "setup": setup,
                    "seq": pairs(S) if vp else list(S), "record": rec, "solve": rec,
                    "meta": {"study": "noise_ensemble", "design": it["name"], "eval_tag": tag, "ks": kk,
                             "channels_per_sensor": 2 if vp else 1}})
    return out


def all600_designs(tags):
    out = []
    for tag in tags:
        vp = tag.endswith("_VP")
        setup = tag[:-3] if vp else tag
        d = {"name": f"ne_all600__{tag}", "group": "ens", "setup": setup, "seq": list(range(N)), "record": "last",
             "solve": "last", "meta": {"study": "noise_ensemble", "design": "all600", "eval_tag": tag, "ks": [N],
                                       "channels_per_sensor": 1, "velocity_eliminated": vp}}
        if vp:  # velocity at all 600 sensors eliminated exactly first (velocity_cond.py), as round 1's window all600
            d["vcond"] = list(range(N))
        out.append(d)
    return out


VO_BRANCHES = ("gV_doptimal", "gV_aqoi", "gV_qoi", "geo")
VO_NTS = (256, 420)


def velonly_tag(nt):
    return f"vel_only_nt{nt}"


def velonly_catalogue(root, alpha, nts=VO_NTS, branches=VO_BRANCHES):
    """Velocity-only designs of one alpha: catalogue items (as Catalogue.items) and the skipped files."""
    items, skipped = [], []
    D = f"{root}/vel_only_a{alpha}/designs"
    for nt in nts:
        for br in branches:
            f = f"{D}/{br}_eul_nt{nt}.txt"
            if not os.path.exists(f):
                skipped.append({"name": f"{br}_nt{nt}", "file": f, "why": "missing"})
                continue
            S = read_order(f)[:BUDGET]
            if len(S) < BUDGET or len(set(S)) != BUDGET or min(S) < 0 or max(S) >= N:
                skipped.append({"name": f"{br}_nt{nt}", "file": f, "why": "not 175 distinct ids in 0..599"})
                continue
            greedy = br.startswith("gV_")
            items.append({"name": f"{br}_nt{nt}", "file": os.path.abspath(f),
                          "source": f"results/vel_only_a{alpha}/designs", "precision": "fp64" if greedy else "",
                          "objective": br[3:] if greedy else br, "sel_tag": velonly_tag(nt), "sel_alpha": float(alpha),
                          "stored": None, "full_only": False, "alias_of": None, "velocity_only": True,
                          "rule": f"greedy {br[3:]} on the 600 velocity channels" if greedy else
                          "geographic farthest-point order of the 600 sites", "seq": S})
    return items, skipped


def velonly_spec_designs(items, nt, ks):
    out = []
    kk = sorted(k for k in ks if 0 < k <= BUDGET)
    for it in items:
        if it["sel_tag"] != velonly_tag(nt):
            continue
        tag = velonly_tag(nt)
        out.append({"name": f"ne_{it['name']}__{tag}", "group": "ens", "setup": f"eul_nt{nt}",
                    "seq": [N + int(j) for j in it["seq"]], "record": list(kk), "solve": list(kk),
                    "meta": {"study": "noise_ensemble", "design": it["name"], "eval_tag": tag, "ks": kk,
                             "channels_per_sensor": 1, "velocity_only": True, "sel_alpha": it["sel_alpha"]}})
    return out


def write_velonly(root, alpha, ks):
    """ens_velonly_nt<T>.json and velonly/designs.json of one alpha; returns the number of designs."""
    items, skipped = velonly_catalogue(root, alpha)
    D = f"{root}/noise_ensemble_a{alpha}"
    for nt in VO_NTS:
        dump(f"{D}/specs/ens_velonly_nt{nt}.json", velonly_spec_designs(items, nt, ks))
    rows = [{k: v for k, v in it.items() if k != "seq"} | {"n_sensors": len(it["seq"])} for it in items]
    meta = {"ks": ks, "alpha": alpha, "tags": [velonly_tag(nt) for nt in VO_NTS], "skipped": skipped, "designs": rows}
    os.makedirs(f"{D}/velonly", exist_ok=True)
    with open(f"{D}/velonly/designs.json.tmp", "w") as f:
        json.dump(meta, f, indent=1)
    os.replace(f"{D}/velonly/designs.json.tmp", f"{D}/velonly/designs.json")
    return len(items), skipped


def dump(path, designs):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"setup": None, "s": 1e4, "designs": designs}, f)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("AOED_RESULTS"), help="results directory ($AOED_RESULTS)")
    ap.add_argument("--designs", default=aoed_paths.OUT + "/designs")
    ap.add_argument("--manifest", default=None, help="fp64 manifest (default <root>/fp64_reselect2/manifest.json)")
    ap.add_argument("--ks", default="25,50,100,175")
    ap.add_argument("--alphas", default=",".join(ALPHAS))
    ap.add_argument("--no-all600", action="store_true")
    ap.add_argument("--only", choices=("all", "velonly"), default="all",
                    help="velonly: only the velocity-only specs and catalogues (nothing else is written)")
    a = ap.parse_args()
    assert a.root, "--root or AOED_RESULTS"
    ks = [int(k) for k in a.ks.split(",")]
    for al in a.alphas.split(","):
        if os.path.isdir(f"{a.root}/vel_only_a{al}/designs"):
            n, sk = write_velonly(a.root, al, ks)
            print(f"velocity-only, alpha {al}: {n} designs -> {a.root}/noise_ensemble_a{al}/specs/ens_velonly_nt*.json"
                  + "".join(f"\n  skipped {x['name']}: {x['why']} ({x['file']})" for x in sk))
    if a.only == "velonly":
        return
    manifest = a.manifest or f"{a.root}/fp64_reselect2/manifest.json"
    cat = build_catalogue(a.designs, aoed_paths.OUT, a.root, manifest)
    E = f"{a.root}/noise_ensemble"
    rows = [{k: v for k, v in it.items() if k != "seq"} | {"n_sensors": len(it["seq"])} for it in cat.items]
    meta = {"ks": ks, "tags": TAGS, "manifest": manifest, "manifest_found": os.path.exists(manifest),
            "skipped": [{"name": n, "file": p, "why": w} for n, p, w in cat.skipped], "designs": rows}
    os.makedirs(E, exist_ok=True)
    with open(f"{E}/designs.json.tmp", "w") as f:
        json.dump(meta, f, indent=1)
    os.replace(f"{E}/designs.json.tmp", f"{E}/designs.json")
    ncan = len(cat.canonical())
    for tag in P_TAGS:
        dump(f"{E}/pressure_only/specs/ens_{tag}.json", spec_designs(cat, tag, ks))
    if not a.no_all600:
        dump(f"{E}/pressure_only/specs/ens_all600.json", all600_designs(P_TAGS))
    for al in a.alphas.split(","):
        D = f"{a.root}/noise_ensemble_a{al}"
        for tag in VP_TAGS:
            dump(f"{D}/specs/ens_{tag}.json", spec_designs(cat, tag, ks))
        if not a.no_all600:
            dump(f"{D}/specs/ens_all600_VP.json", all600_designs(VP_TAGS))
    print(f"{len(cat.items)} designs ({ncan} evaluated, {len(cat.items) - ncan} aliases), {len(cat.skipped)} skipped; "
          f"per setup and alpha {ncan} evaluations (+ all-600: {0 if a.no_all600 else 1}); "
          f"manifest {'found' if os.path.exists(manifest) else 'not found'}: {manifest}")
    for n, p, w in cat.skipped:
        print(f"  skipped {n}: {w} ({p})")


if __name__ == "__main__":
    main()
