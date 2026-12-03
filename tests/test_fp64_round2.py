"""Round 2: fp64 re-selected designs added to the mixed study (make_specs.py --fp64-manifest, collect.py
--manifest), the certificate and cross-evaluation plans of frontier/tools/fp64_round2.py (CPU, synthetic data).

Pins: without a manifest the spec is unchanged; an fp64 base gets the branch set of its stored counterpart and
names that cannot collide; only differing entries whose stored file is the round-1 base are used; collect reads
several runs directories in order (round-1 rows first and unchanged) and adds precision / k_storage /
counterpart only with --manifest; a design already cross-evaluated in round 1 with the same order is skipped.
"""
import csv
import json
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "mixed_obs"))
sys.path.insert(0, os.path.join(ROOT, "frontier", "tools"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fp64_round2 as r2  # noqa: E402
import make_specs as ms  # noqa: E402
from test_mixed_obs_tables import write_runs, step  # noqa: E402

N = 600
TAG = "lag_nt256"


@pytest.fixture
def fake_data(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    out = tmp_path / "lagr_oed"
    (out / "designs").mkdir(parents=True)
    (out / "alpha0154" / "designs").mkdir(parents=True)
    for nm in ["uniform175"] + [f"{o}_{TAG}{v}" for o in ("doptimal", "aqoi", "qoi", "aoptimal") for v in ("", "_VP")]:
        np.savetxt(out / "designs" / f"{nm}.txt", np.stack([rng.choice(N, 175, replace=False), np.arange(175)], 1),
                   fmt="%d")
    np.savetxt(out / "alpha0154" / "designs" / f"qoi_{TAG}_VP.txt", rng.choice(N, 175, replace=False)[:, None], fmt="%d")
    coords = tmp_path / "coords.csv"
    xy = np.stack([-126 + rng.random(N), 44 + rng.random(N)], 1)
    np.savetxt(coords, xy, delimiter=",", header="lon,lat", comments="")
    monkeypatch.setattr(ms, "O", str(out))
    monkeypatch.setattr(ms, "COORDS600", str(coords))
    monkeypatch.setattr(ms, "order", lambda name, designs=str(out / "designs"): [
        int(x) for x in np.loadtxt(f"{designs}/{name}.txt", ndmin=2)[:, 0]])
    monkeypatch.setattr(r2, "O", str(out))
    return out


def fp64_file(path, base, swap=(10, 20)):
    S = list(base)
    S[swap[0]], S[swap[1]] = S[swap[1]], S[swap[0]]
    with open(path, "w") as fh:
        fh.write("# fp64 re-selection\n" + "".join(f"{c} 0.0\n" for c in S))
    return S


def entry(name, stored, file, differs=True, velocity="none", alpha=None):
    return dict(name=name, stored=stored, file=file, setup=TAG, objective=name.split("_")[1], velocity=velocity,
                alpha=alpha, differs=differs, first_diff_k=11 if differs else None, k_storage="fp64",
                route="block_greedy", machine="frontier")


def test_specs_with_manifest(fake_data, tmp_path):
    kw = dict(base_objs=("doptimal", "aqoi", "qoi", "aoptimal"), goal_d_all=True, with_a600=True, b600_budget=600,
              n_random_600=3, suffix_600="_n600")
    ref = ms.specs(TAG, **kw)
    assert ms.specs(TAG, fp64_manifest=[], **kw) == ref
    d = fake_data / "designs"
    S = fp64_file(tmp_path / "q.txt", ms.order(f"qoi_{TAG}"))
    man = [entry(f"f64_qoi_{TAG}", str(d / f"qoi_{TAG}.txt"), str(tmp_path / "q.txt")),
           entry(f"f64_aqoi_{TAG}", str(d / f"aqoi_{TAG}.txt"), str(tmp_path / "q.txt"), differs=False),
           entry(f"f64_qoi_{TAG}_VP_vnr0.0154", str(fake_data / "alpha0154" / "designs" / f"qoi_{TAG}_VP.txt"),
                 str(tmp_path / "q.txt"), velocity="paired", alpha=0.0154)]
    sp = ms.specs(TAG, fp64_manifest=man, **kw)
    assert sp["groups"][:len(ref["groups"])] == ref["groups"]
    new = sp["groups"][len(ref["groups"]):]
    assert [g["name"] for g in new] == [f"A_f64_qoi_{TAG}", f"B_f64_qoi_{TAG}"]
    assert ms.specs(TAG, fp64_manifest=man, fp64_only=True, **kw)["groups"] == new
    old = {g["name"]: g for g in ref["groups"]}
    for g in new:
        c = old[g["name"][:2] + f"qoi_{TAG}"]
        assert [b["name"] for b in g["branches"]] == [b["name"] for b in c["branches"]]
        assert g["base"] == f"f64_qoi_{TAG}" and g["counterpart"] == f"qoi_{TAG}" and g["prefixes"] == c["prefixes"]
    a, b = new
    assert a["forced"] == S and b["forced"] == [N + j for j in S]
    first = {x["name"]: x for x in a["branches"]}["first"]
    assert first["forced"] == [N + j for j in S]
    # a bare stored name works too; the round-1 base names are never reused
    man2 = [dict(man[0], stored=f"qoi_{TAG}")]
    assert [g["name"] for g in ms.specs(TAG, fp64_manifest=man2, fp64_only=True, **kw)["groups"]] == \
        [g["name"] for g in new]
    assert ms.specs(TAG, fp64_manifest=[dict(man[0], superseded=True)], fp64_only=True, **kw)["groups"] == []
    sup = [dict(man[0], differs=False), man[0]]  # the later entry of a name wins
    assert len(ms.specs(TAG, fp64_manifest=sup, fp64_only=True, **kw)["groups"]) == 2
    assert ms.specs(TAG, fp64_manifest=sup[::-1], fp64_only=True, **kw)["groups"] == []
    with pytest.raises(ValueError):
        ms.specs(TAG, fp64_manifest=[dict(man[0], name=f"x__{TAG}")], **kw)


def test_collect_two_runs_dirs_and_precision(tmp_path):
    r1 = tmp_path / "r1"
    r1.mkdir()
    write_runs(r1)
    out1 = tmp_path / "out1"
    subprocess.run([sys.executable, f"{ROOT}/mixed_obs/collect.py", "--runs", str(r1 / "runs"), "--errors",
                    str(r1 / "errors.json"), "--out", str(out1)], check=True, capture_output=True)
    # round 2: a stored greedy base and its fp64 re-selection
    r2d = tmp_path / "r2" / "runs" / "lag_nt420"
    r2d.mkdir(parents=True)
    for g in ("A_qoi_lag_nt420", "A_f64_qoi_lag_nt420"):
        js = {"setup": "lag_nt420", "group": g, "branch": {"name": "first"}, "n_forced": 1, "nt": 420,
              "pressure": "lag", "steps": [step(1, 3, .5), step(2, N + 3, .4)], "prefixes": [1, 2]}
        (r2d / f"{g}__first.json").write_text(json.dumps(js))
    man = tmp_path / "man.json"
    man.write_text(json.dumps([entry("f64_qoi_lag_nt420", "/x/designs/qoi_lag_nt420.txt", "/x/f.txt")]))
    out = tmp_path / "out2"
    cmd = [sys.executable, f"{ROOT}/mixed_obs/collect.py", "--runs", str(r1 / "runs"), str(tmp_path / "r2" / "runs"),
           "--errors", str(r1 / "errors.json"), "--out", str(out), "--manifest", str(man)]
    subprocess.run(cmd, check=True, capture_output=True)
    old = list(csv.DictReader(open(out1 / "mixed_obs_results.csv")))
    new = list(csv.DictReader(open(out / "mixed_obs_results.csv")))
    assert [{k: r[k] for k in old[0]} for r in new[:len(old)]] == old  # round-1 rows first, unchanged
    assert list(new[0])[-3:] == ["precision", "k_storage", "counterpart"] and "precision" not in old[0]
    p = {r["config"]: (r["precision"], r["k_storage"], r["counterpart"]) for r in new}
    assert p["lag_nt420/A_f64_qoi_lag_nt420/first/k2"] == ("fp64", "fp64", "qoi_lag_nt420")
    assert p["lag_nt420/A_qoi_lag_nt420/first/k1"] == ("fp32-selected", "", "f64_qoi_lag_nt420")
    assert p["lag_nt420/A_adhoc175/gV_aqoi/k2"][0] == "n/a" and p["lag_nt420/B0/all600V/k600"][0] == "n/a"
    md = tmp_path / "s.md"
    subprocess.run([sys.executable, f"{ROOT}/mixed_obs/summarize.py", str(out / "mixed_obs_results.csv"), "--out",
                    str(md)], check=True, capture_output=True)
    text = md.read_text()
    assert "| base | precision | rule |" in text and "f64_qoi_lag_nt420 / qoi_lag_nt420" in text
    # the same branch in two runs directories is refused
    (tmp_path / "r2" / "runs" / "lag_nt420" / "A_adhoc175__gV_aqoi.json").write_text(
        (r1 / "runs" / "lag_nt420" / "A_adhoc175__gV_aqoi.json").read_text())
    assert subprocess.run(cmd, capture_output=True).returncode != 0


def test_cert_and_xeval_plans(fake_data, tmp_path):
    d, a0 = fake_data / "designs", fake_data / "alpha0154" / "designs"
    for nm in ("doptimal_eul_nt420", "doptimal_eul_nt420_VP"):
        np.savetxt(d / f"{nm}.txt", np.arange(175)[:, None], fmt="%d")
    np.savetxt(a0 / "doptimal_lag_nt256_VP.txt", np.arange(175)[:, None], fmt="%d")
    f = tmp_path / "f.txt"
    np.savetxt(f, np.arange(175)[::-1][:, None], fmt="%d")
    man = [entry("f64_doptimal_eul_nt420", str(d / "doptimal_eul_nt420.txt"), str(f)),
           entry("f64_doptimal_eul_nt420_VP", "doptimal_eul_nt420_VP", str(f), velocity="paired", alpha=1),
           entry("f64_doptimal_lag_nt256_VP_vnr0.0154", str(a0 / "doptimal_lag_nt256_VP.txt"), str(f),
                 velocity="paired", alpha=0.0154),
           entry("f64_qoi_eul_nt420", str(d / "qoi_eul_nt420.txt"), str(f)),
           entry("f64_doptimal_lag_nt420", str(d / "doptimal_lag_nt420.txt"), str(f), differs=False)]
    # fp64_reselect2.py style: bare stored names, alpha = 0.0154 ones with the _vnr suffix; a later entry of the
    # same name supersedes an earlier one
    bare = [entry("f64_doptimal_lag_nt420_VP_vnr0.0154", "doptimal_lag_nt420_VP_vnr0.0154", str(f), velocity="paired",
                  alpha=0.0154), dict(man[0], differs=False), man[0]]
    assert [(task, a, sn) for task, a, sn, _ in r2.cert_tasks(r2.dedupe(bare))] == [
        ("prefix", "0.0154", "doptimal_lag_nt420_VP"), ("stride5", "0.0154", "doptimal_lag_nt420_VP"),
        ("relax", "0.0154", "doptimal_lag_nt420_VP"), ("udescent", "0.0154", "doptimal_lag_nt420_VP"),
        ("prefix", "1", "doptimal_eul_nt420")]
    assert r2.dedupe([man[0], dict(man[0], superseded=True, file="x")]) == [man[0]]  # superseded entries skipped
    t = [(task, a, sn) for task, a, sn, _ in r2.cert_tasks(man)]
    assert t == [("prefix", "1", "doptimal_eul_nt420"), ("prefix", "1", "doptimal_eul_nt420_VP"),
                 ("stride5", "0.0154", "doptimal_lag_nt256_VP"), ("relax", "0.0154", "doptimal_lag_nt256_VP"),
                 ("udescent", "0.0154", "doptimal_lag_nt256_VP")]
    # cross-evaluation: round 1 has f64_doptimal_eul_nt420 with the same order at every k -> skipped
    x1 = tmp_path / "x1"
    x1.mkdir()
    for tg in r2.TAGS_V:
        for o in r2.XOBJS:
            vals = {"f64_doptimal_eul_nt420": {str(k): 1.0 for k in range(1, 176)},
                    "f64_qoi_eul_nt420": {str(k): 1.0 for k in range(1, 175)}}  # k = 175 missing
            (x1 / f"xeval_{tg}_{o}.json").write_text(json.dumps({"values": vals}))
    r1f = {"f64_doptimal_eul_nt420": str(f), "f64_qoi_eul_nt420": str(f)}
    st = {e["name"]: s for e, s in r2.xeval_new(man, "1", str(x1), r1f, r2.TAGS_V, r2.XOBJS)}
    assert st["f64_doptimal_eul_nt420"] == "round1" and st["f64_qoi_eul_nt420"] == "new"
    assert st["f64_doptimal_lag_nt420"] == "new"  # not in round 1
    g = tmp_path / "g.txt"
    np.savetxt(g, np.arange(175)[:, None], fmt="%d")
    st = {e["name"]: s for e, s in r2.xeval_new(man, "1", str(x1), {"f64_doptimal_eul_nt420": str(g)},
                                                r2.TAGS_V, r2.XOBJS)}
    assert st["f64_doptimal_eul_nt420"] == "new"  # same name, other order
    dst = tmp_path / "copy" / "a.txt"
    assert r2.stage_copy(str(f), str(dst)) == "new" and r2.stage_copy(str(f), str(dst)) == "same"
    assert r2.stage_copy(str(g), str(dst)) == "changed" and r2.read_order(str(dst)) == r2.read_order(str(f))


def test_disp_bases_and_velocity_only(fake_data, tmp_path):
    rng = np.random.default_rng(5)
    d1, d2 = fake_data / "designs", tmp_path / "disp_goal"
    d2.mkdir()
    for d, nm in ((d1, f"adisp_{TAG}"), (d2, f"ahist_{TAG}"), (d2, f"ahist_{TAG}_VP"), (d1, f"adisp_{TAG}_VP_vnr0.0154"),
                  (d2, f"ahist_{TAG}_VP_vnr0.0154")):
        np.savetxt(d / f"{nm}.txt", rng.choice(N, 175, replace=False)[:, None], fmt="%d")
    kw = dict(base_objs=("doptimal", "aqoi", "qoi", "aoptimal"), goal_d_all=True, fp64_manifest=[], fp64_only=True)
    names = lambda sp: [g["name"] for g in sp["groups"]]  # noqa: E731
    assert names(ms.specs(TAG, disp_alpha=1, disp_dirs=[str(d1), str(d2)], **kw)) == [
        f"{m}_{b}" for b in (f"adisp_{TAG}", f"ahist_{TAG}", f"ahist_{TAG}_VP") for m in "AB"]
    f = tmp_path / "f.txt"
    np.savetxt(f, rng.choice(N, 175, replace=False)[:, None], fmt="%d")
    man = [entry(f"f64_ahist_{TAG}_VP_vnr0.0154", f"ahist_{TAG}_VP_vnr0.0154", str(f), velocity="paired", alpha=0.0154)]
    sp = ms.specs(TAG, disp_alpha=0.0154, disp_dirs=[str(d1), str(d2)], **dict(kw, fp64_manifest=man))
    assert names(sp) == [f"{m}_{b}" for b in (f"adisp_{TAG}", f"ahist_{TAG}", f"adisp_{TAG}_VP_vnr0.0154",
                                              f"ahist_{TAG}_VP_vnr0.0154", f"f64_ahist_{TAG}_VP_vnr0.0154")
                         for m in "AB"]
    g = {x["name"]: x for x in sp["groups"]}
    assert [b["name"] for b in g[f"A_f64_ahist_{TAG}_VP_vnr0.0154"]["branches"]] == \
        [b["name"] for b in g[f"A_ahist_{TAG}_VP_vnr0.0154"]["branches"]]
    v = ms.specs(TAG, velocity_only=True, **kw)["groups"]
    assert [x["name"] for x in v] == ["V_full600"] and v[0]["forced"] == [] and min(v[0]["columns"]) == N
    assert [b["name"] for b in v[0]["branches"]] == ["gV_doptimal", "gV_aqoi", "gV_qoi", "geo", "rand0", "rand1", "rand2"]
    assert all(c >= N for b in v[0]["branches"] for c in b.get("forced", b.get("candidates")))
