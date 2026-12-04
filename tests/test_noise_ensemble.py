"""Noise-realisation ensemble (study R1): many data columns through one factorization (eval_sets / channel_ops),
the compact right-hand-side inputs of param_error.py against the original dense loop, perr_chunks counting
right-hand sides, the noise draws, the ensemble specs and the collector."""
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
import channel_ops as co  # noqa: E402
import eval_sets as es  # noqa: E402
import param_error as pe  # noqa: E402
from test_block_greedy import Mixed  # noqa: E402
from test_select_velocity import N, VARIANTS, Synth  # noqa: E402


@pytest.fixture(scope="module")
def mixed():
    return {name: Mixed(Synth(nt, rg)) for name, (nt, rg) in VARIANTS.items()}


# ---------------------------------------------------------------------------------------------
def test_ensemble_columns():
    assert co.ensemble_rhs_names(3) == ["noisy_000", "noisy_001", "noisy_002", "clean"]
    assert co.ensemble_rhs_names(2, orig=True)[-2:] == ["clean", "orig"]
    clean = np.arange(6.0)
    e = np.arange(12.0).reshape(2, 6) * 0.1
    d = co.ensemble_data(clean, e, orig=clean + 7)
    assert d.shape == (6, 4)
    assert np.array_equal(d[:, 0], clean + e[0]) and np.array_equal(d[:, 1], clean + e[1])
    assert np.array_equal(d[:, 2], clean) and np.array_equal(d[:, 3], clean + 7)


def test_noise_draws_reproducible_and_nested():
    import make_noise_draws as mnd

    a = mnd.draw(11, 3, 2.0, 0.5, n=1000)
    b = mnd.draw(11, 3, 2.0, 0.5, n=1000)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert not np.array_equal(a[0], mnd.draw(11, 4, 2.0, 0.5, n=1000)[0])
    assert abs(a[0].std() - 2.0) < 0.2 and abs(a[1].std() - 0.5) < 0.05


def test_load_noise_draws(tmp_path):
    ep = np.random.default_rng(0).standard_normal((4, 600 * 420))
    np.save(tmp_path / co.NOISE_P, ep)
    np.save(tmp_path / co.NOISE_V, 2 * ep)
    json.dump({"base_seed": 5, "n_draws": 4}, open(tmp_path / co.NOISE_META, "w"))
    p, v, meta = co.load_noise_draws(str(tmp_path), 3)
    assert p.shape == (3, 600 * 420) and np.array_equal(p, ep[:3]) and np.array_equal(v, 2 * ep[:3])
    with pytest.raises(AssertionError):
        co.load_noise_draws(str(tmp_path), 5)


# ---------------------------------------------------------------------------------------------
def ops_with(mx, dp, dv, names):
    sy = mx.sy
    return co.DenseOps(sy.C, sy.B, n=N, nt=sy.nt, s=sy.s, a=sy.a - sy.rg * sy.gamma[:, :, None], gamma=sy.gamma,
                       aq=sy.aq, Gq=sy.Gq, data_p=dp, data_v=dv, q_true=mx.q_true, rhs_names=names)


@pytest.mark.parametrize("variant", list(VARIANTS))
@pytest.mark.parametrize("vcond", [False, True])
def test_many_columns_equal_two_column_runs(mixed, variant, vcond):
    """Columns noisy_000 .. noisy_m-1, clean, orig through one factorization equal the two-column runs of each
    noise realisation (QoI errors, the window split, y)."""
    mx = mixed[variant]
    rng = np.random.default_rng(7)
    clean_p, clean_v = mx.dp[..., 1], mx.dv[..., 1]
    m = 4
    ep = 0.05 * rng.standard_normal((m,) + clean_p.shape)
    ev = 0.05 * rng.standard_normal((m,) + clean_v.shape)
    names = co.ensemble_rhs_names(m, orig=True)
    dp = np.stack([clean_p + ep[i] for i in range(m)] + [clean_p, mx.dp[..., 0]], -1)
    dv = np.stack([clean_v + ev[i] for i in range(m)] + [clean_v, mx.dv[..., 0]], -1)
    S = [5, 2, 9, 0, 11, 7]
    seq = S if vcond else [c for i in S for c in (i, N + i)]
    d = {"name": "x", "seq": seq, "record": [2, 4, len(seq)], "solve": [4, len(seq)]}
    if vcond:
        d["vcond"] = sorted(S)
    res, ys, extra, _ = es.evaluate(ops_with(mx, dp, dv, names), d)
    for i in [0, 3, "orig"]:
        if i == "orig":
            p2, v2, col = mx.dp, mx.dv, "orig"
        else:
            p2 = np.stack([clean_p + ep[i], clean_p], -1)
            v2 = np.stack([clean_v + ev[i], clean_v], -1)
            col = f"noisy_{i:03d}"
        r2, y2, ex2, _ = es.evaluate(ops_with(mx, p2, v2, ["noisy", "clean"]), d)
        e = names.index(col)
        for ra, rb in zip(res["records"], r2["records"]):
            for key in rb:
                if key.startswith("qerr") and key.endswith("_noisy"):
                    assert abs(ra[key[: -len("noisy")] + col] - rb[key]) < 1e-12, key
                    assert abs(ra[key[: -len("noisy")] + "clean"] - rb[key[: -len("noisy")] + "clean"]) < 1e-12
            for o in ("doptimal", "aqoi", "qoi"):
                assert ra[o] == rb[o]
        for kp in y2:
            sc = np.abs(y2[kp]).max()
            assert np.allclose(ys[kp][:, e], y2[kp][:, 0], rtol=0, atol=1e-11 * sc)
            assert np.allclose(ys[kp][:, names.index("clean")], y2[kp][:, 1], rtol=0, atol=1e-11 * sc)
        for kp in ex2:
            assert np.allclose(extra[kp][1][:, e], ex2[kp][1][:, 0], rtol=0, atol=1e-11 * np.abs(ex2[kp][1]).max())


# ---------------------------------------------------------------------------------------------
def legacy_build_inputs(cfgs, nrhs=2):
    """The round-1 param_error.build_inputs (dense loop), kept as the reference."""
    NN, NT = 600, 420
    Bt = len(cfgs) * nrhs
    Xp = np.zeros((Bt, NN, NT), dtype=np.float32)
    Y = np.zeros((Bt, NN, NT), dtype=np.float64)
    for a, c in enumerate(cfgs):
        nt = c["nt"]
        for e in range(nrhs):
            b = a * nrhs + e
            for k, ch in enumerate(c["channels"]):
                v = c["y"][k, :, e]
                if ch < NN:
                    Xp[b, ch, :nt] = v
                    if c["lag"]:
                        S = np.cumsum(v[::-1])[::-1]
                        Y[b, ch, :nt] -= co.RHO_G * S
                else:
                    Y[b, ch - NN, :nt] += c.get("vw", 1.0) * v
    return Xp, Y


def random_cfgs(nrhs, seed=0):
    rng = np.random.default_rng(seed)
    cfgs = []
    for lag, nt, vel, vw in ((False, 420, False, 1.0), (True, 256, False, 1.0), (True, 420, True, 0.0154 ** -0.5),
                             (False, 256, True, 1.0), (True, 30, True, 8.0)):
        S = rng.choice(600, 9, replace=False)
        ch = [c for i in S for c in ((int(i), 600 + int(i)) if vel else (int(i),))]
        if vel:  # velocity before pressure at some sensors (order of the channels must not matter)
            ch[0], ch[1] = ch[1], ch[0]
        y = rng.standard_normal((len(ch), nt, nrhs)) * 10.0 ** rng.integers(-8, 3)
        cfgs.append(dict(nt=nt, channels=np.array(ch), y=y, lag=lag, vw=vw))
    return cfgs


@pytest.mark.parametrize("nrhs", [2, 5])
def test_compact_inputs_equal_legacy_dense_loop(nrhs):
    cfgs = random_cfgs(nrhs)
    Xr, Yr = legacy_build_inputs(cfgs, nrhs)
    Xp, Y = pe.build_inputs(cfgs)
    assert np.array_equal(Xp, Xr) and np.array_equal(Y, Yr)  # bit for bit
    cc = [pe.compact(dict(c)) for c in cfgs]
    offs = pe.vector_offsets(cc)
    assert offs[-1] == len(cfgs) * nrhs
    for b0, b1 in ((0, 3), (3, 4), (1, len(cfgs) * nrhs), (len(cfgs) * nrhs - 2, len(cfgs) * nrhs)):
        assert np.array_equal(pe.batch_inputs(cc, offs, b0, b1, "cpu", "xp").numpy(), Xr[b0:b1])
        y, nz = pe.batch_inputs(cc, offs, b0, b1, "cpu", "y")
        assert np.array_equal(y.numpy(), Yr[b0:b1]) and nz == bool(np.any(Yr[b0:b1]))


def test_compact_eulerian_pressure_has_no_gamma_part():
    cfgs = random_cfgs(3)[:1]
    cc = [pe.compact(dict(c)) for c in cfgs]
    y, nz = pe.batch_inputs(cc, pe.vector_offsets(cc), 0, 3, "cpu", "y")
    assert not nz and not y.any()


# ---------------------------------------------------------------------------------------------
def write_branch(d, name, nt, prefixes, nrhs, rhs_names=None):
    os.makedirs(d, exist_ok=True)
    picks = np.arange(max(prefixes))
    arrs = {f"y_{k}": np.zeros((k * nt, nrhs)) for k in prefixes}
    np.savez(f"{d}/{name}.npz", picks=picks, prefixes=np.array(prefixes), **arrs)
    js = {"setup": "eul_nt3", "group": "ens", "branch": {"name": name}, "nt": nt, "pressure": "eul", "n_forced": 0}
    if rhs_names:
        js["rhs_names"] = rhs_names
    json.dump(js, open(f"{d}/{name}.json", "w"))


def run_chunks(tmp_path, *extra):
    out = subprocess.run([sys.executable, os.path.join(ROOT, "frontier", "tools", "perr_chunks.py"), "--out-prefix",
                          str(tmp_path / "lists" / "c"), *extra, str(tmp_path / "y" / "*.json")],
                         capture_output=True, text=True, check=True, env=dict(os.environ, AOED_NO_MPI_PREIMPORT="1"))
    return [open(f).read().split() for f in out.stdout.split()]


def test_perr_chunks_counts_right_hand_sides(tmp_path):
    names7 = co.ensemble_rhs_names(6)
    for i in range(3):
        write_branch(str(tmp_path / "y"), f"a{i}", 3, [1, 2], 2)
        write_branch(str(tmp_path / "y"), f"b{i}", 3, [1, 2], 7, names7)
    cf = pe.load_configs([str(tmp_path / "y" / "b0.json")], names_only=True)
    assert [c["nrhs"] for c in cf] == [7, 7]
    full = pe.load_configs([str(tmp_path / "y" / "b0.json")])
    assert full[0]["rhs"] == names7 and full[0]["y"].shape == (1, 3, 7)
    # designs only: the round-1 behaviour
    assert [len(c) for c in run_chunks(tmp_path, "--max-designs", "4")] == [2, 2, 2]
    # vectors: a-files 4 vectors, b-files 14
    ch = run_chunks(tmp_path, "--max-vectors", "18")
    assert sum(len(c) for c in ch) == 6
    for c in ch:
        nv = sum(4 if os.path.basename(p).startswith("a") else 14 for p in c)
        assert nv <= 18 or len(c) == 1


# ---------------------------------------------------------------------------------------------
def test_ensemble_specs_catalogue(tmp_path):
    import ensemble_specs as ens

    rng = np.random.default_rng(2)
    D = tmp_path / "designs"
    D.mkdir()
    S = {}
    for nm in ("qoi_eul_nt420", "qoi_lag_nt420", "aqoi_eul_nt256_VP", "uniform175"):
        S[nm] = rng.choice(600, 175, replace=False)
        np.savetxt(D / f"{nm}.txt", np.stack([S[nm], np.arange(175)], 1), fmt="%d")
    np.savetxt(D / "aqoi_lag_nt256_VP.txt", np.stack([S["aqoi_eul_nt256_VP"], np.arange(175)], 1), fmt="%d")
    np.savetxt(D / "doptimal_eul_nt420.txt", np.stack([S["qoi_eul_nt420"][:100], np.arange(100)], 1), fmt="%d")
    R = tmp_path / "results"
    (R / "fp64_reselect" / "compare").mkdir(parents=True)
    f64 = S["qoi_eul_nt420"].copy()
    f64[[3, 4]] = f64[[4, 3]]
    np.savetxt(R / "fp64_reselect" / "compare" / "qoi_eul_nt420_fp64.txt", np.stack([f64, np.arange(175)], 1),
               fmt="%d", header="fp64")
    cat = ens.build_catalogue(str(D), str(tmp_path / "out"), str(R), manifest=str(R / "none.json"))
    names = [it["name"] for it in cat.items]
    assert names[:4] == ["qoi_eul_nt420", "qoi_lag_nt420", "aqoi_eul_nt256_VP", "aqoi_lag_nt256_VP"]
    assert "doptimal_eul_nt420" not in names and cat.skipped
    it = cat.by_name["aqoi_lag_nt256_VP"]
    assert it["alias_of"] == "aqoi_eul_nt256_VP" and it["sel_alpha"] == 1.0
    f = cat.by_name["f64_qoi_eul_nt420"]
    assert f["precision"] == "fp64" and f["stored"] == "qoi_eul_nt420" and f["alias_of"] is None
    ad = cat.by_name["adhoc175"]
    sp = ens.spec_designs(cat, "lag_nt256_VP", [25, 50, 100, 175])
    byn = {d["name"]: d for d in sp}
    assert "ne_aqoi_lag_nt256_VP__lag_nt256_VP" not in byn  # alias: not evaluated again
    d = byn["ne_qoi_eul_nt420__lag_nt256_VP"]
    assert d["setup"] == "lag_nt256" and d["record"] == [50, 100, 200, 350] and d["seq"][:2] == [int(S["qoi_eul_nt420"][0]), 600 + int(S["qoi_eul_nt420"][0])]
    assert byn["ne_adhoc175__lag_nt256_VP"]["record"] == [350] and ad["full_only"]
    sp = ens.spec_designs(cat, "eul_nt420", [25, 50, 100, 175])
    assert {d["name"]: d for d in sp}["ne_qoi_lag_nt420__eul_nt420"]["record"] == [25, 50, 100, 175]
    # a manifest adds designs; earlier names stay as they were
    man = [{"name": "f64x_qoi_lag_nt420", "stored": "qoi_lag_nt420", "file": "x.txt", "setup": "lag_nt420",
            "objective": "qoi", "velocity": "none", "alpha": None, "differs": True, "k_storage": 175}]
    np.savetxt(R / "x.txt", np.stack([S["qoi_lag_nt420"][::-1], np.arange(175)], 1), fmt="%d")
    json.dump(man, open(R / "m.json", "w"))
    cat2 = ens.build_catalogue(str(D), str(tmp_path / "out"), str(R), manifest=str(R / "m.json"))
    assert [it["name"] for it in cat2.items][: len(names)] == names
    m = cat2.by_name["f64x_qoi_lag_nt420"]
    assert m["precision"] == "fp64" and m["stored"] == "qoi_lag_nt420" and m["sel_tag"] == "lag_nt420"


def test_collector_stats_and_pairs(tmp_path):
    import ensemble_collect as ec

    root = tmp_path
    names = co.ensemble_rhs_names(60, orig=True)
    rng = np.random.default_rng(4)
    cat = {"designs": [
        {"name": "qoi_eul_nt420", "precision": "fp32-selected", "objective": "qoi", "sel_tag": "eul_nt420",
         "sel_alpha": None, "alias_of": None, "stored": None},
        {"name": "qoi_lag_nt420", "precision": "fp32-selected", "objective": "qoi", "sel_tag": "lag_nt420",
         "sel_alpha": None, "alias_of": "qoi_eul_nt420", "stored": None},
        {"name": "f64_qoi_eul_nt420", "precision": "fp64", "objective": "qoi", "sel_tag": "eul_nt420",
         "sel_alpha": None, "alias_of": None, "stored": "qoi_eul_nt420"},
        {"name": "adhoc175", "precision": "fp32-selected", "objective": "adhoc", "sel_tag": None, "sel_alpha": None,
         "alias_of": None, "stored": None}]}
    base = {}
    rows = []
    for dn, ks, off in (("qoi_eul_nt420", [25, 175], 0.0), ("f64_qoi_eul_nt420", [25, 175], 0.01), ("adhoc175", [175], 0.1)):
        recs = []
        for k in ks:
            v = base.setdefault(k, rng.random(len(names)))
            recs.append({"k_channels": k, **{f"qerr_{c}": float(v[i] + off) for i, c in enumerate(names)}})
        rows.append({"name": f"ne_{dn}__eul_nt420", "setup": "eul_nt420", "rhs_names": names, "records": recs,
                     "meta": {"study": "noise_ensemble", "design": dn, "eval_tag": "eul_nt420", "ks": ks,
                              "channels_per_sensor": 1}})
    d = root / "noise_ensemble" / "pressure_only" / "runs"
    d.mkdir(parents=True)
    with open(d / "results_g0.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    pe_ = {"eul_nt420/ens/ne_qoi_eul_nt420__eul_nt420/25": {f"m_int_rel_err_{c}": 0.5 for c in names}}
    json.dump({"errors": pe_}, open(root / "noise_ensemble" / "pressure_only" / "param_errors_x.json", "w"))
    out = root / "noise_ensemble_a1"
    res = ec.collect(str(root), "1", cat, str(out))
    import csv

    st = list(csv.DictReader(open(out / "ensemble_stats.csv")))
    r = [x for x in st if x["design"] == "qoi_eul_nt420" and x["k"] == "25" and x["metric"] == "qerr"][0]
    x = base[25][:60]
    assert abs(float(r["mean"]) - x.mean()) < 1e-9 and int(r["n"]) == 60 and int(r["n_50"]) == 50
    assert abs(float(r["mean_50"]) - x[:50].mean()) < 1e-9 and abs(float(r["std"]) - x.std(ddof=1)) < 1e-9
    assert abs(float(r["p95"]) - np.percentile(x, 95)) < 1e-9
    assert abs(float(r["clean"]) - base[25][60]) < 1e-9 and abs(float(r["orig"]) - base[25][61]) < 1e-9
    assert any(x["design"] == "qoi_lag_nt420" and x["alias_of"] == "qoi_eul_nt420" for x in st)
    assert any(x["metric"] == "m_int_rel_err" for x in st)
    pr = list(csv.DictReader(open(out / "ensemble_paired.csv")))
    f = [x for x in pr if x["kind"] == "fp64_minus_fp32" and x["k"] == "25" and x["metric"] == "qerr"][0]
    assert abs(float(f["mean"]) - 0.01) < 1e-9 and float(f["frac_sign_of_mean"]) == 1.0
    a = [x for x in pr if x["kind"] == "minus_adhoc175" and x["design"] == "qoi_eul_nt420"]
    assert [x["k"] for x in a if x["metric"] == "qerr"] == ["175"] and abs(float(a[0]["mean"]) + 0.1) < 1e-9
    el = [x for x in pr if x["kind"] == "eul_minus_lag" and x["metric"] == "qerr"]
    assert el and all(abs(float(x["mean"])) < 1e-12 for x in el)  # alias: identical values
    ec.readme(str(root), "1", cat, res, str(out), None)
    assert (out / "README.md").exists()


def test_write_y_names_round_trip(tmp_path):
    names = co.ensemble_rhs_names(3, orig=True)
    d = {"name": "ne_x__eul_nt3", "seq": [4, 9], "group": "ens"}
    ys = {1: np.arange(3.0 * 5).reshape(3, 5), 2: np.arange(6.0 * 5).reshape(6, 5)}
    es.write_y(str(tmp_path), "eul_nt3", 3, "eul", d, ys, {}, 1.0, names)
    js = json.load(open(tmp_path / "y" / "ne_x__eul_nt3.json"))
    assert js["rhs_names"] == names
    cf = pe.load_configs([str(tmp_path / "y" / "ne_x__eul_nt3.json")])
    assert [c["name"] for c in cf] == ["eul_nt3/ens/ne_x__eul_nt3/1", "eul_nt3/ens/ne_x__eul_nt3/2"]
    assert cf[1]["rhs"] == names and np.array_equal(cf[1]["y"].reshape(6, 5), ys[2])
    # two columns: the json is as before (no rhs_names key)
    es.write_y(str(tmp_path), "eul_nt3", 3, "eul", dict(d, name="two"), {1: np.zeros((3, 2))}, {}, 1.0, ["noisy", "clean"])
    assert "rhs_names" not in json.load(open(tmp_path / "y" / "two.json"))


def test_velonly_specs_and_collector(tmp_path):
    """Velocity-only designs: specs (velocity channels only, own window, eval tag vel_only_nt<T>), the collector's
    statistics and the paired-by-draw differences against the p+v and pressure-only designs (other evaluation
    tags), sign fractions and first-50 subsets."""
    import csv

    import ensemble_collect as ec
    import ensemble_specs as ens

    root = tmp_path
    rng = np.random.default_rng(6)
    D = root / "vel_only_a0.0154" / "designs"
    D.mkdir(parents=True)
    seqs = {}
    for br in ("gV_aqoi", "geo"):
        seqs[br] = rng.choice(600, 175, replace=False)
        np.savetxt(D / f"{br}_eul_nt256.txt", np.stack([seqs[br], np.arange(175)], 1), fmt="%d", header="x")
    n, sk = ens.write_velonly(str(root), "0.0154", [25, 175])
    assert n == 2 and {x["name"] for x in sk} >= {"gV_qoi_nt256", "gV_aqoi_nt420"}
    sp = json.load(open(root / "noise_ensemble_a0.0154" / "specs" / "ens_velonly_nt256.json"))["designs"]
    d = {x["name"]: x for x in sp}["ne_gV_aqoi_nt256__vel_only_nt256"]
    assert d["setup"] == "eul_nt256" and d["seq"] == [600 + int(j) for j in seqs["gV_aqoi"]]
    assert min(d["seq"]) >= 600 and d["record"] == d["solve"] == [25, 175]
    assert d["meta"]["eval_tag"] == "vel_only_nt256" and d["meta"]["channels_per_sensor"] == 1
    assert json.load(open(root / "noise_ensemble_a0.0154" / "specs" / "ens_velonly_nt420.json"))["designs"] == []
    # results: velocity-only (own directory), p+v (alpha directory) and pressure-only designs
    names = co.ensemble_rhs_names(60, orig=True)
    cat = {"designs": [
        {"name": n_, "precision": p_, "objective": "aqoi", "sel_tag": t_, "sel_alpha": a_, "alias_of": None,
         "stored": None}
        for n_, p_, t_, a_ in (("f64_aqoi_eul_nt256_VP_vnr0.0154", "fp64", "eul_nt256_VP", 0.0154),
                               ("f64_aqoi_eul_nt256_VP", "fp64", "eul_nt256_VP", 1.0),
                               ("a0154_aqoi_eul_nt256_VP", "fp32-selected", "eul_nt256_VP", 0.0154),
                               ("f64_aqoi_eul_nt256", "fp64", "eul_nt256", None),
                               ("aqoi_eul_nt256", "fp32-selected", "eul_nt256", None))]}
    vals = {}

    def write_rows(d_, rows_):
        d_.mkdir(parents=True, exist_ok=True)
        with open(d_ / "results_g0.jsonl", "w") as f:
            for r in rows_:
                f.write(json.dumps(r) + "\n")

    def row(dn, tag, setup, cps, off):
        v = vals.setdefault(dn, rng.random(len(names)) + off)
        return {"name": f"ne_{dn}__{tag}", "setup": setup, "rhs_names": names,
                "records": [{"k_channels": 175 * cps, **{f"qerr_{c}": float(v[i]) for i, c in enumerate(names)}}],
                "meta": {"study": "noise_ensemble", "design": dn, "eval_tag": tag, "ks": [175],
                         "channels_per_sensor": cps}}

    A = root / "noise_ensemble_a0.0154"
    write_rows(A / "velonly" / "runs", [row("gV_aqoi_nt256", "vel_only_nt256", "eul_nt256", 1, 0.0),
                                        row("geo_nt256", "vel_only_nt256", "eul_nt256", 1, 0.0)])
    write_rows(A / "runs", [row(n_, "eul_nt256_VP", "eul_nt256", 2, -1.0) for n_ in
                            ("f64_aqoi_eul_nt256_VP_vnr0.0154", "f64_aqoi_eul_nt256_VP", "a0154_aqoi_eul_nt256_VP")])
    write_rows(root / "noise_ensemble" / "pressure_only" / "runs",
               [row(n_, "eul_nt256", "eul_nt256", 1, 0.25) for n_ in ("f64_aqoi_eul_nt256", "aqoi_eul_nt256")])
    pe_ = {"eul_nt256/ens/ne_gV_aqoi_nt256__vel_only_nt256/175": {f"m_int_rel_err_{c}": 0.5 for c in names}}
    json.dump({"errors": pe_}, open(A / "velonly" / "param_errors_x.json", "w"))
    res = ec.collect(str(root), "0.0154", cat, str(A))
    st = list(csv.DictReader(open(A / "ensemble_stats.csv")))
    r = [x for x in st if x["eval_tag"] == "vel_only_nt256" and x["design"] == "gV_aqoi_nt256" and x["metric"] == "qerr"]
    assert len(r) == 1 and r[0]["k"] == "175" and r[0]["sel_alpha"] == "0.0154" and r[0]["precision"] == "fp64"
    assert abs(float(r[0]["orig"]) - vals["gV_aqoi_nt256"][61]) < 1e-9
    assert any(x["design"] == "gV_aqoi_nt256" and x["metric"] == "m_int_rel_err" for x in st)
    pr = list(csv.DictReader(open(A / "ensemble_paired.csv")))
    vo = {(x["kind"], x["metric"]): x for x in pr if x["kind"].startswith("velonly")}
    assert {k for k, m in vo} == {"velonly_minus_VP", "velonly_minus_VP_fp32", "velonly_minus_P",
                                  "velonly_minus_P_fp32", "velonly_minus_geo"}
    x = vo[("velonly_minus_VP", "qerr")]
    assert x["minus"] == "f64_aqoi_eul_nt256_VP_vnr0.0154" and x["minus_eval_tag"] == "eul_nt256_VP"
    assert x["eval_tag"] == "vel_only_nt256" and x["k"] == "175"
    dd = vals["gV_aqoi_nt256"][:60] - vals["f64_aqoi_eul_nt256_VP_vnr0.0154"][:60]
    assert abs(float(x["mean"]) - dd.mean()) < 1e-9 and abs(float(x["std"]) - dd.std(ddof=1)) < 1e-9
    assert abs(float(x["p05"]) - np.percentile(dd, 5)) < 1e-9 and abs(float(x["mean_50"]) - dd[:50].mean()) < 1e-9
    assert float(x["frac_sign_of_mean"]) == pytest.approx(np.mean(np.sign(dd) == np.sign(dd.mean())))
    assert float(x["frac_sign_of_mean"]) == 1.0   # offsets: velocity-only above p+v in every draw
    assert vo[("velonly_minus_VP_fp32", "qerr")]["minus"] == "a0154_aqoi_eul_nt256_VP"
    assert vo[("velonly_minus_P", "qerr")]["minus"] == "f64_aqoi_eul_nt256"
    assert vo[("velonly_minus_P", "qerr")]["minus_eval_tag"] == "eul_nt256"
    assert vo[("velonly_minus_P_fp32", "qerr")]["minus"] == "aqoi_eul_nt256"
    assert vo[("velonly_minus_geo", "qerr")]["minus"] == "geo_nt256"
    # the generic kinds are not formed for velocity-only designs; other rows carry minus_eval_tag = eval_tag
    assert not any(x["design"] == "gV_aqoi_nt256" and not x["kind"].startswith("velonly") for x in pr)
    assert all(x["minus_eval_tag"] == x["eval_tag"] for x in pr if not x["kind"].startswith("velonly"))
    ec.readme(str(root), "0.0154", cat, res, str(A), None)
    txt = open(A / "README.md").read()
    assert "## Velocity-only designs" in txt and "| velonly_minus_VP | gV_aqoi_nt256 | f64_aqoi_eul_nt256_VP_vnr0.0154 |" in txt
