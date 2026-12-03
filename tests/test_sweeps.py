"""mixed_obs sweep tooling: coalesced K / B reads, the fixed-design evaluator (eval_sets.py) against
dense fp64 brute force (values, realised QoI errors, window / forecast split, K^-1 d, velocity
elimination), and the design lists of sweep_specs.py (random subsets, loss draws, orders)."""
import glob
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "mixed_obs"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import channel_ops as co  # noqa: E402
import eval_sets as es  # noqa: E402
import sweep_specs as ss  # noqa: E402
from test_block_greedy import Mixed, rel  # noqa: E402
from test_select_velocity import N, NQ, NTQ, VARIANTS, Synth  # noqa: E402


# ---------------------------------------------------------------------------------------------
def test_coalesce_runs():
    P = [0, 1, 2, 7, 8, 20, 26, 40]
    assert co.coalesce_runs(P, None) == [(0, 41, 0, 8)]
    assert co.coalesce_runs(P, 0) == [(0, 3, 0, 3), (7, 9, 3, 5), (20, 21, 5, 6), (26, 27, 6, 7), (40, 41, 7, 8)]
    assert co.coalesce_runs(P, 5) == [(0, 9, 0, 5), (20, 27, 5, 7), (40, 41, 7, 8)]
    with pytest.raises(AssertionError):
        co.coalesce_runs([3, 1], 2)


class FakeFlat(co.CascadiaOps):
    """CascadiaOps read paths on small raw files (no Cascadia data)."""

    def __init__(self, tmp, n, nt, nqt, NT=co.NT_FULL, seed=0):
        rng = np.random.default_rng(seed)
        self.n, self.nt, self.N, self.nqt, self.pressure = n, nt, n * NT, nqt, "eul"
        self.K = rng.standard_normal((self.N, self.N))
        self.B = rng.standard_normal((nqt, self.N))  # QoI-major
        kp, bp = os.path.join(tmp, "K.bin"), os.path.join(tmp, "B.bin")
        with open(kp, "wb") as f:
            f.write(b"\0" * 24)
            f.write(self.K.tobytes())
        with open(bp, "wb") as f:
            f.write(self.B.tobytes())
        self.kfd, self.k_off = os.open(kp, os.O_RDONLY), 24
        self.bfd, self.b_off = os.open(bp, os.O_RDONLY), 0
        self.pool = ThreadPoolExecutor(4)
        self.cache_b = False


@pytest.mark.parametrize("gap", [None, 0, 1, 4])
def test_flat_reads_exact_columns(tmp_path, gap, monkeypatch):
    monkeypatch.setattr(co, "NT_FULL", 7)
    f = FakeFlat(str(tmp_path), n=9, nt=5, nqt=6, NT=7)
    f.max_gap = gap
    NT, nt = 7, 5
    P = [0, 2, 3, 7, 8]
    cols = np.concatenate([np.arange(j * NT, j * NT + nt) for j in P])
    for i in (0, 3, 8):
        ref = f.K[i * NT : i * NT + nt][:, cols]
        assert np.array_equal(f.pp_rows(i, P), ref)
        f.prefetch(i, P)
        assert np.array_equal(f.pp_rows(i, P), ref)  # served by the prefetch
    assert not f._pf
    assert np.array_equal(f.bp_rows(P), f.B[:, cols].T)
    f.cache_b = True  # all sensors read once, then indexed
    assert np.array_equal(f.bp_rows(P), f.B[:, cols].T) and f._bcache.shape == (9 * nt, 6)
    assert np.array_equal(f.bp_rows([1, 4]), f.B[:, np.r_[7:12, 28:33]].T)


def test_cached_lagrangian_b_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(co, "NT_FULL", 7)
    f = FakeFlat(str(tmp_path), n=9, nt=5, nqt=2 * 7, NT=7)
    f.pressure, f.max_gap = "lag", 4
    f.aq_np = np.random.default_rng(3).standard_normal((2, 9, 7))
    ref = f.bp_rows([0, 3, 8])
    f.cache_b = True
    assert np.allclose(f.bp_rows([0, 3, 8]), ref, rtol=0, atol=1e-13)


# ---------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def mixed():
    return {name: Mixed(Synth(nt, rg)) for name, (nt, rg) in VARIANTS.items()}


def test_window_split_layout():
    m = es.window_split(3, 2, ntq=5)
    assert m.tolist() == [False, False, False, True, True] * 2
    qt = np.arange(1.0, 11.0)
    q = np.stack([qt * 0.9, qt], -1)
    out = es.split_metrics(qt, q, np.ones(10), 2 * np.ones(10), m)
    assert abs(out["qerr_fc_noisy"] - 0.1) < 1e-14 and out["qerr_fc_clean"] == 0.0
    assert out["qvar_fc"] == 0.5 and out["qvar_win"] == 0.5
    assert "qerr_fc_noisy" not in es.split_metrics(qt, q, np.ones(10), np.ones(10), np.zeros(10, bool))


def test_assign_balances_and_is_deterministic():
    costs = [5, 1, 9, 3, 3, 7, 2]
    a = es.assign(costs, 3)
    assert sorted(sum(a, [])) == list(range(7)) and a == es.assign(costs, 3)
    loads = [sum(costs[i] for i in g) for g in a]
    assert max(loads) - min(loads) <= max(costs)


def brute_split(mx, seq, nt):
    ref = mx.brute(seq)
    sy = mx.sy
    F, _ = mx.rows(seq)
    K = np.eye(F.shape[0]) + sy.s * F @ sy.G1 @ F.T
    B = F @ sy.G1 @ sy.Fq.T
    post = np.diag(sy.Gq) - sy.s * np.einsum("ij,ij->j", B, np.linalg.solve(K, B))
    mask = es.window_split(nt, NQ, NTQ)
    return ref, es.split_metrics(mx.q_true, ref["q"], post, np.diag(sy.Gq), mask)


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_evaluate_matches_brute_force(mixed, variant):
    mx = mixed[variant]
    nt = mx.sy.nt
    seq = [5, 2, N + 7, 9, 0, N + 0, 11]
    d = {"name": "x", "seq": seq, "record": [2, 4, 7], "solve": [4, 7], "keep_q": True}
    res, ys, extra, qd = es.evaluate(mx.ops(), d)
    assert [r["k_channels"] for r in res["records"]] == [2, 4, 7] and not extra
    for r in res["records"]:
        ref, sp = brute_split(mx, seq[: r["k_channels"]], nt)
        for o in ("doptimal", "aqoi", "qoi"):
            assert rel(r[o], ref[o]) < 1e-9
        assert abs(r["qerr_noisy"] - ref["qerr"][0]) < 1e-10
        for key, v in sp.items():
            assert abs(r[key] - v) < 1e-9, key
        assert ("qerr_fc_noisy" in r) == (nt < NTQ)
    for kp in (4, 7):
        yref = mx.brute(seq[:kp])["y"]
        assert np.allclose(ys[kp], yref, rtol=1e-9, atol=1e-11 * np.abs(yref).max())
        assert np.allclose(res["qerr_from_y"][str(kp)], mx.brute(seq[:kp])["qerr"], atol=1e-10)
    ref = mx.brute(seq)
    assert np.allclose(qd["q_map"], ref["q"], rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_evaluate_velocity_eliminated_design(mixed, variant):
    """A PV design (velocity at the design sensors, eliminated exactly) equals the explicit
    joint design; its y holds the velocity rows too."""
    mx = mixed[variant]
    nt = mx.sy.nt
    S = [7, 2, 10, 4]
    d = {"name": "pv", "seq": S, "vcond": sorted(S), "record": "all", "solve": "last"}
    res, ys, extra, _ = es.evaluate(mx.ops(), d)
    explicit = [N + j for j in sorted(S)] + S
    for k, r in enumerate(res["records"], 1):
        ref, sp = brute_split(mx, [N + j for j in sorted(S)] + S[:k], nt)
        for o in ("doptimal", "aqoi", "qoi", "qvar"):
            v = ref[o] if o != "qvar" else 1 - mx.sy.s * ref["aqoi"] / np.trace(mx.sy.Gq)
            assert rel(r[o], v) < 1e-9, (k, o)
        assert abs(r["qerr_clean"] - ref["qerr"][1]) < 1e-10
        for key, v in sp.items():
            assert abs(r[key] - v) < 1e-9, key
    yref = mx.brute(explicit)["y"]
    ch, yv = extra[len(S)]
    assert ch == [N + j for j in sorted(S)]
    assert np.allclose(yv, yref[: len(S) * nt], rtol=1e-9, atol=1e-11 * np.abs(yref).max())
    assert np.allclose(ys[len(S)], yref[len(S) * nt :], rtol=1e-9, atol=1e-11 * np.abs(yref).max())
    # velocity lost at some sensors, pressure everywhere (sensor-loss "vfail")
    keep = [2, 10]
    res, _, _, _ = es.evaluate(mx.ops(), {"name": "vf", "seq": S, "vcond": keep, "record": "last"})
    ref = mx.brute([N + j for j in keep] + S)
    assert rel(res["records"][-1]["aqoi"], ref["aqoi"]) < 1e-9
    assert abs(res["records"][-1]["qerr_noisy"] - ref["qerr"][0]) < 1e-10


def test_reverse_order_gives_top_r_removals(mixed):
    mx = mixed["lag_trunc"]
    S = [3, 8, 1, 10, 6, 0]
    res, _, _, _ = es.evaluate(mx.ops(), {"name": "top", "seq": S[::-1], "record": [len(S) - r for r in (1, 2, 4)]})
    for r, rec in zip((4, 2, 1), res["records"]):
        ref = mx.brute(S[r:])
        assert rel(rec["doptimal"], ref["doptimal"]) < 1e-9 and abs(rec["qerr_noisy"] - ref["qerr"][0]) < 1e-10


# ---------------------------------------------------------------------------------------------
def test_random_subsets_and_draws_are_fixed():
    a, b = ss.random_subsets(n=5, size=175), ss.random_subsets(n=5, size=175)
    assert np.array_equal(a, b) and a.shape == (5, 175)
    for row in a:
        assert len(set(row.tolist())) == 175 and row.min() >= 0 and row.max() < 600 and np.all(np.diff(row) > 0)
    assert not np.array_equal(a[0], a[1])
    d = ss.loss_draws()
    assert set(d) == set(ss.R_LOSS)
    for r, D in d.items():
        assert D.shape == (ss.N_DRAWS, r) and all(len(set(x)) == r and max(x) < 175 for x in D.tolist())
    assert np.array_equal(d[40], ss.loss_draws()[40])


@pytest.fixture
def designs_dir(tmp_path):
    rng = np.random.default_rng(1)
    names = ["uniform175"] + [f"{o}_{t}" for o in ss.OBJS for t in ss.TAGS]
    for nm in names:
        S = rng.choice(600, 175, replace=False)
        np.savetxt(tmp_path / f"{nm}.txt", np.stack([S, np.arange(175)], 1), fmt="%d")
    return str(tmp_path)


def test_design_lists(designs_dir):
    S = ss.order("aqoi_lag_nt420_VP", designs_dir)
    kd = {d["name"]: d for d in ss.k_designs("lag_nt420_VP", designs_dir)}
    d = kd["k_aqoi_lag_nt420_VP"]
    assert d["setup"] == "lag_nt420" and d["seq"][:4] == [S[0], 600 + S[0], S[1], 600 + S[1]]
    assert d["record"][-1] == 350 and d["solve"] == [2 * k for k in ss.KS]
    assert ss.k_designs("eul_nt256", designs_dir)[0]["record"] == "all"
    draws = ss.loss_draws()
    ld = ss.loss_designs("eul_nt256_VP", designs_dir, draws)
    by = {d["name"]: d for d in ld}
    base = ss.order("doptimal_eul_nt256_VP", designs_dir)
    x = by["l_eul_nt256_VP_doptimal_rand_r10_03"]
    lost = set(np.sort(base)[draws[10][3]].tolist())
    assert len(x["seq"]) == 165 and x["seq"] == [c for c in base if c not in lost] and x["vcond"] == sorted(x["seq"])
    v = by["l_eul_nt256_VP_doptimal_vfail_r10_03"]
    assert v["seq"] == base and v["vcond"] == sorted(x["seq"])
    assert by["l_eul_nt256_VP_aqoi_top_r5"]["seq"] == ss.order("aqoi_eul_nt256_VP", designs_dir)[5:]
    adhoc = [by[f"l_eul_nt256_VP_adhoc175_rand_r5_{j:02d}"]["seq"] for j in range(3)]
    ldP = {d["name"]: d for d in ss.loss_designs("lag_nt420", designs_dir, draws)}
    assert [ldP[f"l_lag_nt420_adhoc175_rand_r5_{j:02d}"]["seq"] for j in range(3)] == adhoc  # same draws
    top = ldP["l_lag_nt420_aqoi_top"]
    assert top["seq"] == ss.order("aqoi_lag_nt420", designs_dir)[::-1] and top["record"] == [170, 165, 155, 135]
    assert "vcond" not in top
    w = ss.window_designs("eul", designs_dir)
    assert len(w) == len(ss.WINDOWS) * 6 * 2
    wd = {d["name"]: d for d in w}
    assert wd["w_eul_T90_PV_aqoi256"]["seq"] == ss.order("aqoi_eul_nt256_VP", designs_dir)
    assert wd["w_eul_T90_PV_aqoi256"]["setup"] == "eul_nt90" and wd["w_eul_T90_P_all600"]["seq"] == list(range(600))
    c = ss.continue_spec("lag_nt420", designs_dir)
    assert c["groups"][0]["forced"] == ss.order("aqoi_lag_nt420", designs_dir)


# ---------------------------------------------------------------------------------------------
def alpha_ops(mx, alpha):
    sy = mx.sy
    return co.DenseOps(sy.C, sy.B, n=N, nt=sy.nt, s=sy.s, a=sy.a - sy.rg * sy.gamma[:, :, None], gamma=sy.gamma,
                       aq=sy.aq, Gq=sy.Gq, data_p=mx.dp, data_v=mx.dv, q_true=mx.q_true, vel_noise_ratio=alpha)


def brute_alpha(mx, seq, alpha):
    """Dense posterior with noise covariance blockdiag(I, alpha I) on the (pressure, velocity) rows:
    whitened rows W F, W d with W = 1 (pressure) or alpha^-1/2 (velocity)."""
    sy = mx.sy
    F, d = mx.rows(seq)
    wv = np.concatenate([np.full(sy.nt, 1.0 if c < N else alpha ** -0.5) for c in seq])
    F, d = F * wv[:, None], d * wv[:, None]
    K = np.eye(F.shape[0]) + sy.s * F @ sy.G1 @ F.T
    B = F @ sy.G1 @ sy.Fq.T
    red = B.T @ np.linalg.solve(K, B)
    y = np.linalg.solve(K, d)
    q = sy.s * B.T @ y
    m = sy.s * sy.G1 @ F.T @ y  # parameter MAP
    # the same MAP from the unwhitened rows: m = s G1 F^T (W y)
    m2 = sy.s * sy.G1 @ mx.rows(seq)[0].T @ (wv[:, None] * y)
    assert np.allclose(m, m2)
    return dict(doptimal=np.linalg.slogdet(K)[1], aqoi=np.trace(red),
                qoi=np.linalg.slogdet(sy.Gq)[1] - np.linalg.slogdet(sy.Gq - sy.s * red)[1], y=y, q=q,
                qerr=np.linalg.norm(mx.q_true[:, None] - q, axis=0) / np.linalg.norm(mx.q_true), wv=wv)


@pytest.mark.parametrize("variant", list(VARIANTS))
@pytest.mark.parametrize("alpha", [0.0154, 3.0])
def test_velocity_noise_ratio_matches_brute_force(mixed, variant, alpha):
    import block_greedy as bg
    import velocity_cond as vc

    mx = mixed[variant]
    nt = mx.sy.nt
    seq = [N + 3, 5, 2, N + 7, N + 5, 9, 0, N + 0, 11]
    st = bg.BlockGreedy(alpha_ops(mx, alpha), list(range(2 * N)), kmax=len(seq))
    recs = bg.run_sequence(st, forced=seq)
    for k, r in enumerate(recs, 1):
        ref = brute_alpha(mx, seq[:k], alpha)
        for o in ("doptimal", "aqoi", "qoi"):
            assert rel(r[o], ref[o]) < 1e-9, (k, o)
        assert abs(r["qerr_noisy"] - ref["qerr"][0]) < 1e-9
    ys = st.solve_prefixes([len(seq)])
    ref = brute_alpha(mx, seq, alpha)
    assert np.allclose(ys[len(seq)], ref["y"], rtol=1e-9, atol=1e-11 * np.abs(ref["y"]).max())
    # greedy picks among all channels
    st = bg.BlockGreedy(alpha_ops(mx, alpha), list(range(2 * N)), kmax=5)
    got = [r["channel"] for r in bg.run_sequence(st, objective="aqoi", candidates=list(range(2 * N)), budget=5)]
    want = []
    for _ in range(5):
        sc = [(brute_alpha(mx, want + [c], alpha)["aqoi"], -c) for c in range(2 * N) if c not in want]
        want.append(-max(sc)[1])
    assert got == want
    # velocity eliminated exactly (PV designs), with its velocity-row solution
    S = [7, 2, 10, 4]
    res, ys, extra, _ = es.evaluate(alpha_ops(mx, alpha), {"name": "pv", "seq": S, "vcond": sorted(S),
                                                           "record": "last", "solve": "last"})
    explicit = [N + j for j in sorted(S)] + S
    ref = brute_alpha(mx, explicit, alpha)
    for o in ("doptimal", "aqoi", "qoi"):
        assert rel(res["records"][-1][o], ref[o]) < 1e-9
    assert abs(res["records"][-1]["qerr_clean"] - ref["qerr"][1]) < 1e-9
    ch, yv = extra[len(S)]
    assert np.allclose(yv, ref["y"][: len(S) * nt], rtol=1e-9, atol=1e-11 * np.abs(ref["y"]).max())
    assert isinstance(vc.VelocityConditioned(alpha_ops(mx, alpha), S), vc.VelocityConditioned)


def test_velocity_noise_ratio_one_is_identity(mixed):
    """alpha = 1 leaves every operator block, value and solution bit-identical to the default."""
    import block_greedy as bg

    mx = mixed["lag_trunc"]
    o0, o1 = mx.ops(), alpha_ops(mx, 1.0)
    cols = [1, 4, N + 0, N + 4]
    for c in (4, N + 4):
        assert torch_equal(o0.k_rows(c, cols), o1.k_rows(c, cols))
    assert torch_equal(o0.k_diag(cols), o1.k_diag(cols)) and torch_equal(o0.b_rows(cols), o1.b_rows(cols))
    assert np.array_equal(o0.data_v, o1.data_v)
    seq = [N + 3, 5, N + 7, 0]
    r0 = bg.run_sequence(bg.BlockGreedy(o0, sorted(seq), kmax=4), forced=seq)
    r1 = bg.run_sequence(bg.BlockGreedy(o1, sorted(seq), kmax=4), forced=seq)
    for a, b in zip(r0, r1):
        assert all(a[k] == b[k] for k in ("doptimal", "aqoi", "qoi", "qerr_noisy", "qerr_clean"))


def torch_equal(a, b):
    import torch

    return bool(torch.equal(a, b))


def test_param_error_scales_whitened_velocity_rows():
    import param_error as pe

    y = np.arange(1.0, 2 * 3 * 2 + 1).reshape(2, 3, 2)  # 2 channels (pressure 5, velocity 600 + 7), nt 3, 2 rhs
    base = dict(nt=3, channels=np.array([5, 607]), y=y, lag=False)
    Xp1, Y1 = pe.build_inputs([dict(base)])
    Xp2, Y2 = pe.build_inputs([dict(base, vw=0.0154 ** -0.5)])
    assert np.array_equal(Xp1, Xp2)
    assert np.allclose(Y2[:, 7, :3], 0.0154 ** -0.5 * Y1[:, 7, :3]) and np.abs(Y1[:, 7, :3]).sum() > 0


def test_collect_percentile_and_dedupe(tmp_path):
    import sweep_collect as sc

    pc, z = sc.pct_z(1.0, [0.0, 2.0, 3.0, 4.0], lower_better=True)
    assert pc == 75.0 and abs(z - (1.0 - 2.25) / np.std([0, 2, 3, 4], ddof=1)) < 1e-12
    pc, _ = sc.pct_z(1.0, [0.0, 1.0, 2.0, 3.0], lower_better=False)
    assert pc == 37.5  # better than 1 of 4, tied with 1
    assert sc.pct_z(float("nan"), [1.0], True) == (None, None)
    p = tmp_path / "results_g0.jsonl"
    p.write_text('{"name": "a", "v": 1}\n{"name": "b", "v": 2}\n{"name": "a", "v": 3}\n{"name": "c", "v"\n')
    rows = sc.read_jsonl([str(p)])
    assert set(rows) == {"a", "b"} and rows["a"]["v"] == 1


# ---------------------------------------------------------------------------------------------
def write_manifest(tmp_path, designs_dir, entries):
    out = []
    for name, obj, setup, vel, alpha, differs, seq, *sup in entries:
        f = tmp_path / f"{name}.txt"
        np.savetxt(f, np.stack([seq, np.arange(len(seq))], 1), fmt="%d", header="fp64 re-selection")
        stored = f"{obj}_{ss.setup_of(setup)[0]}" + ("_VP" if vel == "paired" else "")
        out.append({"name": name, "stored": stored, "file": str(f), "setup": setup, "objective": obj, "velocity": vel,
                    "alpha": alpha, "differs": differs, "first_diff_k": 3 if differs else None, "k_storage": 7,
                    "route": "test", "machine": "test", "m_storage": None, "superseded": bool(sup and sup[0])})
    p = tmp_path / "manifest.json"
    p.write_text(__import__("json").dumps(out))
    return str(p)


def test_fp64_additions(tmp_path, designs_dir):
    """The fp64 additions use the stored designs' rules (draw positions, top-r, prefixes, PV pairs); entries that
    do not differ, alpha = 0.0154 paired re-selections and non-sweep objectives are skipped."""
    rng = np.random.default_rng(7)
    sP, sV = rng.choice(600, 175, replace=False).tolist(), rng.choice(600, 175, replace=False).tolist()
    st = ss.order("doptimal_lag_nt420", designs_dir)
    perm = st[:29] + st[30:31] + st[29:30] + st[31:]  # same set, orders differ from k = 30 on
    man = write_manifest(tmp_path, designs_dir, [
        ("f64_qoi_eul_nt420", "qoi", "eul_nt420", "none", None, True, sP),
        ("f64_qoi_lag_nt256_VP", "qoi", "lag_nt256_VP", "paired", 1, True, sV),
        ("f64_qoi_lag_nt256_VP_vnr0.0154", "qoi", "lag_nt256", "paired", 0.0154, True, sV),
        ("f64_aqoi_eul_nt256", "aqoi", "eul_nt256", "none", None, False, ss.order("aqoi_eul_nt256", designs_dir)),
        ("f64_adisp_eul_nt420", "adisp", "eul_nt420", "none", None, True, sP),
        ("f64_doptimal_lag_nt420", "doptimal", "lag_nt420", "none", None, False, perm),
        ("f64_aqoi_lag_nt420", "aqoi", "lag_nt420", "none", None, True, sP, True)])
    used, skipped = ss.fp64_entries(man, designs=designs_dir)
    assert [e["name"] for e in used] == ["f64_qoi_eul_nt420", "f64_qoi_lag_nt256_VP", "f64_doptimal_lag_nt420"]
    assert len(skipped) == 4 and used[0]["seq"] == sP and used[1]["tag"] == "lag_nt256_VP"
    assert [e["scope"] for e in used] == ["all", "all", "order"] and used[2]["order_first_diff"] == 30
    assert {x["name"]: x["reason"] for x in skipped}["f64_aqoi_lag_nt420"] == "superseded"
    # same sensor set, other order: error vs k, intact base and top-r only; no window network
    od = used[2]
    assert ss.fp64_window_designs("lag", [od]) == [] and len(ss.fp64_k_designs("lag_nt420", [od])) == 1
    assert [d["meta"]["kind"] for d in ss.fp64_loss_designs("lag_nt420", [od], ss.loss_draws())] == ["none", "top"]
    used = used[:2]
    # error vs k: same prefixes as the stored design's k_design
    kd = ss.fp64_k_designs("eul_nt420", used)
    ref = ss.k_design("x", "eul_nt420", sP, {})
    assert len(kd) == 1 and kd[0]["name"] == "k_f64_qoi_eul_nt420" and kd[0]["seq"] == sP
    assert kd[0]["record"] == ref["record"] == "all" and kd[0]["solve"] == ss.KS
    assert kd[0]["meta"]["precision"] == "fp64" and kd[0]["meta"]["objective"] == "qoi"
    kv = ss.fp64_k_designs("lag_nt256_VP", used)[0]
    assert kv["seq"][:2] == [sV[0], 600 + sV[0]] and kv["solve"] == [2 * k for k in ss.KS]
    # sensor loss: the stored base's rule applied to the fp64 base; with the stored sequence it gives the stored designs
    draws = ss.loss_draws()
    stored = {d["name"]: d for d in ss.loss_designs("eul_nt420", designs_dir, draws, ("qoi",))}
    same = [dict(used[0], seq=ss.order("qoi_eul_nt420", designs_dir))]
    for d in ss.fp64_loss_designs("eul_nt420", same, draws):
        s = stored[d["name"].replace("_f64_qoi_", "_qoi_")]
        assert d["seq"] == s["seq"] and d.get("record") == s.get("record") and d["meta"]["base"] == "qoi"
    lp = {d["name"]: d for d in ss.fp64_loss_designs("eul_nt420", used, draws)}
    assert len(lp) == 1 + 4 * ss.N_DRAWS + 1
    lost = set(np.sort(sP)[draws[20][4]].tolist())
    assert lp["l_eul_nt420_f64_qoi_rand_r20_04"]["seq"] == [c for c in sP if c not in lost]
    assert lp["l_eul_nt420_f64_qoi_top"]["seq"] == sP[::-1]
    lv = {d["name"]: d for d in ss.fp64_loss_designs("lag_nt256_VP", used, draws)}
    assert len(lv) == 1 + 2 * 4 * ss.N_DRAWS + 2 * 4 and lv["l_lag_nt256_VP_f64_qoi_top_r5"]["seq"] == sV[5:]
    # window: P network for the pressure-only re-selection, PV network for the paired one
    we = {d["name"]: d for d in ss.fp64_window_designs("eul", used)}
    wl = {d["name"]: d for d in ss.fp64_window_designs("lag", used)}
    assert len(we) == len(wl) == len(ss.WINDOWS)
    d = we["w_eul_T90_P_f64_qoi420"]
    assert d["seq"] == sP and d["setup"] == "eul_nt90" and d["meta"]["network"] == "qoi420" and d["keep_q"]
    assert wl["w_lag_T300_PV_f64_qoi256"]["vcond"] == sorted(sV)
    # prep: all designs at alpha 0.0154; velocity only (the others seeded) elsewhere; a changed file is refused
    out = str(tmp_path / "s2")
    ss.main_fp64(out, man, ss.OBJS, False, designs_dir)
    import json

    bk = json.load(open(f"{out}/specs/fp64_designs.json"))
    assert bk["used"][0]["n_designs"] == {"window": 11, "error_vs_k": 1, "loss": 82}
    n = sum(len(json.load(open(p))["designs"]) for p in glob.glob(f"{out}/specs/*.json") if "fp64_designs" not in p)
    assert n == 11 + 1 + 82 + 11 + 1 + 169 + 1 + 2
    out1 = str(tmp_path / "s2a1")
    ss.main_fp64(out1, man, ss.OBJS, True, designs_dir)
    n1 = sum(len(json.load(open(p))["designs"]) for p in glob.glob(f"{out1}/specs/*.json") if "fp64_designs" not in p)
    assert n1 == 11 + 1 + 169 and len(open(f"{out1}/specs/seeded_names.txt").read().split()) == 11 + 1 + 82 + 1 + 2
    ss.main_fp64(out, man, ss.OBJS, False, designs_dir)  # unchanged manifest: fine
    lines = open(used[0]["file"]).read().splitlines()
    open(used[0]["file"], "w").write("\n".join(lines[:1] + lines[2:3] + lines[1:2] + lines[3:]) + "\n")
    with pytest.raises(SystemExit):  # same sensors, other order
        ss.main_fp64(out, man, ss.OBJS, False, designs_dir)
    with open(used[0]["file"], "a") as fh:
        fh.write("1 1\n")
    with pytest.raises(SystemExit):  # no longer a valid design, still refused
        ss.main_fp64(out, man, ss.OBJS, False, designs_dir)


def test_collect_merges_fp64_rows(tmp_path):
    """Round-1 rows unchanged next to the fp64 rows; loss deltas against the matching base; alpha column."""
    import json

    import sweep_collect as sc

    def rec(k, v):
        return {"k_channels": k, "doptimal": v, "aqoi": v, "qoi": v, "qvar": 1 - v / 1e3, "qerr_noisy": v,
                "qerr_clean": v}

    B, D = tmp_path / "sweeps_a1", tmp_path / "sweeps2_a1"
    rows1 = [{"name": "l_lag_nt256_VP_qoi_r0", "vel_noise_ratio": 1.0, "records": [rec(350, 10.0)],
              "meta": {"study": "loss", "tag": "lag_nt256_VP", "base": "qoi", "kind": "none", "r": 0}},
             {"name": "l_lag_nt256_VP_qoi_rand_r5_00", "vel_noise_ratio": 1.0, "records": [rec(340, 8.0)],
              "meta": {"study": "loss", "tag": "lag_nt256_VP", "base": "qoi", "kind": "random", "r": 5, "draw": 0}}]
    fp = {"precision": "fp64", "design": "f64_qoi_lag_nt256_VP", "k_storage": 7, "first_diff_k": 3}
    rows2 = [{"name": "l_lag_nt256_VP_f64_qoi_r0", "vel_noise_ratio": 1.0, "records": [rec(350, 20.0)],
              "meta": {"study": "loss", "tag": "lag_nt256_VP", "base": "qoi", "kind": "none", "r": 0, **fp}},
             {"name": "l_lag_nt256_VP_f64_qoi_rand_r5_00", "vel_noise_ratio": 1.0, "records": [rec(340, 19.0)],
              "meta": {"study": "loss", "tag": "lag_nt256_VP", "base": "qoi", "kind": "random", "r": 5, "draw": 0, **fp}}]
    for d, rows in ((B, rows1), (D, rows2)):
        (d / "runs" / "loss").mkdir(parents=True)
        (d / "runs" / "loss" / "results_g0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    res = sc.read_jsonl([str(B / "runs/loss/results_g0.jsonl"), str(D / "runs/loss/results_g0.jsonl")])
    L = {(r["precision"], r["kind"]): r for r in sc.loss_rows(res)}
    assert L[("fp32-selected", "random")]["d_doptimal"] == -2.0 and L[("fp64", "random")]["d_doptimal"] == -1.0
    assert L[("fp64", "random")]["k_storage"] == 7 and L[("fp32-selected", "random")]["vel_noise_ratio"] == 1.0
    assert sc.infer_alpha(str(D), res) == 1.0
    assert sc.labelled([L[("fp64", "none")]], "base")[0]["base"] == "f64_qoi"
    assert sc.ordered({"qoi", "f64_qoi", "adhoc175", "zz"}, ["adhoc175", "qoi"]) == ["adhoc175", "qoi", "f64_qoi", "zz"]
    lines = sc.validation_lines([], [], [], "no reference available: test")
    assert lines[0].startswith("* no reference") and all("nan" not in x for x in lines)


def test_seed_results_refresh(tmp_path):
    """seed_results.py sweeps --pressure-only --suffix --refresh: pressure-only rows and errors, re-copied when the
    source grows; the default (no --refresh) never rewrites."""
    import importlib.util
    import json

    spec = importlib.util.spec_from_file_location("seed_results", os.path.join(ROOT, "frontier/tools/seed_results.py"))
    sr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sr)
    src, dst = tmp_path / "s2_a0.0154", tmp_path / "s2_a1"
    (src / "runs" / "k").mkdir(parents=True)
    f = src / "runs" / "k" / "results_g0_1.jsonl"
    f.write_text('{"name": "k_f64_qoi_eul_nt420"}\n{"name": "k_f64_qoi_lag_nt256_VP"}\n')
    (src / "runs" / "param_errors_f1_000.json").write_text(json.dumps({"errors": {
        "eul_nt420/error_vs_k/k_f64_qoi_eul_nt420/175": 1, "lag_nt256/error_vs_k/k_f64_qoi_lag_nt256_VP/350": 2}}))
    sr.sweeps(str(src), str(dst), True, "_a0.0154", True)
    out = dst / "runs" / "k" / "results_g0_1_a0.0154.jsonl"
    assert out.read_text() == '{"name": "k_f64_qoi_eul_nt420"}\n'
    pe = json.load(open(dst / "runs" / "param_errors_a0.0154_pressure_only.json"))["errors"]
    assert list(pe) == ["eul_nt420/error_vs_k/k_f64_qoi_eul_nt420/175"]
    f.write_text(f.read_text() + '{"name": "w_eul_T30_P_f64_qoi420"}\n')
    sr.sweeps(str(src), str(dst), True, "_a0.0154", False)
    assert out.read_text().count("\n") == 1  # without --refresh: never rewritten
    sr.sweeps(str(src), str(dst), True, "_a0.0154", True)
    assert out.read_text().count("\n") == 2


def test_disp_designs(tmp_path, designs_dir):
    """--disp: stored adisp / ahist designs found by name in the directories (first wins), each in its own setup
    with the alpha it was selected for; fp64 entries: identical order -> alias, superseded -> skipped."""
    import json

    rng = np.random.default_rng(3)
    d1, d2 = tmp_path / "d1", tmp_path / "d2"
    d1.mkdir(), d2.mkdir()
    seqs = {}
    for d, nm in ((d1, "adisp_eul_nt256"), (d1, "adisp_lag_nt420_VP_vnr0.0154"), (d2, "ahist_eul_nt420_VP"),
                  (d2, "adisp_eul_nt256"), (d1, "uniform175"), (d1, "adisp_eul_nt256_vnr0.0154")):
        seqs.setdefault(nm, rng.choice(600, 175, replace=False).tolist())
        np.savetxt(d / f"{nm}.txt", np.stack([seqs[nm], np.arange(175)], 1), fmt="%d")
    np.savetxt(d2 / "ahist_lag_nt256.txt", np.arange(10)[:, None], fmt="%d")  # not 175 sensors
    st, bad = ss.disp_designs([str(d1), str(d2)])
    assert sorted(st) == ["adisp_eul_nt256", "adisp_lag_nt420_VP_vnr0.0154", "ahist_eul_nt420_VP"] and len(bad) == 1
    assert st["adisp_eul_nt256"]["file"].startswith(str(d1)) and st["adisp_eul_nt256"]["selected_alpha"] is None
    assert st["adisp_lag_nt420_VP_vnr0.0154"]["tag"] == "lag_nt420_VP"
    assert st["adisp_lag_nt420_VP_vnr0.0154"]["selected_alpha"] == 0.0154 and st["ahist_eul_nt420_VP"]["selected_alpha"] == 1
    other = rng.choice(600, 175, replace=False).tolist()
    man = write_manifest(tmp_path, designs_dir, [
        ("f64_adisp_eul_nt256", "adisp", "eul_nt256", "none", None, False, seqs["adisp_eul_nt256"]),
        ("f64_adisp_lag_nt420_VP_vnr0.0154", "adisp", "lag_nt420_VP", "paired", 0.0154, True, other),
        ("f64_ahist_eul_nt420_VP", "ahist", "eul_nt420", "paired", 1, True, other, True)])
    out = str(tmp_path / "sd")
    ss.main_disp(out, [str(d1), str(d2)], man, False)
    bk = json.load(open(f"{out}/specs/disp_designs.json"))
    assert [(x["name"], x["alias_of"]) for x in bk["aliases"]] == [("f64_adisp_eul_nt256", "adisp_eul_nt256")]
    assert [x["reason"] for x in bk["skipped"]] == ["superseded"]
    k = {d["name"]: d for p in ("eul_nt256", "lag_nt420_VP", "eul_nt420_VP")
         for d in json.load(open(f"{out}/specs/k_{p}.json"))["designs"]}
    assert sorted(k) == ["k_adisp_eul_nt256", "k_adisp_lag_nt420_VP_vnr0.0154", "k_ahist_eul_nt420_VP",
                         "k_f64_adisp_lag_nt420_VP_vnr0.0154"]
    f = k["k_f64_adisp_lag_nt420_VP_vnr0.0154"]
    assert f["seq"][:2] == [other[0], 600 + other[0]] and f["solve"] == [2 * x for x in ss.KS]
    assert f["meta"]["precision"] == "fp64" and f["meta"]["selected_alpha"] == 0.0154 and f["setup"] == "lag_nt420"
    assert k["k_adisp_eul_nt256"]["record"] == "all" and k["k_adisp_eul_nt256"]["meta"]["precision"] == "fp32-selected"
    out1 = str(tmp_path / "sd1")
    ss.main_disp(out1, [str(d1), str(d2)], man, True)
    assert open(f"{out1}/specs/seeded_names.txt").read().split() == ["k_adisp_eul_nt256"]


def test_collect_stda_and_alias(tmp_path):
    """Standard A of the random designs: pressure-only tags from the alpha = 0.0154 sibling, p+v only from the
    directory of its own alpha; a displacement alias copies the rows (and m_int) of its stored design."""
    import json

    import sweep_collect as sc

    def xe(d, tag, vals):
        (d / "stdA_random").mkdir(parents=True, exist_ok=True)
        (d / "stdA_random" / f"xeval_{tag}_aoptimal.json").write_text(json.dumps(
            {"tag": tag, "objective": "aoptimal", "ks": [175], "values": {f"r_{i:03d}": {"175": v} for i, v in vals}}))

    a0, a1 = tmp_path / "sweeps_a0.0154", tmp_path / "sweeps_a1"
    xe(a0, "eul_nt256", [(0, 1.0), (1, 2.0)])
    xe(a0, "eul_nt256_VP", [(0, 3.0)])
    xe(a1, "eul_nt256_VP", [(0, 4.0)])
    v, src = sc.read_stda([None, str(a1)], 1.0)
    assert v == {("eul_nt256_VP", 0): 4.0, ("eul_nt256", 0): 1.0, ("eul_nt256", 1): 2.0}
    D = tmp_path / "sweeps_disp_a1"
    (D / "runs" / "k").mkdir(parents=True)
    (D / "specs").mkdir()
    rec = [{"k_channels": k, "doptimal": float(k), "aqoi": 1.0, "qoi": 1.0, "qvar": 0.5, "qerr_noisy": 0.3,
            "qerr_clean": 0.2} for k in range(1, 176)]
    row = {"name": "k_adisp_eul_nt256", "n_channels": 175, "vel_noise_ratio": 1.0, "records": rec,
           "meta": {"study": "error_vs_k", "tag": "eul_nt256", "objective": "adisp", "precision": "fp32-selected",
                    "selected_alpha": None}}
    (D / "runs" / "k" / "results_g0.jsonl").write_text(json.dumps(row) + "\n")
    (D / "runs" / "param_errors_f1_000.json").write_text(json.dumps({"errors": {
        "eul_nt256/error_vs_k/k_adisp_eul_nt256/175": {"m_int_rel_err_noisy": 0.4, "m_int_rel_err_clean": 0.35}}}))
    meta = {**row["meta"], "precision": "fp64", "k_storage": "fp32-stored", "m_storage": "fp64", "design": "f64_x"}
    (D / "specs" / "disp_designs.json").write_text(json.dumps({
        "dirs": ["d"], "manifest": "m", "designs": [], "skipped": [],
        "aliases": [{"name": "f64_adisp_eul_nt256", "alias_of": "adisp_eul_nt256", "file": "f", "objective": "adisp",
                     "tag": "eul_nt256", "selected_alpha": None, "meta": meta}]}))
    sc.collect_disp(str(D), 1.0)
    import csv

    rows = list(csv.DictReader(open(D / "error_vs_k.csv")))
    assert list(rows[0])[-4:] == ["precision", "k_storage", "m_storage", "selected_alpha"]
    f = [r for r in rows if r["precision"] == "fp64"]
    assert len(f) == 175 and f[0]["source"].startswith("alias of k_adisp_eul_nt256") and f[-1]["m_int_noisy"] == "0.4"
    assert f[-1]["m_storage"] == "fp64" and "alias of adisp_eul_nt256" in open(D / "README.md").read()
