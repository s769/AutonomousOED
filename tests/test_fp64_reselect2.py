"""Round-2 fp64 re-selection tools: fp64 copies of the 2-D operator files (frontier/tools/build_2d_fp64.py) on a small
synthetic problem, the design-name parsing of design_provenance.py, and the manifest / comparison of
fp64_reselect2.py (keys, first differing k, gain gap)."""
import json
import os
import sys
import types

import h5py
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "frontier", "tools"))
sys.path.insert(0, os.path.join(ROOT, "lagrangian"))
import build_2d_fp64 as bt  # noqa: E402
import design_provenance as dp  # noqa: E402
import fp64_reselect2 as r2  # noqa: E402


@pytest.fixture
def small(monkeypatch):
    ns, nt0 = 5, 6
    monkeypatch.setattr(bt, "NS", ns)
    monkeypatch.setattr(bt, "NT", nt0)
    monkeypatch.setattr(bt, "N", ns * nt0)
    return ns, nt0


def _sym(n, seed):
    a = np.random.default_rng(seed).standard_normal((n, n))
    return a @ a.T + n * np.eye(n)


def _write_2d(path, dset, A, nt, dtype):
    with h5py.File(path, "w") as h:
        d = h.create_dataset(dset, data=A.astype(dtype), chunks=(nt, nt))
        d.attrs.update(n_obs=A.shape[0] // nt, obs_steps=nt, prior_scale=1.0, noise_added=0, source="x")


def _window(A, ns, nt0, nt):
    return A.reshape(ns, nt0, ns, nt0)[:, :nt, :, :nt].reshape(ns * nt, ns * nt)


@pytest.mark.parametrize("flat", [True, False])
def test_build_k_fp64_matches_source_and_fp32(tmp_path, small, flat):
    ns, nt0 = small
    nt = 4
    A = _sym(ns * nt0, 1)
    if flat:
        src = str(tmp_path / "flat.h5")
        with h5py.File(src, "w") as h:
            h.create_dataset("mat", data=A.reshape(-1))
    else:
        src = str(tmp_path / "src2d.h5")
        _write_2d(src, "K_matrix", A, nt0, np.float64)
    flat_path = str(tmp_path / "flatK.h5")
    with h5py.File(flat_path, "w") as h:
        h.create_dataset("mat", data=A.reshape(-1))
    ref = str(tmp_path / "K32.h5")
    _write_2d(ref, "K_matrix", _window(A, ns, nt0, nt), nt, np.float32)
    sp = dict(kind="K", tag="x_nt4", nt=nt, lag=False, dset="K_matrix", ref=ref, name="K_x_2d.h5", flat=flat_path,
              src=dict(path=src, dset="mat" if flat else "K_matrix", flat=flat, lag_corr=False))
    out = str(tmp_path / "K64")
    bt.cmd_create(sp, out)
    bt.cmd_run(sp, out)
    path = f"{out}/K_x_2d.h5"
    with h5py.File(path, "r") as h:
        d = h["K_matrix"]
        assert d.dtype == np.float64 and d.chunks == (nt, nt)
        assert np.array_equal(d[:], _window(A, ns, nt0, nt))  # bitwise: raw chunk writes land where HDF5 reads them
        assert d.attrs["storage_dtype"] == "float64"
    bt.cmd_verify(sp, out, n_sample=2, seed=0)
    v = json.load(open(path + ".verify.json"))
    assert v["pass"] and v["fp32_round_equal_all"] and v["source_bitwise_all"] and v["fp32_max_rel_elem"] <= 2.0 ** -24
    assert os.path.exists(path + ".VERIFIED")


def test_build_m_lagrangian_correction(tmp_path, small):
    ns, nt0 = small
    nt = nt0
    M = _sym(ns * nt0, 2)
    src = str(tmp_path / "M420.h5")
    _write_2d(src, "M_matrix", M, nt0, np.float64)
    rng = np.random.default_rng(3)
    a2, g2 = rng.standard_normal((ns, ns, nt0)), _sym(ns, 4)
    bt._CORR.clear()
    bt._CORR.update(a=a2, g=g2, rg=0.01)
    import build_m_inputs as bmi

    exp = np.stack([(M[i * nt0:(i + 1) * nt0].reshape(nt0, ns, nt0) - bmi.lagrangian_correction(a2, g2, i, nt, 0.01))
                    .reshape(nt, ns * nt) for i in range(ns)]).reshape(ns * nt, ns * nt)
    ref = str(tmp_path / "M32.h5")
    _write_2d(ref, "M_matrix", exp, nt, np.float32)
    sp = dict(kind="M", tag="lag_x", nt=nt, lag=True, dset="M_matrix", ref=ref, name="M_x_2d.h5", flat=None,
              src=dict(path=src, dset="M_matrix", flat=False, lag_corr=True))
    out = str(tmp_path / "M64")
    bt.cmd_create(sp, out)
    bt.cmd_run(sp, out)
    with h5py.File(f"{out}/M_x_2d.h5", "r") as h:
        assert np.array_equal(h["M_matrix"][:], exp)
    bt.cmd_verify(sp, out, n_sample=1, seed=0)
    assert json.load(open(f"{out}/M_x_2d.h5.verify.json"))["pass"]
    bt._CORR.clear()


def test_verify_rejects_wrong_values(tmp_path, small):
    ns, nt0 = small
    A = _sym(ns * nt0, 5)
    src = str(tmp_path / "flat.h5")
    with h5py.File(src, "w") as h:
        h.create_dataset("mat", data=A.reshape(-1))
    ref = str(tmp_path / "K32.h5")
    B = A.copy()
    B[0, 1] *= 1 + 1e-5  # fp32 file of a different matrix
    _write_2d(ref, "K_matrix", B, nt0, np.float32)
    sp = dict(kind="K", tag="x", nt=nt0, lag=False, dset="K_matrix", ref=ref, name="K_x_2d.h5", flat=src,
              src=dict(path=src, dset="mat", flat=True, lag_corr=False))
    out = str(tmp_path / "K64")
    bt.cmd_create(sp, out)
    bt.cmd_run(sp, out)
    bt.cmd_verify(sp, out, n_sample=1, seed=0)
    assert not json.load(open(f"{out}/K_x_2d.h5.verify.json"))["pass"]
    assert not os.path.exists(f"{out}/K_x_2d.h5.VERIFIED")


def test_parse_names():
    assert dp.parse_name("qoi_lag_nt256_VP", 0.0154) == dict(setup="lag_nt256_VP", objective="qoi", velocity="paired",
                                                            alpha=0.0154, vel_channels="")
    assert dp.parse_name("aqoi_eul_nt420_VP_vnr1.54e-4", 1.0)["alpha"] == pytest.approx(1.54e-4)
    assert dp.parse_name("ahist_lag_nt420", 1.0) == dict(setup="lag_nt420", objective="ahist", velocity="none",
                                                        alpha=None, vel_channels="")
    assert dp.parse_name("doptimal_lag_nt256_V10", 1.0)["velocity"] == "fixed_set"
    assert dp.parse_name("uniform175", 1.0) is None
    info = dp.parse_name("qoi_eul_nt256_VP", 0.0154)
    assert dp.canonical("qoi_eul_nt256_VP", info) == "qoi_eul_nt256_VP_vnr0.0154"


def test_compare2_manifest_and_gain_gap(tmp_path, monkeypatch):
    r2dir = tmp_path / "results" / "fp64_reselect2"
    (r2dir / "designs").mkdir(parents=True)
    (r2dir / "eval").mkdir()
    O = tmp_path / "out"
    (O / "designs").mkdir(parents=True)
    monkeypatch.setattr(r2, "O", str(O))
    monkeypatch.setenv("AOED_RESULTS", str(tmp_path / "results"))
    stored = list(range(175))
    f64 = stored[:9] + [stored[10], stored[9]] + stored[11:]  # swap at k = 10
    np.savetxt(O / "designs" / "aoptimal_eul_nt256_VP.txt", np.c_[stored, np.arange(175.0)], fmt="%d %.6e")
    np.savetxt(r2dir / "designs" / "f64_aoptimal_eul_nt256_VP.txt", np.c_[f64, np.arange(175.0)], fmt="%d %.6e")
    meta = dict(stored="aoptimal_eul_nt256_VP", stored_file=str(O / "designs" / "aoptimal_eul_nt256_VP.txt"),
                route="select_velocity", k_storage="fp64", m_storage="fp64",
                precision_label="fp64 storage and arithmetic")
    r1vp = tmp_path / "results" / "fp64_reselect" / "vp"  # an earlier fp64 design of the same name
    r1vp.mkdir(parents=True)
    np.savetxt(r1vp / "aoptimal_eul_nt256_VP_fp64.txt", np.c_[stored, np.arange(175.0)], fmt="%d %.6e")
    json.dump(meta, open(r2dir / "designs" / "f64_aoptimal_eul_nt256_VP.case.json", "w"))
    vs = {str(k): float(k) for k in range(1, 176)}
    json.dump({"values": vs}, open(r2dir / "eval" / "stored__aoptimal_eul_nt256_VP.json", "w"))
    v64 = dict(vs, **{"10": 10.25})
    json.dump({"values": {k: v for k, v in v64.items() if int(k) >= 9}},
              open(r2dir / "eval" / "f64__frontier.select_velocity.fp64__aoptimal_eul_nt256_VP.json", "w"))
    r2.compare2(types.SimpleNamespace(r2=str(r2dir), case_table=None, results=str(tmp_path / "results")))
    man = json.load(open(r2dir / "manifest.json"))
    assert len(man) == 2 and all(tuple(e) == r2.MANIFEST_KEYS for e in man)
    assert man[0]["superseded"] is True and man[0]["first_diff_k"] is None and man[0]["k_storage"] == "fp32-stored"
    m = man[1]
    assert m["superseded"] is False and m["m_storage"] == "fp64"
    assert m["name"] == "f64_aoptimal_eul_nt256_VP" and m["first_diff_k"] == 10 and m["differs"] is False
    assert m["alpha"] == 1.0 and m["velocity"] == "paired" and m["route"] == "select_velocity"
    g = [v for v in json.load(open(r2dir / "compare2" / "summary.json")).values() if v["gain_gap"]][0]["gain_gap"]
    assert g["k"] == 10 and g["fp64_pick"] == 10 and g["stored_pick"] == 9
    assert g["gain_fp64_pick"] == pytest.approx(1.25) and g["gain_stored_pick"] == pytest.approx(1.0)
    assert (r2dir / "README.md").exists()


@pytest.mark.parametrize("pressure", ["eul", "lag"])
def test_build_m_weighted_dtype(tmp_path, monkeypatch, pressure):
    """build_m_weighted.py --dtype float64: the fp64 files hold the fp64 transforms, and rounding them gives the
    default fp32 output byte for byte (same arithmetic, only the storage differs)."""
    import build_gram as bg
    import build_m_weighted as bmw
    import build_m_inputs as bmi

    ns, nt0 = 4, 6
    monkeypatch.setattr(bmw, "NS", ns)
    monkeypatch.setattr(bmw, "NT", nt0)
    M = _sym(ns * nt0, 7)
    src = str(tmp_path / "M_eul_nt6_2d.h5")
    bg.create_output(src, ns, nt0, stripe=0, dtype="f8")
    with h5py.File(src, "r+") as h:
        h["M_matrix"][...] = M
    os.remove(src + ".chunk_offsets.npy")  # read-only source tree: offsets are rebuilt from the chunk index
    rng = np.random.default_rng(8)
    a2, g2 = rng.standard_normal((ns, ns, nt0)), _sym(ns, 9)
    np.savez(tmp_path / "a2.npz", a2_tensor=a2)
    np.savez(tmp_path / "g2.npz", gamma2=g2)
    files = {}
    for dt in ("float32", "float64"):
        out = tmp_path / dt
        out.mkdir()
        args = types.SimpleNamespace(src=src, out_dir=str(out), kinds=["disp", "hist"], pressures=[pressure],
                                     windows=[nt0, 4], a2=str(tmp_path / "a2.npz"), gamma2=str(tmp_path / "g2.npz"),
                                     work=str(out / "work"), threads=2, stripe=0, dtype=dt,
                                     src_offsets=str(tmp_path / "offs.npy"))
        bmw.cmd_create(args)
        bmw.cmd_run(args)
        assert bmw.cmd_verify(args) == 0
        files[dt] = args
    rg = bmw.lc.rho_g()
    for kind in ("disp", "hist"):
        for nt in (nt0, 4):
            with h5py.File(bmw.out_path(str(tmp_path / "float32"), kind, pressure, nt)) as h:
                f32 = h["M_matrix"][:]
            with h5py.File(bmw.out_path(str(tmp_path / "float64"), kind, pressure, nt)) as h:
                f64 = h["M_matrix"][:]
            assert f32.dtype == np.float32 and f64.dtype == np.float64
            assert np.array_equal(f64.astype(np.float32), f32)
            for i in range(ns):  # independent recomputation of row strip i
                X = M[i * nt0:(i + 1) * nt0].reshape(nt0, ns, nt0).transpose(1, 0, 2)
                if pressure == "lag":
                    X = X - bmi.lagrangian_correction(a2, g2, i, nt0, rg).transpose(1, 0, 2)
                Q = bmw.disp_from_m(X)
                Y = Q if kind == "disp" else bmw.hist_from_disp(Q, nt0)
                exp = Y[:, :nt, :nt].transpose(1, 0, 2).reshape(nt, ns * nt)
                assert np.array_equal(f64[i * nt:(i + 1) * nt], exp)
