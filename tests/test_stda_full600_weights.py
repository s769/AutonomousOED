"""lagrangian/stda_vel_full600.py with time weights (adisp / ahist all-600 saturation values, evaluation only).

The Schur-form assembly used for the 600-sensor value,
    f_W(V) = tr(W) tr(G2) + tr(Kt^-1 Mt_W),  Kt = I + s (C - sum P(u, u)),  Mt_W = M^W + sum P_W(u, w2) + P_W(w2, u),
built from the helpers of the script (conditioned_terms, kt_corr_strip, weighted_pair_strip), is compared with
the dense fp64 brute force of tests/test_disp_goal.py (stacked [F_p; F_v] operator, noise blockdiag(I, alpha I),
never the lag structure) and with select_velocity.GreedyState; the pressure-only form tr(K^-1 M^W) likewise.
"""
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "lagrangian"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import select_velocity as sv  # noqa: E402
import stda_vel_full600 as sf  # noqa: E402
import test_disp_goal as tdg  # noqa: E402
import test_select_velocity as tsv  # noqa: E402

NTQ = tsv.NTQ
OBJ = {"identity": "aoptimal", "ones": "adisp", "hist": "ahist"}


@pytest.fixture(scope="module")
def synth():
    return {name: tdg.Synth(nt, rg) for name, (nt, rg) in tsv.VARIANTS.items()}


def schur_value(sy, V, weight, alpha):
    """f_W(V) by the script's Schur-form assembly (dense, CPU, fp64)."""
    p = sy.problem(objective=OBJ[weight], noise_ratio=alpha)
    nt, s, k = sy.nt, sy.s, len(V)
    Vt = torch.as_tensor(V, dtype=torch.long)
    u, w2, G2 = sf.conditioned_terms(p, Vt, s, nt)
    tw = sv.TimeWeight(weight, nt, NTQ if weight == "hist" else None)
    rows = np.concatenate([np.arange(i * nt, (i + 1) * nt) for i in V])
    C = torch.as_tensor(sy.C[np.ix_(rows, rows)])
    MW = torch.as_tensor(sy.m_weighted(OBJ[weight])[np.ix_(rows, rows)])
    Kt = s * (C - torch.cat([sf.kt_corr_strip(u[b], u) for b in range(k)]))
    Kt += torch.eye(k * nt, dtype=torch.float64)
    Mt = MW + torch.cat([sf.weighted_pair_strip(tw, u[b], w2[b], u, w2) for b in range(k)])
    return tw.trace * float(G2.diagonal().sum()) + float(torch.linalg.solve(Kt, Mt).diagonal().sum())


@pytest.mark.parametrize("variant", list(tsv.VARIANTS))
@pytest.mark.parametrize("weight", ("identity", "ones", "hist"))
@pytest.mark.parametrize("alpha", (1.0, 0.0154))
def test_schur_form_matches_brute_force(synth, variant, weight, alpha):
    sy = synth[variant]
    for V in ([4], [9, 2, 7], [0, 11, 5, 3, 8], list(range(tsv.N))):
        ref = sy.brute_w(V, OBJ[weight], "paired", alpha)
        assert tsv.rel(schur_value(sy, V, weight, alpha), ref) < 1e-9


@pytest.mark.parametrize("weight", ("identity", "ones", "hist"))
def test_schur_form_matches_greedy_state(synth, weight):
    sy = synth["lag_trunc"]
    V = [3, 8, 1, 10, 6]
    st = sv.GreedyState(sy.problem(objective=OBJ[weight], noise_ratio=0.0154), OBJ[weight], "paired",
                        torch.float64, param_steps=NTQ)
    for c in V:
        st.append(c)
    assert tsv.rel(schur_value(sy, V, weight, 0.0154), st.value) < 1e-10


def test_identity_strip_is_the_original_diag_cumsum():
    """The identity weight keeps the pre-existing correction (einsum + diag_cumsum) exactly."""
    rng = np.random.default_rng(1)
    k, nt = 4, 7
    u, w2 = (torch.as_tensor(rng.standard_normal((k, k, nt))) for _ in range(2))
    tw = sv.TimeWeight("identity", nt)
    for b in range(k):
        X = torch.einsum("mt,imz->itz", u[b], w2) + torch.einsum("mt,imz->itz", w2[b], u)
        ref = sv.diag_cumsum(X).permute(1, 0, 2).reshape(nt, k * nt)
        assert torch.equal(sf.weighted_pair_strip(tw, u[b], w2[b], u, w2), ref)


@pytest.mark.parametrize("weight", ("identity", "ones", "hist"))
def test_pressure_only_trace(synth, weight):
    """tr(K^-1 M^W) (what --pressure-only full mode sums) equals the brute force without velocity."""
    sy = synth["eul_trunc"]
    V = [0, 11, 5, 3, 8]
    nt, s = sy.nt, sy.s
    rows = np.concatenate([np.arange(i * nt, (i + 1) * nt) for i in V])
    K = np.eye(len(rows)) + s * sy.C[np.ix_(rows, rows)]
    MW = sy.m_weighted(OBJ[weight])[np.ix_(rows, rows)]
    val = float(np.sum(np.linalg.inv(K) * MW))
    assert tsv.rel(val, sy.brute_w(V, OBJ[weight], "none")) < 1e-9


def test_cli_parsing():
    a = sf.parse_args(["full", "--tag", "eul_nt256", "--kinv", "x", "--out", "o"])
    assert a.time_weight == ["identity"] and not a.pressure_only and a.param_steps == sv.PARAM_STEPS
    a = sf.parse_args(["full", "--tag", "eul_nt256", "--kinv", "x", "--out", "o", "--time-weight", "identity",
                       "ones", "hist", "--pressure-only"])
    assert a.time_weight == ["identity", "ones", "hist"] and a.pressure_only
    with pytest.raises(SystemExit):
        sf.parse_args(["full", "--tag", "eul_nt256", "--kinv", "x", "--out", "o", "--time-weight", "ones", "ones"])
    with pytest.raises(SystemExit):
        sf.parse_args(["full", "--tag", "eul_nt256", "--kinv", "x", "--out", "o", "--time-weight", "disp"])
    with pytest.raises(SystemExit):
        sf.parse_args(["kschur", "--tag", "eul_nt256", "--kschur", "x", "--out", "o", "--pressure-only"])


def test_m_file_names_and_weight_check(tmp_path, monkeypatch):
    import h5py
    assert sf.m_file("lag_nt256", "identity").endswith("/M_lag_nt256_2d.h5")
    assert sf.m_file("lag_nt256", "ones").endswith("/M_disp_lag_nt256_2d.h5")
    assert sf.m_file("lag_nt256", "hist").endswith("/M_hist_lag_nt256_2d.h5")
    path = tmp_path / "M.h5"
    with h5py.File(path, "w") as h:
        d = h.create_dataset("M_matrix", (600 * 3, 600 * 3), dtype="f4")
        d.attrs["time_weight"] = "hist"
        d.attrs["param_steps"] = 420
        d.attrs["obs_steps"] = 3
    sf.check_m_file(str(path), "hist", 3, 420)
    with pytest.raises(ValueError):
        sf.check_m_file(str(path), "ones", 3, 420)
    with pytest.raises(ValueError):
        sf.check_m_file(str(path), "hist", 3, 256)
    with pytest.raises(SystemExit):
        sf.check_m_file(str(path), "hist", 4, 420)
