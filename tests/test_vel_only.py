"""Velocity-only designs (no pressure channel) in mixed_obs/block_greedy.py: greedy over the velocity channels
alone against dense fp64 brute force (synthetic problem of test_block_greedy.py), and independence of the
pressure type (Eulerian / Lagrangian variants with the same window give the same order and values)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_block_greedy import Mixed, OBJ, bg, mixed, rel  # noqa: E402,F401  (fixture)
from test_select_velocity import N, VARIANTS  # noqa: E402

V = [N + j for j in range(N)]


@pytest.mark.parametrize("variant", list(VARIANTS))
@pytest.mark.parametrize("objective", OBJ)
def test_velocity_only_greedy_matches_brute_force(mixed, variant, objective):  # noqa: F811
    mx = mixed[variant]
    st = bg.BlockGreedy(mx.ops(), V, kmax=6)
    recs = bg.run_sequence(st, objective=objective, candidates=V, budget=6)
    got = [r["channel"] for r in recs]
    assert got == mx.brute_greedy(objective, V, 6)
    for k, r in enumerate(recs, 1):
        ref = mx.brute(got[:k])
        for o in OBJ:
            assert rel(r[o], ref[o]) < 1e-9, (k, o)
        assert abs(r["qerr_noisy"] - ref["qerr"][0]) < 1e-9 and abs(r["qerr_clean"] - ref["qerr"][1]) < 1e-9
    y = st.solve_prefixes([6])[6]
    assert np.allclose(y, mx.brute(got)["y"], rtol=1e-9, atol=1e-11 * np.abs(y).max())


@pytest.mark.parametrize("objective", OBJ)
def test_velocity_only_independent_of_pressure_type(mixed, objective):  # noqa: F811
    pairs = [(f"eul_{k}", f"lag_{k}") for k in ("full", "trunc") if f"eul_{k}" in VARIANTS and f"lag_{k}" in VARIANTS]
    assert pairs and all(VARIANTS[e][0] == VARIANTS[l][0] for e, l in pairs)  # same window, other pressure type
    for e, l in pairs:
        out = []
        for v in (e, l):
            st = bg.BlockGreedy(mixed[v].ops(), V, kmax=6)
            out.append(bg.run_sequence(st, objective=objective, candidates=V, budget=6))
        assert [r["channel"] for r in out[0]] == [r["channel"] for r in out[1]]
        for a, b in zip(*out):
            for o in OBJ + ("qerr_noisy", "qerr_clean"):
                assert rel(a[o], b[o]) < 1e-10, o
