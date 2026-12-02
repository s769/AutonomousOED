"""mixed_obs/block_greedy.py (mixed pressure / velocity channels) against dense fp64 brute force.

The synthetic problem is the one of test_select_velocity.py (random causal forward map, spatial prior
white in time, Eulerian and Lagrangian pressure, full and truncated windows).  Brute force stacks the
dense observation rows of any channel sequence [F_p(i) or F_v(j), ...] and evaluates the objectives,
the QoI MAP and K^-1 d directly; it never uses the lag structure or the block-Cholesky recursion.
"""
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "mixed_obs"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import block_greedy as bg  # noqa: E402
import channel_ops as co  # noqa: E402
from test_select_velocity import NTQ, NX, N, Synth, VARIANTS  # noqa: E402

OBJ = ("doptimal", "aqoi", "qoi")


class Mixed:
    def __init__(self, sy, seed=3):
        self.sy = sy
        rng = np.random.default_rng(seed)
        nt = sy.nt
        self.m_true = np.linalg.cholesky(sy.G1) @ rng.standard_normal(sy.G1.shape[0])
        dp = (sy.Fp @ self.m_true).reshape(N, nt)
        dv = (sy.Fv @ self.m_true).reshape(N, nt)
        noise_p = 0.05 * rng.standard_normal(dp.shape)
        noise_v = 0.05 * rng.standard_normal(dv.shape)
        self.dp = np.stack([dp + noise_p, dp], -1)
        self.dv = np.stack([dv + noise_v, dv], -1)
        self.q_true = sy.Fq @ self.m_true

    def ops(self):
        sy = self.sy
        return co.DenseOps(sy.C, sy.B, n=N, nt=sy.nt, s=sy.s, a=sy.a - sy.rg * sy.gamma[:, :, None],
                           gamma=sy.gamma, aq=sy.aq, Gq=sy.Gq, data_p=self.dp, data_v=self.dv, q_true=self.q_true)

    def rows(self, seq):
        sy, nt = self.sy, self.sy.nt
        F, d = [], []
        for c in seq:
            if c < N:
                F.append(sy.Fp[c * nt : (c + 1) * nt])
                d.append(self.dp[c])
            else:
                F.append(sy.Fv[(c - N) * nt : (c - N + 1) * nt])
                d.append(self.dv[c - N])
        return np.concatenate(F), np.concatenate(d)

    def brute(self, seq):
        sy = self.sy
        F, d = self.rows(seq)
        K = np.eye(F.shape[0]) + sy.s * F @ sy.G1 @ F.T
        B = F @ sy.G1 @ sy.Fq.T
        red = B.T @ np.linalg.solve(K, B)
        y = np.linalg.solve(K, d)
        q = sy.s * B.T @ y
        return dict(doptimal=np.linalg.slogdet(K)[1], aqoi=np.trace(red),
                    qoi=np.linalg.slogdet(sy.Gq)[1] - np.linalg.slogdet(sy.Gq - sy.s * red)[1], y=y, q=q,
                    qerr=np.linalg.norm(self.q_true[:, None] - q, axis=0) / np.linalg.norm(self.q_true))

    def brute_greedy(self, objective, cands, budget, start=()):
        seq = list(start)
        for _ in range(budget):
            sc = [(self.brute(seq + [c])[objective], -c) for c in cands if c not in seq]
            seq.append(-max(sc)[1])
        return seq[len(start):]


@pytest.fixture(scope="module")
def mixed():
    return {name: Mixed(Synth(nt, rg)) for name, (nt, rg) in VARIANTS.items()}


def rel(a, b):
    return abs(a - b) / max(abs(b), 1e-300)


ALL = list(range(2 * N))


def test_toeplitz_and_lagrangian_correction_match_lagr_common():
    sys.path.insert(0, os.path.join(ROOT, "lagrangian"))
    import lagr_common as lc

    rng = np.random.default_rng(0)
    A = rng.standard_normal((3, 7))
    for nr, nc in ((7, 7), (5, 7), (7, 4)):
        assert np.allclose(co.toeplitz_rows(torch.as_tensor(A), nr, nc).numpy(), lc.toeplitz_lower(A, nr, nc))
    aq = rng.standard_normal((2, 5, 9))
    assert np.allclose(co.lagrangian_b_correction(aq, [4, 1], 6), lc.lagrangian_b_correction(aq, [4, 1], nt_obs=6))
    assert co.RHO_G == lc.rho_g()


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_structured_blocks_match_dense_operators(mixed, variant):
    mx = mixed[variant]
    ops, sy, nt = mx.ops(), mx.sy, mx.sy.nt
    F, _ = mx.rows(ALL)
    K = np.eye(F.shape[0]) + sy.s * F @ sy.G1 @ F.T
    B = F @ sy.G1 @ sy.Fq.T
    cols = [1, 4, 5, 9, N + 0, N + 4, N + 11]
    idx = np.concatenate([np.arange(c * nt, (c + 1) * nt) for c in cols])
    for c in (4, 7, N + 4, N + 2):
        got = ops.k_rows(c, cols).numpy()
        assert np.allclose(got, K[c * nt : (c + 1) * nt][:, idx], rtol=1e-12, atol=1e-12)
    dg = ops.k_diag(cols).numpy()
    for b, c in enumerate(cols):
        assert np.allclose(dg[b], K[c * nt : (c + 1) * nt, c * nt : (c + 1) * nt], rtol=1e-12, atol=1e-12)
    assert np.allclose(ops.b_rows(cols).numpy(), B[idx], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_forced_mixed_sequence_values_qmap_and_solutions(mixed, variant):
    mx = mixed[variant]
    seq = [N + 3, 5, 2, N + 7, N + 5, 9, 0, N + 0, 11]
    st = bg.BlockGreedy(mx.ops(), ALL, kmax=len(seq))
    recs = bg.run_sequence(st, forced=seq)
    for k, r in enumerate(recs, 1):
        ref = mx.brute(seq[:k])
        for o in OBJ:
            assert rel(r[o], ref[o]) < 1e-9, (k, o, r[o], ref[o])
        assert abs(r["qerr_noisy"] - ref["qerr"][0]) < 1e-9 and abs(r["qerr_clean"] - ref["qerr"][1]) < 1e-9
        assert abs(r["qvar"] - (1 - sy_s(mx) * ref["aqoi"] / np.trace(mx.sy.Gq))) < 1e-9
    ys = st.solve_prefixes([1, 4, len(seq)])
    for kp, y in ys.items():
        ref = mx.brute(seq[:kp])
        assert np.allclose(y, ref["y"], rtol=1e-9, atol=1e-11 * np.abs(ref["y"]).max())
        assert np.allclose(st.q_from_y(y, kp).numpy(), ref["q"], rtol=1e-9, atol=1e-12)
    assert st.max_diag_mismatch < 1e-10


def sy_s(mx):
    return mx.sy.s


@pytest.mark.parametrize("variant", list(VARIANTS))
@pytest.mark.parametrize("objective", OBJ)
def test_joint_greedy_matches_brute_force(mixed, variant, objective):
    mx = mixed[variant]
    st = bg.BlockGreedy(mx.ops(), ALL, kmax=8)
    recs = bg.run_sequence(st, objective=objective, candidates=ALL, budget=8)
    got = [r["channel"] for r in recs]
    assert got == mx.brute_greedy(objective, ALL, 8)
    ref = mx.brute(got)
    assert rel(recs[-1][objective], ref[objective]) < 1e-9


@pytest.mark.parametrize("objective", OBJ)
def test_conditioned_velocity_and_pressure_greedy(mixed, objective):
    """Fixed pressure set, greedy velocity (columns = forced + velocity only); and the flip:
    fixed velocity set, greedy pressure."""
    mx = mixed["lag_trunc"]
    P = [3, 8, 1, 10]
    V = [N + j for j in range(N)]
    st = bg.BlockGreedy(mx.ops(), sorted(P + V), kmax=len(P) + 5)
    recs = bg.run_sequence(st, forced=P, objective=objective, candidates=V, budget=5)
    got = [r["channel"] for r in recs[len(P):]]
    assert got == mx.brute_greedy(objective, V, 5, start=P)
    Vf = [N + 6, N + 2, N + 9]
    Pc = list(range(N))
    st = bg.BlockGreedy(mx.ops(), sorted(Vf + Pc), kmax=len(Vf) + 4)
    recs = bg.run_sequence(st, forced=Vf, objective=objective, candidates=Pc, budget=4)
    assert [r["channel"] for r in recs[len(Vf):]] == mx.brute_greedy(objective, Pc, 4, start=Vf)


def test_snapshot_restore_branches(mixed):
    mx = mixed["eul_trunc"]
    P = [2, 7, 4]
    V = [N + j for j in range(N)]
    st = bg.BlockGreedy(mx.ops(), sorted(P + V), kmax=len(P) + 4)
    bg.run_sequence(st, forced=P)
    snap = st.snapshot()
    a = [r["channel"] for r in bg.run_sequence(st, objective="aqoi", candidates=V, budget=4)]
    st.restore(snap)
    d = bg.run_sequence(st, objective="doptimal", candidates=V, budget=4)
    st.restore(snap)
    a2 = [r["channel"] for r in bg.run_sequence(st, objective="aqoi", candidates=V, budget=4)]
    assert a == a2 == mx.brute_greedy("aqoi", V, 4, start=P)
    assert [r["channel"] for r in d] == mx.brute_greedy("doptimal", V, 4, start=P)
    ref = mx.brute(P + a)
    ys = st.solve_prefixes([len(P) + 4])
    assert np.allclose(ys[len(P) + 4], ref["y"], rtol=1e-9, atol=1e-11 * np.abs(ref["y"]).max())


def test_split_columns_partitions():
    cols = [0, 3, 5, 9, 12, 13, 20, 23]
    for size in (1, 2, 3, 5):
        parts = bg.split_columns(cols, 12, size)
        assert sorted(sum(parts, [])) == cols
        for p in parts:
            assert p == sorted(p)


def test_velocity_only_matches_spatial_formulas(mixed):
    """Velocity-only designs reduce to the spatial matrix A_V = I + s Gamma_VV:
    log det K = nt log det A_V and tr(B^T K^-1 B) = tr(A_V^-1 Q_VV),
    Q[j, j'] = sum_{q, lag} aq[q, j, lag] aq[q, j', lag] min(nt, ntq - lag)."""
    mx = mixed["eul_trunc"]
    sy, nt = mx.sy, mx.sy.nt
    V = [4, 0, 9, 2]
    st = bg.BlockGreedy(mx.ops(), [N + j for j in V], kmax=len(V))
    r = bg.run_sequence(st, forced=[N + j for j in V])[-1]
    A = np.eye(len(V)) + sy.s * sy.gamma[np.ix_(V, V)]
    w = np.minimum(nt, NTQ - np.arange(NTQ)).astype(float)
    Q = np.einsum("qjl,qkl,l->jk", sy.aq[:, V, :], sy.aq[:, V, :], w)
    assert rel(r["doptimal"], nt * np.linalg.slogdet(A)[1]) < 1e-11
    assert rel(r["aqoi"], np.trace(np.linalg.solve(A, Q))) < 1e-11


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_velocity_conditioned_provider(mixed, variant):
    """Pressure-only selection on operators conditioned on a fixed velocity set equals the joint
    design (velocity set first, then the pressure channels): values, greedy picks, q, y."""
    import velocity_cond as vc

    mx = mixed[variant]
    nt = mx.sy.nt
    Vc = [5, 0, 9, 3, 11]
    ops = vc.VelocityConditioned(mx.ops(), Vc)
    Vch = [N + j for j in Vc]
    for objective in OBJ:
        st = bg.BlockGreedy(ops, list(range(N)), kmax=5)
        recs = bg.run_sequence(st, objective=objective, candidates=list(range(N)), budget=5)
        S = [r["channel"] for r in recs]
        assert S == mx.brute_greedy(objective, list(range(N)), 5, start=Vch)
        for k in (1, 3, 5):
            ref = mx.brute(Vch + S[:k])
            for o in OBJ:
                assert rel(recs[k - 1][o], ref[o]) < 1e-9, (objective, k, o)
            assert abs(recs[k - 1]["qerr_noisy"] - ref["qerr"][0]) < 1e-9
        ys = st.solve_prefixes([5])
        ref = mx.brute(Vch + S)
        yref = ref["y"]
        assert np.allclose(ys[5], yref[len(Vc) * nt :], rtol=1e-9, atol=1e-11 * np.abs(yref).max())
        ch, yv = ops.y_velocity(S, ys[5])
        assert ch == Vch
        assert np.allclose(yv, yref[: len(Vc) * nt], rtol=1e-9, atol=1e-11 * np.abs(yref).max())
        assert np.allclose(st.q_from_y(ys[5], 5).numpy(), ref["q"], rtol=1e-9, atol=1e-12)
