"""select_velocity.py against dense fp64 brute force on a small structured problem (CPU, no MPI).

The synthetic problem is generated from a random causal, time-invariant forward map F, a random
spatial prior covariance Gamma (white in time) and a random QoI map Fq, so that every operator the
module consumes (C, B, Gamma_q, M, a, Gamma_red, aq, a2, Gamma2) is consistent with one joint
Gaussian.  Brute force never uses the lag structure: it stacks the pressure and velocity rows of
a design into one dense matrix [F_S; V_S] and evaluates each objective directly.
"""
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import select_velocity as sv  # noqa: E402

OBJECTIVES = ("doptimal", "qoi", "aqoi", "aoptimal")
VELOCITY = ("none", "paired")
N, NX, NTQ, NQ, S_SCALE = 12, 20, 8, 2, 30.0
# name -> (observation window, rho g of the Lagrangian correction)
VARIANTS = {"eul_full": (NTQ, 0.0), "eul_trunc": (6, 0.0), "lag_trunc": (6, 0.7)}


class Synth:
    """Parameter m(x, tau), tau < NTQ, prior Gamma (x) I_time.  Pressure sensor i observes
    p_i(t) = sum_{tau <= t} f_i[t - tau] . m(., tau) (minus rho g sum_{tau <= t} m(x_i, tau) when
    Lagrangian) for t < nt; its velocity channel observes m(x_i, t), t < nt; QoI q likewise with fq,
    for all NTQ steps."""

    def __init__(self, nt, rg, seed=0):
        rng = np.random.default_rng(seed)
        self.nt, self.rg, self.s = nt, rg, S_SCALE
        a = rng.standard_normal((NX, NX))
        self.gam = a @ a.T / NX + 0.3 * np.eye(NX)
        self.nodes = rng.choice(NX, N, replace=False)
        decay = np.exp(-0.25 * np.arange(NTQ))[None, :, None]
        self.f = rng.standard_normal((N, NTQ, NX)) * decay / np.sqrt(NX)  # f[i, lag, x]
        self.fq = rng.standard_normal((NQ, NTQ, NX)) / np.sqrt(NX)
        f_obs = self.f.copy()
        for i in range(N):  # Lagrangian pressure: the kernel loses rho g at the sensor's own node, every lag
            f_obs[i, :, self.nodes[i]] -= rg
        self.Fp = np.concatenate([self._conv(f_obs[i], nt) for i in range(N)])  # (N nt, NTQ NX)
        self.Fq = np.concatenate([self._conv(self.fq[q], NTQ) for q in range(NQ)])
        self.Fv = np.zeros((N * nt, NTQ * NX))
        for j in range(N):
            for t in range(nt):
                self.Fv[j * nt + t, t * NX + self.nodes[j]] = 1.0
        self.G1 = np.kron(np.eye(NTQ), self.gam)
        self.G2 = np.kron(np.eye(NTQ), self.gam @ self.gam)
        # what the module is given: pressure-only operators and the (Eulerian) lag tensors
        self.C = self.Fp @ self.G1 @ self.Fp.T
        self.B = self.Fp @ self.G1 @ self.Fq.T
        self.Gq = self.Fq @ self.G1 @ self.Fq.T
        self.M = self.Fp @ self.G2 @ self.Fp.T
        gn, g2n = self.gam[:, self.nodes], (self.gam @ self.gam)[:, self.nodes]
        self.a = np.einsum("ilx,xj->ijl", self.f, gn)
        self.aq = np.einsum("qlx,xj->qjl", self.fq, gn)
        self.a2 = np.einsum("ilx,xj->ijl", self.f, g2n)
        self.gamma, self.gamma2 = gn[self.nodes], g2n[self.nodes]

    @staticmethod
    def _conv(kern, nrows):
        """Rows t < nrows of the causal convolution: [t, (tau, x)] = kern[t - tau, x] for t >= tau."""
        out = np.zeros((nrows, NTQ, NX))
        for t in range(nrows):
            for tau in range(t + 1):
                out[t, tau] = kern[t - tau]
        return out.reshape(nrows, NTQ * NX)

    def problem(self, dtype=np.float64, noise_ratio=1.0):
        return sv.DenseProblem(self.C.astype(dtype), self.nt, self.s, B=self.B, Gq=self.Gq, M=self.M.astype(dtype),
                               a=self.a, gamma=self.gamma, aq=self.aq, a2=self.a2, gamma2=self.gamma2,
                               lagrangian=self.rg != 0.0, rho_g=self.rg, noise_ratio=noise_ratio)

    def brute(self, S, objective, velocity, alpha=1.0):
        """Objective of the design S from the dense stacked observation operator.  The noise covariance
        is blockdiag(I, alpha I) (pressure rows, velocity rows), not whitened: D is log det of the
        whitened Hessian, i.e. log det K - (velocity rows) log alpha."""
        if not len(S):
            return 0.0
        nt, s = self.nt, self.s
        rows = np.concatenate([np.arange(i * nt, (i + 1) * nt) for i in S])
        Fall = self.Fp[rows] if velocity == "none" else np.concatenate([self.Fp[rows], self.Fv[rows]])
        nv = 0 if velocity == "none" else len(rows)
        noise = np.concatenate([np.ones(len(rows)), np.full(nv, float(alpha))])
        K = np.diag(noise) + s * Fall @ self.G1 @ Fall.T
        if objective == "doptimal":
            return np.linalg.slogdet(K)[1] - nv * np.log(alpha)
        if objective == "aoptimal":
            return np.trace(np.linalg.solve(K, Fall @ self.G2 @ Fall.T))
        Ball = Fall @ self.G1 @ self.Fq.T
        red = Ball.T @ np.linalg.solve(K, Ball)  # (Gq - Gq_post) / s
        if objective == "aqoi":
            return np.trace(red)
        return np.linalg.slogdet(self.Gq)[1] - np.linalg.slogdet(self.Gq - s * red)[1]

    def brute_greedy(self, objective, velocity, budget, start=(), alpha=1.0):
        S, vals = list(start), []
        while len(S) < budget:
            sc = [(self.brute(S + [c], objective, velocity, alpha), -c) for c in range(N) if c not in S]
            v, mc = max(sc)
            S.append(-mc)
            vals.append(v)
        return S, vals


@pytest.fixture(scope="module")
def synth():
    return {name: Synth(nt, rg) for name, (nt, rg) in VARIANTS.items()}


def rel(a, b):
    return abs(a - b) / max(abs(b), 1e-300)


# ---------------------------------------------------------------------------------------------
def test_constants_match_lagr_common():
    sys.path.insert(0, os.path.join(ROOT, "lagrangian"))
    import lagr_common as lc

    assert sv.RHO_G == lc.rho_g() and sv.FILES == lc.FILES and sv.OUT == lc.OUT


def test_diag_cumsum_and_toeplitz():
    rng = np.random.default_rng(1)
    for r, c in ((5, 5), (4, 7), (7, 3)):
        x, y = rng.standard_normal((3, r)), rng.standard_normal((3, c))
        ref = np.zeros((r, c))
        for t in range(r):
            for tp in range(c):
                ref[t, tp] = sum(x[m, t - j] * y[m, tp - j] for m in range(3) for j in range(min(t, tp) + 1))
        got = sv.diag_cumsum(torch.as_tensor(x.T @ y)[None])[0].numpy()
        assert np.allclose(got, ref, rtol=1e-13, atol=1e-13)
        # P(x, y) = sum_m T(x_m) T(y_m)^T
        tx, ty = sv.toeplitz(torch.as_tensor(x), r, max(r, c)), sv.toeplitz(torch.as_tensor(y), c, max(r, c))
        assert np.allclose(torch.einsum("mta,msa->ts", tx, ty).numpy(), ref, rtol=1e-13, atol=1e-13)
    t = sv.toeplitz(torch.arange(1.0, 4.0), 4, 5).numpy()
    assert t[2].tolist() == [3, 2, 1, 0, 0] and t[3].tolist() == [0, 3, 2, 1, 0] and t[0].tolist() == [1, 0, 0, 0, 0]


@pytest.mark.parametrize("variant", list(VARIANTS))
@pytest.mark.parametrize("velocity", VELOCITY)
@pytest.mark.parametrize("objective", OBJECTIVES)
def test_objective_of_arbitrary_sets(synth, variant, velocity, objective):
    """(a) the retained-state objective and the candidate scores equal brute force to 1e-9."""
    sy = synth[variant]
    for S in ([4], [9, 2, 7], [0, 11, 5, 3, 8]):
        st = sv.GreedyState(sy.problem(), objective, velocity, torch.float64)
        assert st.value == 0.0
        for j, c in enumerate(S):
            assert rel(st.score(c), sy.brute(S[: j + 1], objective, velocity)) < 1e-9
            st.append(c)
            assert rel(st.value, sy.brute(S[: j + 1], objective, velocity)) < 1e-9
        for c in (1, 6, 10):
            assert rel(st.score(c), sy.brute(S + [c], objective, velocity)) < 1e-9


@pytest.mark.parametrize("variant", list(VARIANTS))
@pytest.mark.parametrize("velocity", VELOCITY)
@pytest.mark.parametrize("objective", OBJECTIVES)
def test_greedy_matches_brute_force(synth, variant, velocity, objective):
    """(b) same greedy sequence and per-step objective values as a brute-force greedy."""
    sy = synth[variant]
    S, vals = sv.greedy(sv.GreedyState(sy.problem(), objective, velocity, torch.float64), 5)
    S_ref, vals_ref = sy.brute_greedy(objective, velocity, 5)
    assert S == S_ref
    assert max(rel(v, r) for v, r in zip(vals, vals_ref)) < 1e-9


@pytest.mark.parametrize("velocity", VELOCITY)
@pytest.mark.parametrize("objective", OBJECTIVES)
def test_restart_reproduces_continuation(synth, velocity, objective):
    """(c) rebuilding the state from a sensor list (no refactor between appends) continues identically."""
    sy = synth["lag_trunc"]
    S, vals = sv.greedy(sv.GreedyState(sy.problem(), objective, velocity, torch.float64), 6)
    st = sv.GreedyState(sy.problem(), objective, velocity, torch.float64)
    for c in S[:3]:
        st.append(c, refresh=False)
    st.refresh()
    assert rel(st.value, vals[2]) < 1e-10
    S2, vals2 = sv.greedy(st, 6)
    assert S2 == S and max(rel(v, r) for v, r in zip(vals2, vals[3:])) < 1e-10


def test_exclusion_and_candidate_subset(synth):
    sy = synth["eul_trunc"]
    S, _ = sv.greedy(sv.GreedyState(sy.problem(), "doptimal", "paired", torch.float64), 3)
    S2, _ = sv.greedy(sv.GreedyState(sy.problem(), "doptimal", "paired", torch.float64), 3, exclude={S[0]})
    assert S[0] not in S2 and len(S2) == 3


@pytest.mark.parametrize("velocity", VELOCITY)
@pytest.mark.parametrize("objective", OBJECTIVES)
def test_single_precision_is_close(synth, velocity, objective):
    """fp32 operators with fp64 small determinants: same picks, values to fp32 accuracy."""
    sy = synth["lag_trunc"]
    S, vals = sv.greedy(sv.GreedyState(sy.problem(np.float32), objective, velocity, torch.float32), 4)
    S_ref, vals_ref = sy.brute_greedy(objective, velocity, 4)
    assert S == S_ref
    assert max(rel(v, r) for v, r in zip(vals, vals_ref)) < 2e-4


def test_missing_inputs_are_reported(synth):
    sy = synth["eul_trunc"]
    p = sv.DenseProblem(sy.C, sy.nt, sy.s)
    with pytest.raises(ValueError):
        sv.GreedyState(p, "doptimal", "paired")  # no a / gamma
    with pytest.raises(ValueError):
        sv.GreedyState(p, "qoi", "none")  # no B
    assert sv.greedy(sv.GreedyState(p, "doptimal", "none", torch.float64), 2)[0] == \
        sy.brute_greedy("doptimal", "none", 2)[0]


# ---------------------------------------------------------------------------------------------
# Command line on HDF5 / npz files (serial, CPU): host cache, checkpoint, restart, exclusion
# ---------------------------------------------------------------------------------------------
def write_files(sy, d):
    import h5py

    nt = sy.nt
    with h5py.File(d / "K.h5", "w") as h:
        h.create_dataset("K_matrix", data=sy.C, chunks=(nt, nt)).attrs["lagrangian"] = int(sy.rg != 0)
    with h5py.File(d / "M.h5", "w") as h:
        h.create_dataset("M_matrix", data=sy.M, chunks=(nt, nt))
    with h5py.File(d / "B.h5", "w") as h:
        h.create_dataset("B", data=sy.B, chunks=(nt, NTQ))
    with h5py.File(d / "Gq.h5", "w") as h:
        h.create_dataset("mat", data=sy.Gq.reshape(-1))
    np.savez(d / "a.npz", a_tensor=sy.a)
    np.savez(d / "g.npz", gamma=sy.gamma)
    np.savez(d / "aq.npz", aq_tensor=sy.aq)
    np.savez(d / "a2.npz", a2_tensor=sy.a2)
    np.savez(d / "g2.npz", gamma2=sy.gamma2)


def cli(d, objective, velocity, budget, ckpt, sy, extra=()):
    argv = [str(d / "K.h5"), "--budget", str(budget), "--r_sq", repr(sy.s), "--objective", objective,
            "--velocity", velocity, "--h5_store_B", str(d / "B.h5"), "--h5_store_M", str(d / "M.h5"),
            "--gamma_q", str(d / "Gq.h5"), "--a_tensor", str(d / "a.npz"), "--gamma_red", str(d / "g.npz"),
            "--aq_tensor", str(d / "aq.npz"), "--a2_tensor", str(d / "a2.npz"), "--gamma2_red", str(d / "g2.npz"),
            "--rho_g", repr(sy.rg), "--checkpoint_file", str(ckpt), "--precision", "double", "--no_mpi",
            "--device", "cpu", "--verbose"] + (["--lagrangian"] if sy.rg else []) + list(extra)
    assert sv.main(argv) == 0
    out = np.loadtxt(ckpt, ndmin=2)
    return out[:, 0].astype(int).tolist(), out[:, 1].tolist()


@pytest.mark.parametrize("velocity", VELOCITY)
@pytest.mark.parametrize("objective", OBJECTIVES)
def test_cli_checkpoint_and_restart(synth, tmp_path, velocity, objective):
    import json

    sy = synth["lag_trunc"]
    write_files(sy, tmp_path)
    S_ref, vals_ref = sy.brute_greedy(objective, velocity, 5)
    S, vals = cli(tmp_path, objective, velocity, 5, tmp_path / "full.txt", sy)
    assert S == S_ref and max(rel(v, r) for v, r in zip(vals, vals_ref)) < 1e-9
    timing = json.load(open(str(tmp_path / "full.txt") + ".timing.json"))
    assert timing["n_start"] == 0 and timing["n_end"] == 5 and timing["n_new"] == 5 and len(timing["steps"]) == 5
    # restart: first 2 picks, then resume from the checkpoint to 5 (the driver's auto-resume pattern)
    ck = tmp_path / "part.txt"
    cli(tmp_path, objective, velocity, 2, ck, sy)
    S2, vals2 = cli(tmp_path, objective, velocity, 5, ck, sy, extra=["--restart_from", str(ck)])
    assert S2 == S and max(rel(v, r) for v, r in zip(vals2, vals)) < 1e-10
    assert json.load(open(str(ck) + ".timing.json"))["n_start"] == 2


def test_cli_exclude_file(synth, tmp_path):
    sy = synth["lag_trunc"]
    write_files(sy, tmp_path)
    S_ref, _ = sy.brute_greedy("qoi", "paired", 3)
    (tmp_path / "excl.txt").write_text(f"{S_ref[0]}\n")
    S, _ = cli(tmp_path, "qoi", "paired", 3, tmp_path / "e.txt", sy, extra=["--exclude_file", str(tmp_path / "excl.txt")])
    assert S_ref[0] not in S and len(S) == 3


def test_cli_rejects_paired_block_files_and_wrong_pressure_type(synth, tmp_path):
    import h5py

    sy = synth["lag_trunc"]
    write_files(sy, tmp_path)
    with pytest.raises(SystemExit):  # K says Lagrangian, flag missing
        sv.main([str(tmp_path / "K.h5"), "2", "--r_sq", "30", "--no_mpi", "--device", "cpu",
                 "--a_tensor", str(tmp_path / "a.npz"), "--gamma_red", str(tmp_path / "g.npz")])
    with h5py.File(tmp_path / "K.h5", "r+") as h:
        h["K_matrix"].attrs["paired"] = 1
    with pytest.raises(SystemExit):
        sv.main([str(tmp_path / "K.h5"), "2", "--r_sq", "30", "--no_mpi", "--device", "cpu", "--velocity", "none"])


def test_read_chunked_matches_plain_slicing(tmp_path):
    import h5py

    x = np.random.default_rng(3).standard_normal((10, 14))
    with h5py.File(tmp_path / "x.h5", "w") as h:
        h.create_dataset("c", data=x, chunks=(4, 5))
        h.create_dataset("n", data=x)
    with h5py.File(tmp_path / "x.h5", "r") as h:
        for r0, r1, c0, c1 in ((0, 10, 0, 14), (4, 8, 5, 10), (3, 9, 2, 13), (8, 10, 10, 14), (1, 2, 6, 7)):
            for name in ("c", "n"):
                assert np.array_equal(sv.read_chunked(h[name], r0, r1, c0, c1), x[r0:r1, c0:c1])
        assert sv.read_chunked(h["c"], 0, 4, 0, 5, np.float32).dtype == np.float32


def _packed(n, seed):
    """A PackedStore holding a random lower-triangular L and the upper triangle of a symmetric M, plus the
    dense fp64 references (the other triangle of each view is the neighbour's data, i.e. junk)."""
    rng = np.random.default_rng(seed)
    L = np.tril(rng.standard_normal((n, n))) + 4.0 * np.eye(n)
    M = rng.standard_normal((n, n))
    M = M + M.T
    P = sv.PackedStore(n, torch.float32, "cpu")
    P.lower(n).copy_(torch.as_tensor(L, dtype=torch.float32))
    sv.set_upper_(P.upper(n), 0, torch.as_tensor(M))
    return P, L.astype(np.float32).astype(np.float64), M.astype(np.float32).astype(np.float64)


def test_packed_store_triangle_kernels():
    n = 37
    P, L, M = _packed(n, 7)
    Lv, Uv = P.lower(n), P.upper(n)
    assert np.array_equal(np.tril(Lv.numpy()), L) and np.array_equal(np.triu(Uv.numpy()), np.triu(M))
    rng = np.random.default_rng(8)
    B = rng.standard_normal((n, 5))
    for nb in (4, 16, 64):
        x = sv.solve_lower_(Lv, torch.as_tensor(B).clone(), nb=nb).numpy()  # fp64 arithmetic on fp32 storage
        assert np.allclose(L @ x, B, rtol=1e-12, atol=1e-12)
        x = sv.solve_lower_t_(Lv, torch.as_tensor(B).clone(), nb=nb).numpy()
        assert np.allclose(L.T @ x, B, rtol=1e-12, atol=1e-12)
        assert np.allclose(sv.symm_upper_mm(Uv, torch.as_tensor(B), nb=nb).numpy(), M @ B, rtol=1e-12, atol=1e-12)
        for cols in (False, True):  # row / column panels (AOED_SV_COL_PANELS)
            x = sv.solve_lower_(Lv, torch.as_tensor(B).clone(), nb=nb, cols=cols).numpy()
            assert np.allclose(L @ x, B, rtol=1e-12, atol=1e-12)
            assert np.allclose(sv.symm_upper_mm(Uv, torch.as_tensor(B), nb=nb, cols=cols).numpy(), M @ B,
                               rtol=1e-12, atol=1e-12)
        x32 = sv.solve_lower_(Lv, torch.as_tensor(B, dtype=torch.float32), nb=nb)  # fp32 arithmetic
        assert x32.dtype == torch.float32 and np.allclose(L @ x32.numpy(), B, rtol=1e-3, atol=1e-3)
    # rank update of the upper triangle leaves the factor (the other triangle) untouched
    a, b = rng.standard_normal((n, 3)).astype(np.float32), rng.standard_normal((n, 3)).astype(np.float32)
    sv.rank_update_upper_(Uv, torch.as_tensor(a), torch.as_tensor(b), alpha=-0.5, nb=8)
    ref = M - 0.5 * a.astype(np.float64) @ b.astype(np.float64).T
    assert np.allclose(np.triu(Uv.numpy()), np.triu(ref), rtol=1e-5, atol=1e-5)
    assert np.array_equal(np.tril(Lv.numpy()), L)
    # growing keeps both triangles
    before_l, before_u = np.tril(Lv.numpy()).copy(), np.triu(Uv.numpy()).copy()
    P.ensure(n + 5)
    assert P.cap >= n + 5 and np.array_equal(np.tril(P.lower(n).numpy()), before_l)
    assert np.array_equal(np.triu(P.upper(n).numpy()), before_u)


@pytest.mark.skipif(not (torch.cuda.is_available() and getattr(torch.version, "hip", None)), reason="ROCm GPU only")
def test_rocm_diag_inverse_cache_identical():
    """The per-factor cache of inverted diagonal blocks (GreedyState._tri) changes nothing, bit for bit."""
    import rocm_compat
    was = rocm_compat.active()
    rocm_compat.install()
    try:
        n = 300
        P, L, M = _packed(n, 11)
        dev = torch.device("cuda")
        Pg = sv.PackedStore(n, torch.float32, dev)
        Pg.A.copy_(P.A)
        Lv = Pg.lower(n)  # strided fp32 view, fp64 right-hand sides: as in score()
        B = torch.as_tensor(np.random.default_rng(12).standard_normal((n, 6)), device=dev)
        cache = {}
        for _ in range(2):  # second pass uses the cached blocks
            for nb in (64, 128):
                assert torch.equal(sv.solve_lower_(Lv, B.clone(), nb=nb, cache=cache), sv.solve_lower_(Lv, B.clone(), nb=nb))
                assert torch.equal(sv.solve_lower_t_(Lv, B.clone(), nb=nb, cache=cache),
                                   sv.solve_lower_t_(Lv, B.clone(), nb=nb))
        assert len(cache) == 2 * 7  # blocks [0:64] .. [256:300] and [0:128] .. [256:300] ([256:300] shared)
    finally:
        if not was:
            rocm_compat.uninstall()


def test_cholesky_packed_in_one_store():
    """Kt in the upper slot, its factor written to the lower slot of the same array, fp64 arithmetic."""
    rng = np.random.default_rng(5)
    n = 70
    x = rng.standard_normal((n, 90))
    K64 = np.eye(n) + 1e4 * x @ np.diag(np.logspace(-6, 0, 90)) @ x.T
    K32 = torch.as_tensor(K64, dtype=torch.float32)
    ref = torch.linalg.cholesky(K32.double())
    for nb, cb in ((16, 8), (16, 64), (100, 100)):
        P = sv.PackedStore(n, torch.float32, "cpu")
        sv.set_upper_(P.upper(n), 0, K32)
        logdet = sv.cholesky_packed_(P.upper(n), P.lower(n), nb=nb, cb=cb)
        L = torch.tril(P.lower(n)).double()
        assert torch.equal(torch.triu(P.upper(n)), torch.triu(K32))  # Kt is still there
        assert float((L - ref).abs().max() / ref.abs().max()) < 2e-5  # stored columns are fp32
        assert float((L @ L.T - K32.double()).norm() / K32.double().norm()) < 1e-7
        assert abs(logdet - float(torch.linalg.slogdet(K32.double())[1])) < 1e-4


@pytest.mark.parametrize("velocity", VELOCITY)
@pytest.mark.parametrize("objective", OBJECTIVES)
def test_capacity_growth_and_fixed_capacity_agree(synth, velocity, objective):
    """The retained store allocated for the budget and one that has to grow give the same greedy."""
    sy = synth["lag_trunc"]
    a = sv.greedy(sv.GreedyState(sy.problem(), objective, velocity, torch.float64, capacity=6), 6)
    b = sv.greedy(sv.GreedyState(sy.problem(), objective, velocity, torch.float64, capacity=1), 6)
    assert a[0] == b[0] and max(rel(x, y) for x, y in zip(a[1], b[1])) < 1e-12


@pytest.mark.parametrize("velocity", VELOCITY)
@pytest.mark.parametrize("arith", ("double", "mixed", "single"))
def test_standard_a_single_precision_storage(synth, velocity, arith):
    """fp32 retained matrices: fp64-accumulated solves (and Mt X) keep the standard A greedy on track."""
    sy = synth["lag_trunc"]
    st = sv.GreedyState(sy.problem(np.float32), "aoptimal", velocity, torch.float32, stda_arith=arith)
    S, vals = sv.greedy(st, 4)
    S_ref, vals_ref = sy.brute_greedy("aoptimal", velocity, 4)
    assert S == S_ref and max(rel(v, r) for v, r in zip(vals, vals_ref)) < 2e-4
    assert rel(st.value, vals_ref[-1]) < 2e-4  # tr(K^-1 M) recomputed from the packed state


@pytest.mark.parametrize("velocity", VELOCITY)
@pytest.mark.parametrize("objective", ("qoi", "aqoi"))
def test_e0_double_with_single_storage(synth, velocity, objective):
    """e0_double (AOED_SV_E0_F64): fp64 E0 solve on fp32 storage.  Same picks, the refreshed value is at least as
    close to brute force as the fp32 solve, E0 stays in the storage dtype; no effect with fp64 storage."""
    sy = synth["lag_trunc"]
    S_ref, vals_ref = sy.brute_greedy(objective, velocity, 4)
    errs = {}
    for e0d in (False, True):
        st = sv.GreedyState(sy.problem(np.float32), objective, velocity, torch.float32, e0_double=e0d)
        assert st.e0_64 == e0d
        S, vals = sv.greedy(st, 4)
        assert S == S_ref and max(rel(v, r) for v, r in zip(vals, vals_ref)) < 2e-4
        assert st.E0.dtype == torch.float32
        errs[e0d] = rel(st.value, vals_ref[-1])
    assert errs[True] < 2e-4 and errs[True] <= errs[False] * 1.5 + 1e-12
    a = sv.greedy(sv.GreedyState(sy.problem(), objective, velocity, torch.float64), 4)
    st64 = sv.GreedyState(sy.problem(), objective, velocity, torch.float64, e0_double=True)
    assert not st64.e0_64 and sv.greedy(st64, 4) == a  # fp64 storage: bit for bit unchanged


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_kt_in_host_memory(synth, objective):
    """Paired velocity with Kt streamed from host memory: same greedy, also after a rebuild and with growth."""
    sy = synth["lag_trunc"]
    ref = sv.greedy(sv.GreedyState(sy.problem(), objective, "paired", torch.float64, capacity=6), 6)
    st = sv.GreedyState(sy.problem(), objective, "paired", torch.float64, capacity=2, kt_host=True)
    assert st.P2 is None and st.Kh is not None
    for c in ref[0][:3]:
        st.append(c, refresh=False)
    st.refresh()
    assert rel(st.value, ref[1][2]) < 1e-10
    S, vals = sv.greedy(st, 6)
    assert S == ref[0] and max(rel(v, r) for v, r in zip(vals, ref[1][3:])) < 1e-10
    st32 = sv.GreedyState(sy.problem(np.float32), objective, "paired", torch.float32, kt_host=True)
    assert sv.greedy(st32, 4)[0] == ref[0][:4]


def test_host_upper_queued_updates():
    """Queued rank updates of growing leading blocks, applied by flush() or while the panels are read."""
    rng = np.random.default_rng(11)
    n = 23
    K = rng.standard_normal((n, n))
    K = K + K.T
    ups = [(rng.standard_normal((m, 2)).astype(np.float32), rng.standard_normal((m, 2)).astype(np.float32), -0.3)
           for m in (7, 15, 23)]
    ref = K.astype(np.float32).astype(np.float64)
    for a, b, al in ups:
        m = a.shape[0]
        ref[:m, :m] += al * a.astype(np.float64) @ b.astype(np.float64).T
    for limit in (0, 1 << 40):  # flush on every call / only when read
        H = sv.HostUpper(n, torch.float32, torch.device("cpu"))
        H.A.copy_(torch.as_tensor(K, dtype=torch.float32))
        for a, b, al in ups:
            H.rank_update(torch.as_tensor(a), torch.as_tensor(b), al, limit=limit)
        assert (len(H.pending) == 0) == (limit == 0)
        rows, done = H.read_all(n)
        got = np.zeros((n, n))
        for p0 in range(0, n, 5):
            p1 = min(n, p0 + 5)
            got[p0:p1, p0:] = rows(p0, p1).numpy()
        done()
        assert not H.pending
        assert np.allclose(np.triu(got), np.triu(ref), rtol=1e-5, atol=1e-5)
        assert np.allclose(np.triu(H.A.numpy()), np.triu(ref), rtol=1e-5, atol=1e-5)  # written back


# ---------------------------------------------------------------------------------------------
# Velocity noise different from pressure noise: K = blockdiag(I, alpha I) + s C
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("alpha", (0.03, 9.0))
@pytest.mark.parametrize("variant", ("eul_trunc", "lag_trunc"))
@pytest.mark.parametrize("objective", OBJECTIVES)
def test_velocity_noise_ratio_matches_brute_force(synth, alpha, variant, objective):
    """Scaling the velocity tensors at load (a, aq, a2 by alpha^-1/2, Gamma_red, Gamma2 by 1/alpha) gives
    the objectives, candidate scores and greedy sequence of the dense problem with noise blockdiag(I, alpha I)."""
    sy = synth[variant]
    for S in ([9, 2, 7], [0, 11, 5, 3, 8]):
        st = sv.GreedyState(sy.problem(noise_ratio=alpha), objective, "paired", torch.float64)
        for j, c in enumerate(S):
            assert rel(st.score(c), sy.brute(S[: j + 1], objective, "paired", alpha)) < 1e-9
            st.append(c)
            assert rel(st.value, sy.brute(S[: j + 1], objective, "paired", alpha)) < 1e-9
    S, vals = sv.greedy(sv.GreedyState(sy.problem(noise_ratio=alpha), objective, "paired", torch.float64), 5)
    S_ref, vals_ref = sy.brute_greedy(objective, "paired", 5, alpha=alpha)
    assert S == S_ref and max(rel(v, r) for v, r in zip(vals, vals_ref)) < 1e-9


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_velocity_noise_ratio_limits(synth, objective):
    """alpha = 1 is the default exactly; alpha -> infinity removes the velocity information (pressure only)."""
    sy = synth["lag_trunc"]
    S = [0, 11, 5, 3]
    one = sv.GreedyState(sy.problem(noise_ratio=1.0), objective, "paired", torch.float64)
    dflt = sv.GreedyState(sy.problem(), objective, "paired", torch.float64)
    big = sv.GreedyState(sy.problem(noise_ratio=1e12), objective, "paired", torch.float64)
    none = sv.GreedyState(sy.problem(), objective, "none", torch.float64)
    for c in S:
        for st in (one, dflt, big, none):
            st.append(c)
    assert one.value == dflt.value
    assert rel(big.value, none.value) < 1e-8
    with pytest.raises(ValueError):
        sy.problem(noise_ratio=0.0)


def test_cli_velocity_noise_ratio(synth, tmp_path):
    sy = synth["lag_trunc"]
    write_files(sy, tmp_path)
    for objective in ("aqoi", "aoptimal"):
        S_ref, vals_ref = sy.brute_greedy(objective, "paired", 4, alpha=0.2)
        S, vals = cli(tmp_path, objective, "paired", 4, tmp_path / f"{objective}.txt", sy,
                      extra=["--vel_noise_ratio", "0.2"])
        assert S == S_ref and max(rel(v, r) for v, r in zip(vals, vals_ref)) < 1e-9
