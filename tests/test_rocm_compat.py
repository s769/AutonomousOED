"""rocm_compat.py: the replacement algorithms, called directly on CPU tensors, against torch.linalg (LAPACK).

On CPU the installed patch passes through to torch, so the internal functions are called explicitly here.
The GPU path is checked by frontier/validate.py selftest.
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import rocm_compat as rc  # noqa: E402

DT = {torch.float64: 1e-12, torch.float32: 2e-5}


def tri(shape, n, dtype, upper, seed=0):
    """Well-conditioned triangular matrix (random strict triangle, diagonal in [1, 2])."""
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(shape + (n, n), generator=g, dtype=torch.float64) / max(1, n) ** 0.5
    A.diagonal(dim1=-2, dim2=-1).copy_(1 + torch.rand(shape + (n,), generator=g, dtype=torch.float64))
    A = torch.triu(A) if upper else torch.tril(A)
    A = A + (torch.tril(torch.randn_like(A), -1) if upper else torch.triu(torch.randn_like(A), 1))  # junk triangle
    return A.to(dtype)


def rel(x, ref):
    return float((x - ref).abs().max() / ref.abs().max().clamp_min(1e-300)) if ref.numel() else 0.0


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("upper", [False, True])
@pytest.mark.parametrize("left", [True, False])
@pytest.mark.parametrize("unit", [False, True])
@pytest.mark.parametrize("n,nb", [(1, 128), (5, 128), (100, 128), (128, 128), (256, 128), (384, 128), (385, 128),
                                  (300, 64), (333, 16), (256, 32)])
def test_solve_triangular_options(dtype, upper, left, unit, n, nb):
    A = tri((), n, dtype, upper, seed=n)
    B = torch.randn((n, 7) if left else (7, n), dtype=dtype)
    X = rc.solve_triangular(A, B, upper=upper, left=left, unitriangular=unit, nb=nb)
    R = torch.linalg.solve_triangular(A, B, upper=upper, left=left, unitriangular=unit)
    assert X.shape == R.shape and X.dtype == R.dtype
    assert rel(X, R) < DT[dtype]


@pytest.mark.parametrize("ashape,bshape", [((3,), (3,)), ((), (4,)), ((4,), ()), ((2, 1), (1, 3)), ((5,), (1,))])
@pytest.mark.parametrize("left", [True, False])
def test_solve_triangular_broadcast(ashape, bshape, left):
    n = 70
    A = tri(ashape, n, torch.float64, False)
    B = torch.randn(bshape + ((n, 9) if left else (9, n)), dtype=torch.float64)
    X = rc.solve_triangular(A, B, upper=False, left=left, nb=16)
    R = torch.linalg.solve_triangular(A, B, upper=False, left=left)
    assert X.shape == R.shape
    assert rel(X, R) < 1e-12


def test_solve_triangular_views_and_out():
    n = 200
    L = tri((), n, torch.float64, False)
    B = torch.randn(n, 50, dtype=torch.float64)
    R = torch.linalg.solve_triangular(L, B, upper=False)
    # transposed (non-contiguous) factor
    assert rel(rc.solve_triangular(L.mT, B, upper=True, nb=32),
               torch.linalg.solve_triangular(L.mT, B, upper=True)) < 1e-12
    # in place, out=B (the form used in select_sensors / d_opt_certificate)
    X = B.clone()
    ptr = X.data_ptr()
    Y = rc.solve_triangular(L, X, upper=False, out=X, nb=32)
    assert Y is X and X.data_ptr() == ptr and rel(X, R) < 1e-12
    # in place on a row slice of a larger array, factor a column-major strided view
    big = torch.randn(n + 30, 50, dtype=torch.float64)
    blk = big[10 : n + 10]
    keep = big.clone()
    Rb = torch.linalg.solve_triangular(L, blk, upper=False)
    store = torch.empty(n * n, dtype=torch.float64)
    Lcm = torch.as_strided(store, (n, n), (1, n))
    Lcm.copy_(L)
    rc.solve_triangular(Lcm, blk, upper=False, out=blk, nb=64)
    assert rel(blk, Rb) < 1e-12
    assert torch.equal(big[:10], keep[:10]) and torch.equal(big[n + 10 :], keep[n + 10 :])
    # separate out, and out that needs resizing
    o = torch.empty(n, 50, dtype=torch.float64)
    assert rc.solve_triangular(L, B, upper=False, out=o) is o and rel(o, R) < 1e-12
    o = torch.empty(0, dtype=torch.float64)
    rc.solve_triangular(L, B, upper=False, out=o)
    assert o.shape == R.shape and rel(o, R) < 1e-12
    # B unchanged when out is not given
    B0 = B.clone()
    rc.solve_triangular(L, B, upper=False)
    assert torch.equal(B, B0)


@pytest.mark.parametrize("upper,left", [(False, True), (True, False)])
def test_solve_triangular_13440(upper, left):
    """n = 32 * 420 = 105 * 128 (a growing factor of 32 blocks of nt = 420), fp32 to keep it cheap."""
    n = 13440
    g = torch.Generator().manual_seed(2)
    A = torch.randn(n, n, generator=g, dtype=torch.float32).div_(n ** 0.5)
    A = A.triu_() if upper else A.tril_()
    A.diagonal().add_(2.0)
    B = torch.randn((n, 4) if left else (4, n), generator=g, dtype=torch.float32)
    X = rc.solve_triangular(A, B, upper=upper, left=left)
    R = torch.linalg.solve_triangular(A, B, upper=upper, left=left)
    assert rel(X, R) < 1e-4


def test_solve_triangular_column_chunks():
    n = 150
    L = tri((2,), n, torch.float64, False)
    B = torch.randn(2, n, 1000, dtype=torch.float64)
    X = B.clone()
    rc.trsm_left_(L, X, upper=False, nb=32, tmp_bytes=2 * 2 * 32 * 8 * 100)  # chunks of 100 columns
    assert rel(X, torch.linalg.solve_triangular(L, B, upper=False)) < 1e-12


@pytest.mark.parametrize("upper", [False, True])
@pytest.mark.parametrize("n", [100, 300])
def test_trsm_precomputed_diag_inverses_identical(upper, n):
    """dinv from diag_block_inverses gives bit-for-bit the same solve as computing it inside trsm_left_."""
    A = tri((), n, torch.float64, upper, seed=3)
    B = torch.randn(n, 7, dtype=torch.float64, generator=torch.Generator().manual_seed(4))
    for nb in (None, 32):
        ref = rc.trsm_left_(A, B.clone(), upper, nb=nb)
        dinv = rc.diag_block_inverses(A, upper, nb=nb)
        assert torch.equal(rc.trsm_left_(A, B.clone(), upper, nb=nb, dinv=dinv), ref)


@pytest.mark.parametrize("left", [True, False])
def test_solve_triangular_empty(left):
    for n, k, b in [(5, 0, ()), (0, 4, ()), (5, 3, (0,))]:
        A = tri(b, n, torch.float64, False)
        B = torch.randn(b + ((n, k) if left else (k, n)), dtype=torch.float64)
        X = rc.solve_triangular(A, B, upper=False, left=left)
        assert X.shape == torch.linalg.solve_triangular(A, B, upper=False, left=left).shape


def test_diag_inverse_ill_conditioned_backward_error():
    """Unit lower triangular with O(1) random entries (condition number ~1e17): normwise backward error
    stays at roundoff, as for LAPACK trsm."""
    torch.manual_seed(1)
    n = 512
    L = torch.tril(torch.randn(n, n, dtype=torch.float64), -1) + torch.eye(n, dtype=torch.float64)
    B = torch.randn(n, 8, dtype=torch.float64)
    X = rc.solve_triangular(L, B, upper=False)
    assert float((B - L @ X).norm() / (L.norm() * X.norm())) < 1e-15


def gen(shape, n, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape + (n, n), generator=g, dtype=torch.float64) + 3 * n ** 0.5 * torch.eye(n, dtype=torch.float64)


@pytest.mark.parametrize("shape", [(), (4,), (2, 3)])
@pytest.mark.parametrize("n", [1, 7, 130])
def test_lu_family(shape, n):
    A = gen(shape, n, seed=n)
    A[..., 0, :] *= -1  # a negative determinant somewhere
    LU, piv, info = rc.lu_factor_ex_looped(A) if shape else torch.linalg.lu_factor_ex(A)
    LUr, pivr, _ = torch.linalg.lu_factor_ex(A)
    assert torch.equal(piv, pivr) and rel(LU, LUr) < 1e-13 and int(info.abs().max()) == 0
    B = torch.randn(shape + (n, 6), dtype=torch.float64)
    for left in (True, False):
        for adjoint in (False, True):
            Bx = B if left else B.mT
            X = rc.lu_solve(LU, piv, Bx, left=left, adjoint=adjoint, nb=32)
            R = torch.linalg.lu_solve(LUr, pivr, Bx, left=left, adjoint=adjoint)
            assert X.shape == R.shape and rel(X, R) < 1e-11
    s, la = rc.slogdet_lu(A)
    sr, lar = torch.linalg.slogdet(A)
    assert torch.equal(s, sr) and float((la - lar).abs().max()) < 1e-11
    assert rel(rc.solve(A, B), torch.linalg.solve(A, B)) < 1e-11
    assert rel(rc.solve(A, B.mT, left=False), torch.linalg.solve(A, B.mT, left=False)) < 1e-11
    v = B[..., 0]
    assert rel(rc.solve(A, v), torch.linalg.solve(A, v)) < 1e-11


def test_lu_broadcast_and_singular():
    A = gen((3,), 40)
    B = torch.randn(40, 5, dtype=torch.float64)
    LU, piv, _ = rc.lu_factor_ex_looped(A)
    assert rel(rc.lu_solve(LU, piv, B), torch.linalg.solve(A, B)) < 1e-11
    A[1] = 0.0
    s, la = rc.slogdet_lu(A)
    assert float(s[1]) == 0.0 and float(la[1]) == float("-inf")
    with pytest.raises(torch.linalg.LinAlgError):
        rc.solve(A, B)


def test_perm_cache_follows_inplace_change():
    A = gen((), 30)
    LU, piv = torch.linalg.lu_factor(A)
    p1 = rc._perm_from_pivots(piv)
    LU2, piv2 = torch.linalg.lu_factor(gen((), 30, seed=5))
    piv.copy_(piv2)
    assert torch.equal(rc._perm_from_pivots(piv), rc._perm_from_pivots(piv2.clone()))
    assert p1.shape == (30,)


@pytest.mark.parametrize("upper", [False, True])
def test_cholesky_chunked(upper):
    n = 60
    G = torch.randn(2, n, n, dtype=torch.float64)
    A = G @ G.mT + n * torch.eye(n, dtype=torch.float64)
    L = torch.linalg.cholesky(A, upper=upper)
    B = torch.randn(2, n, 1001, dtype=torch.float64)
    X = rc.cholesky_solve_chunked(B, L, upper=upper, max_bytes=n * 8 * 100)
    assert rel(X, torch.cholesky_solve(B, L, upper=upper)) < 1e-12
    o = torch.empty(2, n, 1001, dtype=torch.float64)
    assert rc.cholesky_solve_chunked(B, L, upper=upper, max_bytes=n * 8 * 100, out=o) is o
    assert rel(o, torch.cholesky_solve(B, L, upper=upper)) < 1e-12
    Xi = rc.cholesky_inverse_chunked(L[0], upper=upper, max_bytes=n * 8 * 7)
    assert rel(Xi, torch.cholesky_inverse(L[0], upper=upper)) < 1e-12


@pytest.mark.parametrize("upper", [False, True])
def test_cholesky_looped(upper):
    G = torch.randn(3, 2, 300, 300, dtype=torch.float32)
    A = G @ G.mT / 300 + torch.eye(300)
    L, info = rc.cholesky_ex_looped(A, upper=upper)
    assert L.shape == A.shape and info.shape == (3, 2) and int(info.abs().max()) == 0
    assert rel(L, torch.linalg.cholesky(A, upper=upper)) < 1e-6
    assert rc._chol_bad(A) and not rc._chol_bad(A.double()) and not rc._chol_bad(A[0, 0])
    A[1, 0] = -torch.eye(300)
    assert int(rc.cholesky_ex_looped(A)[1][1, 0]) > 0


def test_install_passthrough_on_cpu(monkeypatch):
    was = rc.active()
    try:
        rc.uninstall()
        monkeypatch.setenv("AOED_ROCM_COMPAT", "0")
        assert rc.install() is False and not rc.active()
        monkeypatch.delenv("AOED_ROCM_COMPAT")
        on = rc.install()
        assert on == bool(torch.version.hip) and rc.install() == on  # idempotent
        L = tri((3,), 50, torch.float64, False)
        B = torch.randn(3, 50, 4, dtype=torch.float64)
        X = torch.linalg.solve_triangular(L, B, upper=False)
        assert torch.equal(X, rc._orig("solve_triangular")(L, B, upper=False))  # CPU goes to torch unchanged
        assert not rc._use(L, B)
    finally:
        rc.uninstall()
        if was:
            rc.install()
