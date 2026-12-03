"""Replacements for torch GPU linear algebra that fails with the ROCm torch wheels (torch 2.10.0+rocm7.1 on
MI250X / MI210), installed by monkeypatching so the study code is unchanged:

    import rocm_compat; rocm_compat.install()      (frontier/launch.py and frontier/validate.py do this)

Failures seen with that wheel (HIPBLAS_STATUS_ALLOC_FAILED / HIPSOLVER_STATUS_INTERNAL_ERROR):
  * solve_triangular (hipblas trsm, batched and not) beyond small sizes, also inside lu_solve / linalg.solve;
  * batched LU (hipblasDgetrfBatched): batched lu_factor, slogdet, solve;
  * cholesky_solve / cholesky_inverse (potrs) once the right-hand side of one matrix exceeds ~2 GiB.
Routines that work at all sizes tested and are used here as building blocks: GEMM / bmm, non-batched getrf
(lu_factor_ex on a 2-D tensor, up to n = 20000), potrs below 2 GiB of right-hand side.

What install() patches (GPU tensors on a ROCm build only; CPU tensors, non-ROCm builds, complex dtypes,
autograd and out= of the LU routines go to the original functions):
  torch.linalg.solve_triangular  blocked left-looking substitution (trsm below), always
  torch.linalg.lu_solve          row permutation + two trsm, always
  torch.linalg.solve             lu_factor_ex + lu_solve above, always
  torch.linalg.lu_factor(_ex)    batched input: CPU LAPACK for n <= 1024 (faster than the GPU loop at
                                 (600, 420, 420)), else a loop over the native non-batched getrf
  torch.linalg.slogdet           batched input: from that LU
  torch.cholesky_solve           right-hand side split into column chunks of < 1 GiB per matrix
  torch.cholesky_inverse         potrs on chunks of identity columns, when n^2 elements exceed 1 GiB
  torch.linalg.cholesky(_ex)     batched fp32 with 257 <= n <= 384: loop over the non-batched routine
                                 (batched spotrf fails with a launch failure for n = 257..352)

Environment: AOED_ROCM_COMPAT=0 disables install(); AOED_ROCM_COMPAT_VERBOSE=1 prints one line to stderr;
AOED_ROCM_TRSM_NB (power of two, default 128) is the diagonal block size; AOED_ROCM_TRSM_TMP_MB (default
512) bounds the temporaries of one trsm call.  Importing this module imports torch only.
"""
import os
import sys

import numpy as np
import torch

_ORIG = {}
_ACTIVE = False
_CHOL_MAX_BYTES = 1 << 30  # potrs right-hand side per matrix, half the observed failure size


def _env_int(name, default):
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _nb():
    nb = _env_int("AOED_ROCM_TRSM_NB", 128)
    return nb if nb >= 1 and nb & (nb - 1) == 0 else 128


def _next_pow2(n):
    return 1 << max(0, int(n - 1).bit_length())


def _orig(name):
    if name in _ORIG:
        return _ORIG[name]
    return getattr(torch if name in _TORCH else torch.linalg, name)


# ------------------------------------------------------------------------------------------------
# triangular solve
def _inv_lower_pow2(T):
    """Inverses of the lower-triangular (..., m, m) matrices T, m a power of two: recursive 2 x 2 block
    inversion inv([[A, 0], [C, D]]) = [[A^-1, 0], [-D^-1 C A^-1, D^-1]], all blocks of one level at once."""
    m = T.shape[-1]
    Tf = T.reshape(-1, m, m)
    W = torch.zeros_like(Tf)
    W.diagonal(dim1=-2, dim2=-1).copy_(Tf.diagonal(dim1=-2, dim2=-1).reciprocal())
    bt = Tf.shape[0]
    s = 1
    while s < m:
        size, stride = (bt, m // (2 * s), s, s), (m * m, 2 * s * (m + 1), m, 1)

        def blk(X, r, c):
            return X.as_strided(size, stride, X.storage_offset() + r * s * m + c * s)

        blk(W, 1, 0).copy_(-(blk(W, 1, 1) @ (blk(Tf, 1, 0) @ blk(W, 0, 0))))
        s *= 2
    return W.reshape(T.shape)


def _diag_block_inverses(A, upper, unit, nb):
    """Inverses of the nb x nb diagonal blocks of the triangle of A (the last block padded with I):
    (*A.batch, nblk, nb, nb).  Only the diagonal blocks of A are copied."""
    n = A.shape[-1]
    batch = A.shape[:-2]
    nfull, rem = divmod(n, nb)
    D = A.new_zeros(batch + (nfull + (rem > 0), nb, nb))
    st = A.stride()
    if nfull:
        D[..., :nfull, :, :] = A.as_strided(batch + (nfull, nb, nb), st[:-2] + (nb * (st[-2] + st[-1]), st[-2], st[-1]),
                                            A.storage_offset())
    if rem:
        r0 = nfull * nb
        D[..., nfull, :rem, :rem] = A[..., r0:, r0:]
        D[..., nfull, rem:, rem:].diagonal(dim1=-2, dim2=-1).fill_(1)
    if upper:
        D = D.transpose(-1, -2)
    D = torch.tril(D)
    if unit:
        D.diagonal(dim1=-2, dim2=-1).fill_(1)
    W = _inv_lower_pow2(D)
    return W.transpose(-1, -2) if upper else W


def _sub_mm_(C, A, B):
    """C -= A @ B, in place without a temporary where BLAS allows it."""
    if C.dim() == 2 and A.dim() == 2:
        C.addmm_(A, B, alpha=-1.0)
    elif C.dim() == 3 and A.dim() == 3 and A.shape[0] == C.shape[0] and B.shape[0] == C.shape[0]:
        C.baddbmm_(A, B, alpha=-1.0)
    else:
        C.sub_(torch.matmul(A, B))


def diag_block_inverses(A, upper, unitriangular=False, nb=None):
    """The inverted diagonal blocks trsm_left_ computes for tri(A): pass them as ``dinv`` to repeated
    solves with the same A (same arithmetic, the inversion is done once)."""
    return _diag_block_inverses(A, upper, unitriangular, min(nb or _nb(), _next_pow2(A.shape[-1])))


def trsm_left_(A, X, upper, unitriangular=False, nb=None, tmp_bytes=None, dinv=None):
    """X <- tri(A)^-1 X in place.  A (..., n, n) broadcasts to X (..., n, k), which has the full batch
    shape and no internal overlap.  Only the triangle of A is read; A is never copied beyond its diagonal
    blocks.  Left-looking blocked substitution: for each block row, one GEMM with the solved rows, then
    the precomputed inverse of the nb x nb diagonal block (as in rocBLAS / MAGMA trsm).  ``dinv``:
    diag_block_inverses(A, upper, unitriangular, nb) from an earlier call with the same A."""
    n, k = A.shape[-1], X.shape[-1]
    if n == 0 or X.numel() == 0:
        return X
    nbe = min(nb or _nb(), _next_pow2(n))
    Dinv = _diag_block_inverses(A, upper, unitriangular, nbe) if dinv is None else dinv
    if tmp_bytes is None:
        tmp_bytes = _env_int("AOED_ROCM_TRSM_TMP_MB", 512) << 20
    nbatch = X.numel() // max(1, n * k)
    chunk = max(min(k, 64), tmp_bytes // max(1, 2 * nbatch * nbe * X.element_size()))
    blocks = [(i0, min(n, i0 + nbe)) for i0 in range(0, n, nbe)]
    order = list(enumerate(blocks))
    if upper:
        order.reverse()
    for c0 in range(0, k, chunk):
        Xc = X[..., c0 : c0 + chunk]
        for bi, (i0, i1) in order:
            Xi = Xc[..., i0:i1, :]
            if not upper and i0 > 0:
                _sub_mm_(Xi, A[..., i0:i1, :i0], Xc[..., :i0, :])
            elif upper and i1 < n:
                _sub_mm_(Xi, A[..., i0:i1, i1:], Xc[..., i1:, :])
            m = i1 - i0
            Xi.copy_(torch.matmul(Dinv[..., bi, :m, :m], Xi))
    return X


def _no_internal_overlap(t):
    return all(s > 0 or d <= 1 for s, d in zip(t.stride(), t.shape))


def _same_view(a, b):
    return (a.data_ptr() == b.data_ptr() and a.shape == b.shape and a.stride() == b.stride()
            and a.dtype == b.dtype)


def _shares_storage(a, b):
    return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()


def solve_triangular(A, B, *, upper, left=True, unitriangular=False, out=None, nb=None):
    """torch.linalg.solve_triangular through trsm_left_ (any device).  Makes one copy of B (none when
    out is B itself, the in-place form used in the repository)."""
    if A.dim() < 2 or B.dim() < 2 or A.shape[-1] != A.shape[-2]:
        raise RuntimeError("solve_triangular: A must be a batch of square matrices and B a batch of matrices")
    n = A.shape[-1]
    if (B.shape[-2] if left else B.shape[-1]) != n:
        raise RuntimeError(f"solve_triangular: incompatible shapes {tuple(A.shape)} and {tuple(B.shape)}")
    if A.dtype != B.dtype:
        raise RuntimeError(f"solve_triangular: dtypes differ ({A.dtype}, {B.dtype})")
    shape = torch.broadcast_shapes(A.shape[:-2], B.shape[:-2]) + B.shape[-2:]
    X = None
    if out is not None and tuple(out.shape) == tuple(shape) and out.dtype == B.dtype and out.device == B.device \
            and _no_internal_overlap(out) and not _shares_storage(out, A):
        if _same_view(out, B):
            X = out
        elif not _shares_storage(out, B):
            X = out
            X.copy_(B.expand(shape))
    if X is None:
        X = B.expand(shape).clone()
    if left:
        trsm_left_(A, X, upper, unitriangular, nb)
    else:  # X A = B  <=>  A^T X^T = B^T
        trsm_left_(A.mT, X.mT, not upper, unitriangular, nb)
    if out is not None and X is not out:
        if tuple(out.shape) != tuple(shape):
            out.resize_(shape)
        out.copy_(X)
        return out
    return X


# ------------------------------------------------------------------------------------------------
# LU family
def _perm_from_pivots(piv):
    """Row permutation of the LAPACK pivots (1-based sequential swaps): P^T B = B[..., perm, :].
    Cached on the pivot tensor (keyed by its version counter)."""
    c = getattr(piv, "_aoed_perm", None)
    if c is not None and c[0] == piv._version:
        return c[1]
    n = piv.shape[-1]
    p = piv.detach().reshape(-1, n).cpu().numpy().astype(np.int64) - 1
    perm = np.tile(np.arange(n, dtype=np.int64), (p.shape[0], 1))
    ar = np.arange(p.shape[0])
    for i in range(n):
        j = p[:, i]
        t = perm[ar, i].copy()
        perm[ar, i] = perm[ar, j]
        perm[ar, j] = t
    out = torch.from_numpy(perm.reshape(piv.shape)).to(piv.device)
    try:
        piv._aoed_perm = (piv._version, out)
    except (AttributeError, RuntimeError):
        pass
    return out


def lu_solve(LU, pivots, B, *, left=True, adjoint=False, nb=None):
    """torch.linalg.lu_solve for real dtypes with A = P L U from lu_factor: two trsm_left_ calls."""
    if not left:  # X A = B  <=>  A^T X^T = B^T
        return lu_solve(LU, pivots, B.mT, left=True, adjoint=not adjoint, nb=nb).mT
    n = LU.shape[-1]
    if B.shape[-2] != n or LU.shape[-2] != n:
        raise RuntimeError(f"lu_solve: incompatible shapes {tuple(LU.shape)} and {tuple(B.shape)}")
    shape = torch.broadcast_shapes(LU.shape[:-2], pivots.shape[:-1], B.shape[:-2]) + B.shape[-2:]
    perm = _perm_from_pivots(pivots)
    idx = perm[..., :, None].expand(shape)
    if not adjoint:  # X = U^-1 L^-1 P^T B
        X = torch.gather(B.expand(shape), -2, idx)
        trsm_left_(LU, X, upper=False, unitriangular=True, nb=nb)
        trsm_left_(LU, X, upper=True, unitriangular=False, nb=nb)
        return X
    # A^T X = B: U^T L^T P^T X = B  ->  X = P L^-T U^-T B
    Z = B.expand(shape).clone()
    trsm_left_(LU.mT, Z, upper=False, unitriangular=False, nb=nb)
    trsm_left_(LU.mT, Z, upper=True, unitriangular=True, nb=nb)
    return torch.empty_like(Z).scatter_(-2, idx, Z)


_LU_CPU_MAX_N = 1024  # batched LU of matrices up to this size: CPU LAPACK (faster than the GPU loop)


def lu_factor_ex_looped(A, *, pivot=True):
    """lu_factor_ex of a batch: small matrices on the CPU (copied back), larger ones by the non-batched
    GPU routine, one matrix at a time."""
    f = _orig("lu_factor_ex")
    m, n = A.shape[-2:]
    batch = A.shape[:-2]
    if A.is_cuda and pivot and max(m, n) <= _LU_CPU_MAX_N:
        LU, piv, info = f(A.cpu())
        return LU.to(A.device), piv.to(A.device), info.to(A.device)
    Af = A.reshape(-1, m, n)
    nbt = Af.shape[0]
    LU = torch.empty((nbt, n, m), dtype=A.dtype, device=A.device).mT  # column-major, as torch returns
    piv = torch.empty((nbt, min(m, n)), dtype=torch.int32, device=A.device)
    info = torch.empty((nbt,), dtype=torch.int32, device=A.device)
    for i in range(nbt):
        l, p, inf = f(Af[i], pivot=pivot)
        LU[i].copy_(l)
        piv[i].copy_(p)
        info[i].copy_(inf)
    return LU.reshape(batch + (m, n)), piv.reshape(batch + (min(m, n),)), info.reshape(batch)


def _lu_factor_ex_any(A, pivot=True):
    return lu_factor_ex_looped(A, pivot=pivot) if A.dim() > 2 else _orig("lu_factor_ex")(A, pivot=pivot)


def slogdet_lu(A):
    """(sign, log|det|) from the LU factors (looped LU for batches)."""
    LU, piv, _ = _lu_factor_ex_any(A)
    d = LU.diagonal(dim1=-2, dim2=-1)
    n = A.shape[-1]
    swaps = (piv != torch.arange(1, n + 1, dtype=piv.dtype, device=piv.device)).sum(-1)
    sign = torch.sign(d).prod(-1) * (1 - 2 * (swaps % 2)).to(d.dtype)
    return sign, torch.log(d.abs()).sum(-1)


def _raise_singular(info, api):
    bad = torch.nonzero(info.reshape(-1) > 0).flatten()
    if bad.numel():
        i = int(bad[0])
        where = f"(Batch element {i}): " if info.dim() else ""
        raise torch.linalg.LinAlgError(f"{api}: {where}The solver failed because the input matrix is singular.")


def solve(A, B, *, left=True, nb=None):
    """torch.linalg.solve (real dtypes): LU with partial pivoting + lu_solve."""
    vec = B.dim() == 1 or (B.dim() == A.dim() - 1 and B.shape == A.shape[:-1])
    if vec:
        B = B.unsqueeze(-1) if left else B.unsqueeze(-2)
    LU, piv, info = _lu_factor_ex_any(A)
    _raise_singular(info, "torch.linalg.solve")
    X = lu_solve(LU, piv, B, left=left, nb=nb)
    return X.squeeze(-1 if left else -2) if vec else X


# ------------------------------------------------------------------------------------------------
# Cholesky solves: native potrs in column chunks
def cholesky_solve_chunked(B, L, upper=False, max_bytes=_CHOL_MAX_BYTES, out=None):
    f = _orig("cholesky_solve")
    n, k = B.shape[-2:]
    shape = torch.broadcast_shapes(B.shape[:-2], L.shape[:-2]) + (n, k)
    X = out if out is not None and tuple(out.shape) == tuple(shape) and not _shares_storage(out, B) \
        and not _shares_storage(out, L) else torch.empty(shape, dtype=B.dtype, device=B.device)
    w = max(1, max_bytes // max(1, n * B.element_size()))
    for c0 in range(0, k, w):
        X[..., c0 : c0 + w].copy_(f(B[..., c0 : c0 + w], L, upper=upper))
    if out is not None and X is not out:
        out.resize_(shape)
        out.copy_(X)
        return out
    return X


def cholesky_inverse_chunked(L, upper=False, max_bytes=_CHOL_MAX_BYTES):
    f = _orig("cholesky_solve")
    n = L.shape[-1]
    X = torch.empty(L.shape, dtype=L.dtype, device=L.device)
    w = max(1, max_bytes // max(1, n * L.element_size()))
    for c0 in range(0, n, w):
        c1 = min(n, c0 + w)
        E = torch.zeros(L.shape[:-2] + (n, c1 - c0), dtype=L.dtype, device=L.device)
        E[..., c0:c1, :].diagonal(dim1=-2, dim2=-1).fill_(1)
        X[..., c0:c1].copy_(f(E, L, upper=upper))
        del E
    return X


# ------------------------------------------------------------------------------------------------
# patched entry points
_REAL = (torch.float32, torch.float64)


def _use(*ts):
    """True if the replacement applies: all tensors on the GPU, real fp32/fp64, no autograd."""
    if not _ACTIVE:
        return False
    for t in ts:
        if not isinstance(t, torch.Tensor) or not t.is_cuda:
            return False
        if t.is_floating_point() and t.dtype not in _REAL:
            return False
        if t.is_complex():
            return False
    return not (torch.is_grad_enabled() and any(t.requires_grad for t in ts))


def _p_solve_triangular(A, B, *, upper, left=True, unitriangular=False, out=None):
    if _use(A, B) and A.dtype == B.dtype and (out is None or _use(out)):
        return solve_triangular(A, B, upper=upper, left=left, unitriangular=unitriangular, out=out)
    return _ORIG["solve_triangular"](A, B, upper=upper, left=left, unitriangular=unitriangular, out=out)


def _copy_out(res, out):
    if out is None:
        return res
    if isinstance(res, tuple):
        for o, r in zip(out, res):
            o.resize_(r.shape)
            o.copy_(r)
        return out
    out.resize_(res.shape)
    out.copy_(res)
    return out


def _p_lu_solve(LU, pivots, B, *, left=True, adjoint=False, out=None):
    if _use(LU, pivots, B) and LU.dtype == B.dtype:
        return _copy_out(lu_solve(LU, pivots, B, left=left, adjoint=adjoint), out)
    return _ORIG["lu_solve"](LU, pivots, B, left=left, adjoint=adjoint, out=out)


def _p_lu_factor_ex(A, *, pivot=True, check_errors=False, out=None):
    if A.dim() > 2 and _use(A):
        res = lu_factor_ex_looped(A, pivot=pivot)
        return torch.return_types.linalg_lu_factor_ex(res) if out is None else _copy_out(res, out)
    return _ORIG["lu_factor_ex"](A, pivot=pivot, check_errors=check_errors, out=out)


def _p_lu_factor(A, *, pivot=True, out=None):
    if A.dim() > 2 and _use(A):
        LU, piv, info = lu_factor_ex_looped(A, pivot=pivot)
        bad = torch.nonzero(info.reshape(-1) > 0).flatten()
        if bad.numel():
            i = int(bad[0])
            j = int(info.reshape(-1)[i])
            raise torch.linalg.LinAlgError(f"torch.linalg.lu_factor: (Batch element {i}): U[{j},{j}] is zero and "
                                           "using it on lu_solve would result in a division by zero.")
        return torch.return_types.linalg_lu_factor((LU, piv)) if out is None else _copy_out((LU, piv), out)
    return _ORIG["lu_factor"](A, pivot=pivot, out=out)


def _p_slogdet(A, *, out=None):
    if A.dim() > 2 and _use(A):
        res = slogdet_lu(A)
        return torch.return_types.linalg_slogdet(res) if out is None else _copy_out(res, out)
    return _ORIG["slogdet"](A, out=out)


def _p_solve(A, B, *, left=True, out=None):
    if _use(A, B) and A.dtype == B.dtype:
        return _copy_out(solve(A, B, left=left), out)
    return _ORIG["solve"](A, B, left=left, out=out)


def _p_cholesky_solve(B, L, upper=False, *, out=None):
    if _use(B, L) and B.dim() >= 2 and B.shape[-2] * B.shape[-1] * B.element_size() > _CHOL_MAX_BYTES:
        return cholesky_solve_chunked(B, L, upper=upper, out=out)
    if out is None:
        return _ORIG["cholesky_solve"](B, L, upper=upper)
    return _ORIG["cholesky_solve"](B, L, upper=upper, out=out)


def _p_cholesky_inverse(L, upper=False, *, out=None):
    if _use(L) and L.dim() >= 2 and L.shape[-1] ** 2 * L.element_size() > _CHOL_MAX_BYTES:
        return _copy_out(cholesky_inverse_chunked(L, upper=upper), out)
    if out is None:
        return _ORIG["cholesky_inverse"](L, upper=upper)
    return _ORIG["cholesky_inverse"](L, upper=upper, out=out)


# Batched fp32 potrf fails ("unspecified launch failure", device stays usable) for 257 <= n <= 352 (measured
# for batch 2..600, n = 2..1199 on gfx90a); non-batched fp32 and fp64 work.  Margin up to 384.
_CHOL32_BAD = (257, 384)


def _chol_bad(A):
    return (A.dtype == torch.float32 and A.dim() > 2 and _CHOL32_BAD[0] <= A.shape[-1] <= _CHOL32_BAD[1]
            and A.numel() > A.shape[-1] ** 2)


def cholesky_ex_looped(A, upper=False):
    """cholesky_ex of a batch by the non-batched routine, one matrix at a time."""
    f = _orig("cholesky_ex")
    n = A.shape[-1]
    Af = A.reshape(-1, n, n)
    L = torch.empty_like(Af, memory_format=torch.contiguous_format)
    info = torch.empty((Af.shape[0],), dtype=torch.int32, device=A.device)
    for i in range(Af.shape[0]):
        l, inf = f(Af[i], upper=upper)
        L[i].copy_(l)
        info[i].copy_(inf)
    return L.reshape(A.shape), info.reshape(A.shape[:-2])


def _chol_loop(A):
    # AOED_CHOL_LOOP=1: every batched factorisation goes through the non-batched routine (diagnostic / fallback
    # for failures of the batched potrf outside the measured fp32 window)
    return _chol_bad(A) or (A.dim() > 2 and os.environ.get("AOED_CHOL_LOOP", "0") == "1")


def _p_cholesky_ex(A, *, upper=False, check_errors=False, out=None):
    if _use(A) and _chol_loop(A):
        L, info = cholesky_ex_looped(A, upper=upper)
        return torch.return_types.linalg_cholesky_ex((L, info)) if out is None else _copy_out((L, info), out)
    return _ORIG["cholesky_ex"](A, upper=upper, check_errors=check_errors, out=out)


def _p_cholesky(A, *, upper=False, out=None):
    if _use(A) and _chol_loop(A):
        L, info = cholesky_ex_looped(A, upper=upper)
        bad = torch.nonzero(info.reshape(-1) > 0).flatten()
        if bad.numel():
            i = int(bad[0])
            raise torch.linalg.LinAlgError(
                f"linalg.cholesky: (Batch element {i}): The factorization could not be completed because the input "
                f"is not positive-definite (the leading minor of order {int(info.reshape(-1)[i])} is not "
                "positive-definite).")
        return _copy_out(L, out)
    return _ORIG["cholesky"](A, upper=upper, out=out)


_LINALG = {"solve_triangular": _p_solve_triangular, "lu_solve": _p_lu_solve, "lu_factor_ex": _p_lu_factor_ex,
           "lu_factor": _p_lu_factor, "slogdet": _p_slogdet, "solve": _p_solve,
           "cholesky": _p_cholesky, "cholesky_ex": _p_cholesky_ex}
_TORCH = {"cholesky_solve": _p_cholesky_solve, "cholesky_inverse": _p_cholesky_inverse}


def active():
    return _ACTIVE


def install():
    """Patch the routines listed in the module docstring (ROCm builds only).  Idempotent.  Returns True if
    the shim is active."""
    global _ACTIVE
    if _ACTIVE:
        return True
    if os.environ.get("AOED_ROCM_COMPAT", "1") == "0" or not getattr(torch.version, "hip", None):
        return False
    for name, f in _LINALG.items():
        _ORIG.setdefault(name, getattr(torch.linalg, name))
        setattr(torch.linalg, name, f)
    for name, f in _TORCH.items():
        _ORIG.setdefault(name, getattr(torch, name))
        setattr(torch, name, f)
    _ACTIVE = True
    if os.environ.get("AOED_ROCM_COMPAT_VERBOSE") == "1":
        print(f"rocm_compat: patched {', '.join(list(_LINALG) + list(_TORCH))} for GPU tensors "
              f"(torch {torch.__version__}, hip {torch.version.hip})", file=sys.stderr, flush=True)
    return True


def uninstall():
    global _ACTIVE
    for name in _LINALG:
        if name in _ORIG:
            setattr(torch.linalg, name, _ORIG[name])
    for name in _TORCH:
        if name in _ORIG:
            setattr(torch, name, _ORIG[name])
    _ACTIVE = False
