"""In-place fp64 LAPACK / BLAS calls on numpy arrays through the OpenBLAS (ILP64) that numpy ships.

The Frontier environment has numpy but no scipy, and numpy.linalg has neither an in-place Cholesky nor
triangular solves; the dense calibration matrices (up to 147,000^2 = 173 GB) leave no room for copies.
This module calls the LAPACK routines of the library numpy itself links (``numpy.libs/libscipy_openblas64_*``,
symbols ``scipy_<name>_64_``, 64-bit integers), with ``AOED_LAPACK=mkl`` the Intel MKL linked into torch's CPU
library (``libtorch_cpu.so``, symbols ``<name>_64_``; needed for n ~ 147,000, where this OpenBLAS's dpotrf reports
a spurious failure), or of ``$AOED_LAPACK_LIB`` (symbol prefix/suffix
``$AOED_LAPACK_PREFIX`` / ``$AOED_LAPACK_SUFFIX``).

Conventions: matrices are Fortran-ordered views (``a.T`` of a C-ordered array is one, no copy), exactly as
scipy.linalg.lapack is used in the Perlmutter check-1 scripts:
    potrf(a, lower=False)            a = U^T U, U in the upper triangle (in place; lower triangle untouched)
    potrs(u, b, lower=False)         b <- A^-1 b with the factor from potrf (in place)
    trtrs(u, b, lower=False, trans)  b <- U^-1 b (trans=0) or U^-T b (trans=1) (in place)
    trmm_left(u, b, lower, trans)    b <- op(U) b (in place)
Threads: OPENBLAS_NUM_THREADS (read when numpy is imported) or set_threads(n).
"""
import ctypes
import glob
import os

import numpy as np

_lib = None
_pre, _suf = "scipy_", "_64_"
_int = ctypes.c_int64


def _load():
    global _lib, _pre, _suf, _int
    if _lib is not None:
        return _lib
    path = os.environ.get("AOED_LAPACK_LIB")
    if os.environ.get("AOED_LAPACK", "").lower() == "mkl" and not path:
        # Intel MKL as linked into torch's CPU library (ILP64 symbols <name>_64_); importing torch first loads
        # its dependencies.  Threads: MKL_NUM_THREADS / OMP_NUM_THREADS.
        import torch
        path = os.path.join(os.path.dirname(torch.__file__), "lib", "libtorch_cpu.so")
        _pre, _suf, _int = "", "_64_", ctypes.c_int64
        _lib = ctypes.CDLL(path)
        return _lib
    if path:
        _pre = os.environ.get("AOED_LAPACK_PREFIX", "")
        _suf = os.environ.get("AOED_LAPACK_SUFFIX", "_")
        if os.environ.get("AOED_LAPACK_INT32"):
            _int = ctypes.c_int32
    else:
        d = os.path.join(os.path.dirname(os.path.dirname(np.__file__)), "numpy.libs")
        cands = sorted(glob.glob(os.path.join(d, "libscipy_openblas64_*.so*")))
        if not cands:
            raise RuntimeError(f"no libscipy_openblas64_ in {d}; set AOED_LAPACK_LIB")
        path = cands[0]
    _lib = ctypes.CDLL(path)
    return _lib


def library():
    _load()
    return _lib._name


def _f(name):
    return getattr(_load(), _pre + name + _suf)


def _c(ch):
    return ctypes.c_char_p(ch.encode())


def _i(v):
    return ctypes.byref(_int(int(v)))


def _ptr(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _check_f(a, name):
    if a.dtype != np.float64 or not a.flags.f_contiguous:
        raise ValueError(f"{name}: need a Fortran-contiguous float64 array (got {a.dtype}, "
                         f"F={a.flags.f_contiguous}); pass x.T of a C-ordered array or np.asfortranarray(x)")


_ONE = ctypes.c_size_t(1)


def set_threads(n):
    try:
        _load()
        getattr(_lib, _pre + "openblas_set_num_threads" + _suf)(ctypes.c_int(int(n)))
    except AttributeError:
        pass


def get_threads():
    try:
        _load()
        return int(getattr(_lib, _pre + "openblas_get_num_threads" + _suf)())
    except AttributeError:
        return -1


def potrf(a, lower=False):
    """In-place Cholesky of the symmetric F-ordered a; returns info (0 = success)."""
    _check_f(a, "potrf")
    n = a.shape[0]
    assert a.shape == (n, n)
    info = _int(0)
    _f("dpotrf")(_c("L" if lower else "U"), _i(n), _ptr(a), _i(max(1, n)), ctypes.byref(info), _ONE)
    return int(info.value)


def potrs(u, b, lower=False):
    """b <- A^-1 b in place, u = potrf factor; b F-ordered (n,) or (n, m). Returns info."""
    _check_f(u, "potrs")
    _check_f(b, "potrs rhs")
    n = u.shape[0]
    m = 1 if b.ndim == 1 else b.shape[1]
    assert b.shape[0] == n
    info = _int(0)
    _f("dpotrs")(_c("L" if lower else "U"), _i(n), _i(m), _ptr(u), _i(max(1, n)), _ptr(b), _i(max(1, n)),
                 ctypes.byref(info), _ONE)
    return int(info.value)


def _has(name):
    try:
        _f(name)
        return True
    except AttributeError:
        return False


def trtrs(u, b, lower=False, trans=0):
    """b <- op(T)^-1 b in place (op = identity for trans=0, transpose for trans=1). Returns info.
    (dtrsm when the library has no dtrtrs; the factor's diagonal is then not checked for zeros.)"""
    _check_f(u, "trtrs")
    _check_f(b, "trtrs rhs")
    n = u.shape[0]
    m = 1 if b.ndim == 1 else b.shape[1]
    assert b.shape[0] == n
    if not _has("dtrtrs"):
        al = ctypes.c_double(1.0)
        _f("dtrsm")(_c("L"), _c("L" if lower else "U"), _c("T" if trans else "N"), _c("N"), _i(n), _i(m),
                    ctypes.byref(al), _ptr(u), _i(max(1, n)), _ptr(b), _i(max(1, n)), _ONE, _ONE, _ONE, _ONE)
        return 0
    info = _int(0)
    _f("dtrtrs")(_c("L" if lower else "U"), _c("T" if trans else "N"), _c("N"), _i(n), _i(m), _ptr(u),
                 _i(max(1, n)), _ptr(b), _i(max(1, n)), ctypes.byref(info), _ONE, _ONE, _ONE)
    return int(info.value)


def trmm_left(u, b, lower=False, trans=0, alpha=1.0):
    """b <- alpha op(T) b in place (BLAS dtrmm, side L, non-unit diagonal); only T's triangle is read."""
    _check_f(u, "trmm")
    _check_f(b, "trmm rhs")
    n = u.shape[0]
    m = 1 if b.ndim == 1 else b.shape[1]
    assert b.shape[0] == n
    if not _has("dtrmm"):
        _trmm_numpy(u, b, lower, trans, alpha)
        return
    al = ctypes.c_double(alpha)
    _f("dtrmm")(_c("L"), _c("L" if lower else "U"), _c("T" if trans else "N"), _c("N"), _i(n), _i(m),
                ctypes.byref(al), _ptr(u), _i(max(1, n)), _ptr(b), _i(max(1, n)), _ONE, _ONE, _ONE, _ONE)


def _trmm_numpy(u, b, lower, trans, alpha, panel=4096):
    """dtrmm (side L) by row panels with numpy GEMMs; only the triangle of u is read."""
    n = u.shape[0]
    T = u.T   # C-ordered view of the F-ordered u: T[r, c] = u[c, r]
    low = (lower and not trans) or (not lower and trans)   # op(u) is lower triangular
    b2 = b.reshape(n, -1)
    out = np.empty_like(b2)

    def opu(r0, r1, c0, c1):   # op(u)[r0:r1, c0:c1]
        return u[r0:r1, c0:c1] if not trans else T[r0:r1, c0:c1]

    for r0 in range(0, n, panel):
        r1 = min(n, r0 + panel)
        d = opu(r0, r1, r0, r1)
        d = np.tril(d) if low else np.triu(d)
        if low:
            out[r0:r1] = opu(r0, r1, 0, r0) @ b2[:r0] + d @ b2[r0:r1]
        else:
            out[r0:r1] = d @ b2[r0:r1] + opu(r0, r1, r1, n) @ b2[r1:]
    b2[:] = alpha * out
