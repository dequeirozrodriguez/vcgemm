"""
vcgemm — V-Cache GEMM Engine Python Frontend

A V-Cache-aware, AVX2-optimized SGEMM/DGEMM library targeting
the AMD Ryzen 7 5700X3D (96MB 3D V-Cache).

Usage:
    import vcgemm
    import numpy as np

    A = np.random.randn(1024, 1024).astype(np.float32)
    B = np.random.randn(1024, 1024).astype(np.float32)
    C = vcgemm.gemm(A, B)

    print(vcgemm.info())
    vcgemm.verify(256)
"""

__version__ = "0.1.0"

import ctypes
import ctypes.util
import os
import sys
import time
from pathlib import Path

import numpy as np

# ═══════════════════════════════════════════════════
# S5.1: Library Loader
# ═══════════════════════════════════════════════════

def _find_library():
    """Search for libvcgemm.so in standard locations."""
    search_paths = [
        # 1. Adjacent to this Python file (pip install layout)
        Path(__file__).parent / "libvcgemm.so",
        # 2. Package build directory
        Path(__file__).parent.parent / "build" / "libvcgemm.so",
        # 3. Project root build directory
        Path(__file__).parent.parent.parent / "build" / "libvcgemm.so",
        # 4. System paths
        Path("/usr/local/lib/libvcgemm.so"),
        Path("/usr/lib/libvcgemm.so"),
    ]

    # Also check VCGEMM_LIB_PATH env var
    env_path = os.environ.get("VCGEMM_LIB_PATH")
    if env_path:
        search_paths.insert(0, Path(env_path))

    for p in search_paths:
        if p.exists():
            return str(p)

    # Try system library search
    found = ctypes.util.find_library("vcgemm")
    if found:
        return found

    raise OSError(
        "Cannot find libvcgemm.so. Searched:\n"
        + "\n".join(f"  {p}" for p in search_paths)
        + "\n\nSet VCGEMM_LIB_PATH or run 'make install'."
    )


# Pre-load libgomp so OpenMP symbols are available
try:
    ctypes.CDLL("libgomp.so.1", mode=ctypes.RTLD_GLOBAL)
except OSError:
    pass  # Will fail later if vcgemm actually needs it

_lib = ctypes.CDLL(_find_library())


# ═══════════════════════════════════════════════════
# S5.2: ctypes Struct Mirrors
# ═══════════════════════════════════════════════════

class _CacheInfo(ctypes.Structure):
    _fields_ = [
        ("l1d_size",  ctypes.c_size_t),
        ("l2_size",   ctypes.c_size_t),
        ("l3_size",   ctypes.c_size_t),
        ("line_size", ctypes.c_size_t),
        ("num_cores", ctypes.c_int),
        ("l3_shared", ctypes.c_int),
    ]


class _TileDims(ctypes.Structure):
    _fields_ = [
        ("MC", ctypes.c_int),
        ("NC", ctypes.c_int),
        ("KC", ctypes.c_int),
        ("MR", ctypes.c_int),
        ("NR", ctypes.c_int),
    ]


class _InfoStruct(ctypes.Structure):
    _fields_ = [
        ("cache",         _CacheInfo),
        ("tiles_fp32",    _TileDims),
        ("tiles_fp64",    _TileDims),
        ("num_threads",   ctypes.c_int),
        ("huge_pages",    ctypes.c_int),
        ("compiler_info", ctypes.c_char_p),
    ]


# ═══════════════════════════════════════════════════
# Symbol Resolution
# ═══════════════════════════════════════════════════

_lib.vcgemm_sgemm.restype = ctypes.c_int
_lib.vcgemm_sgemm.argtypes = [
    ctypes.c_char,                    # transa
    ctypes.c_char,                    # transb
    ctypes.c_int,                     # M
    ctypes.c_int,                     # N
    ctypes.c_int,                     # K
    ctypes.c_float,                   # alpha
    ctypes.POINTER(ctypes.c_float),   # A
    ctypes.c_int,                     # lda
    ctypes.POINTER(ctypes.c_float),   # B
    ctypes.c_int,                     # ldb
    ctypes.c_float,                   # beta
    ctypes.POINTER(ctypes.c_float),   # C
    ctypes.c_int,                     # ldc
]

_lib.vcgemm_dgemm.restype = ctypes.c_int
_lib.vcgemm_dgemm.argtypes = [
    ctypes.c_char,
    ctypes.c_char,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_double,
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_int,
    ctypes.c_double,
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_int,
]

_lib.vcgemm_get_info.restype = _InfoStruct
_lib.vcgemm_get_info.argtypes = []

_lib.vcgemm_set_num_threads.restype = None
_lib.vcgemm_set_num_threads.argtypes = [ctypes.c_int]

# Timing API (S7.1)
class _TimingStruct(ctypes.Structure):
    _fields_ = [
        ("total_ns",   ctypes.c_double),
        ("pack_a_ns",  ctypes.c_double),
        ("pack_b_ns",  ctypes.c_double),
        ("compute_ns", ctypes.c_double),
        ("valid",      ctypes.c_int),
    ]

_lib.vcgemm_get_timing.restype = _TimingStruct
_lib.vcgemm_get_timing.argtypes = []

_lib.vcgemm_set_timing.restype = None
_lib.vcgemm_set_timing.argtypes = [ctypes.c_int]

# ── Element-wise ops symbol resolution ────────────
_fptr = ctypes.POINTER(ctypes.c_float)
_dptr = ctypes.POINTER(ctypes.c_double)

for _name, _res, _args in [
    ("vcgemm_sadd", None, [ctypes.c_int, ctypes.c_float, _fptr, ctypes.c_float, _fptr, _fptr]),
    ("vcgemm_ssub", None, [ctypes.c_int, _fptr, _fptr, _fptr]),
    ("vcgemm_sscale", None, [ctypes.c_int, ctypes.c_float, _fptr, _fptr]),
    ("vcgemm_shadamard", None, [ctypes.c_int, _fptr, _fptr, _fptr]),
    ("vcgemm_sdot", ctypes.c_float, [ctypes.c_int, _fptr, _fptr]),
    ("vcgemm_ssum", ctypes.c_float, [ctypes.c_int, _fptr]),
    ("vcgemm_smax", ctypes.c_float, [ctypes.c_int, _fptr]),
    ("vcgemm_smin", ctypes.c_float, [ctypes.c_int, _fptr]),
    ("vcgemm_snorm", ctypes.c_float, [ctypes.c_int, _fptr]),
    ("vcgemm_stranspose", None, [ctypes.c_int, ctypes.c_int, _fptr, ctypes.c_int, _fptr, ctypes.c_int]),
    ("vcgemm_dadd", None, [ctypes.c_int, ctypes.c_double, _dptr, ctypes.c_double, _dptr, _dptr]),
    ("vcgemm_dsub", None, [ctypes.c_int, _dptr, _dptr, _dptr]),
    ("vcgemm_dscale", None, [ctypes.c_int, ctypes.c_double, _dptr, _dptr]),
    ("vcgemm_dhadamard", None, [ctypes.c_int, _dptr, _dptr, _dptr]),
    ("vcgemm_ddot", ctypes.c_double, [ctypes.c_int, _dptr, _dptr]),
    ("vcgemm_dsum", ctypes.c_double, [ctypes.c_int, _dptr]),
    ("vcgemm_dmax", ctypes.c_double, [ctypes.c_int, _dptr]),
    ("vcgemm_dmin", ctypes.c_double, [ctypes.c_int, _dptr]),
    ("vcgemm_dnorm", ctypes.c_double, [ctypes.c_int, _dptr]),
    ("vcgemm_dtranspose", None, [ctypes.c_int, ctypes.c_int, _dptr, ctypes.c_int, _dptr, ctypes.c_int]),
]:
    fn = getattr(_lib, _name)
    fn.restype = _res
    fn.argtypes = _args

# Error code mapping
_ERRORS = {
    0: "VCGEMM_SUCCESS",
    -1: "VCGEMM_ERR_DIM: Invalid dimensions (M, N, K must be > 0)",
    -2: "VCGEMM_ERR_NULL: NULL pointer",
    -3: "VCGEMM_ERR_LDA: Leading dimension too small",
    -4: "VCGEMM_ERR_TRANS: Invalid transpose character",
}


# ═══════════════════════════════════════════════════
# S5.3: Array Marshalling
# ═══════════════════════════════════════════════════

def _check_and_marshal(arr, name, dtype):
    """Validate and marshal a NumPy array for C consumption.

    Ensures:
    - Correct dtype (float32 or float64)
    - C-contiguous layout (row-major)
    - 2D shape
    - Returns (ctypes pointer, rows, cols, leading_dim)
    """
    if not isinstance(arr, np.ndarray):
        raise TypeError(f"{name} must be a numpy ndarray, got {type(arr)}")

    if arr.dtype != dtype:
        raise TypeError(
            f"{name} has dtype {arr.dtype}, expected {dtype}. "
            f"Use {name}.astype(np.{dtype}) to convert."
        )

    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D, got {arr.ndim}D shape {arr.shape}")

    # Ensure C-contiguous (row-major) — zero-copy if already contiguous
    if not arr.flags["C_CONTIGUOUS"]:
        arr = np.ascontiguousarray(arr)

    rows, cols = arr.shape
    lda = cols  # row-major leading dimension

    if dtype == np.float32:
        ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    else:
        ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    return ptr, rows, cols, lda, arr


# ═══════════════════════════════════════════════════
# S5.4: gemm() — Main API
# ═══════════════════════════════════════════════════

def gemm(A, B, alpha=1.0, beta=0.0, C=None, dtype=None):
    """Compute C = alpha * A @ B + beta * C.

    Parameters
    ----------
    A : np.ndarray
        Input matrix (M × K), float32 or float64.
    B : np.ndarray
        Input matrix (K × N), float32 or float64.
    alpha : float
        Scalar multiplier for A @ B. Default: 1.0.
    beta : float
        Scalar multiplier for existing C. Default: 0.0.
    C : np.ndarray, optional
        Output matrix (M × N). If None, allocated automatically.
        If provided, result is written in-place.
    dtype : np.dtype, optional
        Force computation dtype. If None, inferred from A.

    Returns
    -------
    np.ndarray
        Result matrix C (M × N).

    Raises
    ------
    TypeError
        If A/B dtypes don't match or are unsupported.
    ValueError
        If shapes are incompatible.

    Examples
    --------
    >>> import numpy as np, vcgemm
    >>> A = np.random.randn(1024, 1024).astype(np.float32)
    >>> B = np.random.randn(1024, 1024).astype(np.float32)
    >>> C = vcgemm.gemm(A, B)
    """
    # Infer dtype
    if dtype is None:
        dtype = A.dtype
    if dtype not in (np.float32, np.float64):
        raise TypeError(f"Unsupported dtype {dtype}. Use float32 or float64.")

    # Marshal inputs
    a_ptr, M, K_a, lda, A = _check_and_marshal(A, "A", dtype)
    b_ptr, K_b, N, ldb, B = _check_and_marshal(B, "B", dtype)

    if K_a != K_b:
        raise ValueError(
            f"Shape mismatch: A is {M}×{K_a}, B is {K_b}×{N}. "
            f"Inner dimensions must match."
        )
    K = K_a

    # Allocate or validate C
    if C is None:
        C = np.zeros((M, N), dtype=dtype, order="C")
    else:
        if C.shape != (M, N):
            raise ValueError(
                f"C shape {C.shape} doesn't match expected ({M}, {N})"
            )
        if C.dtype != dtype:
            raise TypeError(f"C dtype {C.dtype} doesn't match {dtype}")
        if not C.flags["C_CONTIGUOUS"]:
            raise ValueError("C must be C-contiguous (row-major)")

    if dtype == np.float32:
        c_ptr = C.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        err = _lib.vcgemm_sgemm(
            b"N", b"N", M, N, K,
            ctypes.c_float(alpha), a_ptr, lda,
            b_ptr, ldb,
            ctypes.c_float(beta), c_ptr, N,
        )
    else:
        c_ptr = C.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        err = _lib.vcgemm_dgemm(
            b"N", b"N", M, N, K,
            ctypes.c_double(alpha), a_ptr, lda,
            b_ptr, ldb,
            ctypes.c_double(beta), c_ptr, N,
        )

    if err != 0:
        msg = _ERRORS.get(err, f"Unknown error {err}")
        raise RuntimeError(f"vcgemm failed: {msg}")

    return C


# ═══════════════════════════════════════════════════
# Element-Wise Operations (Python API)
# ═══════════════════════════════════════════════════

def _flat_ptr(arr, dtype):
    """Get flat pointer and element count from 1D or 2D array."""
    if not isinstance(arr, np.ndarray):
        raise TypeError(f"Expected ndarray, got {type(arr)}")
    if arr.dtype != dtype:
        raise TypeError(f"Expected {dtype}, got {arr.dtype}")
    if not arr.flags["C_CONTIGUOUS"]:
        arr = np.ascontiguousarray(arr)
    n = arr.size
    if dtype == np.float32:
        ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    else:
        ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    return ptr, n, arr


def add(A, B, alpha=1.0, beta=1.0, out=None):
    """C = alpha*A + beta*B (element-wise, AVX2 vectorized).

    Works on any shape — arrays are treated as flat.
    """
    dtype = A.dtype
    a_ptr, n, A = _flat_ptr(A, dtype)
    b_ptr, nb, B = _flat_ptr(B, dtype)
    if n != nb:
        raise ValueError(f"Size mismatch: {n} vs {nb}")

    if out is None:
        out = np.empty_like(A)
    if dtype == np.float32:
        c_ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        _lib.vcgemm_sadd(n, ctypes.c_float(alpha), a_ptr,
                         ctypes.c_float(beta), b_ptr, c_ptr)
    else:
        c_ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        _lib.vcgemm_dadd(n, ctypes.c_double(alpha), a_ptr,
                         ctypes.c_double(beta), b_ptr, c_ptr)
    return out


def sub(A, B, out=None):
    """C = A - B (element-wise, AVX2 vectorized)."""
    dtype = A.dtype
    a_ptr, n, A = _flat_ptr(A, dtype)
    b_ptr, nb, B = _flat_ptr(B, dtype)
    if n != nb:
        raise ValueError(f"Size mismatch: {n} vs {nb}")

    if out is None:
        out = np.empty_like(A)
    if dtype == np.float32:
        c_ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        _lib.vcgemm_ssub(n, a_ptr, b_ptr, c_ptr)
    else:
        c_ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        _lib.vcgemm_dsub(n, a_ptr, b_ptr, c_ptr)
    return out


def scale(A, alpha, out=None):
    """B = alpha * A (element-wise, AVX2 vectorized)."""
    dtype = A.dtype
    a_ptr, n, A = _flat_ptr(A, dtype)

    if out is None:
        out = np.empty_like(A)
    if dtype == np.float32:
        b_ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        _lib.vcgemm_sscale(n, ctypes.c_float(alpha), a_ptr, b_ptr)
    else:
        b_ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        _lib.vcgemm_dscale(n, ctypes.c_double(alpha), a_ptr, b_ptr)
    return out


def hadamard(A, B, out=None):
    """C = A ⊙ B (element-wise multiply, AVX2 vectorized)."""
    dtype = A.dtype
    a_ptr, n, A = _flat_ptr(A, dtype)
    b_ptr, nb, B = _flat_ptr(B, dtype)
    if n != nb:
        raise ValueError(f"Size mismatch: {n} vs {nb}")

    if out is None:
        out = np.empty_like(A)
    if dtype == np.float32:
        c_ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        _lib.vcgemm_shadamard(n, a_ptr, b_ptr, c_ptr)
    else:
        c_ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        _lib.vcgemm_dhadamard(n, a_ptr, b_ptr, c_ptr)
    return out


def dot(A, B):
    """Dot product: scalar = Σ A[i]*B[i] (AVX2 FMA vectorized)."""
    dtype = A.dtype
    a_ptr, n, A = _flat_ptr(A, dtype)
    b_ptr, nb, B = _flat_ptr(B, dtype)
    if n != nb:
        raise ValueError(f"Size mismatch: {n} vs {nb}")

    if dtype == np.float32:
        return float(_lib.vcgemm_sdot(n, a_ptr, b_ptr))
    else:
        return float(_lib.vcgemm_ddot(n, a_ptr, b_ptr))


def asum(A):
    """Sum of all elements (AVX2 vectorized)."""
    dtype = A.dtype
    a_ptr, n, A = _flat_ptr(A, dtype)
    if dtype == np.float32:
        return float(_lib.vcgemm_ssum(n, a_ptr))
    else:
        return float(_lib.vcgemm_dsum(n, a_ptr))


def amax(A):
    """Maximum element (AVX2 vectorized)."""
    dtype = A.dtype
    a_ptr, n, A = _flat_ptr(A, dtype)
    if dtype == np.float32:
        return float(_lib.vcgemm_smax(n, a_ptr))
    else:
        return float(_lib.vcgemm_dmax(n, a_ptr))


def amin(A):
    """Minimum element (AVX2 vectorized)."""
    dtype = A.dtype
    a_ptr, n, A = _flat_ptr(A, dtype)
    if dtype == np.float32:
        return float(_lib.vcgemm_smin(n, a_ptr))
    else:
        return float(_lib.vcgemm_dmin(n, a_ptr))


def norm(A):
    """L2 / Frobenius norm (AVX2 FMA vectorized)."""
    dtype = A.dtype
    a_ptr, n, A = _flat_ptr(A, dtype)
    if dtype == np.float32:
        return float(_lib.vcgemm_snorm(n, a_ptr))
    else:
        return float(_lib.vcgemm_dnorm(n, a_ptr))


def transpose(A, out=None):
    """Matrix transpose B = A^T (AVX2 8×8 / 4×4 block transpose)."""
    dtype = A.dtype
    if A.ndim != 2:
        raise ValueError(f"transpose requires 2D array, got {A.ndim}D")
    if not A.flags["C_CONTIGUOUS"]:
        A = np.ascontiguousarray(A)

    rows, cols = A.shape
    lda = cols
    ldb = rows

    if out is None:
        out = np.empty((cols, rows), dtype=dtype, order="C")

    if dtype == np.float32:
        a_ptr = A.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        b_ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        _lib.vcgemm_stranspose(rows, cols, a_ptr, lda, b_ptr, ldb)
    else:
        a_ptr = A.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        b_ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        _lib.vcgemm_dtranspose(rows, cols, a_ptr, lda, b_ptr, ldb)

    return out


# ═══════════════════════════════════════════════════
# S5.5: info() — Library Configuration
# ═══════════════════════════════════════════════════

def info():
    """Return library configuration as a dictionary.

    Returns
    -------
    dict
        Keys: cache (L1d, L2, L3 sizes), tiles_fp32/fp64 (MC, NC, KC, MR, NR),
        num_threads, huge_pages, compiler.
    """
    raw = _lib.vcgemm_get_info()
    return {
        "cache": {
            "l1d_KB":    raw.cache.l1d_size // 1024,
            "l2_KB":     raw.cache.l2_size // 1024,
            "l3_MB":     raw.cache.l3_size // (1024 * 1024),
            "line_size":  raw.cache.line_size,
            "num_cores":  raw.cache.num_cores,
        },
        "tiles_fp32": {
            "MC": raw.tiles_fp32.MC,
            "KC": raw.tiles_fp32.KC,
            "NC": raw.tiles_fp32.NC,
            "MR": raw.tiles_fp32.MR,
            "NR": raw.tiles_fp32.NR,
        },
        "tiles_fp64": {
            "MC": raw.tiles_fp64.MC,
            "KC": raw.tiles_fp64.KC,
            "NC": raw.tiles_fp64.NC,
            "MR": raw.tiles_fp64.MR,
            "NR": raw.tiles_fp64.NR,
        },
        "num_threads": raw.num_threads,
        "huge_pages":  bool(raw.huge_pages),
        "compiler":    raw.compiler_info.decode("utf-8") if raw.compiler_info else "unknown",
    }


def set_threads(n):
    """Set the number of OpenMP threads used by vcgemm.

    Parameters
    ----------
    n : int
        Number of threads (1 to num_cores).
    """
    _lib.vcgemm_set_num_threads(n)


# ═══════════════════════════════════════════════════
# S5.6: verify() — Correctness Check
# ═══════════════════════════════════════════════════

def verify(N=256, dtype=np.float32, verbose=True):
    """Verify vcgemm correctness against NumPy.

    Parameters
    ----------
    N : int
        Matrix size (N × N).
    dtype : np.dtype
        float32 or float64.
    verbose : bool
        Print results.

    Returns
    -------
    dict
        Keys: passed (bool), max_rel_err, rtol, N, dtype.
    """
    np.random.seed(42)
    A = np.random.randn(N, N).astype(dtype)
    B = np.random.randn(N, N).astype(dtype)

    # NumPy reference
    C_ref = A @ B

    # vcgemm
    C_vc = gemm(A, B)

    # Compute relative error
    if dtype == np.float32:
        rtol = 1e-4
    else:
        rtol = 1e-10

    abs_err = np.abs(C_vc - C_ref)
    scale = np.maximum(np.abs(C_ref), 1.0)
    rel_err = abs_err / scale
    max_rel_err = float(np.max(rel_err))

    passed = max_rel_err < rtol
    result = {
        "passed": passed,
        "max_rel_err": max_rel_err,
        "rtol": rtol,
        "N": N,
        "dtype": str(dtype),
    }

    if verbose:
        status = "\033[32mPASS\033[0m" if passed else "\033[31mFAIL\033[0m"
        print(f"verify(N={N}, dtype={dtype}): {status}  "
              f"max_rel_err={max_rel_err:.2e} (rtol={rtol:.0e})")

    return result


# ═══════════════════════════════════════════════════
# S6.5: Environment Logging
# ═══════════════════════════════════════════════════

def get_environment():
    """Collect system environment for reproducible benchmarking.

    Returns
    -------
    dict
        CPU model, kernel, Python version, NumPy version,
        BLAS backend, vcgemm config.
    """
    import platform

    env = {
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        "cpu": "unknown",
        "kernel": platform.release(),
        "vcgemm_version": __version__,
    }

    # CPU model from /proc/cpuinfo
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    env["cpu"] = line.split(":")[1].strip()
                    break
    except (OSError, IndexError):
        pass

    # NumPy BLAS backend
    try:
        cfg = np.show_config(mode="dicts")
        blas_info = cfg.get("Build Dependencies", {}).get("blas", {})
        env["blas_name"] = blas_info.get("name", "unknown")
        env["blas_version"] = blas_info.get("version", "unknown")
    except Exception:
        env["blas_name"] = "unknown"
        env["blas_version"] = "unknown"

    # vcgemm config
    try:
        i = info()
        env["vcgemm_threads"] = i["num_threads"]
        env["vcgemm_compiler"] = i["compiler"]
        env["l3_MB"] = i["cache"]["l3_MB"]
    except Exception:
        pass

    return env


# ═══════════════════════════════════════════════════
# S6.1–S6.3: Benchmark Framework
# ═══════════════════════════════════════════════════

def _percentile(data, p):
    """Compute percentile from sorted data."""
    k = (len(data) - 1) * p / 100.0
    f = int(k)
    c = f + 1 if f + 1 < len(data) else f
    d = k - f
    return data[f] * (1 - d) + data[c] * d


def benchmark(sizes=None, iterations=50, warmup=5, dtype=np.float32,
              verbose=True, json_output=False, csv_output=False):
    """Benchmark vcgemm vs NumPy with statistical rigor.

    Protocol:
    - For each size: allocate once, run `warmup` discarded iterations,
      then `iterations` timed runs.
    - Timing via time.perf_counter_ns (nanosecond resolution).
    - Reports median, p1, p99 to capture both typical and worst-case.
    - Computes memory footprint and L3-fit indicator.

    Parameters
    ----------
    sizes : list of int, optional
        Matrix sizes. Default: [256, 512, 1024, 1536, 2048].
    iterations : int
        Timed iterations per size. Default: 50.
    warmup : int
        Discarded warm-up iterations. Default: 5.
    dtype : np.dtype
        float32 or float64.
    verbose : bool
        Print formatted table.
    json_output : bool
        Return JSON-serializable output with environment.
    csv_output : bool
        Print CSV to stdout.

    Returns
    -------
    dict
        Keys: environment, results (list of per-size dicts).
    """
    if sizes is None:
        sizes = [256, 512, 1024, 1536, 2048]

    env = get_environment()
    elem_bytes = 4 if dtype == np.float32 else 8
    l3_bytes = env.get("l3_MB", 96) * 1024 * 1024

    results = []

    if verbose:
        print()
        print("┌─────────────────────────────────────────────────────"
              "───────────────────────────┐")
        print("│  vcgemm Benchmark Suite                             "
              "                           │")
        print(f"│  dtype={dtype}  iterations={iterations}  "
              f"warmup={warmup}  threads={env.get('vcgemm_threads', '?')}"
              f"{'':>20s}│")
        print(f"│  CPU: {env['cpu'][:62]:62s}│")
        print(f"│  BLAS: {env['blas_name']} {env.get('blas_version', '')}"
              f"{'':>{62 - len(env['blas_name']) - len(str(env.get('blas_version', ''))) - 1}s}│")
        print("├───────┬──────────┬──────┬──────────────────────┬────"
              "──────────────────┬─────────┤")
        print("│   N   │ Mem (MB) │ Fits │  vcgemm (GFLOPS)     │"
              "  numpy (GFLOPS)      │ Speedup │")
        print("│       │  A+B+C   │  L3? │  med    p1     p99   │"
              "  med    p1     p99   │  ratio  │")
        print("├───────┼──────────┼──────┼──────────────────────┼────"
              "──────────────────┼─────────┤")

    for N in sizes:
        flops = 2.0 * N * N * N
        mem_bytes = 3 * N * N * elem_bytes  # A + B + C
        mem_mb = mem_bytes / (1024 * 1024)
        fits_l3 = mem_bytes <= l3_bytes

        np.random.seed(42)
        A = np.random.randn(N, N).astype(dtype)
        B = np.random.randn(N, N).astype(dtype)
        C = np.zeros((N, N), dtype=dtype)

        # ── Warm up (discarded) ──────────────────
        for _ in range(warmup):
            gemm(A, B, C=C)
            _ = A @ B

        # ── Time vcgemm ──────────────────────────
        times_vc = []
        for _ in range(iterations):
            C[:] = 0
            t0 = time.perf_counter_ns()
            gemm(A, B, C=C)
            t1 = time.perf_counter_ns()
            times_vc.append(t1 - t0)

        # ── Time NumPy ───────────────────────────
        times_np = []
        for _ in range(iterations):
            t0 = time.perf_counter_ns()
            _ = A @ B
            t1 = time.perf_counter_ns()
            times_np.append(t1 - t0)

        # ── Statistics ───────────────────────────
        times_vc.sort()
        times_np.sort()

        def _stats(times):
            med = times[len(times) // 2]
            p1 = _percentile(times, 1)
            p99 = _percentile(times, 99)
            return {
                "median_ns": med,
                "p1_ns": p1,
                "p99_ns": p99,
                "median_gflops": flops / med if med > 0 else 0,
                "p1_gflops": flops / p99 if p99 > 0 else 0,  # p1 perf = p99 time
                "p99_gflops": flops / p1 if p1 > 0 else 0,   # p99 perf = p1 time
            }

        vc = _stats(times_vc)
        np_s = _stats(times_np)

        speedup = (vc["median_gflops"] / np_s["median_gflops"]
                   if np_s["median_gflops"] > 0 else 0)

        r = {
            "N": N,
            "mem_MB": round(mem_mb, 1),
            "fits_L3": fits_l3,
            "vcgemm": {
                "median_gflops": round(vc["median_gflops"], 2),
                "p1_gflops": round(vc["p1_gflops"], 2),
                "p99_gflops": round(vc["p99_gflops"], 2),
                "median_ms": round(vc["median_ns"] / 1e6, 2),
            },
            "numpy": {
                "median_gflops": round(np_s["median_gflops"], 2),
                "p1_gflops": round(np_s["p1_gflops"], 2),
                "p99_gflops": round(np_s["p99_gflops"], 2),
                "median_ms": round(np_s["median_ns"] / 1e6, 2),
            },
            "speedup": round(speedup, 3),
        }
        results.append(r)

        if verbose:
            fit = " ✓" if fits_l3 else " ✗"
            print(f"│ {N:5d} │ {mem_mb:7.1f}  │  {fit}  │"
                  f" {vc['median_gflops']:6.1f} {vc['p1_gflops']:6.1f}"
                  f" {vc['p99_gflops']:6.1f}  │"
                  f" {np_s['median_gflops']:6.1f} {np_s['p1_gflops']:6.1f}"
                  f" {np_s['p99_gflops']:6.1f}  │"
                  f" {speedup:6.3f}x │")

    if verbose:
        print("└───────┴──────────┴──────┴──────────────────────┴────"
              "──────────────────┴─────────┘")
        print()

    if csv_output:
        print("N,mem_MB,fits_L3,vcgemm_median,vcgemm_p1,vcgemm_p99,"
              "numpy_median,numpy_p1,numpy_p99,speedup")
        for r in results:
            print(f"{r['N']},{r['mem_MB']},{r['fits_L3']},"
                  f"{r['vcgemm']['median_gflops']},{r['vcgemm']['p1_gflops']},"
                  f"{r['vcgemm']['p99_gflops']},"
                  f"{r['numpy']['median_gflops']},{r['numpy']['p1_gflops']},"
                  f"{r['numpy']['p99_gflops']},{r['speedup']}")

    output = {
        "environment": env,
        "dtype": str(dtype),
        "iterations": iterations,
        "warmup": warmup,
        "results": results,
    }

    if json_output:
        import json
        print(json.dumps(output, indent=2))

    return output


# ═══════════════════════════════════════════════════
# S7.1–S7.2: Packing Timer API
# ═══════════════════════════════════════════════════

def enable_timing():
    """Enable per-call timing instrumentation (~0.1% overhead)."""
    _lib.vcgemm_set_timing(1)


def disable_timing():
    """Disable per-call timing and clear stored data."""
    _lib.vcgemm_set_timing(0)


def get_timing():
    """Get timing breakdown from last GEMM call.

    Must call enable_timing() first.

    Returns
    -------
    dict or None
        Keys: total_ns, pack_a_ns, pack_b_ns, compute_ns,
        pack_pct (packing as % of total), compute_pct.
    """
    raw = _lib.vcgemm_get_timing()
    if not raw.valid:
        return None

    total = raw.total_ns if raw.total_ns > 0 else 1.0
    pack_total = raw.pack_a_ns + raw.pack_b_ns
    return {
        "total_ns": raw.total_ns,
        "pack_a_ns": raw.pack_a_ns,
        "pack_b_ns": raw.pack_b_ns,
        "compute_ns": raw.compute_ns,
        "pack_pct": round(100.0 * pack_total / total, 2),
        "compute_pct": round(100.0 * raw.compute_ns / total, 2),
    }


def profile_packing(sizes=None, iterations=10, dtype=np.float32, verbose=True):
    """Measure packing overhead as % of total GEMM time.

    Parameters
    ----------
    sizes : list of int
        Matrix sizes. Default: [256, 512, 1024, 2048].
    iterations : int
        Iterations per size (median reported).
    verbose : bool
        Print table.

    Returns
    -------
    list of dict
        Per-size packing overhead data.
    """
    if sizes is None:
        sizes = [256, 512, 1024, 2048]

    enable_timing()
    results = []

    if verbose:
        print()
        print("┌───────┬──────────┬──────────┬──────────┬──────────┐")
        print("│   N   │ pack_A % │ pack_B % │ total %  │compute % │")
        print("├───────┼──────────┼──────────┼──────────┼──────────┤")

    for N in sizes:
        np.random.seed(42)
        A = np.random.randn(N, N).astype(dtype)
        B = np.random.randn(N, N).astype(dtype)
        C = np.zeros((N, N), dtype=dtype)

        # Warm up
        gemm(A, B, C=C)

        pack_a_pcts = []
        pack_b_pcts = []
        pack_pcts = []
        compute_pcts = []

        for _ in range(iterations):
            C[:] = 0
            gemm(A, B, C=C)
            t = get_timing()
            if t:
                total = t["total_ns"] if t["total_ns"] > 0 else 1.0
                pack_a_pcts.append(100.0 * t["pack_a_ns"] / total)
                pack_b_pcts.append(100.0 * t["pack_b_ns"] / total)
                pack_pcts.append(t["pack_pct"])
                compute_pcts.append(t["compute_pct"])

        if pack_pcts:
            pack_a_pcts.sort()
            pack_b_pcts.sort()
            pack_pcts.sort()
            compute_pcts.sort()
            mid = len(pack_pcts) // 2

            r = {
                "N": N,
                "pack_a_pct": round(pack_a_pcts[mid], 1),
                "pack_b_pct": round(pack_b_pcts[mid], 1),
                "pack_pct": round(pack_pcts[mid], 1),
                "compute_pct": round(compute_pcts[mid], 1),
            }
        else:
            r = {"N": N, "pack_a_pct": 0, "pack_b_pct": 0,
                 "pack_pct": 0, "compute_pct": 0}

        results.append(r)

        if verbose:
            print(f"│ {N:5d} │  {r['pack_a_pct']:5.1f}   │"
                  f"  {r['pack_b_pct']:5.1f}   │"
                  f"  {r['pack_pct']:5.1f}   │"
                  f"  {r['compute_pct']:5.1f}   │")

    if verbose:
        print("└───────┴──────────┴──────────┴──────────┴──────────┘")
        print()

    disable_timing()
    return results


# ═══════════════════════════════════════════════════
# S7.3: Crossover Sweep
# ═══════════════════════════════════════════════════

def sweep(start=128, stop=4096, step=128, iterations=20, warmup=3,
          dtype=np.float32, verbose=True):
    """Sweep N from start to stop, reporting vcgemm and numpy GFLOPS.

    Useful for finding the crossover point where vcgemm's V-Cache
    tiling advantage begins/ends.

    Returns
    -------
    dict
        Keys: environment, results (list of per-N dicts).
    """
    sizes = list(range(start, stop + 1, step))
    return benchmark(
        sizes=sizes,
        iterations=iterations,
        warmup=warmup,
        dtype=dtype,
        verbose=verbose,
    )


# ═══════════════════════════════════════════════════
# S7.4: Reproducibility Test
# ═══════════════════════════════════════════════════

def reproducibility(N=1024, runs=5, iterations=30, dtype=np.float32,
                    verbose=True):
    """Run identical benchmarks multiple times and check variance.

    Parameters
    ----------
    N : int
        Matrix size.
    runs : int
        Number of complete benchmark runs.
    iterations : int
        Iterations per run.
    verbose : bool
        Print results.

    Returns
    -------
    dict
        Keys: gflops_values, mean, std, cv_pct (coefficient of variation),
        passed (cv < 5%).
    """
    gflops = []

    for r in range(runs):
        out = benchmark(sizes=[N], iterations=iterations, warmup=5,
                        dtype=dtype, verbose=False)
        g = out["results"][0]["vcgemm"]["median_gflops"]
        gflops.append(g)

    mean = sum(gflops) / len(gflops)
    variance = sum((g - mean) ** 2 for g in gflops) / len(gflops)
    std = variance ** 0.5
    cv = (std / mean * 100) if mean > 0 else 0

    result = {
        "N": N,
        "runs": runs,
        "gflops_values": [round(g, 2) for g in gflops],
        "mean_gflops": round(mean, 2),
        "std_gflops": round(std, 2),
        "cv_pct": round(cv, 2),
        "passed": cv < 5.0,
    }

    if verbose:
        status = "\033[32mPASS\033[0m" if result["passed"] else "\033[31mFAIL\033[0m"
        print(f"reproducibility(N={N}, runs={runs}): {status}  "
              f"mean={mean:.1f} std={std:.2f} CV={cv:.1f}%")
        print(f"  values: {result['gflops_values']}")

    return result


# ═══════════════════════════════════════════════════
# S7.6: Performance Regression Detection
# ═══════════════════════════════════════════════════

def check_regression(baseline, current, threshold_pct=5.0):
    """Compare current benchmark against baseline, flag regressions.

    Parameters
    ----------
    baseline : dict
        Output from benchmark() — the reference.
    current : dict
        Output from benchmark() — the candidate.
    threshold_pct : float
        Flag if GFLOPS drops more than this %.

    Returns
    -------
    dict
        Keys: regressions (list), improvements (list), passed (bool).
    """
    base_map = {r["N"]: r for r in baseline["results"]}
    curr_map = {r["N"]: r for r in current["results"]}

    regressions = []
    improvements = []

    for N in sorted(set(base_map) & set(curr_map)):
        bg = base_map[N]["vcgemm"]["median_gflops"]
        cg = curr_map[N]["vcgemm"]["median_gflops"]
        if bg <= 0:
            continue

        change_pct = (cg - bg) / bg * 100

        entry = {
            "N": N,
            "baseline_gflops": bg,
            "current_gflops": cg,
            "change_pct": round(change_pct, 2),
        }

        if change_pct < -threshold_pct:
            regressions.append(entry)
        elif change_pct > threshold_pct:
            improvements.append(entry)

    return {
        "regressions": regressions,
        "improvements": improvements,
        "passed": len(regressions) == 0,
    }
