"""
test_python.py — Sprint 5: Python Frontend Unit Tests

Run: python3 -m pytest tests/test_python.py -v
  or: python3 tests/test_python.py
"""

import sys
import os
import time

# Add python package to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

# Set library path for ctypes
os.environ["VCGEMM_LIB_PATH"] = os.path.join(
    os.path.dirname(__file__), "..", "build", "libvcgemm.so"
)

import numpy as np

tests_run = 0
tests_passed = 0
tests_failed = 0


def TEST(name):
    global tests_run
    tests_run += 1
    print(f"  {name:<58s} ", end="", flush=True)


def PASS():
    global tests_passed
    tests_passed += 1
    print("\033[32mPASS\033[0m")


def FAIL(msg=""):
    global tests_failed
    tests_failed += 1
    print(f"\033[31mFAIL\033[0m  {msg}")


# ═══════════════════════════════════════════════════
# Test 1: Basic SGEMM
# ═══════════════════════════════════════════════════

def test_sgemm_basic():
    TEST("gemm(A, B) FP32 N=128 vs NumPy")
    import vcgemm

    np.random.seed(42)
    A = np.random.randn(128, 128).astype(np.float32)
    B = np.random.randn(128, 128).astype(np.float32)

    C_vc = vcgemm.gemm(A, B)
    C_np = A @ B

    err = np.max(np.abs(C_vc - C_np) / np.maximum(np.abs(C_np), 1.0))
    if err < 1e-4:
        PASS()
    else:
        FAIL(f"max_rel_err={err:.2e}")


# ═══════════════════════════════════════════════════
# Test 2: DGEMM
# ═══════════════════════════════════════════════════

def test_dgemm_basic():
    TEST("gemm(A, B) FP64 N=128 vs NumPy")
    import vcgemm

    np.random.seed(42)
    A = np.random.randn(128, 128).astype(np.float64)
    B = np.random.randn(128, 128).astype(np.float64)

    C_vc = vcgemm.gemm(A, B)
    C_np = A @ B

    err = np.max(np.abs(C_vc - C_np) / np.maximum(np.abs(C_np), 1.0))
    if err < 1e-10:
        PASS()
    else:
        FAIL(f"max_rel_err={err:.2e}")


# ═══════════════════════════════════════════════════
# Test 3: Alpha/Beta
# ═══════════════════════════════════════════════════

def test_alpha_beta():
    TEST("gemm(A, B, alpha=2.5, beta=0.3, C=C)")
    import vcgemm

    np.random.seed(42)
    N = 64
    A = np.random.randn(N, N).astype(np.float32)
    B = np.random.randn(N, N).astype(np.float32)
    C = np.random.randn(N, N).astype(np.float32)
    C_ref = C.copy()

    C_out = vcgemm.gemm(A, B, alpha=2.5, beta=0.3, C=C)
    C_expected = 2.5 * (A @ B) + 0.3 * C_ref

    err = np.max(np.abs(C_out - C_expected) / np.maximum(np.abs(C_expected), 1.0))
    if err < 1e-4 and C_out is C:  # verify in-place
        PASS()
    else:
        FAIL(f"err={err:.2e} inplace={C_out is C}")


# ═══════════════════════════════════════════════════
# Test 4: Non-square
# ═══════════════════════════════════════════════════

def test_nonsquare():
    TEST("gemm non-square: 100×200 @ 200×150")
    import vcgemm

    np.random.seed(42)
    A = np.random.randn(100, 200).astype(np.float32)
    B = np.random.randn(200, 150).astype(np.float32)

    C_vc = vcgemm.gemm(A, B)
    C_np = A @ B

    assert C_vc.shape == (100, 150), f"Wrong shape: {C_vc.shape}"
    err = np.max(np.abs(C_vc - C_np) / np.maximum(np.abs(C_np), 1.0))
    if err < 1e-4:
        PASS()
    else:
        FAIL(f"err={err:.2e}")


# ═══════════════════════════════════════════════════
# Test 5: dtype mismatch error
# ═══════════════════════════════════════════════════

def test_dtype_error():
    TEST("gemm() rejects int32 arrays")
    import vcgemm

    A = np.ones((4, 4), dtype=np.int32)
    B = np.ones((4, 4), dtype=np.int32)

    try:
        vcgemm.gemm(A, B)
        FAIL("should have raised TypeError")
    except TypeError:
        PASS()


# ═══════════════════════════════════════════════════
# Test 6: shape mismatch error
# ═══════════════════════════════════════════════════

def test_shape_error():
    TEST("gemm() rejects incompatible shapes (3×4 @ 5×6)")
    import vcgemm

    A = np.ones((3, 4), dtype=np.float32)
    B = np.ones((5, 6), dtype=np.float32)

    try:
        vcgemm.gemm(A, B)
        FAIL("should have raised ValueError")
    except ValueError:
        PASS()


# ═══════════════════════════════════════════════════
# Test 7: F-contiguous input (auto-conversion)
# ═══════════════════════════════════════════════════

def test_f_contiguous():
    TEST("gemm() handles F-contiguous (column-major) input")
    import vcgemm

    np.random.seed(42)
    A = np.asfortranarray(np.random.randn(64, 64).astype(np.float32))
    B = np.random.randn(64, 64).astype(np.float32)

    assert not A.flags["C_CONTIGUOUS"]
    C_vc = vcgemm.gemm(A, B)
    C_np = np.ascontiguousarray(A) @ B

    err = np.max(np.abs(C_vc - C_np) / np.maximum(np.abs(C_np), 1.0))
    if err < 1e-4:
        PASS()
    else:
        FAIL(f"err={err:.2e}")


# ═══════════════════════════════════════════════════
# Test 8: info()
# ═══════════════════════════════════════════════════

def test_info():
    TEST("info() returns valid dict with expected keys")
    import vcgemm

    i = vcgemm.info()
    required_keys = ["cache", "tiles_fp32", "tiles_fp64", "num_threads",
                      "huge_pages", "compiler"]
    missing = [k for k in required_keys if k not in i]
    if missing:
        FAIL(f"missing keys: {missing}")
        return

    if i["tiles_fp32"]["MR"] != 6 or i["tiles_fp32"]["NR"] != 16:
        FAIL(f"MR={i['tiles_fp32']['MR']} NR={i['tiles_fp32']['NR']}")
        return

    PASS()


# ═══════════════════════════════════════════════════
# Test 9: verify()
# ═══════════════════════════════════════════════════

def test_verify():
    TEST("verify(N=128) passes")
    import vcgemm

    result = vcgemm.verify(N=128, verbose=False)
    if result["passed"]:
        PASS()
    else:
        FAIL(f"max_rel_err={result['max_rel_err']:.2e}")


# ═══════════════════════════════════════════════════
# Test 10: verify FP64
# ═══════════════════════════════════════════════════

def test_verify_fp64():
    TEST("verify(N=128, dtype=float64) passes")
    import vcgemm

    result = vcgemm.verify(N=128, dtype=np.float64, verbose=False)
    if result["passed"]:
        PASS()
    else:
        FAIL(f"max_rel_err={result['max_rel_err']:.2e}")


# ═══════════════════════════════════════════════════
# Test 11: set_threads()
# ═══════════════════════════════════════════════════

def test_set_threads():
    TEST("set_threads(1) reflected in info()")
    import vcgemm

    vcgemm.set_threads(1)
    i = vcgemm.info()
    if i["num_threads"] != 1:
        FAIL(f"threads={i['num_threads']}")
        return

    vcgemm.set_threads(2)
    i = vcgemm.info()
    if i["num_threads"] != 2:
        FAIL(f"threads={i['num_threads']}")
        return

    PASS()


# ═══════════════════════════════════════════════════
# Test 12: 1D array error
# ═══════════════════════════════════════════════════

def test_1d_error():
    TEST("gemm() rejects 1D arrays")
    import vcgemm

    A = np.ones(16, dtype=np.float32)
    B = np.ones(16, dtype=np.float32)

    try:
        vcgemm.gemm(A, B)
        FAIL("should have raised ValueError")
    except ValueError:
        PASS()


# ═══════════════════════════════════════════════════
# Test 13: Large non-aligned (N=257)
# ═══════════════════════════════════════════════════

def test_large_nonaligned():
    TEST("gemm N=257 (coprime with MR=6, NR=16)")
    import vcgemm

    np.random.seed(42)
    A = np.random.randn(257, 257).astype(np.float32)
    B = np.random.randn(257, 257).astype(np.float32)

    C_vc = vcgemm.gemm(A, B)
    C_np = A @ B

    err = np.max(np.abs(C_vc - C_np) / np.maximum(np.abs(C_np), 1.0))
    if err < 1e-3:
        PASS()
    else:
        FAIL(f"err={err:.2e}")


# ═══════════════════════════════════════════════════
# Test 14: Python call overhead
# ═══════════════════════════════════════════════════

def test_call_overhead():
    TEST("Python call overhead < 100µs (N=1)")
    import vcgemm

    A = np.ones((1, 1), dtype=np.float32)
    B = np.ones((1, 1), dtype=np.float32)

    # Warm up
    vcgemm.gemm(A, B)

    times = []
    for _ in range(100):
        t0 = time.perf_counter_ns()
        vcgemm.gemm(A, B)
        t1 = time.perf_counter_ns()
        times.append(t1 - t0)

    median_us = sorted(times)[50] / 1000.0
    if median_us < 100:
        print(f"[{median_us:.1f}µs] ", end="")
        PASS()
    else:
        FAIL(f"overhead={median_us:.1f}µs")


# ═══════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════

if __name__ == "__main__":
    print()
    print("╔══════════════════════════════════════════════════════════════════╗")
    print("║  vcgemm Sprint 5 — Python Frontend Tests                       ║")
    print("╚══════════════════════════════════════════════════════════════════╝")

    print("\n── GEMM Correctness ────────────────────────────────────────")
    test_sgemm_basic()
    test_dgemm_basic()
    test_alpha_beta()
    test_nonsquare()
    test_large_nonaligned()
    test_f_contiguous()

    print("\n── Error Handling ──────────────────────────────────────────")
    test_dtype_error()
    test_shape_error()
    test_1d_error()

    print("\n── API & Config ────────────────────────────────────────────")
    test_info()
    test_set_threads()
    test_verify()
    test_verify_fp64()
    test_call_overhead()

    print()
    print("════════════════════════════════════════════════════════════")
    print(f"  Results: {tests_passed} passed, {tests_failed} failed, {tests_run} total")
    print("════════════════════════════════════════════════════════════")
    print()

    sys.exit(1 if tests_failed > 0 else 0)
