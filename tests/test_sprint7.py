"""
test_sprint7.py — Sprint 7: Performance Validation Tests

Tests: timing instrumentation, packing overhead measurement,
reproducibility, regression detection, and N-sweep.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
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
# Test 1: enable/disable timing
# ═══════════════════════════════════════════════════

def test_timing_toggle():
    TEST("enable_timing() / disable_timing() work")
    import vcgemm

    vcgemm.disable_timing()
    t = vcgemm.get_timing()
    if t is not None:
        FAIL("should be None when disabled"); return

    vcgemm.enable_timing()
    A = np.random.randn(64, 64).astype(np.float32)
    B = np.random.randn(64, 64).astype(np.float32)
    vcgemm.gemm(A, B)

    t = vcgemm.get_timing()
    if t is None:
        FAIL("should not be None after GEMM"); return
    if t["total_ns"] <= 0:
        FAIL(f"total_ns={t['total_ns']}"); return

    vcgemm.disable_timing()
    PASS()


# ═══════════════════════════════════════════════════
# Test 2: Timing breakdown sums correctly
# ═══════════════════════════════════════════════════

def test_timing_breakdown():
    TEST("pack_a + pack_b + compute ≈ total")
    import vcgemm

    vcgemm.enable_timing()
    N = 256
    A = np.random.randn(N, N).astype(np.float32)
    B = np.random.randn(N, N).astype(np.float32)
    vcgemm.gemm(A, B)

    t = vcgemm.get_timing()
    vcgemm.disable_timing()

    if t is None:
        FAIL("no timing data"); return

    parts_sum = t["pack_a_ns"] + t["pack_b_ns"] + t["compute_ns"]
    total = t["total_ns"]

    # Parts should account for >50% of total (rest is overhead, alloc, etc)
    ratio = parts_sum / total if total > 0 else 0
    if ratio < 0.5:
        FAIL(f"parts={parts_sum:.0f} total={total:.0f} ratio={ratio:.2f}")
    else:
        print(f"[{ratio:.0%} accounted] ", end="")
        PASS()


# ═══════════════════════════════════════════════════
# Test 3: Packing overhead < 50% for N=512
# ═══════════════════════════════════════════════════

def test_packing_overhead():
    TEST("packing overhead < 50% at N=512")
    import vcgemm

    vcgemm.enable_timing()
    N = 512
    A = np.random.randn(N, N).astype(np.float32)
    B = np.random.randn(N, N).astype(np.float32)

    # Warm up
    vcgemm.gemm(A, B)

    # Measure
    vcgemm.gemm(A, B)
    t = vcgemm.get_timing()
    vcgemm.disable_timing()

    if t is None:
        FAIL("no timing"); return

    if t["pack_pct"] > 50:
        FAIL(f"pack={t['pack_pct']:.1f}%")
    else:
        print(f"[pack={t['pack_pct']:.1f}%] ", end="")
        PASS()


# ═══════════════════════════════════════════════════
# Test 4: profile_packing() returns valid data
# ═══════════════════════════════════════════════════

def test_profile_packing():
    TEST("profile_packing() returns list with pack_pct")
    import vcgemm

    results = vcgemm.profile_packing(sizes=[128, 256], iterations=3,
                                      verbose=False)

    if len(results) != 2:
        FAIL(f"expected 2, got {len(results)}"); return

    for r in results:
        if "pack_pct" not in r:
            FAIL("missing pack_pct"); return
        if "compute_pct" not in r:
            FAIL("missing compute_pct"); return
        if r["pack_pct"] < 0 or r["pack_pct"] > 100:
            FAIL(f"pack_pct={r['pack_pct']}"); return

    PASS()


# ═══════════════════════════════════════════════════
# Test 5: Reproducibility (CV < 10%)
# ═══════════════════════════════════════════════════

def test_reproducibility():
    TEST("reproducibility: CV < 10% across 3 runs (N=256)")
    import vcgemm

    result = vcgemm.reproducibility(N=256, runs=3, iterations=10,
                                     verbose=False)

    if result["cv_pct"] > 10:
        FAIL(f"CV={result['cv_pct']:.1f}%")
    else:
        print(f"[CV={result['cv_pct']:.1f}%] ", end="")
        PASS()


# ═══════════════════════════════════════════════════
# Test 6: Regression detection — no regression on identical
# ═══════════════════════════════════════════════════

def test_regression_pass():
    TEST("check_regression: identical runs → no regression")
    import vcgemm

    out = vcgemm.benchmark(sizes=[128], iterations=5, warmup=2, verbose=False)
    result = vcgemm.check_regression(out, out)

    if not result["passed"]:
        FAIL(f"regressions: {result['regressions']}"); return
    if len(result["regressions"]) > 0:
        FAIL("should have 0 regressions"); return

    PASS()


# ═══════════════════════════════════════════════════
# Test 7: Regression detection — synthetic regression
# ═══════════════════════════════════════════════════

def test_regression_detect():
    TEST("check_regression: detects synthetic 20% slowdown")
    import vcgemm
    import copy

    out = vcgemm.benchmark(sizes=[128], iterations=5, warmup=2, verbose=False)

    # Simulate 20% slowdown
    degraded = copy.deepcopy(out)
    degraded["results"][0]["vcgemm"]["median_gflops"] *= 0.75

    result = vcgemm.check_regression(out, degraded, threshold_pct=5.0)

    if result["passed"]:
        FAIL("should have detected regression"); return
    if len(result["regressions"]) != 1:
        FAIL(f"expected 1 regression, got {len(result['regressions'])}"); return

    PASS()


# ═══════════════════════════════════════════════════
# Test 8: Sweep returns correct number of results
# ═══════════════════════════════════════════════════

def test_sweep():
    TEST("sweep(128, 512, 128) returns 4 results")
    import vcgemm

    out = vcgemm.sweep(start=128, stop=512, step=128,
                        iterations=3, warmup=1, verbose=False)

    expected = [128, 256, 384, 512]
    got = [r["N"] for r in out["results"]]
    if got != expected:
        FAIL(f"expected {expected}, got {got}")
    else:
        PASS()


# ═══════════════════════════════════════════════════
# Test 9: Timing not enabled by default
# ═══════════════════════════════════════════════════

def test_timing_default_off():
    TEST("timing disabled by default (no overhead)")
    import vcgemm

    vcgemm.disable_timing()
    A = np.random.randn(64, 64).astype(np.float32)
    B = np.random.randn(64, 64).astype(np.float32)
    vcgemm.gemm(A, B)

    t = vcgemm.get_timing()
    if t is not None:
        FAIL("should be None when disabled")
    else:
        PASS()


# ═══════════════════════════════════════════════════
# Test 10: Timing valid flag resets per call
# ═══════════════════════════════════════════════════

def test_timing_per_call():
    TEST("timing updates per GEMM call")
    import vcgemm

    vcgemm.enable_timing()
    N = 64
    A = np.random.randn(N, N).astype(np.float32)
    B = np.random.randn(N, N).astype(np.float32)

    vcgemm.gemm(A, B)
    t1 = vcgemm.get_timing()

    # Larger matrix should take longer
    N2 = 256
    A2 = np.random.randn(N2, N2).astype(np.float32)
    B2 = np.random.randn(N2, N2).astype(np.float32)
    vcgemm.gemm(A2, B2)
    t2 = vcgemm.get_timing()

    vcgemm.disable_timing()

    if t1 is None or t2 is None:
        FAIL("timing is None"); return

    # N=256 should take more total time than N=64
    if t2["total_ns"] <= t1["total_ns"]:
        FAIL(f"N=64:{t1['total_ns']:.0f} N=256:{t2['total_ns']:.0f}")
    else:
        PASS()


# ═══════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════

if __name__ == "__main__":
    print()
    print("╔══════════════════════════════════════════════════════════════════╗")
    print("║  vcgemm Sprint 7 — Performance Validation Tests                ║")
    print("╚══════════════════════════════════════════════════════════════════╝")

    print("\n── Timing Instrumentation ──────────────────────────────────")
    test_timing_toggle()
    test_timing_breakdown()
    test_timing_per_call()
    test_timing_default_off()
    test_packing_overhead()

    print("\n── Profiling & Analysis ────────────────────────────────────")
    test_profile_packing()
    test_sweep()
    test_reproducibility()

    print("\n── Regression Detection ───────────────────────────────────")
    test_regression_pass()
    test_regression_detect()

    print()
    print("════════════════════════════════════════════════════════════")
    print(f"  Results: {tests_passed} passed, {tests_failed} failed, {tests_run} total")
    print("════════════════════════════════════════════════════════════")
    print()

    sys.exit(1 if tests_failed > 0 else 0)
