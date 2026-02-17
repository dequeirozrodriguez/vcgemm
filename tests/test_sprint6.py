"""
test_sprint6.py — Sprint 6: Benchmark Framework Tests

Tests the production benchmark runner: statistics, environment
logging, output formats, and end-to-end execution.
"""

import sys
import os
import json
import io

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
# Test 1: get_environment() returns required keys
# ═══════════════════════════════════════════════════

def test_environment():
    TEST("get_environment() has required keys")
    import vcgemm
    env = vcgemm.get_environment()

    required = ["python_version", "numpy_version", "platform", "cpu",
                "vcgemm_version", "blas_name"]
    missing = [k for k in required if k not in env]
    if missing:
        FAIL(f"missing: {missing}")
    else:
        print(f"[cpu={env['cpu'][:30]}...] ", end="")
        PASS()


# ═══════════════════════════════════════════════════
# Test 2: benchmark() returns correct structure
# ═══════════════════════════════════════════════════

def test_benchmark_structure():
    TEST("benchmark() returns {environment, results}")
    import vcgemm

    out = vcgemm.benchmark(sizes=[64], iterations=3, warmup=1, verbose=False)

    if "environment" not in out:
        FAIL("missing 'environment'"); return
    if "results" not in out:
        FAIL("missing 'results'"); return
    if len(out["results"]) != 1:
        FAIL(f"expected 1 result, got {len(out['results'])}"); return

    r = out["results"][0]
    required = ["N", "mem_MB", "fits_L3", "vcgemm", "numpy", "speedup"]
    missing = [k for k in required if k not in r]
    if missing:
        FAIL(f"result missing: {missing}"); return

    # Check nested structure
    for lib in ["vcgemm", "numpy"]:
        for stat in ["median_gflops", "p1_gflops", "p99_gflops"]:
            if stat not in r[lib]:
                FAIL(f"{lib} missing {stat}"); return

    PASS()


# ═══════════════════════════════════════════════════
# Test 3: Statistics are sane (p1 <= median <= p99)
# ═══════════════════════════════════════════════════

def test_statistics_order():
    TEST("statistics: p1 <= median <= p99 GFLOPS")
    import vcgemm

    out = vcgemm.benchmark(sizes=[128], iterations=20, warmup=3, verbose=False)
    r = out["results"][0]

    for lib in ["vcgemm", "numpy"]:
        p1 = r[lib]["p1_gflops"]
        med = r[lib]["median_gflops"]
        p99 = r[lib]["p99_gflops"]

        if not (p1 <= med <= p99):
            FAIL(f"{lib}: p1={p1} med={med} p99={p99}")
            return

    PASS()


# ═══════════════════════════════════════════════════
# Test 4: GFLOPS values are positive and reasonable
# ═══════════════════════════════════════════════════

def test_gflops_positive():
    TEST("GFLOPS values positive and > 1")
    import vcgemm

    out = vcgemm.benchmark(sizes=[128], iterations=5, warmup=2, verbose=False)
    r = out["results"][0]

    vc_gflops = r["vcgemm"]["median_gflops"]
    np_gflops = r["numpy"]["median_gflops"]

    if vc_gflops <= 1.0:
        FAIL(f"vcgemm={vc_gflops}"); return
    if np_gflops <= 1.0:
        FAIL(f"numpy={np_gflops}"); return

    PASS()


# ═══════════════════════════════════════════════════
# Test 5: Memory footprint calculation
# ═══════════════════════════════════════════════════

def test_mem_footprint():
    TEST("memory footprint correct (3*N*N*4 bytes for FP32)")
    import vcgemm

    out = vcgemm.benchmark(sizes=[256], iterations=3, warmup=1, verbose=False)
    r = out["results"][0]

    expected_mb = 3 * 256 * 256 * 4 / (1024 * 1024)
    if abs(r["mem_MB"] - expected_mb) > 0.1:
        FAIL(f"got {r['mem_MB']} expected {expected_mb:.1f}")
    else:
        PASS()


# ═══════════════════════════════════════════════════
# Test 6: L3 fit indicator
# ═══════════════════════════════════════════════════

def test_l3_fit():
    TEST("fits_L3 True for small, False for huge matrix")
    import vcgemm

    out = vcgemm.benchmark(sizes=[64, 4096], iterations=3, warmup=1,
                           verbose=False)

    r64 = out["results"][0]
    r4k = out["results"][1]

    if not r64["fits_L3"]:
        FAIL("N=64 should fit L3"); return
    # 4096: 3*4096*4096*4 = 192MB, doesn't fit 96MB L3
    if r4k["fits_L3"]:
        FAIL("N=4096 should NOT fit L3"); return

    PASS()


# ═══════════════════════════════════════════════════
# Test 7: Multiple sizes in one run
# ═══════════════════════════════════════════════════

def test_multi_sizes():
    TEST("benchmark with 3 sizes returns 3 results")
    import vcgemm

    out = vcgemm.benchmark(sizes=[64, 128, 256], iterations=3,
                           warmup=1, verbose=False)

    if len(out["results"]) != 3:
        FAIL(f"got {len(out['results'])}"); return

    sizes_got = [r["N"] for r in out["results"]]
    if sizes_got != [64, 128, 256]:
        FAIL(f"sizes={sizes_got}"); return

    PASS()


# ═══════════════════════════════════════════════════
# Test 8: FP64 benchmark
# ═══════════════════════════════════════════════════

def test_fp64_benchmark():
    TEST("benchmark with dtype=float64")
    import vcgemm

    out = vcgemm.benchmark(sizes=[128], iterations=5, warmup=2,
                           dtype=np.float64, verbose=False)

    if out["dtype"] != str(np.float64):
        FAIL(f"dtype={out['dtype']}"); return

    r = out["results"][0]
    # FP64 memory: 3*128*128*8 = 384KB (should fit L3)
    expected_mb = 3 * 128 * 128 * 8 / (1024 * 1024)
    if abs(r["mem_MB"] - expected_mb) > 0.1:
        FAIL(f"mem={r['mem_MB']} expected={expected_mb:.1f}"); return

    PASS()


# ═══════════════════════════════════════════════════
# Test 9: Speedup is a positive ratio
# ═══════════════════════════════════════════════════

def test_speedup():
    TEST("speedup is positive float")
    import vcgemm

    out = vcgemm.benchmark(sizes=[128], iterations=5, warmup=2, verbose=False)
    r = out["results"][0]

    if not isinstance(r["speedup"], float):
        FAIL(f"type={type(r['speedup'])}"); return
    if r["speedup"] <= 0:
        FAIL(f"speedup={r['speedup']}"); return

    PASS()


# ═══════════════════════════════════════════════════
# Test 10: Verbose output contains table chars
# ═══════════════════════════════════════════════════

def test_verbose_output():
    TEST("verbose=True prints formatted table")
    import vcgemm

    old_stdout = sys.stdout
    sys.stdout = buf = io.StringIO()
    vcgemm.benchmark(sizes=[64], iterations=3, warmup=1, verbose=True)
    sys.stdout = old_stdout
    output = buf.getvalue()

    if "vcgemm" not in output.lower():
        FAIL("no 'vcgemm' in output"); return
    if "│" not in output:
        FAIL("no table borders"); return

    PASS()


# ═══════════════════════════════════════════════════
# Test 11: JSON output is valid JSON
# ═══════════════════════════════════════════════════

def test_json_output():
    TEST("json_output=True produces valid JSON")
    import vcgemm

    old_stdout = sys.stdout
    sys.stdout = buf = io.StringIO()
    vcgemm.benchmark(sizes=[64], iterations=3, warmup=1,
                     verbose=False, json_output=True)
    sys.stdout = old_stdout
    output = buf.getvalue()

    try:
        data = json.loads(output)
        if "results" not in data:
            FAIL("JSON missing 'results'"); return
        if "environment" not in data:
            FAIL("JSON missing 'environment'"); return
        PASS()
    except json.JSONDecodeError as e:
        FAIL(f"invalid JSON: {e}")


# ═══════════════════════════════════════════════════
# Test 12: CSV output has correct columns
# ═══════════════════════════════════════════════════

def test_csv_output():
    TEST("csv_output=True produces valid CSV")
    import vcgemm

    old_stdout = sys.stdout
    sys.stdout = buf = io.StringIO()
    vcgemm.benchmark(sizes=[64, 128], iterations=3, warmup=1,
                     verbose=False, csv_output=True)
    sys.stdout = old_stdout
    output = buf.getvalue().strip().split("\n")

    if len(output) != 3:  # header + 2 data rows
        FAIL(f"expected 3 lines, got {len(output)}"); return

    header = output[0]
    if "N,mem_MB" not in header:
        FAIL(f"bad header: {header}"); return

    # Check data row has right number of fields
    fields = output[1].split(",")
    if len(fields) != 10:
        FAIL(f"expected 10 fields, got {len(fields)}"); return

    PASS()


# ═══════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════

if __name__ == "__main__":
    print()
    print("╔══════════════════════════════════════════════════════════════════╗")
    print("║  vcgemm Sprint 6 — Benchmark Framework Tests                   ║")
    print("╚══════════════════════════════════════════════════════════════════╝")

    print("\n── Environment & Structure ─────────────────────────────────")
    test_environment()
    test_benchmark_structure()

    print("\n── Statistics & Correctness ────────────────────────────────")
    test_statistics_order()
    test_gflops_positive()
    test_mem_footprint()
    test_l3_fit()
    test_speedup()

    print("\n── Output Formats ─────────────────────────────────────────")
    test_multi_sizes()
    test_fp64_benchmark()
    test_verbose_output()
    test_json_output()
    test_csv_output()

    print()
    print("════════════════════════════════════════════════════════════")
    print(f"  Results: {tests_passed} passed, {tests_failed} failed, {tests_run} total")
    print("════════════════════════════════════════════════════════════")
    print()

    sys.exit(1 if tests_failed > 0 else 0)
