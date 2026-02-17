"""
test_sprint8.py — Sprint 8: Release Validation Tests

Validates: version consistency, documentation, benchmark artifacts,
clean install script, and end-to-end API completeness.
"""

import sys
import os
import json
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
os.environ["VCGEMM_LIB_PATH"] = os.path.join(
    os.path.dirname(__file__), "..", "build", "libvcgemm.so"
)

import numpy as np

tests_run = 0
tests_passed = 0
tests_failed = 0

ROOT = Path(__file__).parent.parent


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
# Test 1: Python version matches 0.1.0
# ═══════════════════════════════════════════════════

def test_python_version():
    TEST("Python __version__ == '0.1.0'")
    import vcgemm
    if vcgemm.__version__ == "0.1.0":
        PASS()
    else:
        FAIL(f"got '{vcgemm.__version__}'")


# ═══════════════════════════════════════════════════
# Test 2: pyproject.toml version matches
# ═══════════════════════════════════════════════════

def test_pyproject_version():
    TEST("pyproject.toml version = '0.1.0'")
    toml = (ROOT / "pyproject.toml").read_text()
    if 'version = "0.1.0"' in toml:
        PASS()
    else:
        FAIL("version mismatch in pyproject.toml")


# ═══════════════════════════════════════════════════
# Test 3: vcgemm.h has version defines
# ═══════════════════════════════════════════════════

def test_header_version():
    TEST("vcgemm.h has VCGEMM_VERSION_STRING '0.1.0'")
    header = (ROOT / "include" / "vcgemm.h").read_text()
    if 'VCGEMM_VERSION_STRING "0.1.0"' in header:
        PASS()
    else:
        FAIL("missing or wrong version in vcgemm.h")


# ═══════════════════════════════════════════════════
# Test 4: README.md exists and has key sections
# ═══════════════════════════════════════════════════

def test_readme():
    TEST("README.md exists with key sections")
    readme_path = ROOT / "README.md"
    if not readme_path.exists():
        FAIL("README.md not found"); return

    text = readme_path.read_text()
    required = ["Quick Start", "Architecture", "API Reference",
                 "V-Cache Advantage", "Testing"]
    missing = [s for s in required if s not in text]
    if missing:
        FAIL(f"missing sections: {missing}")
    else:
        print(f"[{len(text)} chars] ", end="")
        PASS()


# ═══════════════════════════════════════════════════
# Test 5: CHANGELOG.md exists
# ═══════════════════════════════════════════════════

def test_changelog():
    TEST("CHANGELOG.md exists with v0.1.0 entry")
    cl_path = ROOT / "CHANGELOG.md"
    if not cl_path.exists():
        FAIL("CHANGELOG.md not found"); return

    text = cl_path.read_text()
    if "v0.1.0" in text:
        PASS()
    else:
        FAIL("no v0.1.0 entry")


# ═══════════════════════════════════════════════════
# Test 6: Benchmark JSON artifact exists and valid
# ═══════════════════════════════════════════════════

def test_benchmark_artifact():
    TEST("results/v010_benchmarks.json is valid")
    jpath = ROOT / "results" / "v010_benchmarks.json"
    if not jpath.exists():
        FAIL("file not found"); return

    try:
        data = json.loads(jpath.read_text())
        if "results" not in data or "environment" not in data:
            FAIL("missing keys"); return
        if len(data["results"]) < 3:
            FAIL(f"only {len(data['results'])} results"); return
        PASS()
    except json.JSONDecodeError as e:
        FAIL(f"invalid JSON: {e}")


# ═══════════════════════════════════════════════════
# Test 7: Clean install script exists
# ═══════════════════════════════════════════════════

def test_install_script():
    TEST("scripts/test_clean_install.sh exists and executable")
    script = ROOT / "scripts" / "test_clean_install.sh"
    if not script.exists():
        FAIL("not found"); return
    if not os.access(script, os.X_OK):
        FAIL("not executable"); return
    PASS()


# ═══════════════════════════════════════════════════
# Test 8: libvcgemm.so exists
# ═══════════════════════════════════════════════════

def test_shared_lib():
    TEST("build/libvcgemm.so exists")
    so = ROOT / "build" / "libvcgemm.so"
    if so.exists():
        size_kb = so.stat().st_size / 1024
        print(f"[{size_kb:.0f} KB] ", end="")
        PASS()
    else:
        FAIL("not found")


# ═══════════════════════════════════════════════════
# Test 9: All public Python API functions exist
# ═══════════════════════════════════════════════════

def test_api_completeness():
    TEST("All public API functions accessible")
    import vcgemm

    required = ["gemm", "info", "verify", "benchmark", "sweep",
                "profile_packing", "reproducibility", "check_regression",
                "enable_timing", "disable_timing", "get_timing",
                "set_threads", "get_environment"]

    missing = [f for f in required if not hasattr(vcgemm, f)]
    if missing:
        FAIL(f"missing: {missing}")
    else:
        print(f"[{len(required)} functions] ", end="")
        PASS()


# ═══════════════════════════════════════════════════
# Test 10: End-to-end: gemm → verify → benchmark
# ═══════════════════════════════════════════════════

def test_e2e():
    TEST("end-to-end: gemm + verify + benchmark")
    import vcgemm

    # gemm
    A = np.random.randn(64, 64).astype(np.float32)
    B = np.random.randn(64, 64).astype(np.float32)
    C = vcgemm.gemm(A, B)
    if C.shape != (64, 64):
        FAIL(f"gemm shape {C.shape}"); return

    # verify
    result = vcgemm.verify(64, verbose=False)
    if not result["passed"]:
        FAIL("verify failed"); return

    # benchmark
    out = vcgemm.benchmark(sizes=[64], iterations=3, warmup=1, verbose=False)
    if len(out["results"]) != 1:
        FAIL("benchmark failed"); return

    PASS()


# ═══════════════════════════════════════════════════
# Test 11: File count matches expectations
# ═══════════════════════════════════════════════════

def test_file_count():
    TEST("project has expected file count (≥18)")
    count = 0
    for ext in ["*.c", "*.h", "*.py", "*.toml", "*.md", "*.sh"]:
        count += len(list(ROOT.rglob(ext)))
    # Exclude build/ and __pycache__
    if count >= 18:
        print(f"[{count} files] ", end="")
        PASS()
    else:
        FAIL(f"only {count} files")


# ═══════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════

if __name__ == "__main__":
    print()
    print("╔══════════════════════════════════════════════════════════════════╗")
    print("║  vcgemm Sprint 8 — Release Validation Tests (v0.1.0)           ║")
    print("╚══════════════════════════════════════════════════════════════════╝")

    print("\n── Version Consistency ─────────────────────────────────────")
    test_python_version()
    test_pyproject_version()
    test_header_version()

    print("\n── Documentation ──────────────────────────────────────────")
    test_readme()
    test_changelog()
    test_benchmark_artifact()
    test_install_script()

    print("\n── Release Artifacts ──────────────────────────────────────")
    test_shared_lib()
    test_api_completeness()
    test_file_count()
    test_e2e()

    print()
    print("════════════════════════════════════════════════════════════")
    print(f"  Results: {tests_passed} passed, {tests_failed} failed, {tests_run} total")
    print("════════════════════════════════════════════════════════════")
    print()

    sys.exit(1 if tests_failed > 0 else 0)
