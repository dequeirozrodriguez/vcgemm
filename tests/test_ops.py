"""
test_ops.py — Element-Wise Operations Tests

Tests all AVX2 vectorized ops: add, sub, scale, hadamard,
dot, sum, max, min, norm, transpose for FP32 and FP64.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
os.environ["VCGEMM_LIB_PATH"] = os.path.join(
    os.path.dirname(__file__), "..", "build", "libvcgemm.so")

import numpy as np
import vcgemm

T = P = F = 0

def TEST(name):
    global T; T += 1
    print(f"  {name:<58s} ", end="", flush=True)

def PASS():
    global P; P += 1; print("\033[32mPASS\033[0m")

def FAIL(msg=""):
    global F; F += 1; print(f"\033[31mFAIL\033[0m  {msg}")

def close(a, b, rtol=1e-5):
    return np.allclose(a, b, rtol=rtol, atol=1e-7)

# ── FP32 Correctness ─────────────────────────────

def test_add_f32():
    TEST("add FP32: C = 2*A + 3*B")
    A = np.random.randn(1000).astype(np.float32)
    B = np.random.randn(1000).astype(np.float32)
    C = vcgemm.add(A, B, alpha=2.0, beta=3.0)
    ref = 2*A + 3*B
    PASS() if close(C, ref) else FAIL(f"err={np.max(np.abs(C-ref)):.2e}")

def test_sub_f32():
    TEST("sub FP32: C = A - B")
    A = np.random.randn(1000).astype(np.float32)
    B = np.random.randn(1000).astype(np.float32)
    C = vcgemm.sub(A, B)
    PASS() if close(C, A - B) else FAIL()

def test_scale_f32():
    TEST("scale FP32: B = 3.14 * A")
    A = np.random.randn(1000).astype(np.float32)
    C = vcgemm.scale(A, 3.14)
    PASS() if close(C, 3.14 * A) else FAIL()

def test_hadamard_f32():
    TEST("hadamard FP32: C = A ⊙ B")
    A = np.random.randn(1000).astype(np.float32)
    B = np.random.randn(1000).astype(np.float32)
    C = vcgemm.hadamard(A, B)
    PASS() if close(C, A * B) else FAIL()

def test_dot_f32():
    TEST("dot FP32: scalar = A·B")
    A = np.random.randn(1000).astype(np.float32)
    B = np.random.randn(1000).astype(np.float32)
    got = vcgemm.dot(A, B)
    ref = float(np.dot(A, B))
    PASS() if abs(got - ref) / max(abs(ref), 1) < 1e-4 else FAIL(f"{got} vs {ref}")

def test_sum_f32():
    TEST("sum FP32")
    A = np.random.randn(1000).astype(np.float32)
    got = vcgemm.asum(A)
    ref = float(np.sum(A))
    PASS() if abs(got - ref) / max(abs(ref), 1) < 1e-4 else FAIL(f"{got} vs {ref}")

def test_max_f32():
    TEST("max FP32")
    A = np.random.randn(1000).astype(np.float32)
    got = vcgemm.amax(A)
    PASS() if got == float(np.max(A)) else FAIL(f"{got} vs {np.max(A)}")

def test_min_f32():
    TEST("min FP32")
    A = np.random.randn(1000).astype(np.float32)
    got = vcgemm.amin(A)
    PASS() if got == float(np.min(A)) else FAIL(f"{got} vs {np.min(A)}")

def test_norm_f32():
    TEST("norm FP32: ||A||₂")
    A = np.random.randn(1000).astype(np.float32)
    got = vcgemm.norm(A)
    ref = float(np.linalg.norm(A))
    PASS() if abs(got - ref) / ref < 1e-4 else FAIL(f"{got} vs {ref}")

def test_transpose_f32():
    TEST("transpose FP32: (100×200)ᵀ = (200×100)")
    A = np.random.randn(100, 200).astype(np.float32)
    B = vcgemm.transpose(A)
    if B.shape != (200, 100):
        FAIL(f"shape {B.shape}"); return
    PASS() if close(B, A.T) else FAIL(f"err={np.max(np.abs(B - A.T)):.2e}")

# ── FP64 Correctness ─────────────────────────────

def test_add_f64():
    TEST("add FP64: C = alpha*A + beta*B")
    A = np.random.randn(1000).astype(np.float64)
    B = np.random.randn(1000).astype(np.float64)
    C = vcgemm.add(A, B, alpha=2.5, beta=-1.0)
    PASS() if close(C, 2.5*A - B, rtol=1e-12) else FAIL()

def test_dot_f64():
    TEST("dot FP64")
    A = np.random.randn(1000).astype(np.float64)
    B = np.random.randn(1000).astype(np.float64)
    got = vcgemm.dot(A, B)
    ref = float(np.dot(A, B))
    PASS() if abs(got - ref) / max(abs(ref), 1) < 1e-10 else FAIL(f"{got} vs {ref}")

def test_transpose_f64():
    TEST("transpose FP64: (50×80)ᵀ = (80×50)")
    A = np.random.randn(50, 80).astype(np.float64)
    B = vcgemm.transpose(A)
    if B.shape != (80, 50):
        FAIL(f"shape {B.shape}"); return
    PASS() if close(B, A.T, rtol=1e-14) else FAIL()

def test_norm_f64():
    TEST("norm FP64")
    A = np.random.randn(1000).astype(np.float64)
    got = vcgemm.norm(A)
    ref = float(np.linalg.norm(A))
    PASS() if abs(got - ref) / ref < 1e-12 else FAIL(f"{got} vs {ref}")

# ── Edge Cases ────────────────────────────────────

def test_small_arrays():
    TEST("all ops work on tiny arrays (n=1, n=3, n=7)")
    for n in [1, 3, 7]:
        A = np.random.randn(n).astype(np.float32)
        B = np.random.randn(n).astype(np.float32)
        vcgemm.add(A, B)
        vcgemm.sub(A, B)
        vcgemm.scale(A, 2.0)
        vcgemm.hadamard(A, B)
        vcgemm.dot(A, B)
        vcgemm.asum(A)
        vcgemm.amax(A)
        vcgemm.amin(A)
        vcgemm.norm(A)
    PASS()

def test_2d_arrays():
    TEST("ops work on 2D matrices (flattened internally)")
    A = np.random.randn(50, 50).astype(np.float32)
    B = np.random.randn(50, 50).astype(np.float32)
    C = vcgemm.add(A, B)
    if C.shape != (50, 50):
        FAIL(f"shape {C.shape}"); return
    PASS() if close(C, A + B) else FAIL()

def test_inplace():
    TEST("in-place: add(A, B, out=A) overwrites A")
    A = np.random.randn(100).astype(np.float32)
    B = np.random.randn(100).astype(np.float32)
    ref = A + B
    vcgemm.add(A, B, out=A)
    PASS() if close(A, ref) else FAIL()

def test_transpose_non_square():
    TEST("transpose non-square remainder (13×17)")
    A = np.random.randn(13, 17).astype(np.float32)
    B = vcgemm.transpose(A)
    PASS() if close(B, A.T) else FAIL()

def test_size_mismatch():
    TEST("add() rejects size mismatch")
    A = np.random.randn(10).astype(np.float32)
    B = np.random.randn(20).astype(np.float32)
    try:
        vcgemm.add(A, B)
        FAIL("should raise ValueError")
    except ValueError:
        PASS()

def test_large_array():
    TEST("ops work on large arrays (n=1M, OpenMP kicks in)")
    A = np.random.randn(1_000_000).astype(np.float32)
    B = np.random.randn(1_000_000).astype(np.float32)
    C = vcgemm.add(A, B)
    if not close(C[:100], (A+B)[:100]):
        FAIL("first 100 elements wrong"); return
    d = vcgemm.dot(A, B)
    ref = float(np.dot(A, B))
    if abs(d - ref) / max(abs(ref), 1) > 1e-2:
        FAIL(f"dot: {d} vs {ref}"); return
    PASS()

# ── Main ──────────────────────────────────────────

if __name__ == "__main__":
    np.random.seed(42)
    print()
    print("╔══════════════════════════════════════════════════════════════════╗")
    print("║  vcgemm Element-Wise Operations Tests                          ║")
    print("╚══════════════════════════════════════════════════════════════════╝")

    print("\n── FP32 Correctness ───────────────────────────────────────")
    test_add_f32(); test_sub_f32(); test_scale_f32()
    test_hadamard_f32(); test_dot_f32(); test_sum_f32()
    test_max_f32(); test_min_f32(); test_norm_f32()
    test_transpose_f32()

    print("\n── FP64 Correctness ───────────────────────────────────────")
    test_add_f64(); test_dot_f64(); test_transpose_f64(); test_norm_f64()

    print("\n── Edge Cases & Robustness ────────────────────────────────")
    test_small_arrays(); test_2d_arrays(); test_inplace()
    test_transpose_non_square(); test_size_mismatch()
    test_large_array()

    print()
    print("════════════════════════════════════════════════════════════")
    print(f"  Results: {P} passed, {F} failed, {T} total")
    print("════════════════════════════════════════════════════════════")
    print()
    sys.exit(1 if F > 0 else 0)
