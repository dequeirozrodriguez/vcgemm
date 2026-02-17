#!/usr/bin/env python3
"""
bench_ops.py — Benchmark vcgemm element-wise ops vs NumPy

Usage:
    PYTHONPATH=python python3 tests/bench_ops.py
    PYTHONPATH=python python3 tests/bench_ops.py --sizes 1000,100000,1000000
    PYTHONPATH=python python3 tests/bench_ops.py --fp64
    PYTHONPATH=python python3 tests/bench_ops.py --json
"""

import sys, os, time, argparse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
os.environ.setdefault("VCGEMM_LIB_PATH", os.path.join(
    os.path.dirname(__file__), "..", "build", "libvcgemm.so"))

import numpy as np
import vcgemm


def bench(fn, warmup=5, iters=50):
    """Time a callable, return median nanoseconds."""
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        fn()
        t1 = time.perf_counter_ns()
        times.append(t1 - t0)
    times.sort()
    return times[len(times) // 2]


def run(sizes, dtype, iters):
    env = vcgemm.get_environment()
    elem = "FP32" if dtype == np.float32 else "FP64"

    print()
    print(f"  vcgemm Element-Wise Ops Benchmark ({elem})")
    print(f"  CPU: {env['cpu']}")
    print(f"  iters={iters}  dtype={dtype}")
    print()

    ops = [
        ("add",       lambda A, B, C: vcgemm.add(A, B, out=C),
                      lambda A, B, C: np.add(A, B, out=C)),
        ("sub",       lambda A, B, C: vcgemm.sub(A, B, out=C),
                      lambda A, B, C: np.subtract(A, B, out=C)),
        ("scale",     lambda A, B, C: vcgemm.scale(A, 3.14, out=C),
                      lambda A, B, C: np.multiply(A, 3.14, out=C)),
        ("hadamard",  lambda A, B, C: vcgemm.hadamard(A, B, out=C),
                      lambda A, B, C: np.multiply(A, B, out=C)),
        ("dot",       lambda A, B, C: vcgemm.dot(A, B),
                      lambda A, B, C: np.dot(A, B)),
        ("sum",       lambda A, B, C: vcgemm.asum(A),
                      lambda A, B, C: np.sum(A)),
        ("max",       lambda A, B, C: vcgemm.amax(A),
                      lambda A, B, C: np.max(A)),
        ("min",       lambda A, B, C: vcgemm.amin(A),
                      lambda A, B, C: np.min(A)),
        ("norm",      lambda A, B, C: vcgemm.norm(A),
                      lambda A, B, C: np.linalg.norm(A)),
    ]

    all_results = {}

    for n in sizes:
        np.random.seed(42)
        A = np.random.randn(n).astype(dtype)
        B = np.random.randn(n).astype(dtype)
        C = np.empty_like(A)

        elem_bytes = 4 if dtype == np.float32 else 8
        mem_kb = n * elem_bytes / 1024

        print(f"┌─────────────┬────────────┬────────────┬──────────┐")
        print(f"│  n={n:<9,d}│  vcgemm    │  numpy     │ speedup  │")
        print(f"│  {mem_kb:,.0f} KB      │  (µs)      │  (µs)      │          │")
        print(f"├─────────────┼────────────┼────────────┼──────────┤")

        results = {}
        for name, vc_fn, np_fn in ops:
            t_vc = bench(lambda: vc_fn(A, B, C), iters=iters) / 1000  # ns → µs
            t_np = bench(lambda: np_fn(A, B, C), iters=iters) / 1000
            spd = t_np / t_vc if t_vc > 0 else 0

            results[name] = {"vcgemm_us": round(t_vc, 1),
                             "numpy_us": round(t_np, 1),
                             "speedup": round(spd, 2)}

            marker = "▲" if spd >= 1.0 else "▼"
            print(f"│  {name:<10s} │ {t_vc:8.1f}   │ {t_np:8.1f}   │"
                  f" {spd:5.2f}x {marker} │")

        # Transpose separately (2D)
        side = int(n ** 0.5) or 1
        if side * side == n and side >= 4:
            M = A.reshape(side, side).copy()
            Mt = np.empty((side, side), dtype=dtype)

            t_vc = bench(lambda: vcgemm.transpose(M, out=Mt), iters=iters) / 1000
            t_np = bench(lambda: np.copyto(Mt, M.T), iters=iters) / 1000
            spd = t_np / t_vc if t_vc > 0 else 0

            results["transpose"] = {"vcgemm_us": round(t_vc, 1),
                                     "numpy_us": round(t_np, 1),
                                     "speedup": round(spd, 2)}

            marker = "▲" if spd >= 1.0 else "▼"
            print(f"│  {'transpose':<10s} │ {t_vc:8.1f}   │ {t_np:8.1f}   │"
                  f" {spd:5.2f}x {marker} │")

        print(f"└─────────────┴────────────┴────────────┴──────────┘")
        print()

        all_results[n] = results

    return all_results


def main():
    parser = argparse.ArgumentParser(description="Benchmark vcgemm element-wise ops")
    parser.add_argument("-s", "--sizes", default="1000,10000,100000,1000000",
                        help="Comma-separated array sizes")
    parser.add_argument("-i", "--iters", type=int, default=50)
    parser.add_argument("--fp64", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    sizes = [int(s) for s in args.sizes.split(",")]
    dtype = np.float64 if args.fp64 else np.float32

    results = run(sizes, dtype, args.iters)

    if args.json:
        import json
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
