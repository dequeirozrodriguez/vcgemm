"""
vcgemm CLI — python -m vcgemm {info|verify|bench}
"""

import argparse
import json
import sys
import numpy as np


def cmd_info(args):
    import vcgemm
    i = vcgemm.info()
    if args.json:
        print(json.dumps(i, indent=2))
    else:
        print(f"vcgemm v{vcgemm.__version__}")
        print(f"  Cache: L1d={i['cache']['l1d_KB']}K  "
              f"L2={i['cache']['l2_KB']}K  "
              f"L3={i['cache']['l3_MB']}M  "
              f"cores={i['cache']['num_cores']}")
        print(f"  FP32 tiles: MC={i['tiles_fp32']['MC']}  "
              f"KC={i['tiles_fp32']['KC']}  "
              f"NC={i['tiles_fp32']['NC']}  "
              f"MR={i['tiles_fp32']['MR']}  "
              f"NR={i['tiles_fp32']['NR']}")
        print(f"  FP64 tiles: MC={i['tiles_fp64']['MC']}  "
              f"KC={i['tiles_fp64']['KC']}  "
              f"NC={i['tiles_fp64']['NC']}  "
              f"MR={i['tiles_fp64']['MR']}  "
              f"NR={i['tiles_fp64']['NR']}")
        print(f"  Threads: {i['num_threads']}  "
              f"Huge pages: {i['huge_pages']}  "
              f"Compiler: {i['compiler']}")


def cmd_verify(args):
    import vcgemm
    dtype = np.float64 if args.fp64 else np.float32
    result = vcgemm.verify(N=args.size, dtype=dtype)
    sys.exit(0 if result["passed"] else 1)


def cmd_bench(args):
    import vcgemm
    dtype = np.float64 if args.fp64 else np.float32
    sizes = [int(s) for s in args.sizes.split(",")]
    output = vcgemm.benchmark(
        sizes=sizes,
        iterations=args.iterations,
        warmup=args.warmup,
        dtype=dtype,
        verbose=not args.json,
        json_output=args.json,
        csv_output=args.csv,
    )


def cmd_sweep(args):
    import vcgemm
    dtype = np.float64 if args.fp64 else np.float32
    output = vcgemm.sweep(
        start=args.start, stop=args.stop, step=args.step,
        iterations=args.iterations,
        dtype=dtype,
    )
    if args.json:
        print(json.dumps(output, indent=2))


def cmd_profile(args):
    import vcgemm
    dtype = np.float64 if args.fp64 else np.float32
    sizes = [int(s) for s in args.sizes.split(",")]
    vcgemm.profile_packing(sizes=sizes, iterations=args.iterations, dtype=dtype)


def cmd_repro(args):
    import vcgemm
    dtype = np.float64 if args.fp64 else np.float32
    vcgemm.reproducibility(N=args.size, runs=args.runs,
                            iterations=args.iterations, dtype=dtype)


def cmd_bench_ops(args):
    """Run element-wise ops benchmark inline."""
    import vcgemm
    import time as _time

    dtype = np.float64 if args.fp64 else np.float32
    sizes = [int(s) for s in args.sizes.split(",")]
    iters = args.iters

    def _bench(fn, iters=iters):
        for _ in range(5):
            fn()
        times = []
        for _ in range(iters):
            t0 = _time.perf_counter_ns()
            fn()
            t1 = _time.perf_counter_ns()
            times.append(t1 - t0)
        times.sort()
        return times[len(times) // 2] / 1000  # µs

    ops = [
        ("add",      lambda A,B,C: vcgemm.add(A,B,out=C),      lambda A,B,C: np.add(A,B,out=C)),
        ("sub",      lambda A,B,C: vcgemm.sub(A,B,out=C),      lambda A,B,C: np.subtract(A,B,out=C)),
        ("scale",    lambda A,B,C: vcgemm.scale(A,3.14,out=C), lambda A,B,C: np.multiply(A,3.14,out=C)),
        ("hadamard", lambda A,B,C: vcgemm.hadamard(A,B,out=C), lambda A,B,C: np.multiply(A,B,out=C)),
        ("dot",      lambda A,B,C: vcgemm.dot(A,B),            lambda A,B,C: np.dot(A,B)),
        ("sum",      lambda A,B,C: vcgemm.asum(A),             lambda A,B,C: np.sum(A)),
        ("max",      lambda A,B,C: vcgemm.amax(A),             lambda A,B,C: np.max(A)),
        ("min",      lambda A,B,C: vcgemm.amin(A),             lambda A,B,C: np.min(A)),
        ("norm",     lambda A,B,C: vcgemm.norm(A),             lambda A,B,C: np.linalg.norm(A)),
    ]

    elem = "FP32" if dtype == np.float32 else "FP64"
    env = vcgemm.get_environment()
    print(f"\n  vcgemm Element-Wise Ops Benchmark ({elem})")
    print(f"  CPU: {env['cpu']}")
    print(f"  iters={iters}\n")

    for n in sizes:
        np.random.seed(42)
        A = np.random.randn(n).astype(dtype)
        B = np.random.randn(n).astype(dtype)
        C = np.empty_like(A)

        print(f"┌─────────────┬────────────┬────────────┬──────────┐")
        print(f"│  n={n:<9,d}│  vcgemm    │  numpy     │ speedup  │")
        print(f"├─────────────┼────────────┼────────────┼──────────┤")

        for name, vc_fn, np_fn in ops:
            t_vc = _bench(lambda: vc_fn(A, B, C))
            t_np = _bench(lambda: np_fn(A, B, C))
            spd = t_np / t_vc if t_vc > 0 else 0
            m = "▲" if spd >= 1.0 else "▼"
            print(f"│  {name:<10s} │ {t_vc:8.1f}µs │ {t_np:8.1f}µs │ {spd:5.2f}x {m} │")

        side = int(n**0.5)
        if side * side == n and side >= 4:
            M = A.reshape(side, side).copy()
            Mt = np.empty((side, side), dtype=dtype)
            t_vc = _bench(lambda: vcgemm.transpose(M, out=Mt))
            t_np = _bench(lambda: np.copyto(Mt, M.T))
            spd = t_np / t_vc if t_vc > 0 else 0
            m = "▲" if spd >= 1.0 else "▼"
            print(f"│  {'transpose':<10s} │ {t_vc:8.1f}µs │ {t_np:8.1f}µs │ {spd:5.2f}x {m} │")

        print(f"└─────────────┴────────────┴────────────┴──────────┘\n")


def cmd_env(args):
    import vcgemm
    env = vcgemm.get_environment()
    if args.json:
        print(json.dumps(env, indent=2))
    else:
        for k, v in env.items():
            print(f"  {k}: {v}")


def main():
    parser = argparse.ArgumentParser(prog="vcgemm", description="V-Cache GEMM Engine")
    sub = parser.add_subparsers(dest="command")

    p_info = sub.add_parser("info", help="Show library configuration")
    p_info.add_argument("--json", action="store_true")

    p_verify = sub.add_parser("verify", help="Verify correctness vs NumPy")
    p_verify.add_argument("-n", "--size", type=int, default=256)
    p_verify.add_argument("--fp64", action="store_true")

    p_bench = sub.add_parser("bench", help="Benchmark vs NumPy")
    p_bench.add_argument("-s", "--sizes", default="256,512,1024,1536,2048")
    p_bench.add_argument("-i", "--iterations", type=int, default=50)
    p_bench.add_argument("-w", "--warmup", type=int, default=5)
    p_bench.add_argument("--fp64", action="store_true")
    p_bench.add_argument("--json", action="store_true")
    p_bench.add_argument("--csv", action="store_true")

    p_sweep = sub.add_parser("sweep", help="N-sweep crossover analysis")
    p_sweep.add_argument("--start", type=int, default=128)
    p_sweep.add_argument("--stop", type=int, default=3072)
    p_sweep.add_argument("--step", type=int, default=256)
    p_sweep.add_argument("-i", "--iterations", type=int, default=20)
    p_sweep.add_argument("--fp64", action="store_true")
    p_sweep.add_argument("--json", action="store_true")

    p_profile = sub.add_parser("profile", help="Packing overhead analysis")
    p_profile.add_argument("-s", "--sizes", default="256,512,1024,2048")
    p_profile.add_argument("-i", "--iterations", type=int, default=10)
    p_profile.add_argument("--fp64", action="store_true")

    p_repro = sub.add_parser("repro", help="Reproducibility test")
    p_repro.add_argument("-n", "--size", type=int, default=1024)
    p_repro.add_argument("-r", "--runs", type=int, default=5)
    p_repro.add_argument("-i", "--iterations", type=int, default=30)
    p_repro.add_argument("--fp64", action="store_true")

    p_env = sub.add_parser("env", help="Show environment info")
    p_env.add_argument("--json", action="store_true")

    p_bops = sub.add_parser("bench_ops", help="Benchmark element-wise ops vs NumPy")
    p_bops.add_argument("-s", "--sizes", default="1000,10000,100000,1000000")
    p_bops.add_argument("-i", "--iters", type=int, default=50)
    p_bops.add_argument("--fp64", action="store_true")

    args = parser.parse_args()
    cmds = {
        "info": cmd_info, "verify": cmd_verify, "bench": cmd_bench,
        "sweep": cmd_sweep, "profile": cmd_profile, "repro": cmd_repro,
        "env": cmd_env, "bench_ops": cmd_bench_ops,
    }
    fn = cmds.get(args.command)
    if fn:
        fn(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
