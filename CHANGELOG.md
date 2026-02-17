# Changelog

## v0.1.0 — 2026-02-17

Initial release of the V-Cache GEMM Engine.

### Features

- **SGEMM/DGEMM**: Full single/double precision matrix multiplication via BLIS 5-loop algorithm
- **AVX2 FMA micro-kernels**: Hand-tuned 6×16 (FP32) and 6×8 (FP64) register tiles
- **V-Cache-optimized tiling**: NC=51,424 (FP32) exploits full 96MB L3 for matrices up to N≈2560
- **OpenMP parallelization**: Loop 3 (ic/MC) with thread-local packed_A, dynamic thread count
- **Cache detection**: Automatic via /sys/devices/system/cpu with env var override
- **Python bindings**: Zero-copy ctypes interface with NumPy, `vcgemm.gemm(A, B)` API
- **Benchmark suite**: Statistical rigor (p1/median/p99), environment logging, JSON/CSV export
- **Performance profiling**: Per-call timing breakdown (pack_A, pack_B, compute)
- **Crossover analysis**: N-sweep tool for identifying V-Cache advantage range
- **Regression detection**: Automated comparison against baselines with configurable thresholds
- **Edge handling**: Scalar fallback for non-aligned remainder tiles (M%6≠0, N%16≠0)
- **Input validation**: Dimension checks, NULL guards, leading dimension validation

### CLI

```
python -m vcgemm info      # Library configuration
python -m vcgemm verify    # Correctness check
python -m vcgemm bench     # GFLOPS comparison
python -m vcgemm sweep     # Crossover analysis
python -m vcgemm profile   # Packing overhead
python -m vcgemm repro     # Reproducibility test
python -m vcgemm env       # Environment info
```

### Quality

- 75 tests across 7 test suites (C + Python)
- Correctness validated against naive triple-loop and NumPy
- Multi-threaded determinism: bit-identical 1T vs 2T results
- Reproducibility: CV < 2% across benchmark runs
- Packing overhead: 5-15% of total GEMM time
