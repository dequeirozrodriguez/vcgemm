# vcgemm — V-Cache GEMM Engine

A V-Cache-aware, AVX2-optimized **SGEMM/DGEMM** library targeting the AMD Ryzen 7 5700X3D (Zen 3 + 96MB 3D V-Cache).

The core thesis: by tuning BLIS tile dimensions to exploit the full 96MB L3, vcgemm keeps packed matrix panels L3-resident for matrices up to **N≈2560** — 3.3× larger than what generic BLAS libraries achieve with standard 32MB L3.

## Quick Start

```bash
# Build
make all

# Verify correctness
make test                    # 75 tests across 7 sprints

# Python usage
python3 -m vcgemm info       # Show detected cache & tile config
python3 -m vcgemm verify     # Correctness check vs NumPy
python3 -m vcgemm bench      # Benchmark vs NumPy/OpenBLAS
python3 -m vcgemm profile    # Packing overhead analysis
python3 -m vcgemm sweep      # N-sweep crossover analysis
```

```python
import vcgemm
import numpy as np

A = np.random.randn(2048, 2048).astype(np.float32)
B = np.random.randn(2048, 2048).astype(np.float32)

C = vcgemm.gemm(A, B)                          # C = A @ B
C = vcgemm.gemm(A, B, alpha=2.0, beta=0.5, C=C)  # C = 2*A@B + 0.5*C

vcgemm.verify(512)           # Correctness check
vcgemm.benchmark()           # GFLOPS comparison table
vcgemm.profile_packing()     # Packing overhead %
```

## Installation

### Requirements

- **CPU**: AMD Zen 2+ (AVX2 + FMA required). Optimized for Zen 3 (5700X3D).
- **Compiler**: GCC 12+ or Clang 14+ with `-march=znver3` support.
- **Python**: 3.10+ with NumPy ≥ 1.24.
- **OS**: Linux (uses `/sys/devices/system/cpu/` for cache detection).

### Build from source

```bash
git clone <repo-url> && cd vcgemm
make all        # Builds libvcgemm.so + test binaries
make test       # Run all 75 unit tests
make install    # (optional) Install to /usr/local/lib
```

### pip install (development)

```bash
pip install -e .    # Editable install, uses build/libvcgemm.so
```

## Architecture

vcgemm follows the **GotoBLAS/BLIS** 5-loop algorithm:

```
Loop 5 (jc/NC): B column panels      → packed_B lives in L3  (~50MB)
  Loop 4 (pc/KC): K depth panels     → repack B per panel
    Loop 3 (ic/MC): A row panels     → packed_A lives in L2  (~500KB)  [OpenMP]
      Loop 2 (jr/NR): B micro-panels → micro-kernel dispatch
        Loop 1 (ir/MR): A micro-panels
          → AVX2 FMA micro-kernel (6×16 FP32, 6×8 FP64)
```

### V-Cache Advantage

| L3 Size | NC (FP32) | Max B panel | Largest N (L3-resident) |
|---------|-----------|-------------|-------------------------|
| 32 MB   | ~15,664   | ~21 MB      | ~960                    |
| **96 MB** | **~51,424** | **~69 MB** | **~2560**              |
| Ratio   | **3.3×**  | **3.3×**    | **2.7×**                |

With 96MB L3, packed_B stays cache-resident for 3.3× larger matrices, eliminating DRAM traffic in the critical inner loops.

### Micro-Kernel

- **FP32**: 6×16 register tile using 12 YMM accumulators (12 of 16 YMM registers), K-unrolled by 4
- **FP64**: 6×8 register tile using 12 YMM accumulators
- Scalar edge fallback for remainder tiles (mr < MR or nr < NR)
- Compiled with `-fno-tree-vectorize` to prevent GCC from interfering with hand-tuned intrinsics

### File Structure

```
include/vcgemm.h              Public API (structs, prototypes, error codes)
src/vcgemm.c                  5-loop driver, packing, init, timing hooks
src/vcgemm_kernel_sgemm.c     AVX2 FMA micro-kernel (FP32, 6×16)
src/vcgemm_kernel_dgemm.c     AVX2 FMA micro-kernel (FP64, 6×8)
src/vcgemm_kernel_edge.c      Scalar edge kernels for remainder tiles
src/vcgemm_cache.c            Cache detection (/sys + cpuid), tile calculator
src/vcgemm_alloc.c            Aligned allocator, huge page support, thread-local pool
python/vcgemm/__init__.py     Python ctypes bindings, benchmark suite
python/vcgemm/__main__.py     CLI (info, verify, bench, sweep, profile, repro)
```

## API Reference

### C API

```c
int vcgemm_sgemm(char transa, char transb, int M, int N, int K,
                 float alpha, const float *A, int lda,
                 const float *B, int ldb,
                 float beta, float *C, int ldc);

int vcgemm_dgemm(char transa, char transb, int M, int N, int K,
                 double alpha, const double *A, int lda,
                 const double *B, int ldb,
                 double beta, double *C, int ldc);

vcgemm_info_t    vcgemm_get_info(void);
void             vcgemm_set_num_threads(int n);
vcgemm_timing_t  vcgemm_get_timing(void);
void             vcgemm_set_timing(int enable);
```

### Python API

| Function | Description |
|----------|-------------|
| `gemm(A, B, alpha, beta, C)` | C = alpha·A@B + beta·C (zero-copy from NumPy) |
| `info()` | Cache config, tile dims, threads, compiler |
| `verify(N, dtype)` | Correctness check vs NumPy |
| `benchmark(sizes, iterations)` | GFLOPS comparison with p1/median/p99 |
| `sweep(start, stop, step)` | Crossover point analysis |
| `profile_packing(sizes)` | Pack_A/Pack_B overhead as % of total |
| `reproducibility(N, runs)` | Variance analysis (CV%) |
| `check_regression(base, curr)` | Flag >5% GFLOPS regressions |
| `enable_timing()` / `get_timing()` | Per-call breakdown (pack_A, pack_B, compute) |

## Testing

75 tests across 7 sprints, run with `make test`:

| Sprint | Tests | Focus |
|--------|-------|-------|
| S1 | 11 | AVX2 micro-kernels, cache detection, aligned allocation |
| S2 | 9 | Edge kernels, tile calculation, V-Cache ratio validation |
| S3 | 8 | GEMM driver correctness (single-thread, N=1..512) |
| S4 | 11 | OpenMP parallel, non-square, non-aligned, stability |
| S5 | 14 | Python API, marshalling, verify, error handling |
| S6 | 12 | Benchmark statistics, JSON/CSV output, environment logging |
| S7 | 10 | Timing instrumentation, packing profiler, regression detection |

## Environment Variables

| Variable | Effect |
|----------|--------|
| `VCGEMM_L3_SIZE` | Override detected L3 size (bytes). E.g. `VCGEMM_L3_SIZE=33554432` for 32MB |
| `VCGEMM_LIB_PATH` | Override library search path for Python bindings |
| `VCGEMM_VERBOSE` | Set to any value to enable init-time diagnostic output |
| `OMP_NUM_THREADS` | Standard OpenMP thread control |

## Performance Notes

- The container/CI environment uses AVX-512-capable OpenBLAS, giving NumPy a ~2× throughput advantage over AVX2. On the target 5700X3D (AVX2-only), the gap closes significantly.
- Packing overhead is ~5-15% depending on matrix size (lower for larger N).
- The small-matrix bypass (N<256) avoids OpenMP fork/join overhead.
- Reproducibility is excellent: CV < 2% across runs on quiet systems.

## License

MIT

## Version

v0.1.0 — February 2026
