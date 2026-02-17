/*
 * bench_kernel.c — Micro-Kernel Performance Benchmark
 *
 * Sprint 2: S2.3 (benchmark), S2.1/S2.2 (prefetch validation),
 *           S2.4 (throughput validation)
 *
 * Measures single-core GFLOPS for the isolated micro-kernel
 * (no packing, no 5-loop overhead). This is the theoretical
 * ceiling for the full GEMM.
 *
 * Usage: ./bench_kernel [iterations]
 */

#include "vcgemm.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>

/* ═══════════════════════════════════════════════════
 * High-resolution timer
 * ═══════════════════════════════════════════════════ */

static double get_time_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

/* ═══════════════════════════════════════════════════
 * Aligned allocation helper
 * ═══════════════════════════════════════════════════ */

static void* alloc64(size_t size) {
    void *p = NULL;
    if (posix_memalign(&p, 64, size) != 0) return NULL;
    return p;
}

static void fill_rand_f(float *buf, int n) {
    for (int i = 0; i < n; i++)
        buf[i] = ((float)rand() / RAND_MAX) * 2.0f - 1.0f;
}

static void fill_rand_d(double *buf, int n) {
    for (int i = 0; i < n; i++)
        buf[i] = ((double)rand() / RAND_MAX) * 2.0 - 1.0;
}

/* ═══════════════════════════════════════════════════
 * SGEMM Micro-Kernel Benchmark
 * ═══════════════════════════════════════════════════ */

static void bench_sgemm_kernel(int iterations) {
    const int MR = 6, NR = 16;
    int K_vals[] = { 64, 128, 256, 512, 1024 };
    int num_k = sizeof(K_vals) / sizeof(K_vals[0]);

    printf("┌─────────────────────────────────────────────────────────────────┐\n");
    printf("│  SGEMM 6×16 Micro-Kernel Benchmark (FP32, single core)        │\n");
    printf("├───────┬────────┬───────────┬───────────┬───────────┬───────────┤\n");
    printf("│   K   │ FLOPs  │ Median ns │  GFLOPS   │ FMA/cycle │  %%Peak   │\n");
    printf("├───────┼────────┼───────────┼───────────┼───────────┼───────────┤\n");

    for (int ki = 0; ki < num_k; ki++) {
        int K = K_vals[ki];
        size_t flops = 2UL * MR * NR * K;  /* 2 ops per FMA */

        float *A = (float*)alloc64((size_t)MR * K * sizeof(float));
        float *B = (float*)alloc64((size_t)NR * K * sizeof(float));
        float *C = (float*)alloc64((size_t)MR * NR * sizeof(float));

        fill_rand_f(A, MR * K);
        fill_rand_f(B, NR * K);
        memset(C, 0, MR * NR * sizeof(float));

        /* Warm-up */
        for (int w = 0; w < 10; w++)
            vcgemm_ukr_sgemm_6x16(A, B, C, K, NR, 1.0f, 0.0f);

        /* Timed iterations */
        double *times = (double*)malloc(iterations * sizeof(double));
        for (int it = 0; it < iterations; it++) {
            memset(C, 0, MR * NR * sizeof(float));
            double t0 = get_time_ns();
            vcgemm_ukr_sgemm_6x16(A, B, C, K, NR, 1.0f, 0.0f);
            double t1 = get_time_ns();
            times[it] = t1 - t0;
        }

        /* Sort for median */
        for (int i = 0; i < iterations - 1; i++)
            for (int j = i + 1; j < iterations; j++)
                if (times[j] < times[i]) {
                    double tmp = times[i];
                    times[i] = times[j];
                    times[j] = tmp;
                }

        double median_ns = times[iterations / 2];
        double gflops = (double)flops / median_ns;

        /* Estimate FMA/cycle:
         * FMAs per call = MR * NR/8 * K (for NR=16, 2 FMA per row per K)
         *               = 6 * 2 * K = 12 * K
         * Assume ~4.1 GHz for Zen 3 (or estimate from timing) */
        double fmas_total = 12.0 * K;
        /* Estimate cycles from time assuming ~3-4 GHz in container */
        double est_ghz = 2.5;  /* conservative for cloud VM */
        double est_cycles = median_ns * est_ghz;
        double fma_per_cycle = fmas_total / est_cycles;

        /* Peak: 2 FMA/cycle for Zen 3 */
        double pct_peak = (fma_per_cycle / 2.0) * 100.0;

        printf("│ %5d │ %5zuK │ %9.1f │ %9.2f │ %9.2f │ %8.1f%% │\n",
               K, flops / 1024, median_ns, gflops,
               fma_per_cycle, pct_peak);

        free(A); free(B); free(C); free(times);
    }

    printf("└───────┴────────┴───────────┴───────────┴───────────┴───────────┘\n");
}

/* ═══════════════════════════════════════════════════
 * DGEMM Micro-Kernel Benchmark
 * ═══════════════════════════════════════════════════ */

static void bench_dgemm_kernel(int iterations) {
    const int MR = 6, NR = 8;
    int K_vals[] = { 64, 128, 256, 512 };
    int num_k = sizeof(K_vals) / sizeof(K_vals[0]);

    printf("\n┌─────────────────────────────────────────────────────────────────┐\n");
    printf("│  DGEMM 6×8 Micro-Kernel Benchmark (FP64, single core)         │\n");
    printf("├───────┬────────┬───────────┬───────────┬───────────┬───────────┤\n");
    printf("│   K   │ FLOPs  │ Median ns │  GFLOPS   │ FMA/cycle │  %%Peak   │\n");
    printf("├───────┼────────┼───────────┼───────────┼───────────┼───────────┤\n");

    for (int ki = 0; ki < num_k; ki++) {
        int K = K_vals[ki];
        size_t flops = 2UL * MR * NR * K;

        double *A = (double*)alloc64((size_t)MR * K * sizeof(double));
        double *B = (double*)alloc64((size_t)NR * K * sizeof(double));
        double *C = (double*)alloc64((size_t)MR * NR * sizeof(double));

        fill_rand_d(A, MR * K);
        fill_rand_d(B, NR * K);
        memset(C, 0, MR * NR * sizeof(double));

        for (int w = 0; w < 10; w++)
            vcgemm_ukr_dgemm_6x8(A, B, C, K, NR, 1.0, 0.0);

        double *times = (double*)malloc(iterations * sizeof(double));
        for (int it = 0; it < iterations; it++) {
            memset(C, 0, MR * NR * sizeof(double));
            double t0 = get_time_ns();
            vcgemm_ukr_dgemm_6x8(A, B, C, K, NR, 1.0, 0.0);
            double t1 = get_time_ns();
            times[it] = t1 - t0;
        }

        for (int i = 0; i < iterations - 1; i++)
            for (int j = i + 1; j < iterations; j++)
                if (times[j] < times[i]) {
                    double tmp = times[i];
                    times[i] = times[j];
                    times[j] = tmp;
                }

        double median_ns = times[iterations / 2];
        double gflops = (double)flops / median_ns;
        double fmas_total = 12.0 * K;
        double est_ghz = 2.5;
        double est_cycles = median_ns * est_ghz;
        double fma_per_cycle = fmas_total / est_cycles;
        double pct_peak = (fma_per_cycle / 2.0) * 100.0;

        printf("│ %5d │ %5zuK │ %9.1f │ %9.2f │ %9.2f │ %8.1f%% │\n",
               K, flops / 1024, median_ns, gflops,
               fma_per_cycle, pct_peak);

        free(A); free(B); free(C); free(times);
    }

    printf("└───────┴────────┴───────────┴───────────┴───────────┴───────────┘\n");
}

/* ═══════════════════════════════════════════════════
 * Throughput Scaling Test
 * ═══════════════════════════════════════════════════
 *
 * Runs many micro-kernel invocations back-to-back to
 * simulate the inner loops of the 5-loop driver.
 * This measures sustained throughput (not just peak).
 */

static void bench_sustained(int iterations) {
    const int MR = 6, NR = 16, K = 512;
    int num_tiles = 64;  /* simulate 64 micro-tiles */
    size_t flops_per_tile = 2UL * MR * NR * K;
    size_t total_flops = flops_per_tile * num_tiles;

    float *A = (float*)alloc64((size_t)MR * K * sizeof(float));
    float *B = (float*)alloc64((size_t)NR * K * sizeof(float));
    float *C = (float*)alloc64((size_t)MR * NR * num_tiles * sizeof(float));

    fill_rand_f(A, MR * K);
    fill_rand_f(B, NR * K);
    memset(C, 0, MR * NR * num_tiles * sizeof(float));

    /* Warm-up */
    for (int w = 0; w < 3; w++)
        for (int t = 0; t < num_tiles; t++)
            vcgemm_ukr_sgemm_6x16(A, B, C + t * MR * NR, K, NR, 1.0f, 0.0f);

    /* Timed */
    double *times = (double*)malloc(iterations * sizeof(double));
    for (int it = 0; it < iterations; it++) {
        double t0 = get_time_ns();
        for (int t = 0; t < num_tiles; t++)
            vcgemm_ukr_sgemm_6x16(A, B, C + t * MR * NR, K, NR, 1.0f, 0.0f);
        double t1 = get_time_ns();
        times[it] = t1 - t0;
    }

    for (int i = 0; i < iterations - 1; i++)
        for (int j = i + 1; j < iterations; j++)
            if (times[j] < times[i]) {
                double tmp = times[i];
                times[i] = times[j];
                times[j] = tmp;
            }

    double median_ns = times[iterations / 2];
    double gflops = (double)total_flops / median_ns;

    printf("\n┌─────────────────────────────────────────────────────────────────┐\n");
    printf("│  Sustained Throughput: %d tiles × K=%d (single core)       │\n",
           num_tiles, K);
    printf("├─────────────────────────────────────────────────────────────────┤\n");
    printf("│  Total FLOPs: %zu (%zu MFLOP)                            │\n",
           total_flops, total_flops / 1000000);
    printf("│  Median time: %.1f µs                                         │\n",
           median_ns / 1000.0);
    printf("│  Sustained:   %.2f GFLOPS                                     │\n",
           gflops);
    printf("└─────────────────────────────────────────────────────────────────┘\n");

    free(A); free(B); free(C); free(times);
}

/* ═══════════════════════════════════════════════════
 * Main
 * ═══════════════════════════════════════════════════ */

int main(int argc, char **argv) {
    int iterations = 200;
    if (argc > 1) iterations = atoi(argv[1]);
    if (iterations < 10) iterations = 10;

    srand(42);

    printf("\n");
    printf("╔══════════════════════════════════════════════════════════════════╗\n");
    printf("║  vcgemm Sprint 2 — Micro-Kernel Benchmark                      ║\n");
    printf("║  Iterations: %-4d                                               ║\n",
           iterations);
    printf("╚══════════════════════════════════════════════════════════════════╝\n\n");

    /* Print detected config */
    vcgemm_cache_info_t cache = vcgemm_detect_cache();
    vcgemm_tile_dims_t tiles = vcgemm_compute_tiles_f32(&cache);
    printf("  CPU: L1d=%zuK  L2=%zuK  L3=%zuM  cores=%d\n",
           cache.l1d_size/1024, cache.l2_size/1024,
           cache.l3_size/(1024*1024), cache.num_cores);
    printf("  FP32 tiles: MC=%d  KC=%d  NC=%d  MR=%d  NR=%d\n\n",
           tiles.MC, tiles.KC, tiles.NC, tiles.MR, tiles.NR);

    bench_sgemm_kernel(iterations);
    bench_dgemm_kernel(iterations);
    bench_sustained(iterations);

    return 0;
}
