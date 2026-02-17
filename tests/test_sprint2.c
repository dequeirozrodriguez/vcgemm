/*
 * test_sprint2.c — Sprint 2 Unit Tests
 *
 * Tests:
 *   1. Edge micro-kernel correctness (various mr × nr)
 *   2. Edge kernel alpha/beta scaling
 *   3. Tile calculation: 5700X3D target (96MB L3)
 *   4. Tile calculation: generic CPU (32MB L3)
 *   5. V-Cache advantage ratio validation
 *   6. Tile calculation: tiny L3 fallback
 *   7. Prefetched vs non-prefetched timing comparison
 *   8. K-unroll remainder correctness (K not multiple of 4)
 */

#include "vcgemm.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

static int tests_run = 0, tests_passed = 0, tests_failed = 0;

#define TEST(name) do { tests_run++; printf("  %-54s ", name); fflush(stdout); } while(0)
#define PASS() do { tests_passed++; printf("\033[32mPASS\033[0m\n"); } while(0)
#define FAIL(msg) do { tests_failed++; printf("\033[31mFAIL\033[0m  %s\n", msg); } while(0)

static void* alloc64(size_t size) {
    void *p = NULL;
    if (posix_memalign(&p, 64, size) != 0) return NULL;
    return p;
}

static void fill_rand_f(float *buf, int n, unsigned seed) {
    srand(seed);
    for (int i = 0; i < n; i++)
        buf[i] = ((float)rand() / RAND_MAX) * 2.0f - 1.0f;
}

static void fill_rand_d(double *buf, int n, unsigned seed) {
    srand(seed);
    for (int i = 0; i < n; i++)
        buf[i] = ((double)rand() / RAND_MAX) * 2.0 - 1.0;
}

/* Scalar reference for arbitrary mr × nr with MR/NR-stride packed layout */
static void ref_gemm_f(const float *A, const float *B, float *C,
                         int mr, int nr, int K, int ldc,
                         float alpha, float beta) {
    const int MR_STRIDE = 6, NR_STRIDE = 16;
    for (int i = 0; i < mr; i++)
        for (int j = 0; j < nr; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++)
                sum += A[k * MR_STRIDE + i] * B[k * NR_STRIDE + j];
            C[i * ldc + j] = alpha * sum + beta * C[i * ldc + j];
        }
}

static void ref_gemm_d(const double *A, const double *B, double *C,
                         int mr, int nr, int K, int ldc,
                         double alpha, double beta) {
    const int MR_STRIDE = 6, NR_STRIDE = 8;
    for (int i = 0; i < mr; i++)
        for (int j = 0; j < nr; j++) {
            double sum = 0.0;
            for (int k = 0; k < K; k++)
                sum += A[k * MR_STRIDE + i] * B[k * NR_STRIDE + j];
            C[i * ldc + j] = alpha * sum + beta * C[i * ldc + j];
        }
}

static double get_time_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

/* ═══════════════════════════════════════════════════
 * Test 1: Edge SGEMM correctness (various mr × nr)
 * ═══════════════════════════════════════════════════ */

static void test_edge_sgemm(void) {
    TEST("edge sgemm correctness (mr=1..6, nr=1..16)");

    int K = 64;
    char msg[128];

    /* Test all valid (mr, nr) combinations that are "edges" */
    int test_mr[] = { 1, 2, 3, 4, 5, 6 };
    int test_nr[] = { 1, 4, 7, 8, 12, 15, 16 };

    for (int mi = 0; mi < 6; mi++) {
        for (int ni = 0; ni < 7; ni++) {
            int mr = test_mr[mi], nr = test_nr[ni];
            /* Skip full tile (handled by AVX2 kernel) */
            if (mr == 6 && nr == 16) continue;

            /* Allocate with full MR/NR stride (matching packer layout) */
            float *A = (float*)alloc64(6 * K * sizeof(float));
            float *B = (float*)alloc64(16 * K * sizeof(float));
            float *C_edge = (float*)calloc(mr * nr, sizeof(float));
            float *C_ref  = (float*)calloc(mr * nr, sizeof(float));

            memset(A, 0, 6 * K * sizeof(float));
            memset(B, 0, 16 * K * sizeof(float));

            /* Fill only the valid mr/nr elements at MR/NR stride */
            srand(42 + mi * 10 + ni);
            for (int k = 0; k < K; k++) {
                for (int i = 0; i < mr; i++)
                    A[k * 6 + i] = ((float)rand() / RAND_MAX) * 2.0f - 1.0f;
                for (int j = 0; j < nr; j++)
                    B[k * 16 + j] = ((float)rand() / RAND_MAX) * 2.0f - 1.0f;
            }

            vcgemm_ukr_sgemm_edge(A, B, C_edge, K, nr, 1.0f, 0.0f, mr, nr);
            ref_gemm_f(A, B, C_ref, mr, nr, K, nr, 1.0f, 0.0f);

            float max_err = 0.0f;
            for (int i = 0; i < mr * nr; i++) {
                float err = fabsf(C_edge[i] - C_ref[i]);
                float scale = fmaxf(fabsf(C_ref[i]), 1e-7f);
                if (err / scale > max_err) max_err = err / scale;
            }

            if (max_err > 1e-3f) {
                snprintf(msg, sizeof(msg),
                    "mr=%d nr=%d max_err=%.2e", mr, nr, max_err);
                free(A); free(B); free(C_edge); free(C_ref);
                FAIL(msg); return;
            }

            free(A); free(B); free(C_edge); free(C_ref);
        }
    }
    PASS();
}

/* ═══════════════════════════════════════════════════
 * Test 2: Edge DGEMM correctness
 * ═══════════════════════════════════════════════════ */

static void test_edge_dgemm(void) {
    TEST("edge dgemm correctness (mr=1..6, nr=1..8)");

    int K = 64;
    char msg[128];

    int test_mr[] = { 1, 3, 5, 6 };
    int test_nr[] = { 1, 3, 5, 7, 8 };

    for (int mi = 0; mi < 4; mi++) {
        for (int ni = 0; ni < 5; ni++) {
            int mr = test_mr[mi], nr = test_nr[ni];
            if (mr == 6 && nr == 8) continue;

            double *A = (double*)alloc64(6 * K * sizeof(double));
            double *B = (double*)alloc64(8 * K * sizeof(double));
            double *C_edge = (double*)calloc(mr * nr, sizeof(double));
            double *C_ref  = (double*)calloc(mr * nr, sizeof(double));

            memset(A, 0, 6 * K * sizeof(double));
            memset(B, 0, 8 * K * sizeof(double));

            srand(42 + mi * 10 + ni);
            for (int k = 0; k < K; k++) {
                for (int i = 0; i < mr; i++)
                    A[k * 6 + i] = ((double)rand() / RAND_MAX) * 2.0 - 1.0;
                for (int j = 0; j < nr; j++)
                    B[k * 8 + j] = ((double)rand() / RAND_MAX) * 2.0 - 1.0;
            }

            vcgemm_ukr_dgemm_edge(A, B, C_edge, K, nr, 1.0, 0.0, mr, nr);
            ref_gemm_d(A, B, C_ref, mr, nr, K, nr, 1.0, 0.0);

            double max_err = 0.0;
            for (int i = 0; i < mr * nr; i++) {
                double err = fabs(C_edge[i] - C_ref[i]);
                double scale = fmax(fabs(C_ref[i]), 1e-15);
                if (err / scale > max_err) max_err = err / scale;
            }

            if (max_err > 1e-12) {
                snprintf(msg, sizeof(msg),
                    "mr=%d nr=%d max_err=%.2e", mr, nr, max_err);
                free(A); free(B); free(C_edge); free(C_ref);
                FAIL(msg); return;
            }

            free(A); free(B); free(C_edge); free(C_ref);
        }
    }
    PASS();
}

/* ═══════════════════════════════════════════════════
 * Test 3: Edge kernel with alpha/beta
 * ═══════════════════════════════════════════════════ */

static void test_edge_alpha_beta(void) {
    TEST("edge sgemm with alpha=2.0, beta=0.5");

    int mr = 3, nr = 7, K = 32;
    float alpha = 2.0f, beta = 0.5f;

    float *A = (float*)alloc64(6 * K * sizeof(float));
    float *B = (float*)alloc64(16 * K * sizeof(float));
    float *C_edge = (float*)alloc64(mr * nr * sizeof(float));
    float *C_ref  = (float*)alloc64(mr * nr * sizeof(float));

    memset(A, 0, 6 * K * sizeof(float));
    memset(B, 0, 16 * K * sizeof(float));
    srand(100);
    for (int k = 0; k < K; k++) {
        for (int i = 0; i < mr; i++)
            A[k * 6 + i] = ((float)rand() / RAND_MAX) * 2.0f - 1.0f;
        for (int j = 0; j < nr; j++)
            B[k * 16 + j] = ((float)rand() / RAND_MAX) * 2.0f - 1.0f;
    }
    fill_rand_f(C_edge, mr * nr, 300);
    memcpy(C_ref, C_edge, mr * nr * sizeof(float));

    vcgemm_ukr_sgemm_edge(A, B, C_edge, K, nr, alpha, beta, mr, nr);
    ref_gemm_f(A, B, C_ref, mr, nr, K, nr, alpha, beta);

    float max_err = 0.0f;
    for (int i = 0; i < mr * nr; i++) {
        float err = fabsf(C_edge[i] - C_ref[i]);
        float scale = fmaxf(fabsf(C_ref[i]), 1e-7f);
        if (err / scale > max_err) max_err = err / scale;
    }

    char msg[128];
    if (max_err > 5e-5f) {
        snprintf(msg, sizeof(msg), "max_err=%.2e", max_err);
        FAIL(msg);
    } else {
        PASS();
    }
    free(A); free(B); free(C_edge); free(C_ref);
}

/* ═══════════════════════════════════════════════════
 * Test 4: 5700X3D tile calculation (96MB L3)
 * ═══════════════════════════════════════════════════ */

static void test_tiles_5700x3d(void) {
    TEST("5700X3D tile calc: MC×KC fits L2, KC×NC fits L3");

    vcgemm_cache_info_t cache = {
        .l1d_size = 32768,       /* 32 KB */
        .l2_size  = 524288,      /* 512 KB */
        .l3_size  = 100663296,   /* 96 MB */
        .line_size = 64,
        .num_cores = 8,
        .l3_shared = 1,
    };
    vcgemm_tile_dims_t t = vcgemm_compute_tiles_f32(&cache);
    char msg[256];

    size_t pack_a = (size_t)t.MC * t.KC * 4;
    size_t pack_b = (size_t)t.KC * t.NC * 4;
    size_t all_a  = (size_t)cache.num_cores * pack_a;

    /* packed_A must fit in L2 */
    if (pack_a > cache.l2_size) {
        snprintf(msg, sizeof(msg), "packed_A=%zu > L2=%zu", pack_a, cache.l2_size);
        FAIL(msg); return;
    }

    /* packed_B + all_A must fit in L3 */
    if (pack_b + all_a > cache.l3_size) {
        snprintf(msg, sizeof(msg), "B(%zu)+A(%zu)=%zu > L3=%zu",
                 pack_b, all_a, pack_b + all_a, cache.l3_size);
        FAIL(msg); return;
    }

    /* NC should be significantly larger than generic 32MB */
    if (t.NC < 2048) {
        snprintf(msg, sizeof(msg), "NC=%d too small for 96MB L3", t.NC);
        FAIL(msg); return;
    }

    printf("[MC=%d KC=%d NC=%d packA=%zuK packB=%zuM] ",
           t.MC, t.KC, t.NC, pack_a/1024, pack_b/(1024*1024));
    PASS();
}

/* ═══════════════════════════════════════════════════
 * Test 5: V-Cache advantage ratio
 * ═══════════════════════════════════════════════════ */

static void test_vcache_advantage(void) {
    TEST("V-Cache advantage: 96MB NC > 2× 32MB NC");

    vcgemm_cache_info_t cache_32 = {
        .l1d_size = 32768, .l2_size = 524288,
        .l3_size = 33554432,  /* 32 MB */
        .line_size = 64, .num_cores = 8, .l3_shared = 1,
    };
    vcgemm_cache_info_t cache_96 = cache_32;
    cache_96.l3_size = 100663296;  /* 96 MB */

    vcgemm_tile_dims_t t32 = vcgemm_compute_tiles_f32(&cache_32);
    vcgemm_tile_dims_t t96 = vcgemm_compute_tiles_f32(&cache_96);

    float ratio = (float)t96.NC / t32.NC;
    char msg[128];

    if (ratio < 2.0f) {
        snprintf(msg, sizeof(msg),
            "NC ratio=%.1fx (32MB→%d, 96MB→%d), expected >2×",
            ratio, t32.NC, t96.NC);
        FAIL(msg); return;
    }

    printf("[32MB→NC=%d  96MB→NC=%d  ratio=%.1fx] ",
           t32.NC, t96.NC, ratio);
    PASS();
}

/* ═══════════════════════════════════════════════════
 * Test 6: Tiny L3 fallback
 * ═══════════════════════════════════════════════════ */

static void test_tiny_l3(void) {
    TEST("tile calc with tiny L3 (4MB) doesn't crash");

    vcgemm_cache_info_t cache = {
        .l1d_size = 32768, .l2_size = 262144,  /* 256KB L2 */
        .l3_size = 4194304,  /* 4 MB */
        .line_size = 64, .num_cores = 4, .l3_shared = 1,
    };
    vcgemm_tile_dims_t t = vcgemm_compute_tiles_f32(&cache);
    char msg[128];

    if (t.MC < 6 || t.NC < 16 || t.KC < 8) {
        snprintf(msg, sizeof(msg), "MC=%d NC=%d KC=%d (too small)", t.MC, t.NC, t.KC);
        FAIL(msg); return;
    }

    size_t pack_a = (size_t)t.MC * t.KC * 4;
    if (pack_a > cache.l2_size) {
        snprintf(msg, sizeof(msg), "packed_A=%zu > L2=%zu", pack_a, cache.l2_size);
        FAIL(msg); return;
    }

    printf("[MC=%d KC=%d NC=%d] ", t.MC, t.KC, t.NC);
    PASS();
}

/* ═══════════════════════════════════════════════════
 * Test 7: FP64 tile V-Cache advantage
 * ═══════════════════════════════════════════════════ */

static void test_vcache_advantage_fp64(void) {
    TEST("V-Cache advantage FP64: 96MB NC > 2× 32MB NC");

    vcgemm_cache_info_t cache_32 = {
        .l1d_size = 32768, .l2_size = 524288,
        .l3_size = 33554432, .line_size = 64,
        .num_cores = 8, .l3_shared = 1,
    };
    vcgemm_cache_info_t cache_96 = cache_32;
    cache_96.l3_size = 100663296;

    vcgemm_tile_dims_t t32 = vcgemm_compute_tiles_f64(&cache_32);
    vcgemm_tile_dims_t t96 = vcgemm_compute_tiles_f64(&cache_96);

    float ratio = (float)t96.NC / t32.NC;
    char msg[128];
    if (ratio < 2.0f) {
        snprintf(msg, sizeof(msg), "FP64 NC ratio=%.1fx, expected >2×", ratio);
        FAIL(msg); return;
    }

    printf("[32MB→NC=%d  96MB→NC=%d  ratio=%.1fx] ", t32.NC, t96.NC, ratio);
    PASS();
}

/* ═══════════════════════════════════════════════════
 * Test 8: K not multiple of 4 (remainder path)
 * ═══════════════════════════════════════════════════ */

static void test_k_remainder(void) {
    TEST("sgemm kernel K=1,2,3,5,7,13 (remainder path)");

    const int MR = 6, NR = 16;
    int K_vals[] = { 1, 2, 3, 5, 7, 13 };
    int nk = sizeof(K_vals) / sizeof(K_vals[0]);
    char msg[128];

    for (int ki = 0; ki < nk; ki++) {
        int K = K_vals[ki];
        float *A = (float*)alloc64(MR * K * sizeof(float));
        float *B = (float*)alloc64(NR * K * sizeof(float));
        float *C_ukr = (float*)calloc(MR * NR, sizeof(float));
        float *C_ref = (float*)calloc(MR * NR, sizeof(float));

        fill_rand_f(A, MR * K, 42 + ki);
        fill_rand_f(B, NR * K, 84 + ki);

        vcgemm_ukr_sgemm_6x16(A, B, C_ukr, K, NR, 1.0f, 0.0f);
        ref_gemm_f(A, B, C_ref, MR, NR, K, NR, 1.0f, 0.0f);

        float max_err = 0.0f;
        for (int i = 0; i < MR * NR; i++) {
            float err = fabsf(C_ukr[i] - C_ref[i]);
            float scale = fmaxf(fabsf(C_ref[i]), 1e-7f);
            if (err / scale > max_err) max_err = err / scale;
        }

        if (max_err > 5e-5f) {
            snprintf(msg, sizeof(msg), "K=%d max_err=%.2e", K, max_err);
            free(A); free(B); free(C_ukr); free(C_ref);
            FAIL(msg); return;
        }
        free(A); free(B); free(C_ukr); free(C_ref);
    }
    PASS();
}

/* ═══════════════════════════════════════════════════
 * Test 9: AVX2 kernel faster than edge kernel
 * ═══════════════════════════════════════════════════ */

static void test_avx2_faster_than_edge(void) {
    TEST("AVX2 6x16 kernel faster than scalar edge kernel");

    const int MR = 6, NR = 16, K = 512;
    int iters = 100;

    float *A = (float*)alloc64(MR * K * sizeof(float));
    float *B = (float*)alloc64(NR * K * sizeof(float));
    float *C = (float*)alloc64(MR * NR * sizeof(float));

    fill_rand_f(A, MR * K, 42);
    fill_rand_f(B, NR * K, 84);

    /* Warm up both */
    for (int w = 0; w < 5; w++) {
        vcgemm_ukr_sgemm_6x16(A, B, C, K, NR, 1.0f, 0.0f);
        vcgemm_ukr_sgemm_edge(A, B, C, K, NR, 1.0f, 0.0f, MR, NR);
    }

    /* Time AVX2 */
    double t0 = get_time_ns();
    for (int i = 0; i < iters; i++)
        vcgemm_ukr_sgemm_6x16(A, B, C, K, NR, 1.0f, 0.0f);
    double avx_ns = (get_time_ns() - t0) / iters;

    /* Time scalar edge */
    t0 = get_time_ns();
    for (int i = 0; i < iters; i++)
        vcgemm_ukr_sgemm_edge(A, B, C, K, NR, 1.0f, 0.0f, MR, NR);
    double edge_ns = (get_time_ns() - t0) / iters;

    char msg[128];
    float speedup = (float)(edge_ns / avx_ns);
    if (speedup < 2.0f) {
        snprintf(msg, sizeof(msg),
            "AVX2=%.0fns edge=%.0fns speedup=%.1fx (expected >2×)",
            avx_ns, edge_ns, speedup);
        FAIL(msg);
    } else {
        printf("[AVX2=%.0fns edge=%.0fns speedup=%.1fx] ",
               avx_ns, edge_ns, speedup);
        PASS();
    }

    free(A); free(B); free(C);
}

/* ═══════════════════════════════════════════════════
 * Main
 * ═══════════════════════════════════════════════════ */

int main(void) {
    printf("\n");
    printf("╔══════════════════════════════════════════════════════════════════╗\n");
    printf("║  vcgemm Sprint 2 Unit Tests                                    ║\n");
    printf("╚══════════════════════════════════════════════════════════════════╝\n\n");

    printf("── Edge Micro-Kernel Tests ─────────────────────────────────\n");
    test_edge_sgemm();
    test_edge_dgemm();
    test_edge_alpha_beta();

    printf("\n── Tile Calculation Validation ─────────────────────────────\n");
    test_tiles_5700x3d();
    test_vcache_advantage();
    test_vcache_advantage_fp64();
    test_tiny_l3();

    printf("\n── Kernel Robustness Tests ─────────────────────────────────\n");
    test_k_remainder();
    test_avx2_faster_than_edge();

    printf("\n════════════════════════════════════════════════════════════\n");
    printf("  Results: %d passed, %d failed, %d total\n",
           tests_passed, tests_failed, tests_run);
    printf("════════════════════════════════════════════════════════════\n\n");

    return tests_failed > 0 ? 1 : 0;
}
