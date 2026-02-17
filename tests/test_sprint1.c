/*
 * test_sprint1.c — Sprint 1 Unit Tests
 *
 * Tests:
 *   1. SGEMM micro-kernel correctness (6×16 tile vs scalar reference)
 *   2. DGEMM micro-kernel correctness (6×8 tile vs scalar reference)
 *   3. Micro-kernel alpha/beta scaling
 *   4. Cache detection sanity
 *   5. Tile calculation constraints
 *   6. Memory allocation & alignment
 *   7. Thread-local buffer pool
 *
 * Compile: make test
 * Run:     ./test_sprint1
 */

#include "vcgemm.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

/* ═══════════════════════════════════════════════════
 * Test Framework (minimal)
 * ═══════════════════════════════════════════════════ */

static int tests_run = 0;
static int tests_passed = 0;
static int tests_failed = 0;

#define TEST(name) do { \
    tests_run++; \
    printf("  %-52s ", name); \
    fflush(stdout); \
} while(0)

#define PASS() do { \
    tests_passed++; \
    printf("\033[32mPASS\033[0m\n"); \
} while(0)

#define FAIL(msg) do { \
    tests_failed++; \
    printf("\033[31mFAIL\033[0m  %s\n", msg); \
} while(0)

#define ASSERT(cond, msg) do { \
    if (!(cond)) { FAIL(msg); return; } \
} while(0)

/* ═══════════════════════════════════════════════════
 * Scalar Reference GEMM (for correctness comparison)
 * ═══════════════════════════════════════════════════ */

static void ref_sgemm(const float *A, const float *B, float *C,
                       int M, int N, int K, int ldc,
                       float alpha, float beta) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += A[k * M + i] * B[k * N + j];
                /* A is packed MR-contiguous: A[k*MR + i] */
                /* B is packed NR-contiguous: B[k*NR + j] */
            }
            C[i * ldc + j] = alpha * sum + beta * C[i * ldc + j];
        }
    }
}

static void ref_dgemm(const double *A, const double *B, double *C,
                       int M, int N, int K, int ldc,
                       double alpha, double beta) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            double sum = 0.0;
            for (int k = 0; k < K; k++) {
                sum += A[k * M + i] * B[k * N + j];
            }
            C[i * ldc + j] = alpha * sum + beta * C[i * ldc + j];
        }
    }
}

/* Aligned allocation helper for tests */
static void* aligned_alloc_64(size_t size) {
    void *p = NULL;
    if (posix_memalign(&p, 64, size) != 0) return NULL;
    return p;
}

/* Fill with reproducible pseudo-random floats in [-1, 1] */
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

/* ═══════════════════════════════════════════════════
 * Test 1: SGEMM Micro-Kernel Correctness (beta=0)
 * ═══════════════════════════════════════════════════ */

static void test_sgemm_kernel_basic(void) {
    TEST("sgemm_6x16 kernel correctness (beta=0)");

    const int MR = 6, NR = 16;
    int K_vals[] = { 1, 4, 7, 16, 64, 128, 512 };
    int num_k = sizeof(K_vals) / sizeof(K_vals[0]);
    char msg[128];

    for (int ki = 0; ki < num_k; ki++) {
        int K = K_vals[ki];
        float *A = (float*)aligned_alloc_64(MR * K * sizeof(float));
        float *B = (float*)aligned_alloc_64(NR * K * sizeof(float));
        float *C_ukr = (float*)aligned_alloc_64(MR * NR * sizeof(float));
        float *C_ref = (float*)aligned_alloc_64(MR * NR * sizeof(float));

        fill_rand_f(A, MR * K, 42 + ki);
        fill_rand_f(B, NR * K, 84 + ki);
        memset(C_ukr, 0, MR * NR * sizeof(float));
        memset(C_ref, 0, MR * NR * sizeof(float));

        /* Run micro-kernel */
        vcgemm_ukr_sgemm_6x16(A, B, C_ukr, K, NR, 1.0f, 0.0f);

        /* Run scalar reference */
        ref_sgemm(A, B, C_ref, MR, NR, K, NR, 1.0f, 0.0f);

        /* Compare */
        float max_err = 0.0f;
        for (int i = 0; i < MR * NR; i++) {
            float err = fabsf(C_ukr[i] - C_ref[i]);
            float scale = fmaxf(fabsf(C_ref[i]), 1e-7f);
            float rel = err / scale;
            if (rel > max_err) max_err = rel;
        }

        /* FMA accumulates with single rounding vs scalar mul+add,
         * so expect ~1-2 ULP difference. 5e-5 is conservative. */
        if (max_err > 5e-5f) {
            snprintf(msg, sizeof(msg),
                "K=%d max_rel_err=%.2e (>5e-5)", K, max_err);
            free(A); free(B); free(C_ukr); free(C_ref);
            FAIL(msg);
            return;
        }

        free(A); free(B); free(C_ukr); free(C_ref);
    }
    PASS();
}

/* ═══════════════════════════════════════════════════
 * Test 2: SGEMM Micro-Kernel with Alpha/Beta
 * ═══════════════════════════════════════════════════ */

static void test_sgemm_kernel_alpha_beta(void) {
    TEST("sgemm_6x16 kernel alpha=2.0, beta=0.5");

    const int MR = 6, NR = 16, K = 128;
    float alpha = 2.0f, beta = 0.5f;

    float *A = (float*)aligned_alloc_64(MR * K * sizeof(float));
    float *B = (float*)aligned_alloc_64(NR * K * sizeof(float));
    float *C_ukr = (float*)aligned_alloc_64(MR * NR * sizeof(float));
    float *C_ref = (float*)aligned_alloc_64(MR * NR * sizeof(float));

    fill_rand_f(A, MR * K, 100);
    fill_rand_f(B, NR * K, 200);
    fill_rand_f(C_ukr, MR * NR, 300);
    memcpy(C_ref, C_ukr, MR * NR * sizeof(float));

    vcgemm_ukr_sgemm_6x16(A, B, C_ukr, K, NR, alpha, beta);
    ref_sgemm(A, B, C_ref, MR, NR, K, NR, alpha, beta);

    float max_err = 0.0f;
    for (int i = 0; i < MR * NR; i++) {
        float err = fabsf(C_ukr[i] - C_ref[i]);
        float scale = fmaxf(fabsf(C_ref[i]), 1e-7f);
        if (err / scale > max_err) max_err = err / scale;
    }

    char msg[128];
    if (max_err > 5e-5f) {
        snprintf(msg, sizeof(msg), "max_rel_err=%.2e (>5e-5)", max_err);
        FAIL(msg);
    } else {
        PASS();
    }

    free(A); free(B); free(C_ukr); free(C_ref);
}

/* ═══════════════════════════════════════════════════
 * Test 3: DGEMM Micro-Kernel Correctness
 * ═══════════════════════════════════════════════════ */

static void test_dgemm_kernel_basic(void) {
    TEST("dgemm_6x8 kernel correctness");

    const int MR = 6, NR = 8;
    int K_vals[] = { 1, 4, 7, 64, 256 };
    int num_k = sizeof(K_vals) / sizeof(K_vals[0]);
    char msg[128];

    for (int ki = 0; ki < num_k; ki++) {
        int K = K_vals[ki];
        double *A = (double*)aligned_alloc_64(MR * K * sizeof(double));
        double *B = (double*)aligned_alloc_64(NR * K * sizeof(double));
        double *C_ukr = (double*)aligned_alloc_64(MR * NR * sizeof(double));
        double *C_ref = (double*)aligned_alloc_64(MR * NR * sizeof(double));

        fill_rand_d(A, MR * K, 42 + ki);
        fill_rand_d(B, NR * K, 84 + ki);
        memset(C_ukr, 0, MR * NR * sizeof(double));
        memset(C_ref, 0, MR * NR * sizeof(double));

        vcgemm_ukr_dgemm_6x8(A, B, C_ukr, K, NR, 1.0, 0.0);
        ref_dgemm(A, B, C_ref, MR, NR, K, NR, 1.0, 0.0);

        double max_err = 0.0;
        for (int i = 0; i < MR * NR; i++) {
            double err = fabs(C_ukr[i] - C_ref[i]);
            double scale = fmax(fabs(C_ref[i]), 1e-15);
            double rel = err / scale;
            if (rel > max_err) max_err = rel;
        }

        if (max_err > 1e-10) {
            snprintf(msg, sizeof(msg),
                "K=%d max_rel_err=%.2e (>1e-10)", K, max_err);
            free(A); free(B); free(C_ukr); free(C_ref);
            FAIL(msg);
            return;
        }

        free(A); free(B); free(C_ukr); free(C_ref);
    }
    PASS();
}

/* ═══════════════════════════════════════════════════
 * Test 4: Cache Detection Sanity
 * ═══════════════════════════════════════════════════ */

static void test_cache_detection(void) {
    TEST("cache detection returns sane values");

    vcgemm_cache_info_t cache = vcgemm_detect_cache();
    char msg[128];

    /* L1d should be 16KB-128KB */
    if (cache.l1d_size < 16384 || cache.l1d_size > 131072) {
        snprintf(msg, sizeof(msg), "L1d=%zu (expected 16KB-128KB)",
                 cache.l1d_size);
        FAIL(msg); return;
    }

    /* L2 should be 128KB-2MB */
    if (cache.l2_size < 131072 || cache.l2_size > 2097152) {
        snprintf(msg, sizeof(msg), "L2=%zu (expected 128KB-2MB)",
                 cache.l2_size);
        FAIL(msg); return;
    }

    /* L3 should be > 0 */
    if (cache.l3_size == 0) {
        FAIL("L3=0 (expected >0)"); return;
    }

    /* Cores should be 1-128 */
    if (cache.num_cores < 1 || cache.num_cores > 128) {
        snprintf(msg, sizeof(msg), "cores=%d (expected 1-128)",
                 cache.num_cores);
        FAIL(msg); return;
    }

    printf("[L1d=%zuK L2=%zuK L3=%zuM cores=%d] ",
           cache.l1d_size/1024, cache.l2_size/1024,
           cache.l3_size/(1024*1024), cache.num_cores);
    PASS();
}

/* ═══════════════════════════════════════════════════
 * Test 5: Tile Calculation Constraints
 * ═══════════════════════════════════════════════════ */

static void test_tile_constraints_f32(void) {
    TEST("FP32 tile dims satisfy cache constraints");

    vcgemm_cache_info_t cache = vcgemm_detect_cache();
    vcgemm_tile_dims_t t = vcgemm_compute_tiles_f32(&cache);
    char msg[256];

    /* MC must be multiple of MR */
    if (t.MC % t.MR != 0) {
        snprintf(msg, sizeof(msg), "MC=%d not multiple of MR=%d",
                 t.MC, t.MR);
        FAIL(msg); return;
    }

    /* NC must be multiple of NR */
    if (t.NC % t.NR != 0) {
        snprintf(msg, sizeof(msg), "NC=%d not multiple of NR=%d",
                 t.NC, t.NR);
        FAIL(msg); return;
    }

    /* KC must be multiple of 8 */
    if (t.KC % 8 != 0) {
        snprintf(msg, sizeof(msg), "KC=%d not multiple of 8", t.KC);
        FAIL(msg); return;
    }

    /* packed_A (per thread) must fit in L2 */
    size_t pack_a = (size_t)t.MC * t.KC * 4;
    if (pack_a > cache.l2_size) {
        snprintf(msg, sizeof(msg), "packed_A=%zu > L2=%zu",
                 pack_a, cache.l2_size);
        FAIL(msg); return;
    }

    /* packed_B must fit in L3 (with room for all packed_A) */
    size_t pack_b = (size_t)t.KC * t.NC * 4;
    size_t total_a = (size_t)cache.num_cores * pack_a;
    if (pack_b + total_a > cache.l3_size + 1024*1024) {
        snprintf(msg, sizeof(msg),
            "packed_B(%zu)+all_A(%zu)=%zu > L3=%zu",
            pack_b, total_a, pack_b + total_a, cache.l3_size);
        FAIL(msg); return;
    }

    printf("[MC=%d KC=%d NC=%d MR=%d NR=%d packA=%zuK packB=%zuK] ",
           t.MC, t.KC, t.NC, t.MR, t.NR,
           pack_a/1024, pack_b/1024);
    PASS();
}

static void test_tile_constraints_f64(void) {
    TEST("FP64 tile dims satisfy cache constraints");

    vcgemm_cache_info_t cache = vcgemm_detect_cache();
    vcgemm_tile_dims_t t = vcgemm_compute_tiles_f64(&cache);
    char msg[256];

    if (t.MC % t.MR != 0) { FAIL("MC%MR!=0"); return; }
    if (t.NC % t.NR != 0) { FAIL("NC%NR!=0"); return; }
    if (t.KC % 8 != 0)    { FAIL("KC%8!=0");  return; }

    size_t pack_a = (size_t)t.MC * t.KC * 8;
    if (pack_a > cache.l2_size) { FAIL("packed_A > L2"); return; }

    printf("[MC=%d KC=%d NC=%d MR=%d NR=%d] ", t.MC, t.KC, t.NC, t.MR, t.NR);
    PASS();
}

/* ═══════════════════════════════════════════════════
 * Test 6: Env Var Override
 * ═══════════════════════════════════════════════════ */

static void test_env_override(void) {
    TEST("cache env var override (VCGEMM_L3_SIZE)");

    /* Set L3 to 32MB to simulate non-V-Cache CPU */
    setenv("VCGEMM_L3_SIZE", "33554432", 1);  /* 32 MB */
    vcgemm_cache_info_t cache = vcgemm_detect_cache();
    unsetenv("VCGEMM_L3_SIZE");

    if (cache.l3_size != 33554432) {
        char msg[128];
        snprintf(msg, sizeof(msg), "L3=%zu (expected 33554432)",
                 cache.l3_size);
        FAIL(msg); return;
    }

    /* With 32MB L3, NC should be much smaller than with 96MB */
    vcgemm_tile_dims_t t32 = vcgemm_compute_tiles_f32(&cache);

    cache.l3_size = 100663296;  /* 96 MB */
    vcgemm_tile_dims_t t96 = vcgemm_compute_tiles_f32(&cache);

    if (t96.NC <= t32.NC) {
        char msg[128];
        snprintf(msg, sizeof(msg),
            "96MB NC=%d should be > 32MB NC=%d", t96.NC, t32.NC);
        FAIL(msg); return;
    }

    printf("[32MB→NC=%d  96MB→NC=%d  ratio=%.1fx] ",
           t32.NC, t96.NC, (float)t96.NC / t32.NC);
    PASS();
}

/* ═══════════════════════════════════════════════════
 * Test 7: Memory Allocation Alignment
 * ═══════════════════════════════════════════════════ */

static void test_alloc_alignment(void) {
    TEST("vcgemm_alloc returns 64-byte aligned pointers");

    size_t sizes[] = { 64, 1024, 65536, 1048576 };
    int nsizes = sizeof(sizes) / sizeof(sizes[0]);

    for (int i = 0; i < nsizes; i++) {
        void *p = vcgemm_alloc(sizes[i], 64, 0);
        if (!p) { FAIL("allocation returned NULL"); return; }

        if ((uintptr_t)p % 64 != 0) {
            char msg[128];
            snprintf(msg, sizeof(msg),
                "ptr %p not 64-byte aligned (size=%zu)",
                p, sizes[i]);
            vcgemm_free(p, sizes[i], 0);
            FAIL(msg); return;
        }

        /* Verify we can write to the buffer */
        memset(p, 0xAA, sizes[i]);

        vcgemm_free(p, sizes[i], 0);
    }
    PASS();
}

/* ═══════════════════════════════════════════════════
 * Test 8: Buffer Pool Reuse
 * ═══════════════════════════════════════════════════ */

static void test_buffer_pool(void) {
    TEST("thread-local buffer pool reuses memory");

    void *p1 = vcgemm_get_pack_a_buf(1024, 0);
    if (!p1) { FAIL("first alloc failed"); return; }

    void *p2 = vcgemm_get_pack_a_buf(512, 0);  /* smaller → reuse */
    if (p2 != p1) {
        FAIL("smaller request should reuse buffer");
        return;
    }

    void *p3 = vcgemm_get_pack_a_buf(1024, 0);  /* same size → reuse */
    if (p3 != p1) {
        FAIL("same size should reuse buffer");
        return;
    }

    /* Larger request should reallocate */
    void *p4 = vcgemm_get_pack_a_buf(1024 * 1024, 0);
    if (!p4) { FAIL("larger alloc failed"); return; }
    /* p4 may or may not equal p1 (depends on allocator) */

    PASS();
}

/* ═══════════════════════════════════════════════════
 * Test 9: Zero-size and NULL edge cases
 * ═══════════════════════════════════════════════════ */

static void test_alloc_edge_cases(void) {
    TEST("allocation edge cases (zero size, free NULL)");

    void *p = vcgemm_alloc(0, 64, 0);
    if (p != NULL) {
        FAIL("zero size should return NULL");
        return;
    }

    /* Free NULL should not crash */
    vcgemm_free(NULL, 0, 0);
    vcgemm_free(NULL, 1024, 1);

    PASS();
}

/* ═══════════════════════════════════════════════════
 * Test 10: SGEMM kernel with K=0 edge case
 * ═══════════════════════════════════════════════════ */

static void test_sgemm_kernel_k_zero(void) {
    TEST("sgemm_6x16 kernel K=0 produces zeros");

    const int MR = 6, NR = 16;
    float *A = (float*)aligned_alloc_64(MR * 1 * sizeof(float));
    float *B = (float*)aligned_alloc_64(NR * 1 * sizeof(float));
    float *C = (float*)aligned_alloc_64(MR * NR * sizeof(float));

    /* Fill C with known pattern */
    for (int i = 0; i < MR * NR; i++) C[i] = 99.0f;

    /* K=0 with beta=0 should zero C */
    vcgemm_ukr_sgemm_6x16(A, B, C, 0, NR, 1.0f, 0.0f);

    for (int i = 0; i < MR * NR; i++) {
        if (C[i] != 0.0f) {
            FAIL("C not zeroed with K=0, beta=0");
            free(A); free(B); free(C);
            return;
        }
    }

    /* K=0 with beta=1 should preserve C */
    for (int i = 0; i < MR * NR; i++) C[i] = 42.0f;
    vcgemm_ukr_sgemm_6x16(A, B, C, 0, NR, 1.0f, 1.0f);

    for (int i = 0; i < MR * NR; i++) {
        if (fabsf(C[i] - 42.0f) > 1e-7f) {
            FAIL("C not preserved with K=0, beta=1");
            free(A); free(B); free(C);
            return;
        }
    }

    free(A); free(B); free(C);
    PASS();
}

/* ═══════════════════════════════════════════════════
 * Main
 * ═══════════════════════════════════════════════════ */

int main(void) {
    printf("\n");
    printf("╔══════════════════════════════════════════════════════════╗\n");
    printf("║  vcgemm Sprint 1 Unit Tests                            ║\n");
    printf("╚══════════════════════════════════════════════════════════╝\n\n");

    printf("── Micro-Kernel Tests ──────────────────────────────────\n");
    test_sgemm_kernel_basic();
    test_sgemm_kernel_alpha_beta();
    test_sgemm_kernel_k_zero();
    test_dgemm_kernel_basic();

    printf("\n── Cache & Tile Tests ──────────────────────────────────\n");
    test_cache_detection();
    test_tile_constraints_f32();
    test_tile_constraints_f64();
    test_env_override();

    printf("\n── Allocation Tests ───────────────────────────────────\n");
    test_alloc_alignment();
    test_buffer_pool();
    test_alloc_edge_cases();

    printf("\n════════════════════════════════════════════════════════\n");
    printf("  Results: %d passed, %d failed, %d total\n",
           tests_passed, tests_failed, tests_run);
    printf("════════════════════════════════════════════════════════\n\n");

    return tests_failed > 0 ? 1 : 0;
}
