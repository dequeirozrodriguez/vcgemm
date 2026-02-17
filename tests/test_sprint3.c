/*
 * test_sprint3.c — Sprint 3: GEMM Driver Correctness Tests
 *
 * Tests the full vcgemm_sgemm/dgemm pipeline:
 *   packing → 5-loop → micro-kernel dispatch → write-back
 *
 * Reference: naive triple-loop (scalar, no blocking).
 * Single-threaded (OMP_NUM_THREADS=1) to isolate driver logic.
 */

#include "vcgemm.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>

static int tests_run = 0, tests_passed = 0, tests_failed = 0;

#define TEST(name) do { tests_run++; printf("  %-56s ", name); fflush(stdout); } while(0)
#define PASS() do { tests_passed++; printf("\033[32mPASS\033[0m\n"); } while(0)
#define FAIL(msg) do { tests_failed++; printf("\033[31mFAIL\033[0m  %s\n", msg); } while(0)

/* ═══════════════════════════════════════════════════
 * Naive Reference GEMM (row-major, no blocking)
 * ═══════════════════════════════════════════════════ */

static void naive_sgemm(int M, int N, int K,
                          float alpha, const float *A, int lda,
                          const float *B, int ldb,
                          float beta, float *C, int ldc) {
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++)
                sum += A[i * lda + k] * B[k * ldb + j];
            C[i * ldc + j] = alpha * sum + beta * C[i * ldc + j];
        }
}

static void naive_dgemm(int M, int N, int K,
                          double alpha, const double *A, int lda,
                          const double *B, int ldb,
                          double beta, double *C, int ldc) {
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            double sum = 0.0;
            for (int k = 0; k < K; k++)
                sum += A[i * lda + k] * B[k * ldb + j];
            C[i * ldc + j] = alpha * sum + beta * C[i * ldc + j];
        }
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

static float max_rel_err_f(const float *a, const float *b,
                            int M, int N, int ldc) {
    float max_err = 0.0f;
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            float ref = b[i * ldc + j];
            float err = fabsf(a[i * ldc + j] - ref);
            float scale = fmaxf(fabsf(ref), 1.0f);
            float rel = err / scale;
            if (rel > max_err) max_err = rel;
        }
    return max_err;
}

static double max_rel_err_d(const double *a, const double *b,
                             int M, int N, int ldc) {
    double max_err = 0.0;
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            double ref = b[i * ldc + j];
            double err = fabs(a[i * ldc + j] - ref);
            double scale = fmax(fabs(ref), 1.0);
            double rel = err / scale;
            if (rel > max_err) max_err = rel;
        }
    return max_err;
}

/* ═══════════════════════════════════════════════════
 * Test 1: SGEMM Square Matrices
 * ═══════════════════════════════════════════════════ */

static void test_sgemm_square(void) {
    TEST("sgemm square N=16,64,128,256");

    int sizes[] = { 16, 64, 128, 256 };
    int nsizes = sizeof(sizes) / sizeof(sizes[0]);
    char msg[128];

    for (int si = 0; si < nsizes; si++) {
        int N = sizes[si];
        int M = N, K_dim = N;

        float *A = (float*)malloc(M * K_dim * sizeof(float));
        float *B = (float*)malloc(K_dim * N * sizeof(float));
        float *C_vc = (float*)calloc(M * N, sizeof(float));
        float *C_ref = (float*)calloc(M * N, sizeof(float));

        fill_rand_f(A, M * K_dim, 42 + si);
        fill_rand_f(B, K_dim * N, 84 + si);

        int err = vcgemm_sgemm('N', 'N', M, N, K_dim,
            1.0f, A, K_dim, B, N, 0.0f, C_vc, N);
        if (err != VCGEMM_SUCCESS) {
            snprintf(msg, sizeof(msg), "N=%d returned error %d", N, err);
            free(A); free(B); free(C_vc); free(C_ref);
            FAIL(msg); return;
        }

        naive_sgemm(M, N, K_dim, 1.0f, A, K_dim, B, N, 0.0f, C_ref, N);

        float merr = max_rel_err_f(C_vc, C_ref, M, N, N);
        /* Tolerance scales with K due to FP accumulation */
        float tol = 5e-5f * sqrtf((float)K_dim);
        if (merr > tol) {
            snprintf(msg, sizeof(msg),
                "N=%d max_rel_err=%.2e (tol=%.2e)", N, merr, tol);
            free(A); free(B); free(C_vc); free(C_ref);
            FAIL(msg); return;
        }

        free(A); free(B); free(C_vc); free(C_ref);
    }
    PASS();
}

/* ═══════════════════════════════════════════════════
 * Test 2: SGEMM with Alpha/Beta
 * ═══════════════════════════════════════════════════ */

static void test_sgemm_alpha_beta(void) {
    TEST("sgemm N=128 alpha=2.5, beta=0.3");

    int M = 128, N = 128, K_dim = 128;
    float alpha = 2.5f, beta = 0.3f;

    float *A = (float*)malloc(M * K_dim * sizeof(float));
    float *B = (float*)malloc(K_dim * N * sizeof(float));
    float *C_vc  = (float*)malloc(M * N * sizeof(float));
    float *C_ref = (float*)malloc(M * N * sizeof(float));

    fill_rand_f(A, M * K_dim, 100);
    fill_rand_f(B, K_dim * N, 200);
    fill_rand_f(C_vc, M * N, 300);
    memcpy(C_ref, C_vc, M * N * sizeof(float));

    vcgemm_sgemm('N', 'N', M, N, K_dim,
        alpha, A, K_dim, B, N, beta, C_vc, N);
    naive_sgemm(M, N, K_dim, alpha, A, K_dim, B, N, beta, C_ref, N);

    float merr = max_rel_err_f(C_vc, C_ref, M, N, N);
    char msg[128];
    float tol = 5e-5f * sqrtf((float)K_dim);
    if (merr > tol) {
        snprintf(msg, sizeof(msg), "max_rel_err=%.2e (tol=%.2e)", merr, tol);
        FAIL(msg);
    } else {
        PASS();
    }
    free(A); free(B); free(C_vc); free(C_ref);
}

/* ═══════════════════════════════════════════════════
 * Test 3: SGEMM Non-Square (M ≠ N ≠ K)
 * ═══════════════════════════════════════════════════ */

static void test_sgemm_nonsquare(void) {
    TEST("sgemm non-square: 100×200×150, 1×1×1, 7×13×5");

    int dims[][3] = { {100, 200, 150}, {1, 1, 1}, {7, 13, 5},
                      {33, 17, 41}, {256, 1, 256} };
    int nd = sizeof(dims) / sizeof(dims[0]);
    char msg[128];

    for (int di = 0; di < nd; di++) {
        int M = dims[di][0], N = dims[di][1], K_dim = dims[di][2];

        float *A = (float*)malloc(M * K_dim * sizeof(float));
        float *B = (float*)malloc(K_dim * N * sizeof(float));
        float *C_vc  = (float*)calloc(M * N, sizeof(float));
        float *C_ref = (float*)calloc(M * N, sizeof(float));

        fill_rand_f(A, M * K_dim, 42 + di);
        fill_rand_f(B, K_dim * N, 84 + di);

        vcgemm_sgemm('N', 'N', M, N, K_dim,
            1.0f, A, K_dim, B, N, 0.0f, C_vc, N);
        naive_sgemm(M, N, K_dim, 1.0f, A, K_dim, B, N, 0.0f, C_ref, N);

        float merr = max_rel_err_f(C_vc, C_ref, M, N, N);
        float tol = 5e-5f * sqrtf((float)K_dim);
        if (tol < 5e-4f) tol = 5e-4f;

        if (merr > tol) {
            snprintf(msg, sizeof(msg),
                "%dx%dx%d err=%.2e (tol=%.2e)",
                M, N, K_dim, merr, tol);
            free(A); free(B); free(C_vc); free(C_ref);
            FAIL(msg); return;
        }
        free(A); free(B); free(C_vc); free(C_ref);
    }
    PASS();
}

/* ═══════════════════════════════════════════════════
 * Test 4: DGEMM Correctness
 * ═══════════════════════════════════════════════════ */

static void test_dgemm(void) {
    TEST("dgemm N=64,128,200");

    int sizes[] = { 64, 128, 200 };
    int nsizes = sizeof(sizes) / sizeof(sizes[0]);
    char msg[128];

    for (int si = 0; si < nsizes; si++) {
        int N = sizes[si];

        double *A = (double*)malloc(N * N * sizeof(double));
        double *B = (double*)malloc(N * N * sizeof(double));
        double *C_vc  = (double*)calloc(N * N, sizeof(double));
        double *C_ref = (double*)calloc(N * N, sizeof(double));

        fill_rand_d(A, N * N, 42 + si);
        fill_rand_d(B, N * N, 84 + si);

        vcgemm_dgemm('N', 'N', N, N, N,
            1.0, A, N, B, N, 0.0, C_vc, N);
        naive_dgemm(N, N, N, 1.0, A, N, B, N, 0.0, C_ref, N);

        double merr = max_rel_err_d(C_vc, C_ref, N, N, N);
        double tol = 1e-10 * sqrt((double)N);
        if (merr > tol) {
            snprintf(msg, sizeof(msg),
                "N=%d err=%.2e (tol=%.2e)", N, merr, tol);
            free(A); free(B); free(C_vc); free(C_ref);
            FAIL(msg); return;
        }
        free(A); free(B); free(C_vc); free(C_ref);
    }
    PASS();
}

/* ═══════════════════════════════════════════════════
 * Test 5: Input Validation
 * ═══════════════════════════════════════════════════ */

static void test_validation(void) {
    TEST("input validation returns correct error codes");

    float A[4], B[4], C[4];
    char msg[128];
    int err;

    /* Invalid dimensions */
    err = vcgemm_sgemm('N', 'N', 0, 2, 2, 1, A, 2, B, 2, 0, C, 2);
    if (err != VCGEMM_ERR_DIM) {
        snprintf(msg, sizeof(msg), "M=0 expected ERR_DIM, got %d", err);
        FAIL(msg); return;
    }

    /* NULL pointer */
    err = vcgemm_sgemm('N', 'N', 2, 2, 2, 1, NULL, 2, B, 2, 0, C, 2);
    if (err != VCGEMM_ERR_NULL) {
        snprintf(msg, sizeof(msg), "A=NULL expected ERR_NULL, got %d", err);
        FAIL(msg); return;
    }

    /* Invalid trans */
    err = vcgemm_sgemm('X', 'N', 2, 2, 2, 1, A, 2, B, 2, 0, C, 2);
    if (err != VCGEMM_ERR_TRANS) {
        snprintf(msg, sizeof(msg), "trans='X' expected ERR_TRANS, got %d", err);
        FAIL(msg); return;
    }

    /* LDA too small */
    err = vcgemm_sgemm('N', 'N', 2, 2, 4, 1, A, 2, B, 2, 0, C, 2);
    if (err != VCGEMM_ERR_LDA) {
        snprintf(msg, sizeof(msg), "lda=2 K=4 expected ERR_LDA, got %d", err);
        FAIL(msg); return;
    }

    PASS();
}

/* ═══════════════════════════════════════════════════
 * Test 6: Alpha=0 Quick Exit
 * ═══════════════════════════════════════════════════ */

static void test_alpha_zero(void) {
    TEST("alpha=0 quick exit: C = beta*C");

    int N = 32;
    float *A = (float*)malloc(N * N * sizeof(float));
    float *B = (float*)malloc(N * N * sizeof(float));
    float *C = (float*)malloc(N * N * sizeof(float));

    fill_rand_f(A, N * N, 42);
    fill_rand_f(B, N * N, 84);

    /* alpha=0, beta=0 → C should be zeroed */
    for (int i = 0; i < N * N; i++) C[i] = 99.0f;
    vcgemm_sgemm('N', 'N', N, N, N, 0.0f, A, N, B, N, 0.0f, C, N);

    for (int i = 0; i < N * N; i++) {
        if (C[i] != 0.0f) {
            FAIL("alpha=0 beta=0 should zero C");
            free(A); free(B); free(C); return;
        }
    }

    /* alpha=0, beta=2.0 → C should be doubled */
    for (int i = 0; i < N * N; i++) C[i] = 3.0f;
    vcgemm_sgemm('N', 'N', N, N, N, 0.0f, A, N, B, N, 2.0f, C, N);

    for (int i = 0; i < N * N; i++) {
        if (fabsf(C[i] - 6.0f) > 1e-7f) {
            FAIL("alpha=0 beta=2 should double C");
            free(A); free(B); free(C); return;
        }
    }

    free(A); free(B); free(C);
    PASS();
}

/* ═══════════════════════════════════════════════════
 * Test 7: get_info sanity
 * ═══════════════════════════════════════════════════ */

static void test_get_info(void) {
    TEST("vcgemm_get_info() returns valid config");

    vcgemm_info_t info = vcgemm_get_info();
    char msg[128];

    if (info.cache.l1d_size == 0) { FAIL("L1d=0"); return; }
    if (info.tiles_fp32.MR != 6)  {
        snprintf(msg, sizeof(msg), "MR=%d (expected 6)", info.tiles_fp32.MR);
        FAIL(msg); return;
    }
    if (info.tiles_fp32.NR != 16) {
        snprintf(msg, sizeof(msg), "NR=%d (expected 16)", info.tiles_fp32.NR);
        FAIL(msg); return;
    }
    if (info.tiles_fp64.NR != 8) {
        snprintf(msg, sizeof(msg), "FP64 NR=%d (expected 8)", info.tiles_fp64.NR);
        FAIL(msg); return;
    }
    if (info.num_threads < 1) { FAIL("threads<1"); return; }
    if (!info.compiler_info || strlen(info.compiler_info) == 0) {
        FAIL("compiler_info empty"); return;
    }

    printf("[threads=%d huge=%d compiler=%s] ",
           info.num_threads, info.huge_pages, info.compiler_info);
    PASS();
}

/* ═══════════════════════════════════════════════════
 * Test 8: Larger matrix (stress packing + multi-panel)
 * ═══════════════════════════════════════════════════ */

static void test_sgemm_larger(void) {
    TEST("sgemm N=512 (multi-panel stress test)");

    int N = 512;
    float *A = (float*)malloc(N * N * sizeof(float));
    float *B = (float*)malloc(N * N * sizeof(float));
    float *C_vc  = (float*)calloc(N * N, sizeof(float));
    float *C_ref = (float*)calloc(N * N, sizeof(float));

    fill_rand_f(A, N * N, 42);
    fill_rand_f(B, N * N, 84);

    vcgemm_sgemm('N', 'N', N, N, N,
        1.0f, A, N, B, N, 0.0f, C_vc, N);
    naive_sgemm(N, N, N, 1.0f, A, N, B, N, 0.0f, C_ref, N);

    float merr = max_rel_err_f(C_vc, C_ref, N, N, N);
    float tol = 5e-5f * sqrtf((float)N);
    char msg[128];
    if (merr > tol) {
        snprintf(msg, sizeof(msg), "N=512 err=%.2e (tol=%.2e)", merr, tol);
        FAIL(msg);
    } else {
        printf("[err=%.2e] ", merr);
        PASS();
    }
    free(A); free(B); free(C_vc); free(C_ref);
}

/* ═══════════════════════════════════════════════════
 * Main
 * ═══════════════════════════════════════════════════ */

int main(void) {
    /* Force single-threaded for correctness isolation */
    omp_set_num_threads(1);

    printf("\n");
    printf("╔══════════════════════════════════════════════════════════════════╗\n");
    printf("║  vcgemm Sprint 3 Unit Tests (single-threaded)                  ║\n");
    printf("╚══════════════════════════════════════════════════════════════════╝\n\n");

    printf("── SGEMM Driver Tests ─────────────────────────────────────\n");
    test_sgemm_square();
    test_sgemm_alpha_beta();
    test_sgemm_nonsquare();
    test_sgemm_larger();

    printf("\n── DGEMM Driver Tests ─────────────────────────────────────\n");
    test_dgemm();

    printf("\n── Validation & Config Tests ───────────────────────────────\n");
    test_validation();
    test_alpha_zero();
    test_get_info();

    printf("\n════════════════════════════════════════════════════════════\n");
    printf("  Results: %d passed, %d failed, %d total\n",
           tests_passed, tests_failed, tests_run);
    printf("════════════════════════════════════════════════════════════\n\n");

    return tests_failed > 0 ? 1 : 0;
}
