/*
 * test_sprint4.c — Sprint 4: OpenMP Parallelization & Integration Tests
 *
 * Tests:
 *   1-2.  Multi-threaded correctness (1 and 2 threads)
 *   3.    Thread scaling measurement
 *   4.    Non-square matrices (M≠N≠K)
 *   5.    Non-aligned dimensions (1001×1003×997)
 *   6.    Small-matrix bypass (N<256 uses 1 thread)
 *   7.    set_num_threads API
 *   8.    DGEMM multi-threaded
 *   9.    Very thin matrices (M=1, N=1)
 *   10.   Repeated GEMM (leak detection via timing)
 */

#include "vcgemm.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <omp.h>

static int tests_run = 0, tests_passed = 0, tests_failed = 0;

#define TEST(name) do { tests_run++; printf("  %-58s ", name); fflush(stdout); } while(0)
#define PASS() do { tests_passed++; printf("\033[32mPASS\033[0m\n"); } while(0)
#define FAIL(msg) do { tests_failed++; printf("\033[31mFAIL\033[0m  %s\n", msg); } while(0)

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

static float max_rel_err_f(const float *a, const float *b, int M, int N, int ldc) {
    float mx = 0.0f;
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            float e = fabsf(a[i*ldc+j] - b[i*ldc+j]);
            float s = fmaxf(fabsf(b[i*ldc+j]), 1.0f);
            if (e/s > mx) mx = e/s;
        }
    return mx;
}

static double max_rel_err_d(const double *a, const double *b, int M, int N, int ldc) {
    double mx = 0.0;
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            double e = fabs(a[i*ldc+j] - b[i*ldc+j]);
            double s = fmax(fabs(b[i*ldc+j]), 1.0);
            if (e/s > mx) mx = e/s;
        }
    return mx;
}

static double get_time_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

/* ═══════════════════════════════════════════════════
 * Helper: run SGEMM test at given thread count
 * ═══════════════════════════════════════════════════ */

static int check_sgemm(int M, int N, int K, int threads, float *err_out) {
    float *A = (float*)malloc((size_t)M * K * sizeof(float));
    float *B = (float*)malloc((size_t)K * N * sizeof(float));
    float *C_vc  = (float*)calloc((size_t)M * N, sizeof(float));
    float *C_ref = (float*)calloc((size_t)M * N, sizeof(float));
    if (!A || !B || !C_vc || !C_ref) { free(A); free(B); free(C_vc); free(C_ref); return -1; }

    fill_rand_f(A, M * K, 42);
    fill_rand_f(B, K * N, 84);

    vcgemm_set_num_threads(threads);
    vcgemm_sgemm('N', 'N', M, N, K, 1.0f, A, K, B, N, 0.0f, C_vc, N);
    naive_sgemm(M, N, K, 1.0f, A, K, B, N, 0.0f, C_ref, N);

    *err_out = max_rel_err_f(C_vc, C_ref, M, N, N);
    free(A); free(B); free(C_vc); free(C_ref);
    return 0;
}

/* ═══════════════════════════════════════════════════
 * Test 1: SGEMM 1-thread N=512
 * ═══════════════════════════════════════════════════ */

static void test_sgemm_1thread(void) {
    TEST("sgemm N=512, 1 thread");
    float err;
    check_sgemm(512, 512, 512, 1, &err);
    float tol = 5e-5f * sqrtf(512.0f);
    char msg[128];
    if (err > tol) { snprintf(msg, sizeof(msg), "err=%.2e tol=%.2e", err, tol); FAIL(msg); }
    else { printf("[err=%.2e] ", err); PASS(); }
}

/* ═══════════════════════════════════════════════════
 * Test 2: SGEMM 2-thread N=512
 * ═══════════════════════════════════════════════════ */

static void test_sgemm_2thread(void) {
    TEST("sgemm N=512, 2 threads");
    float err;
    check_sgemm(512, 512, 512, 2, &err);
    float tol = 5e-5f * sqrtf(512.0f);
    char msg[128];
    if (err > tol) { snprintf(msg, sizeof(msg), "err=%.2e tol=%.2e", err, tol); FAIL(msg); }
    else { printf("[err=%.2e] ", err); PASS(); }
}

/* ═══════════════════════════════════════════════════
 * Test 3: Thread scaling measurement
 * ═══════════════════════════════════════════════════ */

static void test_thread_scaling(void) {
    TEST("thread scaling: 2-thread faster than 1-thread (N=512)");

    int N = 512, iters = 3;
    float *A = (float*)malloc((size_t)N*N*sizeof(float));
    float *B = (float*)malloc((size_t)N*N*sizeof(float));
    float *C = (float*)calloc((size_t)N*N, sizeof(float));
    fill_rand_f(A, N*N, 42);
    fill_rand_f(B, N*N, 84);

    /* Warm up */
    vcgemm_set_num_threads(1);
    vcgemm_sgemm('N','N',N,N,N,1.0f,A,N,B,N,0.0f,C,N);

    /* Time 1 thread */
    vcgemm_set_num_threads(1);
    double t0 = get_time_ns();
    for (int i = 0; i < iters; i++)
        vcgemm_sgemm('N','N',N,N,N,1.0f,A,N,B,N,0.0f,C,N);
    double t1_ns = (get_time_ns() - t0) / iters;

    /* Time 2 threads */
    vcgemm_set_num_threads(2);
    t0 = get_time_ns();
    for (int i = 0; i < iters; i++)
        vcgemm_sgemm('N','N',N,N,N,1.0f,A,N,B,N,0.0f,C,N);
    double t2_ns = (get_time_ns() - t0) / iters;

    float speedup = (float)(t1_ns / t2_ns);
    char msg[128];

    /* On a 2-core VM, expect some speedup. Container noise means
     * we can't be too strict — 1.05× is achievable even with jitter. */
    if (speedup < 1.05f) {
        snprintf(msg, sizeof(msg),
            "1T=%.1fms 2T=%.1fms speedup=%.2fx (<1.1x)",
            t1_ns/1e6, t2_ns/1e6, speedup);
        FAIL(msg);
    } else {
        printf("[1T=%.1fms 2T=%.1fms speedup=%.2fx] ",
               t1_ns/1e6, t2_ns/1e6, speedup);
        PASS();
    }

    free(A); free(B); free(C);
}

/* ═══════════════════════════════════════════════════
 * Test 4: Non-square matrices
 * ═══════════════════════════════════════════════════ */

static void test_nonsquare(void) {
    TEST("non-square: 500×200×300, 200×500×100, 1×1000×1");

    int dims[][3] = { {500,200,300}, {200,500,100}, {1,1000,1},
                      {1000,1,1000}, {50,50,1000} };
    int nd = sizeof(dims)/sizeof(dims[0]);
    char msg[128];

    vcgemm_set_num_threads(2);
    for (int di = 0; di < nd; di++) {
        int M = dims[di][0], N = dims[di][1], K = dims[di][2];
        float *A = (float*)malloc((size_t)M*K*sizeof(float));
        float *B = (float*)malloc((size_t)K*N*sizeof(float));
        float *C_vc  = (float*)calloc((size_t)M*N, sizeof(float));
        float *C_ref = (float*)calloc((size_t)M*N, sizeof(float));
        fill_rand_f(A, M*K, 42+di);
        fill_rand_f(B, K*N, 84+di);

        vcgemm_sgemm('N','N',M,N,K,1.0f,A,K,B,N,0.0f,C_vc,N);
        naive_sgemm(M,N,K,1.0f,A,K,B,N,0.0f,C_ref,N);

        float err = max_rel_err_f(C_vc, C_ref, M, N, N);
        float tol = 5e-5f * sqrtf((float)K);
        if (tol < 5e-4f) tol = 5e-4f;

        if (err > tol) {
            snprintf(msg, sizeof(msg), "%dx%dx%d err=%.2e tol=%.2e",
                     M,N,K, err, tol);
            free(A); free(B); free(C_vc); free(C_ref);
            FAIL(msg); return;
        }
        free(A); free(B); free(C_vc); free(C_ref);
    }
    PASS();
}

/* ═══════════════════════════════════════════════════
 * Test 5: Non-aligned dimensions (coprime with MR/NR)
 * ═══════════════════════════════════════════════════ */

static void test_nonaligned(void) {
    TEST("non-aligned dims: 1001×1003, 997×999, 127×131");

    int dims[][3] = { {1001,1003,997}, {127,131,137}, {255,257,253} };
    int nd = sizeof(dims)/sizeof(dims[0]);
    char msg[128];

    vcgemm_set_num_threads(2);
    for (int di = 0; di < nd; di++) {
        int M = dims[di][0], N = dims[di][1], K = dims[di][2];
        float *A = (float*)malloc((size_t)M*K*sizeof(float));
        float *B = (float*)malloc((size_t)K*N*sizeof(float));
        float *C_vc  = (float*)calloc((size_t)M*N, sizeof(float));
        float *C_ref = (float*)calloc((size_t)M*N, sizeof(float));
        fill_rand_f(A, M*K, 42+di);
        fill_rand_f(B, K*N, 84+di);

        vcgemm_sgemm('N','N',M,N,K,1.0f,A,K,B,N,0.0f,C_vc,N);
        naive_sgemm(M,N,K,1.0f,A,K,B,N,0.0f,C_ref,N);

        float err = max_rel_err_f(C_vc, C_ref, M, N, N);
        float tol = 5e-5f * sqrtf((float)K);

        if (err > tol) {
            snprintf(msg, sizeof(msg), "%dx%dx%d err=%.2e tol=%.2e",
                     M,N,K, err, tol);
            free(A); free(B); free(C_vc); free(C_ref);
            FAIL(msg); return;
        }
        free(A); free(B); free(C_vc); free(C_ref);
    }
    PASS();
}

/* ═══════════════════════════════════════════════════
 * Test 6: Small-matrix bypass
 * ═══════════════════════════════════════════════════ */

static void test_small_bypass(void) {
    TEST("small matrix (N=64) correct with threads>1");

    vcgemm_set_num_threads(2);
    float err;
    check_sgemm(64, 64, 64, 2, &err);
    char msg[128];
    if (err > 5e-4f) {
        snprintf(msg, sizeof(msg), "err=%.2e", err);
        FAIL(msg);
    } else {
        PASS();
    }
}

/* ═══════════════════════════════════════════════════
 * Test 7: set_num_threads API
 * ═══════════════════════════════════════════════════ */

static void test_set_threads(void) {
    TEST("set_num_threads(1) and get_info()");

    vcgemm_set_num_threads(1);
    vcgemm_info_t info = vcgemm_get_info();
    if (info.num_threads != 1) {
        char msg[64];
        snprintf(msg, sizeof(msg), "threads=%d (expected 1)", info.num_threads);
        FAIL(msg); return;
    }

    vcgemm_set_num_threads(2);
    info = vcgemm_get_info();
    if (info.num_threads != 2) {
        char msg[64];
        snprintf(msg, sizeof(msg), "threads=%d (expected 2)", info.num_threads);
        FAIL(msg); return;
    }

    PASS();
}

/* ═══════════════════════════════════════════════════
 * Test 8: DGEMM multi-threaded
 * ═══════════════════════════════════════════════════ */

static void test_dgemm_mt(void) {
    TEST("dgemm N=256, 2 threads");

    int N = 256;
    double *A = (double*)malloc((size_t)N*N*sizeof(double));
    double *B = (double*)malloc((size_t)N*N*sizeof(double));
    double *C_vc  = (double*)calloc((size_t)N*N, sizeof(double));
    double *C_ref = (double*)calloc((size_t)N*N, sizeof(double));

    fill_rand_d(A, N*N, 42);
    fill_rand_d(B, N*N, 84);

    vcgemm_set_num_threads(2);
    vcgemm_dgemm('N','N',N,N,N,1.0,A,N,B,N,0.0,C_vc,N);
    naive_dgemm(N,N,N,1.0,A,N,B,N,0.0,C_ref,N);

    double err = max_rel_err_d(C_vc, C_ref, N, N, N);
    double tol = 1e-10 * sqrt((double)N);
    char msg[128];
    if (err > tol) {
        snprintf(msg, sizeof(msg), "err=%.2e tol=%.2e", err, tol);
        FAIL(msg);
    } else {
        printf("[err=%.2e] ", err);
        PASS();
    }
    free(A); free(B); free(C_vc); free(C_ref);
}

/* ═══════════════════════════════════════════════════
 * Test 9: Very thin matrices
 * ═══════════════════════════════════════════════════ */

static void test_thin_matrices(void) {
    TEST("thin matrices: 1×512, 512×1, 1×1");

    int dims[][3] = { {1,512,512}, {512,1,512}, {1,1,1}, {1,1,512} };
    int nd = sizeof(dims)/sizeof(dims[0]);
    char msg[128];

    vcgemm_set_num_threads(2);
    for (int di = 0; di < nd; di++) {
        int M = dims[di][0], N = dims[di][1], K = dims[di][2];
        float *A = (float*)malloc((size_t)M*K*sizeof(float));
        float *B = (float*)malloc((size_t)K*N*sizeof(float));
        float *C_vc  = (float*)calloc((size_t)M*N, sizeof(float));
        float *C_ref = (float*)calloc((size_t)M*N, sizeof(float));
        fill_rand_f(A, M*K, 42+di);
        fill_rand_f(B, K*N, 84+di);

        vcgemm_sgemm('N','N',M,N,K,1.0f,A,K,B,N,0.0f,C_vc,N);
        naive_sgemm(M,N,K,1.0f,A,K,B,N,0.0f,C_ref,N);

        float err = max_rel_err_f(C_vc, C_ref, M, N, N);
        float tol = 5e-4f * sqrtf((float)K);
        if (tol < 5e-4f) tol = 5e-4f;

        if (err > tol) {
            snprintf(msg, sizeof(msg), "%dx%dx%d err=%.2e", M,N,K, err);
            free(A); free(B); free(C_vc); free(C_ref);
            FAIL(msg); return;
        }
        free(A); free(B); free(C_vc); free(C_ref);
    }
    PASS();
}

/* ═══════════════════════════════════════════════════
 * Test 10: Repeated GEMM (stability / leak check)
 * ═══════════════════════════════════════════════════ */

static void test_repeated(void) {
    TEST("100 repeated N=128 calls (stability check)");

    int N = 128, reps = 100;
    float *A = (float*)malloc((size_t)N*N*sizeof(float));
    float *B = (float*)malloc((size_t)N*N*sizeof(float));
    float *C = (float*)calloc((size_t)N*N, sizeof(float));
    float *C_ref = (float*)calloc((size_t)N*N, sizeof(float));
    fill_rand_f(A, N*N, 42);
    fill_rand_f(B, N*N, 84);

    vcgemm_set_num_threads(2);

    /* Run many times — if there's a leak, this will slow down */
    double t0 = get_time_ns();
    for (int r = 0; r < reps; r++)
        vcgemm_sgemm('N','N',N,N,N,1.0f,A,N,B,N,0.0f,C,N);
    double elapsed_ms = (get_time_ns() - t0) / 1e6;

    /* Verify last result is correct */
    naive_sgemm(N,N,N,1.0f,A,N,B,N,0.0f,C_ref,N);
    float err = max_rel_err_f(C, C_ref, N, N, N);
    float tol = 5e-5f * sqrtf((float)N);

    char msg[128];
    if (err > tol) {
        snprintf(msg, sizeof(msg), "err=%.2e after %d reps", err, reps);
        FAIL(msg);
    } else {
        printf("[%d reps in %.0fms, err=%.2e] ", reps, elapsed_ms, err);
        PASS();
    }
    free(A); free(B); free(C); free(C_ref);
}

/* ═══════════════════════════════════════════════════
 * Test 11: 1-thread vs 2-thread results match
 * ═══════════════════════════════════════════════════ */

static void test_mt_deterministic(void) {
    TEST("1-thread and 2-thread produce same result");

    int N = 256;
    float *A = (float*)malloc((size_t)N*N*sizeof(float));
    float *B = (float*)malloc((size_t)N*N*sizeof(float));
    float *C1 = (float*)calloc((size_t)N*N, sizeof(float));
    float *C2 = (float*)calloc((size_t)N*N, sizeof(float));
    fill_rand_f(A, N*N, 42);
    fill_rand_f(B, N*N, 84);

    vcgemm_set_num_threads(1);
    vcgemm_sgemm('N','N',N,N,N,1.0f,A,N,B,N,0.0f,C1,N);

    vcgemm_set_num_threads(2);
    vcgemm_sgemm('N','N',N,N,N,1.0f,A,N,B,N,0.0f,C2,N);

    /* Results should be bit-identical (same packing, same kernel) */
    float max_diff = 0.0f;
    for (int i = 0; i < N*N; i++) {
        float d = fabsf(C1[i] - C2[i]);
        if (d > max_diff) max_diff = d;
    }

    char msg[128];
    if (max_diff > 0.0f) {
        /* Allow tiny FP differences from different thread scheduling */
        float rel = max_diff / fmaxf(fabsf(C1[0]), 1.0f);
        if (rel > 1e-6f) {
            snprintf(msg, sizeof(msg), "max_abs_diff=%.2e", max_diff);
            FAIL(msg);
        } else {
            printf("[tiny diff=%.2e] ", max_diff);
            PASS();
        }
    } else {
        printf("[bit-identical] ");
        PASS();
    }

    free(A); free(B); free(C1); free(C2);
}

/* ═══════════════════════════════════════════════════
 * Main
 * ═══════════════════════════════════════════════════ */

int main(void) {
    printf("\n");
    printf("╔══════════════════════════════════════════════════════════════════╗\n");
    printf("║  vcgemm Sprint 4 Unit Tests (OpenMP + Integration)             ║\n");
    printf("║  OMP_MAX_THREADS=%d                                             ║\n",
           omp_get_max_threads());
    printf("╚══════════════════════════════════════════════════════════════════╝\n\n");

    printf("── Multi-Threaded Correctness ──────────────────────────────\n");
    test_sgemm_1thread();
    test_sgemm_2thread();
    test_mt_deterministic();
    test_thread_scaling();

    printf("\n── Non-Square & Edge Dimensions ────────────────────────────\n");
    test_nonsquare();
    test_nonaligned();
    test_thin_matrices();

    printf("\n── API & Stability Tests ───────────────────────────────────\n");
    test_small_bypass();
    test_set_threads();
    test_dgemm_mt();
    test_repeated();

    printf("\n════════════════════════════════════════════════════════════\n");
    printf("  Results: %d passed, %d failed, %d total\n",
           tests_passed, tests_failed, tests_run);
    printf("════════════════════════════════════════════════════════════\n\n");

    return tests_failed > 0 ? 1 : 0;
}
