/*
 * vcgemm_ops.c — AVX2 Vectorized Element-Wise Operations
 *
 * All ops process 8 floats / 4 doubles per cycle via AVX2,
 * with OpenMP parallelization for arrays > 64K elements.
 * Memory-bandwidth-bound ops benefit from V-Cache's reduced
 * L3 latency (~10 cycles vs ~40 cycles to DRAM).
 */

#include "vcgemm.h"
#include <immintrin.h>
#include <math.h>
#include <omp.h>

/* Threshold: use OpenMP for arrays larger than this */
#define OMP_THRESHOLD 65536

/* ═══════════════════════════════════════════════════
 * FP32 Operations
 * ═══════════════════════════════════════════════════ */

/* C = alpha*A + beta*B  (generalized add / axpby) */
void vcgemm_sadd(int n, float alpha, const float *A,
                 float beta, const float *B, float *C)
{
    const __m256 valpha = _mm256_set1_ps(alpha);
    const __m256 vbeta  = _mm256_set1_ps(beta);
    const int n8 = n & ~7;

    #pragma omp parallel for if(n > OMP_THRESHOLD) schedule(static)
    for (int i = 0; i < n8; i += 8) {
        __m256 a = _mm256_loadu_ps(A + i);
        __m256 b = _mm256_loadu_ps(B + i);
        __m256 c = _mm256_fmadd_ps(valpha, a, _mm256_mul_ps(vbeta, b));
        _mm256_storeu_ps(C + i, c);
    }
    for (int i = n8; i < n; i++) {
        C[i] = alpha * A[i] + beta * B[i];
    }
}

/* C = A - B */
void vcgemm_ssub(int n, const float *A, const float *B, float *C)
{
    const int n8 = n & ~7;

    #pragma omp parallel for if(n > OMP_THRESHOLD) schedule(static)
    for (int i = 0; i < n8; i += 8) {
        __m256 a = _mm256_loadu_ps(A + i);
        __m256 b = _mm256_loadu_ps(B + i);
        _mm256_storeu_ps(C + i, _mm256_sub_ps(a, b));
    }
    for (int i = n8; i < n; i++) {
        C[i] = A[i] - B[i];
    }
}

/* B = alpha * A */
void vcgemm_sscale(int n, float alpha, const float *A, float *B)
{
    const __m256 valpha = _mm256_set1_ps(alpha);
    const int n8 = n & ~7;

    #pragma omp parallel for if(n > OMP_THRESHOLD) schedule(static)
    for (int i = 0; i < n8; i += 8) {
        __m256 a = _mm256_loadu_ps(A + i);
        _mm256_storeu_ps(B + i, _mm256_mul_ps(valpha, a));
    }
    for (int i = n8; i < n; i++) {
        B[i] = alpha * A[i];
    }
}

/* C = A ⊙ B  (Hadamard / element-wise multiply) */
void vcgemm_shadamard(int n, const float *A, const float *B, float *C)
{
    const int n8 = n & ~7;

    #pragma omp parallel for if(n > OMP_THRESHOLD) schedule(static)
    for (int i = 0; i < n8; i += 8) {
        __m256 a = _mm256_loadu_ps(A + i);
        __m256 b = _mm256_loadu_ps(B + i);
        _mm256_storeu_ps(C + i, _mm256_mul_ps(a, b));
    }
    for (int i = n8; i < n; i++) {
        C[i] = A[i] * B[i];
    }
}

/* result = dot(A, B) = Σ A[i]*B[i] */
float vcgemm_sdot(int n, const float *A, const float *B)
{
    const int n8 = n & ~7;
    __m256 vsum0 = _mm256_setzero_ps();
    __m256 vsum1 = _mm256_setzero_ps();

    /* Dual accumulator to hide FMA latency */
    const int n16 = n & ~15;
    for (int i = 0; i < n16; i += 16) {
        vsum0 = _mm256_fmadd_ps(_mm256_loadu_ps(A + i),
                                 _mm256_loadu_ps(B + i), vsum0);
        vsum1 = _mm256_fmadd_ps(_mm256_loadu_ps(A + i + 8),
                                 _mm256_loadu_ps(B + i + 8), vsum1);
    }
    for (int i = n16; i < n8; i += 8) {
        vsum0 = _mm256_fmadd_ps(_mm256_loadu_ps(A + i),
                                 _mm256_loadu_ps(B + i), vsum0);
    }
    vsum0 = _mm256_add_ps(vsum0, vsum1);

    /* Horizontal sum */
    __m128 hi = _mm256_extractf128_ps(vsum0, 1);
    __m128 lo = _mm256_castps256_ps128(vsum0);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    __m128 s1 = _mm_add_ss(s2, _mm_movehdup_ps(s2));
    float total = _mm_cvtss_f32(s1);

    for (int i = n8; i < n; i++) {
        total += A[i] * B[i];
    }
    return total;
}

/* result = sum(A) */
float vcgemm_ssum(int n, const float *A)
{
    const int n8 = n & ~7;
    __m256 vsum0 = _mm256_setzero_ps();
    __m256 vsum1 = _mm256_setzero_ps();

    const int n16 = n & ~15;
    for (int i = 0; i < n16; i += 16) {
        vsum0 = _mm256_add_ps(vsum0, _mm256_loadu_ps(A + i));
        vsum1 = _mm256_add_ps(vsum1, _mm256_loadu_ps(A + i + 8));
    }
    for (int i = n16; i < n8; i += 8) {
        vsum0 = _mm256_add_ps(vsum0, _mm256_loadu_ps(A + i));
    }
    vsum0 = _mm256_add_ps(vsum0, vsum1);

    __m128 hi = _mm256_extractf128_ps(vsum0, 1);
    __m128 lo = _mm256_castps256_ps128(vsum0);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    __m128 s1 = _mm_add_ss(s2, _mm_movehdup_ps(s2));
    float total = _mm_cvtss_f32(s1);

    for (int i = n8; i < n; i++) {
        total += A[i];
    }
    return total;
}

/* result = max(A) */
float vcgemm_smax(int n, const float *A)
{
    if (n <= 0) return 0.0f;
    const int n8 = n & ~7;
    float result = A[0];

    if (n8 > 0) {
        __m256 vmax = _mm256_loadu_ps(A);  /* first 8 elements */

        for (int i = 8; i < n8; i += 8) {
            vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(A + i));
        }

        /* Horizontal max */
        __m128 hi = _mm256_extractf128_ps(vmax, 1);
        __m128 lo = _mm256_castps256_ps128(vmax);
        __m128 m4 = _mm_max_ps(lo, hi);
        __m128 m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        __m128 m1 = _mm_max_ss(m2, _mm_movehdup_ps(m2));
        result = _mm_cvtss_f32(m1);
    }

    for (int i = n8; i < n; i++) {
        if (A[i] > result) result = A[i];
    }
    return result;
}

/* result = min(A) */
float vcgemm_smin(int n, const float *A)
{
    if (n <= 0) return 0.0f;
    const int n8 = n & ~7;
    float result = A[0];

    if (n8 > 0) {
        __m256 vmin = _mm256_loadu_ps(A);

        for (int i = 8; i < n8; i += 8) {
            vmin = _mm256_min_ps(vmin, _mm256_loadu_ps(A + i));
        }

        __m128 hi = _mm256_extractf128_ps(vmin, 1);
        __m128 lo = _mm256_castps256_ps128(vmin);
        __m128 m4 = _mm_min_ps(lo, hi);
        __m128 m2 = _mm_min_ps(m4, _mm_movehl_ps(m4, m4));
        __m128 m1 = _mm_min_ss(m2, _mm_movehdup_ps(m2));
        result = _mm_cvtss_f32(m1);
    }

    for (int i = n8; i < n; i++) {
        if (A[i] < result) result = A[i];
    }
    return result;
}

/* result = ||A||_2  (L2 / Frobenius norm) */
float vcgemm_snorm(int n, const float *A)
{
    return sqrtf(vcgemm_sdot(n, A, A));
}

/* B = A^T  (out-of-place transpose, A is rows×cols, B is cols×rows) */
void vcgemm_stranspose(int rows, int cols, const float *A, int lda,
                        float *B, int ldb)
{
    /* 8×8 block transpose for cache efficiency */
    const int BR = 8, BC = 8;
    const int rr = rows & ~(BR - 1);
    const int cc = cols & ~(BC - 1);

    #pragma omp parallel for collapse(2) if(rows * cols > OMP_THRESHOLD) schedule(static)
    for (int i = 0; i < rr; i += BR) {
        for (int j = 0; j < cc; j += BC) {
            /* Load 8 rows of 8 floats */
            __m256 r0 = _mm256_loadu_ps(A + (i+0)*lda + j);
            __m256 r1 = _mm256_loadu_ps(A + (i+1)*lda + j);
            __m256 r2 = _mm256_loadu_ps(A + (i+2)*lda + j);
            __m256 r3 = _mm256_loadu_ps(A + (i+3)*lda + j);
            __m256 r4 = _mm256_loadu_ps(A + (i+4)*lda + j);
            __m256 r5 = _mm256_loadu_ps(A + (i+5)*lda + j);
            __m256 r6 = _mm256_loadu_ps(A + (i+6)*lda + j);
            __m256 r7 = _mm256_loadu_ps(A + (i+7)*lda + j);

            /* 8×8 in-register transpose using unpacklo/hi + permute */
            __m256 t0 = _mm256_unpacklo_ps(r0, r1);
            __m256 t1 = _mm256_unpackhi_ps(r0, r1);
            __m256 t2 = _mm256_unpacklo_ps(r2, r3);
            __m256 t3 = _mm256_unpackhi_ps(r2, r3);
            __m256 t4 = _mm256_unpacklo_ps(r4, r5);
            __m256 t5 = _mm256_unpackhi_ps(r4, r5);
            __m256 t6 = _mm256_unpacklo_ps(r6, r7);
            __m256 t7 = _mm256_unpackhi_ps(r6, r7);

            r0 = _mm256_shuffle_ps(t0, t2, 0x44);
            r1 = _mm256_shuffle_ps(t0, t2, 0xEE);
            r2 = _mm256_shuffle_ps(t1, t3, 0x44);
            r3 = _mm256_shuffle_ps(t1, t3, 0xEE);
            r4 = _mm256_shuffle_ps(t4, t6, 0x44);
            r5 = _mm256_shuffle_ps(t4, t6, 0xEE);
            r6 = _mm256_shuffle_ps(t5, t7, 0x44);
            r7 = _mm256_shuffle_ps(t5, t7, 0xEE);

            t0 = _mm256_permute2f128_ps(r0, r4, 0x20);
            t1 = _mm256_permute2f128_ps(r1, r5, 0x20);
            t2 = _mm256_permute2f128_ps(r2, r6, 0x20);
            t3 = _mm256_permute2f128_ps(r3, r7, 0x20);
            t4 = _mm256_permute2f128_ps(r0, r4, 0x31);
            t5 = _mm256_permute2f128_ps(r1, r5, 0x31);
            t6 = _mm256_permute2f128_ps(r2, r6, 0x31);
            t7 = _mm256_permute2f128_ps(r3, r7, 0x31);

            /* Store transposed 8×8 block */
            _mm256_storeu_ps(B + (j+0)*ldb + i, t0);
            _mm256_storeu_ps(B + (j+1)*ldb + i, t1);
            _mm256_storeu_ps(B + (j+2)*ldb + i, t2);
            _mm256_storeu_ps(B + (j+3)*ldb + i, t3);
            _mm256_storeu_ps(B + (j+4)*ldb + i, t4);
            _mm256_storeu_ps(B + (j+5)*ldb + i, t5);
            _mm256_storeu_ps(B + (j+6)*ldb + i, t6);
            _mm256_storeu_ps(B + (j+7)*ldb + i, t7);
        }
    }

    /* Remainder columns (scalar) */
    for (int i = 0; i < rows; i++) {
        for (int j = cc; j < cols; j++) {
            B[j * ldb + i] = A[i * lda + j];
        }
    }
    /* Remainder rows (scalar) */
    for (int i = rr; i < rows; i++) {
        for (int j = 0; j < cc; j++) {
            B[j * ldb + i] = A[i * lda + j];
        }
    }
}


/* ═══════════════════════════════════════════════════
 * FP64 Operations
 * ═══════════════════════════════════════════════════ */

void vcgemm_dadd(int n, double alpha, const double *A,
                 double beta, const double *B, double *C)
{
    const __m256d valpha = _mm256_set1_pd(alpha);
    const __m256d vbeta  = _mm256_set1_pd(beta);
    const int n4 = n & ~3;

    #pragma omp parallel for if(n > OMP_THRESHOLD) schedule(static)
    for (int i = 0; i < n4; i += 4) {
        __m256d a = _mm256_loadu_pd(A + i);
        __m256d b = _mm256_loadu_pd(B + i);
        __m256d c = _mm256_fmadd_pd(valpha, a, _mm256_mul_pd(vbeta, b));
        _mm256_storeu_pd(C + i, c);
    }
    for (int i = n4; i < n; i++) {
        C[i] = alpha * A[i] + beta * B[i];
    }
}

void vcgemm_dsub(int n, const double *A, const double *B, double *C)
{
    const int n4 = n & ~3;

    #pragma omp parallel for if(n > OMP_THRESHOLD) schedule(static)
    for (int i = 0; i < n4; i += 4) {
        __m256d a = _mm256_loadu_pd(A + i);
        __m256d b = _mm256_loadu_pd(B + i);
        _mm256_storeu_pd(C + i, _mm256_sub_pd(a, b));
    }
    for (int i = n4; i < n; i++) {
        C[i] = A[i] - B[i];
    }
}

void vcgemm_dscale(int n, double alpha, const double *A, double *B)
{
    const __m256d valpha = _mm256_set1_pd(alpha);
    const int n4 = n & ~3;

    #pragma omp parallel for if(n > OMP_THRESHOLD) schedule(static)
    for (int i = 0; i < n4; i += 4) {
        __m256d a = _mm256_loadu_pd(A + i);
        _mm256_storeu_pd(B + i, _mm256_mul_pd(valpha, a));
    }
    for (int i = n4; i < n; i++) {
        B[i] = alpha * A[i];
    }
}

void vcgemm_dhadamard(int n, const double *A, const double *B, double *C)
{
    const int n4 = n & ~3;

    #pragma omp parallel for if(n > OMP_THRESHOLD) schedule(static)
    for (int i = 0; i < n4; i += 4) {
        __m256d a = _mm256_loadu_pd(A + i);
        __m256d b = _mm256_loadu_pd(B + i);
        _mm256_storeu_pd(C + i, _mm256_mul_pd(a, b));
    }
    for (int i = n4; i < n; i++) {
        C[i] = A[i] * B[i];
    }
}

double vcgemm_ddot(int n, const double *A, const double *B)
{
    const int n4 = n & ~3;
    __m256d vsum0 = _mm256_setzero_pd();
    __m256d vsum1 = _mm256_setzero_pd();

    const int n8 = n & ~7;
    for (int i = 0; i < n8; i += 8) {
        vsum0 = _mm256_fmadd_pd(_mm256_loadu_pd(A + i),
                                 _mm256_loadu_pd(B + i), vsum0);
        vsum1 = _mm256_fmadd_pd(_mm256_loadu_pd(A + i + 4),
                                 _mm256_loadu_pd(B + i + 4), vsum1);
    }
    for (int i = n8; i < n4; i += 4) {
        vsum0 = _mm256_fmadd_pd(_mm256_loadu_pd(A + i),
                                 _mm256_loadu_pd(B + i), vsum0);
    }
    vsum0 = _mm256_add_pd(vsum0, vsum1);

    __m128d hi = _mm256_extractf128_pd(vsum0, 1);
    __m128d lo = _mm256_castpd256_pd128(vsum0);
    __m128d s2 = _mm_add_pd(lo, hi);
    __m128d s1 = _mm_add_sd(s2, _mm_unpackhi_pd(s2, s2));
    double total = _mm_cvtsd_f64(s1);

    for (int i = n4; i < n; i++) {
        total += A[i] * B[i];
    }
    return total;
}

double vcgemm_dsum(int n, const double *A)
{
    const int n4 = n & ~3;
    __m256d vsum0 = _mm256_setzero_pd();
    __m256d vsum1 = _mm256_setzero_pd();

    const int n8 = n & ~7;
    for (int i = 0; i < n8; i += 8) {
        vsum0 = _mm256_add_pd(vsum0, _mm256_loadu_pd(A + i));
        vsum1 = _mm256_add_pd(vsum1, _mm256_loadu_pd(A + i + 4));
    }
    for (int i = n8; i < n4; i += 4) {
        vsum0 = _mm256_add_pd(vsum0, _mm256_loadu_pd(A + i));
    }
    vsum0 = _mm256_add_pd(vsum0, vsum1);

    __m128d hi = _mm256_extractf128_pd(vsum0, 1);
    __m128d lo = _mm256_castpd256_pd128(vsum0);
    __m128d s2 = _mm_add_pd(lo, hi);
    __m128d s1 = _mm_add_sd(s2, _mm_unpackhi_pd(s2, s2));
    double total = _mm_cvtsd_f64(s1);

    for (int i = n4; i < n; i++) {
        total += A[i];
    }
    return total;
}

double vcgemm_dmax(int n, const double *A)
{
    if (n <= 0) return 0.0;
    const int n4 = n & ~3;
    double result = A[0];

    if (n4 > 0) {
        __m256d vmax = _mm256_loadu_pd(A);
        for (int i = 4; i < n4; i += 4) {
            vmax = _mm256_max_pd(vmax, _mm256_loadu_pd(A + i));
        }
        __m128d hi = _mm256_extractf128_pd(vmax, 1);
        __m128d lo = _mm256_castpd256_pd128(vmax);
        __m128d m2 = _mm_max_pd(lo, hi);
        __m128d m1 = _mm_max_sd(m2, _mm_unpackhi_pd(m2, m2));
        result = _mm_cvtsd_f64(m1);
    }

    for (int i = n4; i < n; i++) {
        if (A[i] > result) result = A[i];
    }
    return result;
}

double vcgemm_dmin(int n, const double *A)
{
    if (n <= 0) return 0.0;
    const int n4 = n & ~3;
    double result = A[0];

    if (n4 > 0) {
        __m256d vmin = _mm256_loadu_pd(A);
        for (int i = 4; i < n4; i += 4) {
            vmin = _mm256_min_pd(vmin, _mm256_loadu_pd(A + i));
        }
        __m128d hi = _mm256_extractf128_pd(vmin, 1);
        __m128d lo = _mm256_castpd256_pd128(vmin);
        __m128d m2 = _mm_min_pd(lo, hi);
        __m128d m1 = _mm_min_sd(m2, _mm_unpackhi_pd(m2, m2));
        result = _mm_cvtsd_f64(m1);
    }

    for (int i = n4; i < n; i++) {
        if (A[i] < result) result = A[i];
    }
    return result;
}

double vcgemm_dnorm(int n, const double *A)
{
    return sqrt(vcgemm_ddot(n, A, A));
}

void vcgemm_dtranspose(int rows, int cols, const double *A, int lda,
                        double *B, int ldb)
{
    /* 4×4 block transpose for FP64 */
    const int BR = 4, BC = 4;
    const int rr = rows & ~(BR - 1);
    const int cc = cols & ~(BC - 1);

    #pragma omp parallel for collapse(2) if(rows * cols > OMP_THRESHOLD) schedule(static)
    for (int i = 0; i < rr; i += BR) {
        for (int j = 0; j < cc; j += BC) {
            __m256d r0 = _mm256_loadu_pd(A + (i+0)*lda + j);
            __m256d r1 = _mm256_loadu_pd(A + (i+1)*lda + j);
            __m256d r2 = _mm256_loadu_pd(A + (i+2)*lda + j);
            __m256d r3 = _mm256_loadu_pd(A + (i+3)*lda + j);

            __m256d t0 = _mm256_unpacklo_pd(r0, r1);
            __m256d t1 = _mm256_unpackhi_pd(r0, r1);
            __m256d t2 = _mm256_unpacklo_pd(r2, r3);
            __m256d t3 = _mm256_unpackhi_pd(r2, r3);

            __m256d o0 = _mm256_permute2f128_pd(t0, t2, 0x20);
            __m256d o1 = _mm256_permute2f128_pd(t1, t3, 0x20);
            __m256d o2 = _mm256_permute2f128_pd(t0, t2, 0x31);
            __m256d o3 = _mm256_permute2f128_pd(t1, t3, 0x31);

            _mm256_storeu_pd(B + (j+0)*ldb + i, o0);
            _mm256_storeu_pd(B + (j+1)*ldb + i, o1);
            _mm256_storeu_pd(B + (j+2)*ldb + i, o2);
            _mm256_storeu_pd(B + (j+3)*ldb + i, o3);
        }
    }

    for (int i = 0; i < rows; i++)
        for (int j = cc; j < cols; j++)
            B[j * ldb + i] = A[i * lda + j];
    for (int i = rr; i < rows; i++)
        for (int j = 0; j < cc; j++)
            B[j * ldb + i] = A[i * lda + j];
}
