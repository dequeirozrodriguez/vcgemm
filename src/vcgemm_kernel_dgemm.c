/*
 * vcgemm_kernel_dgemm.c — FP64 AVX2 FMA Micro-Kernel
 *
 * Register tile: MR=6 rows × NR=8 cols (2 YMM per row, 4 doubles each)
 * 15 of 16 YMM registers utilized (identical utilization to SGEMM).
 * Half throughput vs SGEMM: 16 DP FLOP/cycle/core.
 *
 * Compile: gcc -O3 -march=znver3 -mavx2 -mfma -fno-tree-vectorize -c
 */

#include "vcgemm.h"
#include <immintrin.h>

#define PREFETCH_A_DIST_D  (6 * 8)
#define PREFETCH_B_DIST_D  (8 * 16)

void vcgemm_ukr_dgemm_6x8(
    const double * __restrict__ A,
    const double * __restrict__ B,
    double       * __restrict__ C,
    int K, int ldc,
    double alpha, double beta)
{
    /* 12 accumulator registers: 6 rows × 2 YMM (4 doubles each) */
    __m256d c00 = _mm256_setzero_pd();  /* C[0, 0:4] */
    __m256d c01 = _mm256_setzero_pd();  /* C[0, 4:8] */
    __m256d c10 = _mm256_setzero_pd();
    __m256d c11 = _mm256_setzero_pd();
    __m256d c20 = _mm256_setzero_pd();
    __m256d c21 = _mm256_setzero_pd();
    __m256d c30 = _mm256_setzero_pd();
    __m256d c31 = _mm256_setzero_pd();
    __m256d c40 = _mm256_setzero_pd();
    __m256d c41 = _mm256_setzero_pd();
    __m256d c50 = _mm256_setzero_pd();
    __m256d c51 = _mm256_setzero_pd();

    __m256d a_bc, b_lo, b_hi;
    const int MR = 6, NR = 8;

    /* Main loop, K-unrolled by 4 */
    int k = 0;
    for (; k + 3 < K; k += 4) {

        /* Unrolled 4 K-steps */
        for (int kk = 0; kk < 4; kk++) {
            b_lo = _mm256_load_pd(B + 0);
            b_hi = _mm256_load_pd(B + 4);

            a_bc = _mm256_broadcast_sd(A + 0);
            c00 = _mm256_fmadd_pd(a_bc, b_lo, c00);
            c01 = _mm256_fmadd_pd(a_bc, b_hi, c01);

            a_bc = _mm256_broadcast_sd(A + 1);
            c10 = _mm256_fmadd_pd(a_bc, b_lo, c10);
            c11 = _mm256_fmadd_pd(a_bc, b_hi, c11);

            a_bc = _mm256_broadcast_sd(A + 2);
            c20 = _mm256_fmadd_pd(a_bc, b_lo, c20);
            c21 = _mm256_fmadd_pd(a_bc, b_hi, c21);

            a_bc = _mm256_broadcast_sd(A + 3);
            c30 = _mm256_fmadd_pd(a_bc, b_lo, c30);
            c31 = _mm256_fmadd_pd(a_bc, b_hi, c31);

            a_bc = _mm256_broadcast_sd(A + 4);
            c40 = _mm256_fmadd_pd(a_bc, b_lo, c40);
            c41 = _mm256_fmadd_pd(a_bc, b_hi, c41);

            a_bc = _mm256_broadcast_sd(A + 5);
            c50 = _mm256_fmadd_pd(a_bc, b_lo, c50);
            c51 = _mm256_fmadd_pd(a_bc, b_hi, c51);

            A += MR; B += NR;
        }

        _mm_prefetch((const char*)(A + PREFETCH_A_DIST_D), _MM_HINT_T0);
        _mm_prefetch((const char*)(B + PREFETCH_B_DIST_D), _MM_HINT_T1);
    }

    /* K remainder */
    for (; k < K; k++) {
        b_lo = _mm256_load_pd(B + 0);
        b_hi = _mm256_load_pd(B + 4);

        a_bc = _mm256_broadcast_sd(A + 0);
        c00 = _mm256_fmadd_pd(a_bc, b_lo, c00);
        c01 = _mm256_fmadd_pd(a_bc, b_hi, c01);
        a_bc = _mm256_broadcast_sd(A + 1);
        c10 = _mm256_fmadd_pd(a_bc, b_lo, c10);
        c11 = _mm256_fmadd_pd(a_bc, b_hi, c11);
        a_bc = _mm256_broadcast_sd(A + 2);
        c20 = _mm256_fmadd_pd(a_bc, b_lo, c20);
        c21 = _mm256_fmadd_pd(a_bc, b_hi, c21);
        a_bc = _mm256_broadcast_sd(A + 3);
        c30 = _mm256_fmadd_pd(a_bc, b_lo, c30);
        c31 = _mm256_fmadd_pd(a_bc, b_hi, c31);
        a_bc = _mm256_broadcast_sd(A + 4);
        c40 = _mm256_fmadd_pd(a_bc, b_lo, c40);
        c41 = _mm256_fmadd_pd(a_bc, b_hi, c41);
        a_bc = _mm256_broadcast_sd(A + 5);
        c50 = _mm256_fmadd_pd(a_bc, b_lo, c50);
        c51 = _mm256_fmadd_pd(a_bc, b_hi, c51);

        A += MR; B += NR;
    }

    /* Write-back with alpha/beta */
    __m256d av = _mm256_broadcast_sd(&alpha);

    if (beta == 0.0) {
        #define STORE_D0(row, lo, hi) {                             \
            double *R = C + (row) * ldc;                            \
            _mm256_storeu_pd(R + 0, _mm256_mul_pd(av, lo));         \
            _mm256_storeu_pd(R + 4, _mm256_mul_pd(av, hi));         \
        }
        STORE_D0(0, c00, c01); STORE_D0(1, c10, c11);
        STORE_D0(2, c20, c21); STORE_D0(3, c30, c31);
        STORE_D0(4, c40, c41); STORE_D0(5, c50, c51);
        #undef STORE_D0
    } else {
        __m256d bv = _mm256_broadcast_sd(&beta);
        #define STORE_DG(row, lo, hi) {                             \
            double *R = C + (row) * ldc;                            \
            _mm256_storeu_pd(R + 0, _mm256_fmadd_pd(av, lo,        \
                _mm256_mul_pd(bv, _mm256_loadu_pd(R + 0))));        \
            _mm256_storeu_pd(R + 4, _mm256_fmadd_pd(av, hi,        \
                _mm256_mul_pd(bv, _mm256_loadu_pd(R + 4))));        \
        }
        STORE_DG(0, c00, c01); STORE_DG(1, c10, c11);
        STORE_DG(2, c20, c21); STORE_DG(3, c30, c31);
        STORE_DG(4, c40, c41); STORE_DG(5, c50, c51);
        #undef STORE_DG
    }
}
