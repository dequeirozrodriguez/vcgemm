/*
 * vcgemm_kernel_sgemm.c — FP32 AVX2 FMA Micro-Kernel
 *
 * Register tile: MR=6 rows × NR=16 cols (2 YMM per row)
 * 15 of 16 YMM registers utilized:
 *   ymm0-ymm11:  12 accumulators (6 rows × 2 halves)
 *   ymm12:       A broadcast register
 *   ymm13-ymm14: B load registers
 *   ymm15:       spare (used for alpha/beta vectors in write-back)
 *
 * Compile: gcc -O3 -march=znver3 -mavx2 -mfma -fno-tree-vectorize -c
 *
 * NOTE: -fno-tree-vectorize prevents the compiler autovectorizer from
 * interfering with our explicit SIMD intrinsics.
 */

#include "vcgemm.h"
#include <immintrin.h>

/* Prefetch distances (in elements, tuned for Zen 3):
 * A → L1: ~8 cache lines ahead = 128 floats
 * B → L2: ~16 cache lines ahead = 256 floats
 */
#define PREFETCH_A_DIST  (6 * 8)    /* 8 K-steps of MR=6 floats  */
#define PREFETCH_B_DIST  (16 * 16)  /* 16 K-steps of NR=16 floats */

void vcgemm_ukr_sgemm_6x16(
    const float * __restrict__ A,   /* packed A: MR-contiguous    */
    const float * __restrict__ B,   /* packed B: NR-contiguous    */
    float       * __restrict__ C,   /* output tile in C matrix    */
    int K,                          /* panel depth                */
    int ldc,                        /* leading dim of C           */
    float alpha,
    float beta)
{
    /* ── Zero 12 accumulator registers ─────────────── */
    __m256 c00 = _mm256_setzero_ps();   /* C[0, 0:8 ] */
    __m256 c01 = _mm256_setzero_ps();   /* C[0, 8:16] */
    __m256 c10 = _mm256_setzero_ps();   /* C[1, 0:8 ] */
    __m256 c11 = _mm256_setzero_ps();   /* C[1, 8:16] */
    __m256 c20 = _mm256_setzero_ps();   /* C[2, 0:8 ] */
    __m256 c21 = _mm256_setzero_ps();   /* C[2, 8:16] */
    __m256 c30 = _mm256_setzero_ps();   /* C[3, 0:8 ] */
    __m256 c31 = _mm256_setzero_ps();   /* C[3, 8:16] */
    __m256 c40 = _mm256_setzero_ps();   /* C[4, 0:8 ] */
    __m256 c41 = _mm256_setzero_ps();   /* C[4, 8:16] */
    __m256 c50 = _mm256_setzero_ps();   /* C[5, 0:8 ] */
    __m256 c51 = _mm256_setzero_ps();   /* C[5, 8:16] */

    __m256 a_bc;        /* A broadcast: 1 float → 8 lanes */
    __m256 b_lo, b_hi;  /* B vectors: 2×8 floats = NR=16  */

    /* ── Main K-loop, unrolled by 4 ────────────────── */
    /*
     * Unroll factor = 4 because:
     *   FMA latency = 4 cycles, throughput = 2/cycle (Zen 3)
     *   Need 4 × 12 = 48 FMAs across 6 dependency chains
     *   to keep the pipeline full.
     */
    int k = 0;
    for (; k + 3 < K; k += 4) {

        /* ──── K + 0 ──── */
        b_lo = _mm256_load_ps(B + 0);
        b_hi = _mm256_load_ps(B + 8);

        a_bc = _mm256_broadcast_ss(A + 0);
        c00 = _mm256_fmadd_ps(a_bc, b_lo, c00);
        c01 = _mm256_fmadd_ps(a_bc, b_hi, c01);

        a_bc = _mm256_broadcast_ss(A + 1);
        c10 = _mm256_fmadd_ps(a_bc, b_lo, c10);
        c11 = _mm256_fmadd_ps(a_bc, b_hi, c11);

        a_bc = _mm256_broadcast_ss(A + 2);
        c20 = _mm256_fmadd_ps(a_bc, b_lo, c20);
        c21 = _mm256_fmadd_ps(a_bc, b_hi, c21);

        a_bc = _mm256_broadcast_ss(A + 3);
        c30 = _mm256_fmadd_ps(a_bc, b_lo, c30);
        c31 = _mm256_fmadd_ps(a_bc, b_hi, c31);

        a_bc = _mm256_broadcast_ss(A + 4);
        c40 = _mm256_fmadd_ps(a_bc, b_lo, c40);
        c41 = _mm256_fmadd_ps(a_bc, b_hi, c41);

        a_bc = _mm256_broadcast_ss(A + 5);
        c50 = _mm256_fmadd_ps(a_bc, b_lo, c50);
        c51 = _mm256_fmadd_ps(a_bc, b_hi, c51);

        A += 6; B += 16;  /* Advance by MR and NR */

        /* ──── K + 1 ──── */
        b_lo = _mm256_load_ps(B + 0);
        b_hi = _mm256_load_ps(B + 8);

        a_bc = _mm256_broadcast_ss(A + 0);
        c00 = _mm256_fmadd_ps(a_bc, b_lo, c00);
        c01 = _mm256_fmadd_ps(a_bc, b_hi, c01);
        a_bc = _mm256_broadcast_ss(A + 1);
        c10 = _mm256_fmadd_ps(a_bc, b_lo, c10);
        c11 = _mm256_fmadd_ps(a_bc, b_hi, c11);
        a_bc = _mm256_broadcast_ss(A + 2);
        c20 = _mm256_fmadd_ps(a_bc, b_lo, c20);
        c21 = _mm256_fmadd_ps(a_bc, b_hi, c21);
        a_bc = _mm256_broadcast_ss(A + 3);
        c30 = _mm256_fmadd_ps(a_bc, b_lo, c30);
        c31 = _mm256_fmadd_ps(a_bc, b_hi, c31);
        a_bc = _mm256_broadcast_ss(A + 4);
        c40 = _mm256_fmadd_ps(a_bc, b_lo, c40);
        c41 = _mm256_fmadd_ps(a_bc, b_hi, c41);
        a_bc = _mm256_broadcast_ss(A + 5);
        c50 = _mm256_fmadd_ps(a_bc, b_lo, c50);
        c51 = _mm256_fmadd_ps(a_bc, b_hi, c51);

        A += 6; B += 16;

        /* Software prefetch between K+1 and K+2:
         * A → L1 (T0), B → L2 (T1) */
        _mm_prefetch((const char*)(A + PREFETCH_A_DIST), _MM_HINT_T0);
        _mm_prefetch((const char*)(B + PREFETCH_B_DIST), _MM_HINT_T1);

        /* ──── K + 2 ──── */
        b_lo = _mm256_load_ps(B + 0);
        b_hi = _mm256_load_ps(B + 8);

        a_bc = _mm256_broadcast_ss(A + 0);
        c00 = _mm256_fmadd_ps(a_bc, b_lo, c00);
        c01 = _mm256_fmadd_ps(a_bc, b_hi, c01);
        a_bc = _mm256_broadcast_ss(A + 1);
        c10 = _mm256_fmadd_ps(a_bc, b_lo, c10);
        c11 = _mm256_fmadd_ps(a_bc, b_hi, c11);
        a_bc = _mm256_broadcast_ss(A + 2);
        c20 = _mm256_fmadd_ps(a_bc, b_lo, c20);
        c21 = _mm256_fmadd_ps(a_bc, b_hi, c21);
        a_bc = _mm256_broadcast_ss(A + 3);
        c30 = _mm256_fmadd_ps(a_bc, b_lo, c30);
        c31 = _mm256_fmadd_ps(a_bc, b_hi, c31);
        a_bc = _mm256_broadcast_ss(A + 4);
        c40 = _mm256_fmadd_ps(a_bc, b_lo, c40);
        c41 = _mm256_fmadd_ps(a_bc, b_hi, c41);
        a_bc = _mm256_broadcast_ss(A + 5);
        c50 = _mm256_fmadd_ps(a_bc, b_lo, c50);
        c51 = _mm256_fmadd_ps(a_bc, b_hi, c51);

        A += 6; B += 16;

        /* ──── K + 3 ──── */
        b_lo = _mm256_load_ps(B + 0);
        b_hi = _mm256_load_ps(B + 8);

        a_bc = _mm256_broadcast_ss(A + 0);
        c00 = _mm256_fmadd_ps(a_bc, b_lo, c00);
        c01 = _mm256_fmadd_ps(a_bc, b_hi, c01);
        a_bc = _mm256_broadcast_ss(A + 1);
        c10 = _mm256_fmadd_ps(a_bc, b_lo, c10);
        c11 = _mm256_fmadd_ps(a_bc, b_hi, c11);
        a_bc = _mm256_broadcast_ss(A + 2);
        c20 = _mm256_fmadd_ps(a_bc, b_lo, c20);
        c21 = _mm256_fmadd_ps(a_bc, b_hi, c21);
        a_bc = _mm256_broadcast_ss(A + 3);
        c30 = _mm256_fmadd_ps(a_bc, b_lo, c30);
        c31 = _mm256_fmadd_ps(a_bc, b_hi, c31);
        a_bc = _mm256_broadcast_ss(A + 4);
        c40 = _mm256_fmadd_ps(a_bc, b_lo, c40);
        c41 = _mm256_fmadd_ps(a_bc, b_hi, c41);
        a_bc = _mm256_broadcast_ss(A + 5);
        c50 = _mm256_fmadd_ps(a_bc, b_lo, c50);
        c51 = _mm256_fmadd_ps(a_bc, b_hi, c51);

        A += 6; B += 16;
    }

    /* ── K remainder (0-3 iterations) ──────────────── */
    for (; k < K; k++) {
        b_lo = _mm256_load_ps(B + 0);
        b_hi = _mm256_load_ps(B + 8);

        a_bc = _mm256_broadcast_ss(A + 0);
        c00 = _mm256_fmadd_ps(a_bc, b_lo, c00);
        c01 = _mm256_fmadd_ps(a_bc, b_hi, c01);
        a_bc = _mm256_broadcast_ss(A + 1);
        c10 = _mm256_fmadd_ps(a_bc, b_lo, c10);
        c11 = _mm256_fmadd_ps(a_bc, b_hi, c11);
        a_bc = _mm256_broadcast_ss(A + 2);
        c20 = _mm256_fmadd_ps(a_bc, b_lo, c20);
        c21 = _mm256_fmadd_ps(a_bc, b_hi, c21);
        a_bc = _mm256_broadcast_ss(A + 3);
        c30 = _mm256_fmadd_ps(a_bc, b_lo, c30);
        c31 = _mm256_fmadd_ps(a_bc, b_hi, c31);
        a_bc = _mm256_broadcast_ss(A + 4);
        c40 = _mm256_fmadd_ps(a_bc, b_lo, c40);
        c41 = _mm256_fmadd_ps(a_bc, b_hi, c41);
        a_bc = _mm256_broadcast_ss(A + 5);
        c50 = _mm256_fmadd_ps(a_bc, b_lo, c50);
        c51 = _mm256_fmadd_ps(a_bc, b_hi, c51);

        A += 6; B += 16;
    }

    /* ── Write-back with alpha/beta scaling ────────── */
    /*
     * Fast paths:
     *   beta == 0: C = alpha * accum  (no read of old C, pure store)
     *   beta != 0: C = alpha * accum + beta * C_old  (read-modify-write)
     *
     * The beta==0 path avoids loading C from memory, which matters for
     * the first K-panel where C is uninitialized.
     */
    __m256 alpha_v = _mm256_broadcast_ss(&alpha);

    if (beta == 0.0f) {
        /* Fast path: pure store, no read of old C */
        #define STORE_ROW_BETA0(row, clo, chi) {                    \
            float *Crow = C + (row) * ldc;                          \
            _mm256_storeu_ps(Crow + 0, _mm256_mul_ps(alpha_v, clo));\
            _mm256_storeu_ps(Crow + 8, _mm256_mul_ps(alpha_v, chi));\
        }
        STORE_ROW_BETA0(0, c00, c01);
        STORE_ROW_BETA0(1, c10, c11);
        STORE_ROW_BETA0(2, c20, c21);
        STORE_ROW_BETA0(3, c30, c31);
        STORE_ROW_BETA0(4, c40, c41);
        STORE_ROW_BETA0(5, c50, c51);
        #undef STORE_ROW_BETA0
    } else {
        /* General path: read-modify-write with FMA */
        __m256 beta_v = _mm256_broadcast_ss(&beta);
        #define STORE_ROW_GENERAL(row, clo, chi) {                  \
            float *Crow = C + (row) * ldc;                          \
            __m256 old_lo = _mm256_loadu_ps(Crow + 0);              \
            __m256 old_hi = _mm256_loadu_ps(Crow + 8);              \
            _mm256_storeu_ps(Crow + 0,                              \
                _mm256_fmadd_ps(alpha_v, clo,                       \
                    _mm256_mul_ps(beta_v, old_lo)));                 \
            _mm256_storeu_ps(Crow + 8,                              \
                _mm256_fmadd_ps(alpha_v, chi,                       \
                    _mm256_mul_ps(beta_v, old_hi)));                 \
        }
        STORE_ROW_GENERAL(0, c00, c01);
        STORE_ROW_GENERAL(1, c10, c11);
        STORE_ROW_GENERAL(2, c20, c21);
        STORE_ROW_GENERAL(3, c30, c31);
        STORE_ROW_GENERAL(4, c40, c41);
        STORE_ROW_GENERAL(5, c50, c51);
        #undef STORE_ROW_GENERAL
    }
}
