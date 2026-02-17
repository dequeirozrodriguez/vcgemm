/*
 * vcgemm_kernel_edge.c — Scalar Edge-Case Micro-Kernels
 *
 * Sprint 2: S2.5
 *
 * Handles remainder tiles where the matrix dimensions don't
 * divide evenly by MR (6) or NR (16/8). Instead of AVX2
 * intrinsics, these use simple scalar loops that work for
 * any mr ≤ MR and nr ≤ NR.
 *
 * Performance: ~10× slower than the AVX2 kernels, but these
 * only execute on the last partial tile of each dimension,
 * so total overhead is typically < 1%.
 */

#include "vcgemm.h"

/* ═══════════════════════════════════════════════════
 * FP32 Edge Micro-Kernel (arbitrary mr × nr)
 * ═══════════════════════════════════════════════════ */

void vcgemm_ukr_sgemm_edge(
    const float * __restrict__ A,   /* packed A: MR-contiguous (zero-padded) */
    const float * __restrict__ B,   /* packed B: NR-contiguous (zero-padded) */
    float       * __restrict__ C,
    int K, int ldc,
    float alpha, float beta,
    int mr, int nr)
{
    /*
     * The packer always writes full MR/NR-wide strips with zero padding.
     * So A has stride MR (=6) and B has stride NR (=16) even for edge tiles.
     * We only read/write mr × nr valid elements.
     */
    const int MR_STRIDE = 6;   /* Must match packer's MR */
    const int NR_STRIDE = 16;  /* Must match packer's NR */

    float acc[6 * 16];  /* max MR × max NR */

    /* Zero accumulators */
    for (int i = 0; i < mr; i++)
        for (int j = 0; j < nr; j++)
            acc[i * nr + j] = 0.0f;

    /* Accumulate — note MR_STRIDE/NR_STRIDE for packed indexing */
    for (int k = 0; k < K; k++) {
        for (int i = 0; i < mr; i++) {
            float a_val = A[k * MR_STRIDE + i];
            for (int j = 0; j < nr; j++) {
                acc[i * nr + j] += a_val * B[k * NR_STRIDE + j];
            }
        }
    }

    /* Write-back with alpha/beta */
    if (beta == 0.0f) {
        for (int i = 0; i < mr; i++)
            for (int j = 0; j < nr; j++)
                C[i * ldc + j] = alpha * acc[i * nr + j];
    } else {
        for (int i = 0; i < mr; i++)
            for (int j = 0; j < nr; j++)
                C[i * ldc + j] = alpha * acc[i * nr + j]
                                + beta * C[i * ldc + j];
    }
}

/* ═══════════════════════════════════════════════════
 * FP64 Edge Micro-Kernel (arbitrary mr × nr)
 * ═══════════════════════════════════════════════════ */

void vcgemm_ukr_dgemm_edge(
    const double * __restrict__ A,
    const double * __restrict__ B,
    double       * __restrict__ C,
    int K, int ldc,
    double alpha, double beta,
    int mr, int nr)
{
    const int MR_STRIDE = 6;
    const int NR_STRIDE = 8;

    double acc[6 * 8];  /* max MR × max NR for FP64 */

    for (int i = 0; i < mr; i++)
        for (int j = 0; j < nr; j++)
            acc[i * nr + j] = 0.0;

    for (int k = 0; k < K; k++) {
        for (int i = 0; i < mr; i++) {
            double a_val = A[k * MR_STRIDE + i];
            for (int j = 0; j < nr; j++) {
                acc[i * nr + j] += a_val * B[k * NR_STRIDE + j];
            }
        }
    }

    if (beta == 0.0) {
        for (int i = 0; i < mr; i++)
            for (int j = 0; j < nr; j++)
                C[i * ldc + j] = alpha * acc[i * nr + j];
    } else {
        for (int i = 0; i < mr; i++)
            for (int j = 0; j < nr; j++)
                C[i * ldc + j] = alpha * acc[i * nr + j]
                                + beta * C[i * ldc + j];
    }
}
