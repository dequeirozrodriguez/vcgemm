/*
 * vcgemm.h — V-Cache GEMM Engine Public API
 *
 * A V-Cache-aware, AVX2-optimized SGEMM/DGEMM library
 * targeting the AMD Ryzen 7 5700X3D (Zen 3 + 3D V-Cache).
 *
 * Copyright (c) 2026. MIT License.
 */

#ifndef VCGEMM_H
#define VCGEMM_H

#define VCGEMM_VERSION_MAJOR 0
#define VCGEMM_VERSION_MINOR 1
#define VCGEMM_VERSION_PATCH 0
#define VCGEMM_VERSION_STRING "0.1.0"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ═══════════════════════════════════════════════════
 * Error Codes
 * ═══════════════════════════════════════════════════ */

#define VCGEMM_SUCCESS       0
#define VCGEMM_ERR_DIM      -1   /* Invalid dimensions (M,N,K <= 0)      */
#define VCGEMM_ERR_NULL     -2   /* NULL pointer for A, B, or C          */
#define VCGEMM_ERR_LDA      -3   /* Leading dimension too small          */
#define VCGEMM_ERR_TRANS    -4   /* Invalid transa/transb character      */

/* ═══════════════════════════════════════════════════
 * Configuration Structures
 * ═══════════════════════════════════════════════════ */

/* Cache hierarchy detected at init */
typedef struct {
    size_t l1d_size;         /* L1 data cache per core (bytes)        */
    size_t l2_size;          /* L2 cache per core (bytes)             */
    size_t l3_size;          /* L3 cache total shared (bytes)         */
    size_t line_size;        /* Cache line size (bytes), typically 64 */
    int    num_cores;        /* Physical cores sharing L3             */
    int    l3_shared;        /* 1 if L3 shared across all cores       */
} vcgemm_cache_info_t;

/* Tile dimensions derived from cache geometry */
typedef struct {
    int MC;                  /* Row panel height   (A tile rows)      */
    int NC;                  /* Col panel width    (B tile cols)      */
    int KC;                  /* Panel depth        (shared K dim)     */
    int MR;                  /* Micro-kernel row count                */
    int NR;                  /* Micro-kernel col count                */
} vcgemm_tile_dims_t;

/* Full library configuration (returned by vcgemm_get_info) */
typedef struct {
    vcgemm_cache_info_t cache;
    vcgemm_tile_dims_t  tiles_fp32;
    vcgemm_tile_dims_t  tiles_fp64;
    int                 num_threads;
    int                 huge_pages;      /* 1=enabled, 0=fallback   */
    const char*         compiler_info;
} vcgemm_info_t;

/* ═══════════════════════════════════════════════════
 * SGEMM — Single-Precision GEMM (FP32)
 * ═══════════════════════════════════════════════════
 *
 * Computes: C := alpha * op(A) * op(B) + beta * C
 *
 * where op(X) = X     if trans = 'N' or 'n'
 *       op(X) = X^T   if trans = 'T' or 't'
 *
 * A is M×K (after transpose), B is K×N, C is M×N.
 * All matrices are stored in row-major order.
 *
 * Returns: VCGEMM_SUCCESS (0) on success, negative error code on failure.
 */
int vcgemm_sgemm(
    char        transa,     /* 'N'/'n' or 'T'/'t'                   */
    char        transb,     /* 'N'/'n' or 'T'/'t'                   */
    int         M,          /* Rows of C and op(A)                   */
    int         N,          /* Cols of C and op(B)                   */
    int         K,          /* Cols of op(A), rows of op(B)          */
    float       alpha,      /* Scalar multiplier for A*B             */
    const float *A,         /* Input matrix A                        */
    int         lda,        /* Leading dimension of A                */
    const float *B,         /* Input matrix B                        */
    int         ldb,        /* Leading dimension of B                */
    float       beta,       /* Scalar multiplier for C               */
    float       *C,         /* Output matrix C (M×N, row-major)      */
    int         ldc         /* Leading dimension of C                */
);

/* ═══════════════════════════════════════════════════
 * DGEMM — Double-Precision GEMM (FP64)
 * ═══════════════════════════════════════════════════ */
int vcgemm_dgemm(
    char         transa,
    char         transb,
    int          M,
    int          N,
    int          K,
    double       alpha,
    const double *A,
    int          lda,
    const double *B,
    int          ldb,
    double       beta,
    double       *C,
    int          ldc
);

/* ═══════════════════════════════════════════════════
 * Performance Counters (S7.1)
 * ═══════════════════════════════════════════════════ */

/* Timing breakdown from last GEMM call (thread 0) */
typedef struct {
    double total_ns;       /* Total GEMM wall time                 */
    double pack_a_ns;      /* Time spent packing A (all panels)    */
    double pack_b_ns;      /* Time spent packing B (all panels)    */
    double compute_ns;     /* Time in micro-kernels                */
    int    valid;          /* 1 if timing data available           */
} vcgemm_timing_t;

/* Retrieve timing from last GEMM call */
vcgemm_timing_t vcgemm_get_timing(void);

/* Enable/disable per-call timing (small overhead ~0.1%) */
void vcgemm_set_timing(int enable);

/* ═══════════════════════════════════════════════════
 * Configuration & Info
 * ═══════════════════════════════════════════════════ */

/* Return current library configuration */
vcgemm_info_t vcgemm_get_info(void);

/* Override the number of OpenMP threads */
void vcgemm_set_num_threads(int n);

/* ═══════════════════════════════════════════════════
 * Element-Wise Operations (AVX2 vectorized)
 * ═══════════════════════════════════════════════════
 *
 * All ops work on flat arrays of length n.
 * For matrices, pass n = rows * cols.
 * OpenMP parallel for n > 65536.
 */

/* FP32 */
void  vcgemm_sadd(int n, float alpha, const float *A,
                  float beta, const float *B, float *C);
void  vcgemm_ssub(int n, const float *A, const float *B, float *C);
void  vcgemm_sscale(int n, float alpha, const float *A, float *B);
void  vcgemm_shadamard(int n, const float *A, const float *B, float *C);
float vcgemm_sdot(int n, const float *A, const float *B);
float vcgemm_ssum(int n, const float *A);
float vcgemm_smax(int n, const float *A);
float vcgemm_smin(int n, const float *A);
float vcgemm_snorm(int n, const float *A);
void  vcgemm_stranspose(int rows, int cols, const float *A, int lda,
                         float *B, int ldb);

/* FP64 */
void   vcgemm_dadd(int n, double alpha, const double *A,
                   double beta, const double *B, double *C);
void   vcgemm_dsub(int n, const double *A, const double *B, double *C);
void   vcgemm_dscale(int n, double alpha, const double *A, double *B);
void   vcgemm_dhadamard(int n, const double *A, const double *B, double *C);
double vcgemm_ddot(int n, const double *A, const double *B);
double vcgemm_dsum(int n, const double *A);
double vcgemm_dmax(int n, const double *A);
double vcgemm_dmin(int n, const double *A);
double vcgemm_dnorm(int n, const double *A);
void   vcgemm_dtranspose(int rows, int cols, const double *A, int lda,
                          double *B, int ldb);

/* ═══════════════════════════════════════════════════
 * Internal API (used across translation units)
 * ═══════════════════════════════════════════════════ */

/* Cache detection (vcgemm_cache.c) */
vcgemm_cache_info_t vcgemm_detect_cache(void);
vcgemm_tile_dims_t  vcgemm_compute_tiles_f32(const vcgemm_cache_info_t *cache);
vcgemm_tile_dims_t  vcgemm_compute_tiles_f64(const vcgemm_cache_info_t *cache);

/* Memory allocation (vcgemm_alloc.c) */
void* vcgemm_alloc(size_t size, size_t align, int use_huge);
void  vcgemm_free(void *ptr, size_t size, int was_huge);
int   vcgemm_huge_pages_available(void);
void* vcgemm_get_pack_a_buf(size_t needed, int use_huge);

/* Micro-kernel function signatures (vcgemm_kernel_*.c) */
void vcgemm_ukr_sgemm_6x16(
    const float * __restrict__ A,
    const float * __restrict__ B,
    float       * __restrict__ C,
    int K, int ldc,
    float alpha, float beta
);

void vcgemm_ukr_dgemm_6x8(
    const double * __restrict__ A,
    const double * __restrict__ B,
    double       * __restrict__ C,
    int K, int ldc,
    double alpha, double beta
);

/* Edge micro-kernels for remainder tiles (scalar fallback) */
void vcgemm_ukr_sgemm_edge(
    const float * __restrict__ A,
    const float * __restrict__ B,
    float       * __restrict__ C,
    int K, int ldc,
    float alpha, float beta,
    int mr, int nr
);

void vcgemm_ukr_dgemm_edge(
    const double * __restrict__ A,
    const double * __restrict__ B,
    double       * __restrict__ C,
    int K, int ldc,
    double alpha, double beta,
    int mr, int nr
);

#ifdef __cplusplus
}
#endif

#endif /* VCGEMM_H */
