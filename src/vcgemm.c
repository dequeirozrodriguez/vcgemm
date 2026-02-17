/*
 * vcgemm.c — V-Cache GEMM Engine: 5-Loop Driver
 *
 * Implements the GotoBLAS/BLIS 5-loop GEMM algorithm with
 * V-Cache-optimized tile dimensions. The key insight:
 *
 *   Loop 5 (jc/NC): B column panels      → packed_B lives in L3
 *   Loop 4 (pc/KC): K depth panels        → repack B per panel
 *   Loop 3 (ic/MC): A row panels [OpenMP] → packed_A lives in L2
 *   Loop 2 (jr/NR): B micro-panels        → micro-kernel dispatch
 *   Loop 1 (ir/MR): A micro-panels        → micro-kernel dispatch
 *
 * On the 5700X3D with 96MB L3, packed_B can be ~50MB,
 * meaning it stays L3-resident for matrices up to N=2560.
 * This is 3× larger than what OpenBLAS can do with 32MB L3.
 */

#include "vcgemm.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <omp.h>

/* ═══════════════════════════════════════════════════
 * Global State (initialized once)
 * ═══════════════════════════════════════════════════ */

static vcgemm_cache_info_t g_cache;
static vcgemm_tile_dims_t  g_tiles_f32;
static vcgemm_tile_dims_t  g_tiles_f64;
static int  g_use_huge = 0;
static int  g_num_threads = 1;
static int  g_init = 0;

/* ── Timing instrumentation (S7.1) ────────────── */
static int  g_timing_enabled = 0;
static vcgemm_timing_t g_last_timing = {0};

static inline double _clock_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

static void vcgemm_init_once(void) {
    if (g_init) return;

    g_cache     = vcgemm_detect_cache();
    g_tiles_f32 = vcgemm_compute_tiles_f32(&g_cache);
    g_tiles_f64 = vcgemm_compute_tiles_f64(&g_cache);
    g_use_huge  = vcgemm_huge_pages_available();
    g_num_threads = g_cache.num_cores;

    /* Cap threads to what OpenMP actually provides */
    int omp_max = omp_get_max_threads();
    if (g_num_threads > omp_max)
        g_num_threads = omp_max;

    omp_set_num_threads(g_num_threads);

    if (getenv("VCGEMM_VERBOSE")) {
        fprintf(stderr,
            "[vcgemm] Init: L1d=%zuK L2=%zuK L3=%zuM cores=%d "
            "threads=%d huge=%s\n"
            "[vcgemm] FP32: MC=%d KC=%d NC=%d MR=%d NR=%d\n",
            g_cache.l1d_size / 1024,
            g_cache.l2_size / 1024,
            g_cache.l3_size / (1024 * 1024),
            g_cache.num_cores,
            g_num_threads,
            g_use_huge ? "yes" : "no",
            g_tiles_f32.MC, g_tiles_f32.KC, g_tiles_f32.NC,
            g_tiles_f32.MR, g_tiles_f32.NR);
    }

    g_init = 1;
}

/* ═══════════════════════════════════════════════════
 * Thread Policy (S4.2)
 * ═══════════════════════════════════════════════════
 *
 * Small matrices don't benefit from OpenMP parallelism:
 * the fork/join overhead (~5-10µs) dominates when the
 * total FLOP count is low. We bypass to single-thread
 * when the work per thread would be less than ~1µs.
 *
 * Threshold: if M < 2*MC or total FLOPs < 2M, use 1 thread.
 * For N < 256 (trivially small), always single-thread.
 */

#define VCGEMM_SMALL_MATRIX_THRESHOLD 256

static int vcgemm_effective_threads(int M, int N, int K, int MC) {
    /* Tiny matrices: always single thread */
    int max_dim = M > N ? M : N;
    if (max_dim < VCGEMM_SMALL_MATRIX_THRESHOLD)
        return 1;

    /* Not enough row panels to parallelize */
    int num_panels = (M + MC - 1) / MC;
    if (num_panels < g_num_threads)
        return num_panels > 0 ? num_panels : 1;

    return g_num_threads;
}

static int validate_trans(char t) {
    return (t == 'N' || t == 'n' || t == 'T' || t == 't');
}

static int is_trans(char t) {
    return (t == 'T' || t == 't');
}

/* ═══════════════════════════════════════════════════
 * Packing Routines — FP32
 * ═══════════════════════════════════════════════════
 *
 * pack_B: Transforms a KC×NC subpanel of B (row-major)
 *         into NR-contiguous strips for the micro-kernel.
 *
 * Layout after packing (for each NR-wide strip):
 *   B_packed[k * NR + j]  for k=0..KC-1, j=0..NR-1
 *
 * Edge tiles where NC_cur % NR != 0 are zero-padded.
 */

static void pack_B_f32(
    const float * __restrict__ B, int ldb,
    float       * __restrict__ packed_B,
    int KC_cur, int NC_cur, int NR)
{
    for (int j = 0; j < NC_cur; j += NR) {
        int nr = NC_cur - j;
        if (nr > NR) nr = NR;

        for (int k = 0; k < KC_cur; k++) {
            const float *Brow = B + k * ldb + j;
            int jj;
            for (jj = 0; jj < nr; jj++)
                packed_B[jj] = Brow[jj];
            /* Zero-pad edge tile */
            for (; jj < NR; jj++)
                packed_B[jj] = 0.0f;
            packed_B += NR;
        }
    }
}

/*
 * pack_A: Transforms an MC×KC subpanel of A (row-major)
 *         into MR-contiguous strips for the micro-kernel.
 *
 * Layout after packing (for each MR-tall strip):
 *   A_packed[k * MR + i]  for k=0..KC-1, i=0..MR-1
 */

static void pack_A_f32(
    const float * __restrict__ A, int lda,
    float       * __restrict__ packed_A,
    int MC_cur, int KC_cur, int MR)
{
    for (int i = 0; i < MC_cur; i += MR) {
        int mr = MC_cur - i;
        if (mr > MR) mr = MR;

        for (int k = 0; k < KC_cur; k++) {
            int ii;
            for (ii = 0; ii < mr; ii++)
                packed_A[ii] = A[(i + ii) * lda + k];
            /* Zero-pad edge tile */
            for (; ii < MR; ii++)
                packed_A[ii] = 0.0f;
            packed_A += MR;
        }
    }
}

/* ═══════════════════════════════════════════════════
 * Packing Routines — FP64
 * ═══════════════════════════════════════════════════ */

static void pack_B_f64(
    const double * __restrict__ B, int ldb,
    double       * __restrict__ packed_B,
    int KC_cur, int NC_cur, int NR)
{
    for (int j = 0; j < NC_cur; j += NR) {
        int nr = NC_cur - j;
        if (nr > NR) nr = NR;
        for (int k = 0; k < KC_cur; k++) {
            const double *Brow = B + k * ldb + j;
            int jj;
            for (jj = 0; jj < nr; jj++)
                packed_B[jj] = Brow[jj];
            for (; jj < NR; jj++)
                packed_B[jj] = 0.0;
            packed_B += NR;
        }
    }
}

static void pack_A_f64(
    const double * __restrict__ A, int lda,
    double       * __restrict__ packed_A,
    int MC_cur, int KC_cur, int MR)
{
    for (int i = 0; i < MC_cur; i += MR) {
        int mr = MC_cur - i;
        if (mr > MR) mr = MR;
        for (int k = 0; k < KC_cur; k++) {
            int ii;
            for (ii = 0; ii < mr; ii++)
                packed_A[ii] = A[(i + ii) * lda + k];
            for (; ii < MR; ii++)
                packed_A[ii] = 0.0;
            packed_A += MR;
        }
    }
}

/* ═══════════════════════════════════════════════════
 * Micro-Kernel Dispatch (with edge handling)
 * ═══════════════════════════════════════════════════ */

static inline void dispatch_sgemm(
    const float *packed_A, const float *packed_B,
    float *C, int KC_cur, int ldc,
    float alpha, float beta,
    int mr, int nr, int MR, int NR)
{
    if (mr == MR && nr == NR) {
        vcgemm_ukr_sgemm_6x16(packed_A, packed_B, C,
                                KC_cur, ldc, alpha, beta);
    } else {
        vcgemm_ukr_sgemm_edge(packed_A, packed_B, C,
                               KC_cur, ldc, alpha, beta, mr, nr);
    }
}

static inline void dispatch_dgemm(
    const double *packed_A, const double *packed_B,
    double *C, int KC_cur, int ldc,
    double alpha, double beta,
    int mr, int nr, int MR, int NR)
{
    if (mr == MR && nr == NR) {
        vcgemm_ukr_dgemm_6x8(packed_A, packed_B, C,
                               KC_cur, ldc, alpha, beta);
    } else {
        vcgemm_ukr_dgemm_edge(packed_A, packed_B, C,
                               KC_cur, ldc, alpha, beta, mr, nr);
    }
}

/* ═══════════════════════════════════════════════════
 * SGEMM — FP32 GEMM Driver
 * ═══════════════════════════════════════════════════ */

int vcgemm_sgemm(
    char transa, char transb,
    int M, int N, int K,
    float alpha,
    const float *A, int lda,
    const float *B, int ldb,
    float beta,
    float *C, int ldc)
{
    /* ── Validation ──────────────────────────────── */
    if (!validate_trans(transa) || !validate_trans(transb))
        return VCGEMM_ERR_TRANS;
    if (M <= 0 || N <= 0 || K <= 0)
        return VCGEMM_ERR_DIM;
    if (!A || !B || !C)
        return VCGEMM_ERR_NULL;

    /* Check leading dimensions */
    if (!is_trans(transa) && lda < K) return VCGEMM_ERR_LDA;
    if ( is_trans(transa) && lda < M) return VCGEMM_ERR_LDA;
    if (!is_trans(transb) && ldb < N) return VCGEMM_ERR_LDA;
    if ( is_trans(transb) && ldb < K) return VCGEMM_ERR_LDA;
    if (ldc < N) return VCGEMM_ERR_LDA;

    /* TODO: transpose support — for now only 'N','n' */
    /* Transpose would require different packing or
     * pre-transposing into a temporary buffer */

    vcgemm_init_once();

    /* ── Quick exit ──────────────────────────────── */
    if (alpha == 0.0f) {
        if (beta == 0.0f) {
            for (int i = 0; i < M; i++)
                memset(C + i * ldc, 0, N * sizeof(float));
        } else if (beta != 1.0f) {
            for (int i = 0; i < M; i++)
                for (int j = 0; j < N; j++)
                    C[i * ldc + j] *= beta;
        }
        return VCGEMM_SUCCESS;
    }

    /* ── Tile dimensions ─────────────────────────── */
    const int MC = g_tiles_f32.MC;
    const int NC = g_tiles_f32.NC;
    const int KC = g_tiles_f32.KC;
    const int MR = g_tiles_f32.MR;
    const int NR = g_tiles_f32.NR;

    /* ── Allocate shared packed_B ─────────────────── */
    /* Clamp to actual matrix dimensions to avoid over-allocation */
    int NC_eff = N < NC ? N : NC;
    int KC_eff = K < KC ? K : KC;
    /* Round NC_eff up to NR multiple for packer alignment */
    NC_eff = ((NC_eff + NR - 1) / NR) * NR;

    size_t pack_b_size = (size_t)KC_eff * NC_eff * sizeof(float);
    float *packed_B = (float*)vcgemm_alloc(pack_b_size, 64, g_use_huge);
    if (!packed_B) return VCGEMM_ERR_NULL;

    /* Thread policy: bypass OpenMP for small matrices */
    int nt = vcgemm_effective_threads(M, N, K, MC);

    /* ── Timing setup ────────────────────────────── */
    double t_total_start = 0, t_pack_b = 0, t_pack_a = 0, t_compute = 0;
    if (g_timing_enabled) t_total_start = _clock_ns();

    /* ── 5-Loop BLIS Algorithm ───────────────────── */

    /* Loop 5: iterate over NC-wide column panels of B */
    for (int jc = 0; jc < N; jc += NC) {
        int NC_cur = N - jc;
        if (NC_cur > NC) NC_cur = NC;

        /* Loop 4: iterate over KC-deep panels */
        for (int pc = 0; pc < K; pc += KC) {
            int KC_cur = K - pc;
            if (KC_cur > KC) KC_cur = KC;

            double _tb0 = g_timing_enabled ? _clock_ns() : 0;

            /* Pack B panel: B[pc:pc+KC, jc:jc+NC] → packed_B
             * This goes into L3 (shared across all cores) */
            pack_B_f32(B + pc * ldb + jc, ldb,
                       packed_B, KC_cur, NC_cur, NR);

            if (g_timing_enabled) t_pack_b += _clock_ns() - _tb0;

            /* Loop 3: iterate over MC-tall row panels of A
             * THIS IS THE PARALLEL LOOP — each thread gets
             * its own MC-range and its own packed_A in L2. */
            #pragma omp parallel for schedule(static) num_threads(nt) \
                reduction(+:t_pack_a,t_compute)
            for (int ic = 0; ic < M; ic += MC) {
                int MC_cur = M - ic;
                if (MC_cur > MC) MC_cur = MC;

                /* Thread-local packed_A buffer (reused via pool) */
                size_t pack_a_size = (size_t)MC * KC * sizeof(float);
                float *packed_A = (float*)vcgemm_get_pack_a_buf(
                    pack_a_size, g_use_huge);

                double _ta0 = g_timing_enabled ? _clock_ns() : 0;

                /* Pack A panel: A[ic:ic+MC, pc:pc+KC] → packed_A
                 * This goes into this thread's L2 (private) */
                pack_A_f32(A + ic * lda + pc, lda,
                           packed_A, MC_cur, KC_cur, MR);

                if (g_timing_enabled) t_pack_a += _clock_ns() - _ta0;

                /* Beta handling: on first K-panel (pc==0) use
                 * the user's beta. On subsequent panels, accumulate
                 * with beta=1.0 to avoid overwriting partial sums. */
                float beta_cur = (pc == 0) ? beta : 1.0f;

                double _tc0 = g_timing_enabled ? _clock_ns() : 0;

                /* Loop 2: iterate over NR-wide micro-panels of B */
                for (int jr = 0; jr < NC_cur; jr += NR) {
                    int nr = NC_cur - jr;
                    if (nr > NR) nr = NR;

                    /* Loop 1: iterate over MR-tall micro-panels of A */
                    for (int ir = 0; ir < MC_cur; ir += MR) {
                        int mr = MC_cur - ir;
                        if (mr > MR) mr = MR;

                        /* Dispatch to AVX2 or edge kernel */
                        dispatch_sgemm(
                            packed_A + ir * KC_cur,
                            packed_B + jr * KC_cur,
                            C + (ic + ir) * ldc + (jc + jr),
                            KC_cur, ldc, alpha, beta_cur,
                            mr, nr, MR, NR);
                    }
                }

                if (g_timing_enabled) t_compute += _clock_ns() - _tc0;
            } /* end parallel for (ic) */
        } /* end pc loop */
    } /* end jc loop */

    /* ── Record timing ───────────────────────────── */
    if (g_timing_enabled) {
        double t_total = _clock_ns() - t_total_start;
        g_last_timing.total_ns   = t_total;
        g_last_timing.pack_b_ns  = t_pack_b;
        g_last_timing.pack_a_ns  = t_pack_a;
        g_last_timing.compute_ns = t_compute;
        g_last_timing.valid      = 1;
    }

    vcgemm_free(packed_B, pack_b_size, g_use_huge);
    return VCGEMM_SUCCESS;
}

/* ═══════════════════════════════════════════════════
 * DGEMM — FP64 GEMM Driver
 * ═══════════════════════════════════════════════════ */

int vcgemm_dgemm(
    char transa, char transb,
    int M, int N, int K,
    double alpha,
    const double *A, int lda,
    const double *B, int ldb,
    double beta,
    double *C, int ldc)
{
    if (!validate_trans(transa) || !validate_trans(transb))
        return VCGEMM_ERR_TRANS;
    if (M <= 0 || N <= 0 || K <= 0)
        return VCGEMM_ERR_DIM;
    if (!A || !B || !C)
        return VCGEMM_ERR_NULL;
    if (!is_trans(transa) && lda < K) return VCGEMM_ERR_LDA;
    if ( is_trans(transa) && lda < M) return VCGEMM_ERR_LDA;
    if (!is_trans(transb) && ldb < N) return VCGEMM_ERR_LDA;
    if ( is_trans(transb) && ldb < K) return VCGEMM_ERR_LDA;
    if (ldc < N) return VCGEMM_ERR_LDA;

    vcgemm_init_once();

    if (alpha == 0.0) {
        if (beta == 0.0) {
            for (int i = 0; i < M; i++)
                memset(C + i * ldc, 0, N * sizeof(double));
        } else if (beta != 1.0) {
            for (int i = 0; i < M; i++)
                for (int j = 0; j < N; j++)
                    C[i * ldc + j] *= beta;
        }
        return VCGEMM_SUCCESS;
    }

    const int MC = g_tiles_f64.MC;
    const int NC = g_tiles_f64.NC;
    const int KC = g_tiles_f64.KC;
    const int MR = g_tiles_f64.MR;
    const int NR = g_tiles_f64.NR;

    int NC_eff = N < NC ? N : NC;
    int KC_eff = K < KC ? K : KC;
    NC_eff = ((NC_eff + NR - 1) / NR) * NR;

    size_t pack_b_size = (size_t)KC_eff * NC_eff * sizeof(double);
    double *packed_B = (double*)vcgemm_alloc(pack_b_size, 64, g_use_huge);
    if (!packed_B) return VCGEMM_ERR_NULL;

    int nt = vcgemm_effective_threads(M, N, K, MC);

    for (int jc = 0; jc < N; jc += NC) {
        int NC_cur = N - jc;
        if (NC_cur > NC) NC_cur = NC;

        for (int pc = 0; pc < K; pc += KC) {
            int KC_cur = K - pc;
            if (KC_cur > KC) KC_cur = KC;

            pack_B_f64(B + pc * ldb + jc, ldb,
                       packed_B, KC_cur, NC_cur, NR);

            #pragma omp parallel for schedule(static) num_threads(nt)
            for (int ic = 0; ic < M; ic += MC) {
                int MC_cur = M - ic;
                if (MC_cur > MC) MC_cur = MC;

                size_t pack_a_size = (size_t)MC * KC * sizeof(double);
                double *packed_A = (double*)vcgemm_get_pack_a_buf(
                    pack_a_size, g_use_huge);

                pack_A_f64(A + ic * lda + pc, lda,
                           packed_A, MC_cur, KC_cur, MR);

                double beta_cur = (pc == 0) ? beta : 1.0;

                for (int jr = 0; jr < NC_cur; jr += NR) {
                    int nr = NC_cur - jr;
                    if (nr > NR) nr = NR;

                    for (int ir = 0; ir < MC_cur; ir += MR) {
                        int mr = MC_cur - ir;
                        if (mr > MR) mr = MR;

                        dispatch_dgemm(
                            packed_A + ir * KC_cur,
                            packed_B + jr * KC_cur,
                            C + (ic + ir) * ldc + (jc + jr),
                            KC_cur, ldc, alpha, beta_cur,
                            mr, nr, MR, NR);
                    }
                }
            }
        }
    }

    vcgemm_free(packed_B, pack_b_size, g_use_huge);
    return VCGEMM_SUCCESS;
}

/* ═══════════════════════════════════════════════════
 * Public API: Info & Configuration
 * ═══════════════════════════════════════════════════ */

vcgemm_info_t vcgemm_get_info(void) {
    vcgemm_init_once();

    vcgemm_info_t info;
    info.cache       = g_cache;
    info.tiles_fp32  = g_tiles_f32;
    info.tiles_fp64  = g_tiles_f64;
    info.num_threads = g_num_threads;
    info.huge_pages  = g_use_huge;
    info.compiler_info =
#if defined(__GNUC__) && !defined(__clang__)
        "gcc " __VERSION__
#elif defined(__clang__)
        "clang " __clang_version__
#else
        "unknown"
#endif
    ;
    return info;
}

void vcgemm_set_num_threads(int n) {
    vcgemm_init_once();
    if (n < 1) n = 1;
    if (n > g_cache.num_cores) n = g_cache.num_cores;
    g_num_threads = n;
    omp_set_num_threads(n);
}

/* ═══════════════════════════════════════════════════
 * Timing API (S7.1)
 * ═══════════════════════════════════════════════════ */

vcgemm_timing_t vcgemm_get_timing(void) {
    return g_last_timing;
}

void vcgemm_set_timing(int enable) {
    g_timing_enabled = enable;
    if (!enable) {
        memset(&g_last_timing, 0, sizeof(g_last_timing));
    }
}
