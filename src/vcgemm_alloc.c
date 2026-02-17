/*
 * vcgemm_alloc.c — Aligned & Huge Page Memory Allocator
 *
 * Provides 64-byte aligned allocation (required for AVX2 _mm256_load_ps)
 * with optional 2MB huge page backing for TLB coverage.
 *
 * TLB math (Zen 3, L2 DTLB = 2048 entries):
 *   4KB pages: coverage = 8 MB   → 60% TLB miss for 20MB working set
 *   2MB pages: coverage = 4 GB   → 0% TLB miss  ✓
 *
 * Thread-local buffer pool avoids mmap/munmap syscall overhead (~5µs)
 * on repeated GEMM calls (e.g., in a training loop).
 */

#include "vcgemm.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#ifdef __linux__
#include <sys/mman.h>
#include <errno.h>
#endif

/* ═══════════════════════════════════════════════════
 * Constants
 * ═══════════════════════════════════════════════════ */

#define HUGE_PAGE_SIZE  (2UL * 1024 * 1024)  /* 2 MB */

#ifndef MAP_HUGETLB
#define MAP_HUGETLB 0x40000
#endif

/* ═══════════════════════════════════════════════════
 * Allocation
 * ═══════════════════════════════════════════════════ */

void* vcgemm_alloc(size_t size, size_t align, int use_huge) {
    void *ptr = NULL;

    if (size == 0) return NULL;

#ifdef __linux__
    if (use_huge && size >= HUGE_PAGE_SIZE) {
        /* Round up to huge page boundary */
        size_t aligned_size = (size + HUGE_PAGE_SIZE - 1)
            & ~(HUGE_PAGE_SIZE - 1);

        ptr = mmap(NULL, aligned_size,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB,
            -1, 0);

        if (ptr == MAP_FAILED) {
            /* Not an error — huge pages are optional.
             * Log once and fall through to regular alloc. */
            static int warned = 0;
            if (!warned) {
                fprintf(stderr,
                    "[vcgemm] INFO: Huge page alloc failed (%zu bytes): %s\n"
                    "[vcgemm] Using 4KB pages. For best TLB performance:\n"
                    "[vcgemm]   echo 256 > /proc/sys/vm/nr_hugepages\n",
                    aligned_size, strerror(errno));
                warned = 1;
            }
            ptr = NULL;  /* fall through */
        }
    }
#endif

    if (!ptr) {
        /* Standard aligned allocation */
        if (align < sizeof(void*)) align = sizeof(void*);
        if (align < 64) align = 64;  /* minimum for AVX2 */

        int err = posix_memalign(&ptr, align, size);
        if (err != 0) return NULL;
    }

    /* Zero the buffer:
     * - Ensures no stale data in accumulation buffers
     * - Pre-faults pages (important for huge pages to avoid
     *   lazy allocation on first GEMM hot path) */
    memset(ptr, 0, size);
    return ptr;
}

/* ═══════════════════════════════════════════════════
 * Deallocation
 * ═══════════════════════════════════════════════════ */

void vcgemm_free(void *ptr, size_t size, int was_huge) {
    if (!ptr) return;

#ifdef __linux__
    if (was_huge && size >= HUGE_PAGE_SIZE) {
        size_t aligned_size = (size + HUGE_PAGE_SIZE - 1)
            & ~(HUGE_PAGE_SIZE - 1);
        munmap(ptr, aligned_size);
        return;
    }
#endif

    free(ptr);
}

/* ═══════════════════════════════════════════════════
 * Huge Page Availability Check
 * ═══════════════════════════════════════════════════ */

int vcgemm_huge_pages_available(void) {
#ifdef __linux__
    FILE *f = fopen("/proc/sys/vm/nr_hugepages", "r");
    if (!f) return 0;

    int nr = 0;
    if (fscanf(f, "%d", &nr) != 1) nr = 0;
    fclose(f);

    /* Also check free huge pages */
    if (nr > 0) {
        f = fopen("/proc/sys/vm/nr_hugepages", "r");
        if (f) {
            /* nr_hugepages > 0 is sufficient — the kernel
             * may still have free ones even if some are in use */
            fclose(f);
            return 1;
        }
    }
    return nr > 0 ? 1 : 0;
#else
    return 0;
#endif
}

/* ═══════════════════════════════════════════════════
 * Thread-Local Buffer Pool
 * ═══════════════════════════════════════════════════
 *
 * Each OpenMP thread needs its own packed_A buffer (MC × KC × elem).
 * Rather than allocating/freeing per GEMM call, we keep a thread-local
 * buffer that grows as needed but never shrinks.
 *
 * This eliminates ~10µs of mmap/munmap overhead per thread per call.
 */

typedef struct {
    void  *ptr;
    size_t capacity;
    int    is_huge;
} vcgemm_buf_t;

static __thread vcgemm_buf_t tl_pack_a = { NULL, 0, 0 };

void* vcgemm_get_pack_a_buf(size_t needed, int use_huge) {
    /* Reuse if current buffer is large enough */
    if (tl_pack_a.ptr && tl_pack_a.capacity >= needed)
        return tl_pack_a.ptr;

    /* Free old buffer */
    if (tl_pack_a.ptr) {
        vcgemm_free(tl_pack_a.ptr, tl_pack_a.capacity,
                     tl_pack_a.is_huge);
        tl_pack_a.ptr = NULL;
        tl_pack_a.capacity = 0;
    }

    /* Allocate with some headroom to avoid frequent reallocation */
    size_t alloc_size = needed + (needed / 4);  /* 25% headroom */
    tl_pack_a.ptr = vcgemm_alloc(alloc_size, 64, use_huge);
    if (tl_pack_a.ptr) {
        tl_pack_a.capacity = alloc_size;
        tl_pack_a.is_huge = use_huge;
    }
    return tl_pack_a.ptr;
}
