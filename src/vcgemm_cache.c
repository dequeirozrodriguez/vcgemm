/*
 * vcgemm_cache.c — Cache Topology Detection & Tile Calculation
 *
 * Detects CPU cache hierarchy via /sys/devices/system/cpu/
 * and computes optimal tile dimensions (MC, NC, KC) for
 * the BLIS 5-loop algorithm.
 *
 * Key insight: On the 5700X3D with 96MB L3, we can use
 * NC=8192 (vs ~2048 on generic 32MB L3), meaning the packed
 * B panel is 16MB and stays fully L3-resident.
 */

#include "vcgemm.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* ═══════════════════════════════════════════════════
 * /sys Interface
 * ═══════════════════════════════════════════════════ */

static size_t read_sys_cache_size(int index) {
    char path[128];
    snprintf(path, sizeof(path),
        "/sys/devices/system/cpu/cpu0/cache/index%d/size", index);

    FILE *f = fopen(path, "r");
    if (!f) return 0;

    char buf[32];
    if (!fgets(buf, sizeof(buf), f)) { fclose(f); return 0; }
    fclose(f);

    size_t val = strtoul(buf, NULL, 10);
    /* Handle K/M suffix */
    if (strchr(buf, 'K') || strchr(buf, 'k')) val *= 1024;
    if (strchr(buf, 'M') || strchr(buf, 'm')) val *= 1024 * 1024;
    return val;
}

static int read_sys_core_count(void) {
    /* Count unique physical core IDs */
    FILE *f = fopen("/sys/devices/system/cpu/possible", "r");
    if (f) {
        char buf[64];
        if (fgets(buf, sizeof(buf), f)) {
            fclose(f);
            /* Format: "0-N" → N+1 logical CPUs */
            char *dash = strchr(buf, '-');
            if (dash) {
                int max_cpu = atoi(dash + 1);
                /* Assume SMT-2: physical = logical / 2 */
                return (max_cpu + 1) / 2;
            }
        } else {
            fclose(f);
        }
    }

    /* Fallback: count "processor" lines in /proc/cpuinfo */
    f = fopen("/proc/cpuinfo", "r");
    if (f) {
        char line[256];
        int count = 0;
        while (fgets(line, sizeof(line), f))
            if (strncmp(line, "processor", 9) == 0) count++;
        fclose(f);
        if (count > 0) return count / 2;  /* SMT-2 assumption */
    }

    return 8;  /* safe default for 5700X3D */
}

/* ═══════════════════════════════════════════════════
 * Cache Detection
 * ═══════════════════════════════════════════════════ */

vcgemm_cache_info_t vcgemm_detect_cache(void) {
    vcgemm_cache_info_t info;
    memset(&info, 0, sizeof(info));

    /*
     * /sys cache indices (typical AMD):
     *   index0 = L1 data
     *   index1 = L1 instruction
     *   index2 = L2 unified
     *   index3 = L3 unified
     */
    info.l1d_size = read_sys_cache_size(0);
    info.l2_size  = read_sys_cache_size(2);
    info.l3_size  = read_sys_cache_size(3);
    info.line_size = 64;
    info.num_cores = read_sys_core_count();
    info.l3_shared = 1;   /* single CCD on 5700X3D */

    /* Environment variable overrides (for testing/portability) */
    const char *env;
    if ((env = getenv("VCGEMM_L1_SIZE")) != NULL)
        info.l1d_size = strtoul(env, NULL, 10);
    if ((env = getenv("VCGEMM_L2_SIZE")) != NULL)
        info.l2_size = strtoul(env, NULL, 10);
    if ((env = getenv("VCGEMM_L3_SIZE")) != NULL)
        info.l3_size = strtoul(env, NULL, 10);
    if ((env = getenv("VCGEMM_NUM_CORES")) != NULL)
        info.num_cores = atoi(env);

    /* Sanity defaults if detection failed */
    if (info.l1d_size == 0) info.l1d_size = 32768;         /* 32 KB  */
    if (info.l2_size  == 0) info.l2_size  = 524288;         /* 512 KB */
    if (info.l3_size  == 0) info.l3_size  = 100663296;      /* 96 MB  */
    if (info.num_cores <= 0) info.num_cores = 8;

    return info;
}

/* ═══════════════════════════════════════════════════
 * Tile Calculation — FP32
 * ═══════════════════════════════════════════════════
 *
 * Constraints:
 *   packed_A (per thread): MC × KC × sizeof(float) ≤ L2
 *   packed_B (shared):     KC × NC × sizeof(float) ≤ L3 − all_packed_A
 *   MC must be a multiple of MR (6)
 *   NC must be a multiple of NR (16)
 *   KC must be a multiple of 8 (for unrolled K-loop)
 */

vcgemm_tile_dims_t vcgemm_compute_tiles_f32(
    const vcgemm_cache_info_t *cache)
{
    vcgemm_tile_dims_t t;
    const int elem = 4;  /* sizeof(float) */

    /* Fixed by register tile: MR=6, NR=16 for AVX2 FP32 */
    t.MR = 6;
    t.NR = 16;

    /*
     * MC: row panel height (multiple of MR)
     * Target: MC × KC × elem ≈ L2 per core
     * Start with MC = MR × round(sqrt(L2 / elem) / MR)
     */
    int mc_raw = (int)sqrt((double)cache->l2_size / elem);
    t.MC = t.MR * ((mc_raw + t.MR - 1) / t.MR);
    if (t.MC > 384) t.MC = 384;   /* cap for register pressure */
    if (t.MC < t.MR) t.MC = t.MR;

    /*
     * KC: panel depth, constrained by L2
     * MC × KC × elem ≤ L2 per core
     */
    t.KC = (int)(cache->l2_size / ((size_t)t.MC * elem));
    t.KC = (t.KC / 8) * 8;  /* round down to multiple of 8 */
    if (t.KC < 64) t.KC = 64;
    if (t.KC > 2048) t.KC = 2048;  /* sanity cap */

    /*
     * NC: column panel width (multiple of NR)
     * KC × NC × elem ≤ L3_usable
     * L3_usable = L3_total − num_cores × MC × KC × elem (space for all packed_A)
     *
     * This is where the V-Cache advantage is realized:
     *   32MB L3 → NC ≈ 1536 (packed_B = 3 MB)
     *   96MB L3 → NC ≈ 8192 (packed_B = 16 MB)  ← 5.3× larger tiles!
     */
    size_t l3_used_by_A = (size_t)cache->num_cores * t.MC * t.KC * elem;
    size_t l3_avail;
    if (cache->l3_size > l3_used_by_A + 1024 * 1024) {
        l3_avail = cache->l3_size - l3_used_by_A;
    } else {
        /* If L3 is very small, use half for B */
        l3_avail = cache->l3_size / 2;
    }

    t.NC = (int)(l3_avail / ((size_t)t.KC * elem));
    t.NC = t.NR * (t.NC / t.NR);  /* round down to NR multiple */
    if (t.NC < t.NR) t.NC = t.NR;
    /* Cap NC so packed_B doesn't exceed ~75% of available L3.
     * This leaves headroom for OS/stack/other data. */
    int nc_cap = (int)((l3_avail * 3 / 4) / ((size_t)t.KC * elem));
    nc_cap = t.NR * (nc_cap / t.NR);
    if (nc_cap < t.NR) nc_cap = t.NR;
    if (t.NC > nc_cap) t.NC = nc_cap;

    return t;
}

/* ═══════════════════════════════════════════════════
 * Tile Calculation — FP64
 * ═══════════════════════════════════════════════════ */

vcgemm_tile_dims_t vcgemm_compute_tiles_f64(
    const vcgemm_cache_info_t *cache)
{
    vcgemm_tile_dims_t t;
    const int elem = 8;  /* sizeof(double) */

    t.MR = 6;
    t.NR = 8;   /* 4 doubles per YMM × 2 = 8 */

    int mc_raw = (int)sqrt((double)cache->l2_size / elem);
    t.MC = t.MR * ((mc_raw + t.MR - 1) / t.MR);
    if (t.MC > 192) t.MC = 192;
    if (t.MC < t.MR) t.MC = t.MR;

    t.KC = (int)(cache->l2_size / ((size_t)t.MC * elem));
    t.KC = (t.KC / 8) * 8;
    if (t.KC < 64) t.KC = 64;
    if (t.KC > 2048) t.KC = 2048;

    size_t l3_used_by_A = (size_t)cache->num_cores * t.MC * t.KC * elem;
    size_t l3_avail;
    if (cache->l3_size > l3_used_by_A + 1024 * 1024) {
        l3_avail = cache->l3_size - l3_used_by_A;
    } else {
        l3_avail = cache->l3_size / 2;
    }

    t.NC = (int)(l3_avail / ((size_t)t.KC * elem));
    t.NC = t.NR * (t.NC / t.NR);
    if (t.NC < t.NR) t.NC = t.NR;
    int nc_cap_d = (int)((l3_avail * 3 / 4) / ((size_t)t.KC * elem));
    nc_cap_d = t.NR * (nc_cap_d / t.NR);
    if (nc_cap_d < t.NR) nc_cap_d = t.NR;
    if (t.NC > nc_cap_d) t.NC = nc_cap_d;

    return t;
}
