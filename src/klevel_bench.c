/*
 * standalone k-level eval harness.  handles G > 256 / uint16 pixels, which the
 * PNG benchmark can't do. for one baked (N, M, R, G) it:
 *   - builds a synthetic image,
 *   - checks every linked kernel against a brute-force AHE oracle
 *     (O(N*M*B^2), independent of G), and
 *   - times each kernel  (median of KB_RUNS, rdtsc cycles + wall clock)
 *
 * compile-time params, all required: KB_N, KB_M, KB_R, KB_G, KB_PIXEL.
 * the kernels have to be generated for the SAME N/M/R/G and pixel type.
 *
 * output: a human table plus machine-readable lines --
 *   RESULT G=<g> R=<r> N=<n> M=<m> kernel=<name> ok=<0|1> cyc=<median> ms=<median>
 */
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "intop_counter.h"
#include "timing.h"

#if defined(__linux__)
#include <sched.h>
#include <unistd.h>
#endif

#ifndef KB_N
#error "KB_N must be defined"
#endif
#ifndef KB_M
#error "KB_M must be defined"
#endif
#ifndef KB_R
#error "KB_R must be defined"
#endif
#ifndef KB_G
#error "KB_G must be defined"
#endif
#ifndef KB_PIXEL
#error "KB_PIXEL must be defined (uint8_t or uint16_t)"
#endif
#ifndef KB_RUNS
#define KB_RUNS 3
#endif
#ifndef KB_CHECK
#define KB_CHECK 1
#endif

typedef KB_PIXEL pixel_t;

#ifdef INTOP_COUNTING
uint64_t intop_count = 0;
#endif

enum { N = KB_N, M = KB_M, R = KB_R };
static const uint64_t G = (uint64_t)KB_G;

/* ---- kernels under test (generated separately, linked in) ----
 * KB_SPARSE_ONLY drops the dense kernels entirely: they cannot even compile at
 * G >= 2^31 (their (int)G macro overflows), so the huge-G feasibility run links
 * only the sparse kernel. */
#ifndef KB_SPARSE_ONLY
#ifdef KB_HAVE_BASELINE_ROW
extern void ahe_kb_baseline_row_by_row(const pixel_t *X, pixel_t *Y);
#endif
/* Best measured G=256 generator path; only linked by the eval script when
 * G == 256 because the fused rank helper is intentionally specialized. */
#ifdef KB_HAVE_FUSED_BEST
extern void ahe_gen_row_fused_sym_mask_best_avx(const pixel_t *X, pixel_t *Y);
#endif
#ifdef KB_HAVE_FUSED_MASK
extern void ahe_gen_row_fused_mask_avx(const pixel_t *X, pixel_t *Y);
#endif
#ifdef KB_HAVE_FUSED_MASK_PAD
extern void ahe_gen_row_fused_mask_pad_avx(const pixel_t *X, pixel_t *Y);
#endif
#ifdef KB_HAVE_AUTO_GRID
extern void ahe_gen_auto_avx(const pixel_t *X, pixel_t *Y);
#endif
#ifdef KB_HAVE_SCAN_COLHIST
extern void ahe_gen_row_avx(const pixel_t *X, pixel_t *Y);          /* scan,   colhist  */
#endif
#ifdef KB_HAVE_BUCKET_K2_COL
extern void ahe_gen_row_bucket_avx(const pixel_t *X, pixel_t *Y);   /* k=2,    colhist  */
#endif
#ifdef KB_HAVE_BUCKET_K3_COL
extern void ahe_gen_row_bucket_k3(const pixel_t *X, pixel_t *Y);    /* k=3,    colhist  */
#endif
#ifdef KB_HAVE_BUCKET_TILED_COL
extern void ahe_gen_row_bucket_tiled(const pixel_t *X, pixel_t *Y); /* k=2, tiled colhist */
#endif
#ifdef KB_HAVE_COL_ZIGZAG
extern void ahe_gen_col_zigzag(const pixel_t *X, pixel_t *Y);       /* scan, rowhist */
#endif
#ifdef KB_HAVE_BUCKET_K2_NOC
extern void ahe_gen_row_nc_bucket_k2(const pixel_t *X, pixel_t *Y); /* k=2, no-colhist  */
#endif
#ifdef KB_HAVE_BUCKET_K3_NOC
extern void ahe_gen_row_nc_bucket_k3(const pixel_t *X, pixel_t *Y); /* k=3, no-colhist  */
#endif
#ifdef KB_HAVE_BUCKET_K4_NOC
extern void ahe_gen_row_nc_bucket_k4(const pixel_t *X, pixel_t *Y); /* k=4, no-colhist  */
#endif
#endif
#ifdef KB_HAVE_SPARSE
extern void ahe_sparse_tree(const pixel_t *X, pixel_t *Y);          /* sparse B*logG    */
#endif
#ifdef KB_HAVE_PARTIAL
extern void ahe_partial_hist_search(const pixel_t *X, pixel_t *Y);  /* partial-hist logB*logG */
#endif
#ifdef KB_HAVE_PARTIAL_OPT
extern void ahe_partial_hist_search_opt(const pixel_t *X, pixel_t *Y);
#endif

static void oracle(const pixel_t *X, pixel_t *Y);  /* fwd-decl; also a timed baseline */

typedef struct { const char *name; void (*fn)(const pixel_t *, pixel_t *); } kern_t;
static kern_t kernels[] = {
    { "naive_scan",     oracle },   /* brute-force O(N*M*B^2), G-independent */
#ifndef KB_SPARSE_ONLY
#ifdef KB_HAVE_BASELINE_ROW
    { "baseline_row_by_row", ahe_kb_baseline_row_by_row },
#endif
#ifdef KB_HAVE_FUSED_BEST
    { "fused_best_g256", ahe_gen_row_fused_sym_mask_best_avx },
#endif
#ifdef KB_HAVE_FUSED_MASK
    { "fused_mask_col", ahe_gen_row_fused_mask_avx },
#endif
#ifdef KB_HAVE_FUSED_MASK_PAD
    { "fused_mask_pad_col", ahe_gen_row_fused_mask_pad_avx },
#endif
#ifdef KB_HAVE_AUTO_GRID
    { "auto_grid",      ahe_gen_auto_avx },
#endif
#ifdef KB_HAVE_SCAN_COLHIST
    { "scan_colhist",   ahe_gen_row_avx },
#endif
#ifdef KB_HAVE_BUCKET_K2_COL
    { "bucket_k2_col",  ahe_gen_row_bucket_avx },
#endif
#ifdef KB_HAVE_BUCKET_K3_COL
    { "bucket_k3_col",  ahe_gen_row_bucket_k3 },
#endif
#ifdef KB_HAVE_BUCKET_TILED_COL
    { "bucket_tiled_col", ahe_gen_row_bucket_tiled },
#endif
#ifdef KB_HAVE_COL_ZIGZAG
    { "col_zigzag",     ahe_gen_col_zigzag },
#endif
#ifdef KB_HAVE_BUCKET_K2_NOC
    { "bucket_k2_noc",  ahe_gen_row_nc_bucket_k2 },
#endif
#ifdef KB_HAVE_BUCKET_K3_NOC
    { "bucket_k3_noc",  ahe_gen_row_nc_bucket_k3 },
#endif
#ifdef KB_HAVE_BUCKET_K4_NOC
    { "bucket_k4_noc",  ahe_gen_row_nc_bucket_k4 },
#endif
#endif
#ifdef KB_HAVE_SPARSE
    { "sparse_blogg",   ahe_sparse_tree },
#endif
#ifdef KB_HAVE_PARTIAL
    { "partial_hist",   ahe_partial_hist_search },
#endif
#ifdef KB_HAVE_PARTIAL_OPT
    { "partial_hist_opt", ahe_partial_hist_search_opt },
#endif
};
enum { NKERN = sizeof(kernels) / sizeof(kernels[0]) };

/* Portable hardware tick counter: serialized TSC on x86, cntvct_el0 on
 * AArch64 (see include/timing.h). On AArch64 these are timebase ticks, not
 * core cycles, but this harness only uses them for relative timing; the ms
 * column (clock_gettime) is exact on both. */
static inline uint64_t rdtsc(void) { return _get_hw_ticks_start(); }

/* Which leaf SIMD backend this translation unit compiled to. The kernels and
 * this harness share CFLAGS, so the whole binary is one backend. */
static const char *simd_backend(void) {
#if defined(__AVX2__)
    return "avx2";
#elif defined(__ARM_NEON)
    return "neon";
#else
    return "scalar";
#endif
}
static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* brute-force AHE oracle: per pixel count window values < and == center,
 * Y = (2*below + equal) * (G-1) / (2*area) -- same scaling as the kernels. */
static void oracle(const pixel_t *X, pixel_t *Y) {
    for (int i = 0; i < N; i++) {
        int rlo = i - R < 0 ? 0 : i - R;
        int rhi = i + R > N - 1 ? N - 1 : i + R;
        for (int j = 0; j < M; j++) {
            int clo = j - R < 0 ? 0 : j - R;
            int chi = j + R > M - 1 ? M - 1 : j + R;
            pixel_t v = X[(size_t)i * M + j];
            uint64_t below = 0, equal = 0, area = 0;
            for (int r = rlo; r <= rhi; r++) {
                const pixel_t *row = X + (size_t)r * M;
                for (int c = clo; c <= chi; c++) {
                    pixel_t x = row[c];
                    below += (x < v);
                    equal += (x == v);
                    area++;
                }
            }
            uint64_t r2 = 2 * below + equal;
            Y[(size_t)i * M + j] = (pixel_t)((r2 * (G - 1)) / (2 * area));
        }
    }
}

static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

int main(int argc, char **argv) {
#if defined(__linux__)
    /* Best-effort pin to the highest allowed core (quieter than core 0). */
    cpu_set_t allowed; CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
        for (int c = CPU_SETSIZE - 1; c >= 0; c--) {
            if (CPU_ISSET(c, &allowed)) {
                cpu_set_t s; CPU_ZERO(&s); CPU_SET(c, &s);
                sched_setaffinity(0, sizeof(s), &s);
                break;
            }
        }
    }
#endif
    size_t npix = (size_t)N * (size_t)M;
    pixel_t *X = malloc(npix * sizeof(pixel_t));
    pixel_t *Y = malloc(npix * sizeof(pixel_t));
    pixel_t *Yref = NULL;
#if KB_CHECK
    Yref = malloc(npix * sizeof(pixel_t));
#endif
    if (!X || !Y
#if KB_CHECK
        || !Yref
#endif
    ) { fprintf(stderr, "alloc failed\n"); return 1; }

    /* Deterministic synthetic image: uniform over [0, G) via a fixed LCG. */
    uint64_t s = 0x243F6A8885A308D3ull;
    for (size_t k = 0; k < npix; k++) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        X[k] = (pixel_t)((s >> 33) % G);
    }

#if KB_CHECK
    fprintf(stderr, "[oracle] computing reference (N=%d M=%d R=%d G=%llu)...\n",
            N, M, R, (unsigned long long)G);
    oracle(X, Yref);
#else
    fprintf(stderr, "[oracle] skipped reference check (N=%d M=%d R=%d G=%llu)\n",
            N, M, R, (unsigned long long)G);
#endif

    printf("# N=%d M=%d R=%d G=%llu pixel=%zu-bit runs=%d check=%d simd=%s\n",
           N, M, R, (unsigned long long)G, sizeof(pixel_t) * 8,
           KB_RUNS, KB_CHECK, simd_backend());
        printf("# %-16s %8s %12s %10s %10s %12s %12s\n",
            "kernel", "correct", "med_cycles", "med_ms", "cyc/pix",
            "intops", "intop/cyc");

    uint64_t cyc[KB_RUNS];
    double ms[KB_RUNS];
    for (int ki = 0; ki < NKERN; ki++) {
        /* optional filter: only run kernels whose name matches an argv token */
        if (argc > 1) {
            int want = 0;
            for (int a = 1; a < argc; a++)
                if (strstr(kernels[ki].name, argv[a])) want = 1;
            if (!want) continue;
        }
        /* warmup + correctness */
        memset(Y, 0, npix * sizeof(pixel_t));
        kernels[ki].fn(X, Y);
        size_t mism = 0;
#if KB_CHECK
        for (size_t k = 0; k < npix; k++) mism += (Y[k] != Yref[k]);
#endif

        uint64_t intops = 0;
        for (int r = 0; r < KB_RUNS; r++) {
            INTOP_RESET();
            uint64_t c0 = rdtsc();
            double t0 = now_sec();
            kernels[ki].fn(X, Y);
            double t1 = now_sec();
            uint64_t c1 = rdtsc();
            cyc[r] = c1 - c0;
            ms[r] = (t1 - t0) * 1e3;
            if (r == 0) intops = INTOP_GET();
        }
        qsort(cyc, KB_RUNS, sizeof(uint64_t), cmp_u64);
        for (int a = 0; a < KB_RUNS - 1; a++)
            for (int b = a + 1; b < KB_RUNS; b++)
                if (ms[b] < ms[a]) { double t = ms[a]; ms[a] = ms[b]; ms[b] = t; }
        uint64_t medc = cyc[KB_RUNS / 2];
        double medms = ms[KB_RUNS / 2];

         double intop_per_cyc = medc ? (double)intops / (double)medc : 0.0;
         printf("  %-16s %8s %12llu %10.3f %10.2f %12llu %12.6f\n",
               kernels[ki].name,
#if KB_CHECK
               mism ? "FAIL" : "ok",
#else
               "timing",
#endif
             (unsigned long long)medc, medms, (double)medc / (double)npix,
             (unsigned long long)intops, intop_per_cyc);
         printf("RESULT G=%llu R=%d N=%d M=%d kernel=%s ok=%d cyc=%llu ms=%.4f intops=%llu simd=%s\n",
               (unsigned long long)G, R, N, M, kernels[ki].name,
             mism ? 0 : 1, (unsigned long long)medc, medms,
             (unsigned long long)intops, simd_backend());
        fflush(stdout);
    }

    free(X); free(Y);
#if KB_CHECK
    free(Yref);
#endif
    return 0;
}
