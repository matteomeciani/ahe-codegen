#ifndef BENCHMARK_H
#define BENCHMARK_H

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <math.h>

#if defined(__x86_64__) || defined(__i386__)
    #include <x86intrin.h>
#endif


/* ============================================================================
 * Cache flushing
 *
 * x86:
 *   use CLFLUSH, followed by MFENCE/LFENCE.
 *
 * AArch64:
 *   keep previous M1 behavior.
 * ============================================================================ */
static inline void flush_memory_range(const void *ptr, size_t length) {
    if (length == 0) return;

    const char *addr = (const char *)ptr;
    const char *end = addr + length;

    /*
     * Align to cache line boundary.
     * We assume 64-byte cache lines, which is fine for this project.
     */
    addr = (const char *)((uintptr_t)addr & ~(uintptr_t)(64 - 1));

#if defined(__x86_64__) || defined(__i386__)

    for (; addr < end; addr += 64) {
        _mm_clflush(addr);
    }

    _mm_mfence();
    _mm_lfence();

#elif defined(__aarch64__)

    for (; addr < end; addr += 64) {
        __asm__ volatile("dc civac, %0" : : "r"(addr) : "memory");
    }

    __asm__ volatile("dsb sy" : : : "memory");
    __asm__ volatile("isb" : : : "memory");

#endif
}


/* ============================================================================
 * Basic mean/std statistics.
 *
 * Kept compatible with your existing function signature.
 * ============================================================================ */
static inline void compute_stats(
    double* data,
    int n,
    double* mean_out,
    double* std_out
) {
    if (n <= 0) {
        *mean_out = NAN;
        *std_out = NAN;
        return;
    }

    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        sum += data[i];
    }

    double mean = sum / (double)n;

    double sq_diff_sum = 0.0;
    for (int i = 0; i < n; i++) {
        double diff = data[i] - mean;
        sq_diff_sum += diff * diff;
    }

    *mean_out = mean;
    *std_out = sqrt(sq_diff_sum / (double)n);
}


/* ============================================================================
 * Optional fuller statistics.
 *
 * Useful for final benchmarking because median/min are often more stable
 * than mean/std.
 * ============================================================================ */
typedef struct {
    double mean;
    double stddev;
    double min;
    double median;
    double max;
} benchmark_stats_t;

static inline int _benchmark_cmp_double(const void *a, const void *b) {
    double x = *(const double *)a;
    double y = *(const double *)b;

    return (x > y) - (x < y);
}

static inline benchmark_stats_t compute_stats_full(double *data, int n) {
    benchmark_stats_t s;

    if (n <= 0) {
        s.mean = NAN;
        s.stddev = NAN;
        s.min = NAN;
        s.median = NAN;
        s.max = NAN;
        return s;
    }

    compute_stats(data, n, &s.mean, &s.stddev);

    double *copy = (double *)malloc((size_t)n * sizeof(double));
    if (!copy) {
        s.min = NAN;
        s.median = NAN;
        s.max = NAN;
        return s;
    }

    for (int i = 0; i < n; ++i) {
        copy[i] = data[i];
    }

    qsort(copy, (size_t)n, sizeof(double), _benchmark_cmp_double);

    s.min = copy[0];
    s.max = copy[n - 1];

    if (n & 1) {
        s.median = copy[n / 2];
    } else {
        s.median = 0.5 * (copy[n / 2 - 1] + copy[n / 2]);
    }

    free(copy);
    return s;
}


/* ============================================================================
 * Anti-dead-code-elimination sink.
 *
 * Fold this into benchmark_global_sink after each measured kernel call so the
 * compiler cannot decide that Y is unused.
 * ============================================================================ */
extern volatile uint64_t benchmark_global_sink;

static inline uint64_t checksum_u8(const uint8_t *data, size_t n) {
    uint64_t s = 0;

    for (size_t i = 0; i < n; ++i) {
        s += (uint64_t)data[i];
    }

    return s;
}

#endif
