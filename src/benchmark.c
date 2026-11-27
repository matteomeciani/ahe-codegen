/*
 * Benchmarking code for adaptive histogram equalization (AHE) implementations
 */

#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <ahe.h>
#include <png.h>
#include <string.h>
#include <limits.h>
#include <ctype.h>
#include <signal.h>
#include <setjmp.h>
#include <unistd.h>
#include <time.h>

#if defined(__linux__) && (defined(__x86_64__) || defined(__i386__))
#include <sched.h>
#include <unistd.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <linux/perf_event.h>
#define LINUX_PMU_ENABLED 1
#else
#define LINUX_PMU_ENABLED 0
#endif

#ifndef AHE_BENCH_CPU
#define AHE_BENCH_CPU 6
#endif

#include <sys/mman.h>
#if defined(__APPLE__)
#include <mach/vm_statistics.h>
#endif

#include "timing.h"
#include "benchmark.h"
#include "utils.h"
#include "intop_counter.h"

#ifndef AHE_USE_GENERATED_KERNEL
#define AHE_USE_GENERATED_KERNEL 0
#endif

#if AHE_USE_GENERATED_KERNEL
#include "ahe_generated_suite.h"
#endif

volatile uint64_t benchmark_global_sink = 0;

#ifndef AHE_ENABLE_BENCH_CORRECTNESS
#define AHE_ENABLE_BENCH_CORRECTNESS 0
#endif

/* ---------------------------------------------------------------------------
 * PMU support (Apple Silicon only, requires sudo)
 *
 * Uncomment out this line to enable the use of the Performance Monitoring Unit (PMU).
 * This is only available on ARM and requires sudo privileges on macOS.
 * 
 * ------------------------------------------------------------------------- */
#define PMU

#if defined(__APPLE__) && defined(__aarch64__) && defined(PMU)
#include "kperf.h"
#define PMU_ENABLED 1
#else
#define PMU_ENABLED 0
#endif



#ifndef NUM_RANDOM_TESTS
#define NUM_RANDOM_TESTS 30
#endif

#ifndef NUM_WARMUP_RUNS
#define NUM_WARMUP_RUNS 0
#endif

/* Which leaf SIMD backend this build compiled to. Generated kernels and this
 * harness share CFLAGS, so the whole binary is one backend. */
static const char *ahe_simd_backend(void) {
#if defined(__AVX2__)
    return "avx2";
#elif defined(__ARM_NEON)
    return "neon";
#else
    return "scalar";
#endif
}

#ifndef NUM_RUNS
#define NUM_RUNS 1
#endif

/* Per-phase wall-clock budget. A cold or warm phase is killed once it exceeds
 * this many seconds (so a variant's cold+warm phases together cap at 2x this).
 * A single in-progress run is interrupted mid-execution via SIGALRM. */
#ifndef PHASE_TIME_BUDGET_SECONDS
#define PHASE_TIME_BUDGET_SECONDS 120
#endif

#ifndef VERIFY_N
#define VERIFY_N 256   // fixed verification image height (intentionally small)
#endif
#ifndef VERIFY_M
#define VERIFY_M 256   // fixed verification image width  (intentionally small)
#endif
#ifndef VERIFY_R
#define VERIFY_R 5     // fixed verification radius
#endif
#ifndef VERIFY_G
#define VERIFY_G 256   // fixed verification gray levels
#endif
#define APPLE_M1_BASE_FREQ_GHZ 3.228
#define APPLE_M1_TICK_FREQ_MHZ 24
#define CACHE_FLUSH_SIZE (64 * 1024 * 1024) // 64MB dummy buffer

// Statistical analysis parameters
#define TARGET_ERROR 0.01   // 1% of mean
#define Z_SCORE 1.96        // for 95% confidence interval

// for terminal coloring
#define TERMINAL_COLOR_RED "\033[0;31m"
#define TERMINAL_COLOR_GREEN "\033[1;32m"
#define TERMINAL_COLOR_BLUE "\033[0;34m"
#define TERMINAL_COLOR_CYAN "\033[0;36m"
#define TERMINAL_COLOR_RESET "\033[0m"

/* -------------------------------------------------------------------------
 * Superpage / huge-page allocation helpers
 *
 * Allocates memory backed by 2MB pages to reduce TLB pressure on large
 * image buffers.  Falls back to plain malloc if the OS denies the request.
 *
 * macOS : mmap fd = VM_FLAGS_SUPERPAGE_SIZE_ANY  (best granule available;
 *          2MB on x86-64, up to 32MB on Apple Silicon)
 * Linux : MAP_HUGETLB | MAP_HUGE_2MB  (requires nr_hugepages > 0)
 * ------------------------------------------------------------------------- */

#define SUPERPAGE_2MB (2UL * 1024UL * 1024UL)

static size_t sp_align_up(size_t n, size_t align) {
    return (n + align - 1) & ~(align - 1);
}

typedef struct {
    void  *ptr;
    size_t mapped_size;  /* 0 = malloc; >0 = mmap (use munmap) */
} superpage_buf_t;

static superpage_buf_t superpage_alloc(size_t size) {
    superpage_buf_t buf = {NULL, 0};
    size_t mapped = sp_align_up(size, SUPERPAGE_2MB);

#if defined(__APPLE__)
#ifndef VM_FLAGS_SUPERPAGE_SIZE_ANY
#define VM_FLAGS_SUPERPAGE_SIZE_ANY 0x00200000
#endif
/* MAP_ANON / MAP_ANONYMOUS are BSD extensions hidden under strict _POSIX_C_SOURCE */
#ifndef MAP_ANONYMOUS
#ifdef MAP_ANON
#define MAP_ANONYMOUS MAP_ANON
#else
#define MAP_ANONYMOUS 0x1000
#endif
#endif
    void *p = mmap(NULL, mapped, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, VM_FLAGS_SUPERPAGE_SIZE_ANY, 0);
    if (p != MAP_FAILED) {
        buf.ptr = p;
        buf.mapped_size = mapped;
        return buf;
    }
    fprintf(stderr, "[INFO] 2MB superpage mmap failed, using malloc fallback\n");

#elif defined(__linux__)
#ifdef MAP_HUGETLB
    int flags = MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB;
#ifdef MAP_HUGE_2MB
    flags |= MAP_HUGE_2MB;
#endif
    void *p = mmap(NULL, mapped, PROT_READ | PROT_WRITE, flags, -1, 0);
    if (p != MAP_FAILED) {
        buf.ptr = p;
        buf.mapped_size = mapped;
        return buf;
    }
    fprintf(stderr, "[INFO] 2MB hugepage mmap failed "
            "(check /proc/sys/vm/nr_hugepages), using malloc fallback\n");
#endif /* MAP_HUGETLB */
#endif /* __linux__ */

    buf.ptr = malloc(size);
    return buf;  /* mapped_size stays 0 -> caller uses free() */
}

static void superpage_free(superpage_buf_t *buf) {
    if (!buf || !buf->ptr) return;
    if (buf->mapped_size)
        munmap(buf->ptr, buf->mapped_size);
    else
        free(buf->ptr);
    buf->ptr = NULL;
    buf->mapped_size = 0;
}

static int compare_doubles(const void *a, const void *b) {
    double arg1 = *(const double*)a;
    double arg2 = *(const double*)b;
    if (arg1 < arg2) return -1;
    if (arg1 > arg2) return 1;
    return 0;
}

static double median_sorted(const double *data, int n) {
    if (n <= 0) return NAN;

    if (n & 1) {
        return data[n / 2];
    }

    return 0.5 * (data[n / 2 - 1] + data[n / 2]);
}

typedef struct {
    double cycles_median;
    double seconds_median;
    double pmu_cycles_median;
    double pmu_ref_cycles_median;
    double pmu_instructions_median;
    double pmu_running_ratio_median;
    double ipc;
    int has_pmu;
    int has_intop;
    int timed_out;
    int has_data;   /* >=1 measured run completed (medians are valid) */
    uint64_t intop_count;
} bench_result_t;

typedef struct {
    const char *name;
    ahe_func function;
    int is_generated;
} benchmark_impl_t;

#if LINUX_PMU_ENABLED
typedef struct {
    int leader_fd;
    int ref_fd;
    int instr_fd;
} linux_pmu_group_t;

typedef struct {
    uint64_t cycles;
    uint64_t ref_cycles;
    uint64_t instructions;
    double running_ratio;
} linux_pmu_counts_t;

static long linux_perf_event_open(struct perf_event_attr *hw_event,
                                  pid_t pid, int cpu, int group_fd,
                                  unsigned long flags) {
    return syscall(SYS_perf_event_open, hw_event, pid, cpu, group_fd, flags);
}

static int read_int_file(const char *path, int *out) {
    char buf[64];
    int fd = open(path, O_RDONLY);
    if (fd < 0) return 0;
    ssize_t n = read(fd, buf, sizeof(buf) - 1);
    close(fd);
    if (n <= 0) return 0;
    buf[n] = '\0';
    char *end = NULL;
    long v = strtol(buf, &end, 10);
    if (end == buf) return 0;
    *out = (int)v;
    return 1;
}

static void linux_pmu_close(linux_pmu_group_t *pmu) {
    if (pmu->instr_fd >= 0) close(pmu->instr_fd);
    if (pmu->ref_fd >= 0) close(pmu->ref_fd);
    if (pmu->leader_fd >= 0) close(pmu->leader_fd);
    pmu->leader_fd = pmu->ref_fd = pmu->instr_fd = -1;
}

static int linux_pmu_open_event(uint32_t type, uint64_t config,
                                int group_fd, int disabled) {
    struct perf_event_attr pe;
    memset(&pe, 0, sizeof(pe));
    pe.type = type;
    pe.size = sizeof(pe);
    pe.config = config;
    pe.disabled = disabled;
    pe.exclude_kernel = 1;
    pe.exclude_hv = 1;
    pe.inherit = 0;
    pe.read_format = PERF_FORMAT_GROUP |
                     PERF_FORMAT_TOTAL_TIME_ENABLED |
                     PERF_FORMAT_TOTAL_TIME_RUNNING;
    return (int)linux_perf_event_open(&pe, 0, -1, group_fd, 0);
}

static int linux_pmu_open(linux_pmu_group_t *pmu) {
    pmu->leader_fd = pmu->ref_fd = pmu->instr_fd = -1;

    uint32_t type = PERF_TYPE_HARDWARE;
    uint64_t cycles_config = PERF_COUNT_HW_CPU_CYCLES;
    uint64_t ref_config = PERF_COUNT_HW_REF_CPU_CYCLES;
    uint64_t instr_config = PERF_COUNT_HW_INSTRUCTIONS;

    int cpu_core_type = 0;
    if (read_int_file("/sys/bus/event_source/devices/cpu_core/type",
                      &cpu_core_type)) {
        /* Intel hybrid PMU encoding from cpu_core/events:
         *   cpu-cycles   event=0x3c
         *   ref-cycles   event=0x3c,umask=0x01
         *   instructions event=0xc0
         */
        type = (uint32_t)cpu_core_type;
        cycles_config = 0x3c;
        ref_config = 0x013c;
        instr_config = 0xc0;
    }

    pmu->leader_fd = linux_pmu_open_event(type, cycles_config, -1, 1);
    if (pmu->leader_fd < 0) {
        linux_pmu_close(pmu);
        return 0;
    }
    pmu->ref_fd = linux_pmu_open_event(type, ref_config, pmu->leader_fd, 0);
    if (pmu->ref_fd < 0) {
        linux_pmu_close(pmu);
        return 0;
    }
    pmu->instr_fd = linux_pmu_open_event(type, instr_config, pmu->leader_fd, 0);
    if (pmu->instr_fd < 0) {
        linux_pmu_close(pmu);
        return 0;
    }
    return 1;
}

static int linux_pmu_probe(void) {
    linux_pmu_group_t pmu;
    int ok = linux_pmu_open(&pmu);
    linux_pmu_close(&pmu);
    return ok;
}

static int linux_pmu_start(linux_pmu_group_t *pmu) {
    if (ioctl(pmu->leader_fd, PERF_EVENT_IOC_RESET, PERF_IOC_FLAG_GROUP) != 0)
        return 0;
    if (ioctl(pmu->leader_fd, PERF_EVENT_IOC_ENABLE, PERF_IOC_FLAG_GROUP) != 0)
        return 0;
    return 1;
}

static int linux_pmu_stop_read(linux_pmu_group_t *pmu,
                               linux_pmu_counts_t *counts) {
    struct {
        uint64_t nr;
        uint64_t time_enabled;
        uint64_t time_running;
        uint64_t values[3];
    } data;

    if (ioctl(pmu->leader_fd, PERF_EVENT_IOC_DISABLE,
              PERF_IOC_FLAG_GROUP) != 0)
        return 0;

    ssize_t n = read(pmu->leader_fd, &data, sizeof(data));
    if (n < (ssize_t)sizeof(data) || data.nr < 3)
        return 0;

    double scale = 1.0;
    counts->running_ratio = 1.0;
    if (data.time_running > 0 && data.time_enabled > 0) {
        scale = (double)data.time_enabled / (double)data.time_running;
        counts->running_ratio =
            (double)data.time_running / (double)data.time_enabled;
    }

    counts->cycles = (uint64_t)((double)data.values[0] * scale);
    counts->ref_cycles = (uint64_t)((double)data.values[1] * scale);
    counts->instructions = (uint64_t)((double)data.values[2] * scale);
    return 1;
}
#endif

static const char *summary_row_color(const benchmark_impl_t *impl, int is_best) {
    if (is_best) {
        return TERMINAL_COLOR_GREEN;
    }
    if (impl->is_generated) {
        return TERMINAL_COLOR_CYAN;
    }
    return "";
}

static void print_summary_name(const benchmark_impl_t *impl, int is_best) {
    const char *color = summary_row_color(impl, is_best);
    if (*color) {
        printf("%s%-35s%s | ", color, impl->name, TERMINAL_COLOR_RESET);
    } else {
        printf("%-35s | ", impl->name);
    }
}

static void print_summary_metrics_prefix(const benchmark_impl_t *impl, int is_best) {
    const char *color = summary_row_color(impl, is_best);
    if (*color) {
        printf("%s", color);
    }
}

static void print_summary_metrics_suffix(const benchmark_impl_t *impl, int is_best) {
    if (*summary_row_color(impl, is_best)) {
        printf("%s", TERMINAL_COLOR_RESET);
    }
}

static void format_cycles_cell(char *buf, size_t n, int valid, double v) {
    if (valid) snprintf(buf, n, "%.2f", v);
    else       snprintf(buf, n, "TIMEOUT");
}

static void format_seconds_cell(char *buf, size_t n, int valid, double v) {
    if (valid) snprintf(buf, n, "%.6f", v);
    else       snprintf(buf, n, "-");
}

_Static_assert(sizeof(ahe_pixel_t) == sizeof(uint8_t),
               "benchmark PNG path currently supports only uint8_t ahe_pixel_t");

#if AHE_USE_GENERATED_KERNEL
_Static_assert(sizeof(ahe_generated_pixel_t) == sizeof(uint8_t),
               "benchmark PNG path currently supports only uint8_t generated kernels");

#define AHE_GENERATED_DECLARE_ADAPTER(label, function, cdf_strategy, rl_scan, use_lut) \
static void function##_benchmark_adapter(const ahe_pixel_t *X, \
                                         ahe_pixel_t *Y, \
                                         ahe_hist_t *hist, \
                                         int N, \
                                         int M, \
                                         int R, \
                                         uint64_t G) { \
    (void)hist; \
    (void)N; \
    (void)M; \
    (void)R; \
    (void)G; \
    (void)cdf_strategy; \
    (void)rl_scan; \
    (void)use_lut; \
    function((const ahe_generated_pixel_t *)X, \
             (ahe_generated_pixel_t *)Y); \
}
AHE_GENERATED_VARIANTS(AHE_GENERATED_DECLARE_ADAPTER)
#undef AHE_GENERATED_DECLARE_ADAPTER

static int ahe_generated_config_matches(int N, int M, int R, uint64_t G) {
    return N == (int)AHE_GENERATED_N &&
           M == (int)AHE_GENERATED_M &&
           R == (int)AHE_GENERATED_R &&
           G == (uint64_t)AHE_GENERATED_G;
}
#endif

static int g_num_runs = NUM_RUNS;
static int g_num_warmup_runs = NUM_WARMUP_RUNS;

static int parse_positive_int_arg(const char *value, const char *name, int min_value) {
    char *end = NULL;
    long result = strtol(value, &end, 10);

    if (*value == '\0' || *end != '\0' || result < min_value || result > INT_MAX) {
        fprintf(stderr, "Error: %s must be an integer >= %d\n", name, min_value);
        exit(EXIT_FAILURE);
    }

    return (int)result;
}

static int contains_substr_n(const char *haystack, const char *needle, size_t needle_len) {
    if (needle_len == 0) return 0;
    for (const char *p = haystack; *p != '\0'; p++) {
        if (strncmp(p, needle, needle_len) == 0) return 1;
    }
    return 0;
}

static int implementation_matches_filter(const char *name, const char *filter) {
    if (filter == NULL || *filter == '\0') return 1;

    int exact = getenv("AHE_BENCH_FILTER_EXACT") != NULL;
    const char *p = filter;
    while (*p != '\0') {
        while (*p == ',' || isspace((unsigned char)*p)) p++;
        const char *begin = p;
        while (*p != '\0' && *p != ',') p++;
        const char *end = p;
        while (end > begin && isspace((unsigned char)end[-1])) end--;

        if (end <= begin) continue;

        size_t needle_len = (size_t)(end - begin);
        if (exact) {
            if (strlen(name) == needle_len && strncmp(name, begin, needle_len) == 0) {
                return 1;
            }
        } else if (contains_substr_n(name, begin, needle_len)) {
            return 1;
        }
    }

    return 0;
}

#if defined(__linux__) && (defined(__x86_64__) || defined(__i386__))
/* Returns the core actually pinned to, or -1 if the process is left unpinned. */
static int pin_to_core(int core_id) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core_id, &set);

    if (sched_setaffinity(0, sizeof(set), &set) == 0) {
        return core_id;
    }

    /* requested core may not exist (VM with fewer cores, or a restricted
     * cpuset). fall back to the highest allowed core (core 0 fields most
     * IRQs) instead of aborting. */
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
        for (int c = CPU_SETSIZE - 1; c >= 0; c--) {
            if (!CPU_ISSET(c, &allowed)) continue;
            CPU_ZERO(&set);
            CPU_SET(c, &set);
            if (sched_setaffinity(0, sizeof(set), &set) == 0) {
                fprintf(stderr,
                        "[WARN] requested core %d unavailable; pinned to core %d instead.\n",
                        core_id, c);
                return c;
            }
            break;
        }
    }

    /* Could not pin at all - continue unpinned rather than aborting the run
     * (pinning is a noise-reduction optimization, not a correctness need). */
    fprintf(stderr,
            "[WARN] could not pin to any CPU core (%s); running unpinned - "
            "timing variance may be higher.\n",
            strerror(errno));
    return -1;
}
#endif

void calculate_suggested_reps(double *data, int n, double median) {
    if (n < 2) {
        printf("\n[Stats] Need at least 2 runs to suggest reps.\n");
        return;
    }

    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += data[i];
    double mean = sum / n;

    double sq_diff_sum = 0.0;
    for (int i = 0; i < n; i++) {
        sq_diff_sum += (data[i] - mean) * (data[i] - mean);
    }
    double std_dev = sqrt(sq_diff_sum / (n - 1));
    
    double cv = std_dev / mean;

    // Achieved margin of error: half-width of the 95% CI as a fraction of the mean.
    double achieved = Z_SCORE * cv / sqrt((double)n);

    // Minimum samples needed to reach TARGET_ERROR precision at Z_SCORE confidence.
    int n_suggested = (int)ceil(pow((Z_SCORE * std_dev) / (TARGET_ERROR * mean), 2));
    if (n_suggested < 1) n_suggested = 1;

    printf("\n%s--- Statistical Analysis ---%s\n", TERMINAL_COLOR_CYAN, TERMINAL_COLOR_RESET);
    printf("  Median: %.2f cycles\n", median);
    printf("  Relative Std Dev (CV): %.4f%%\n", cv * 100.0);
    printf("  Achieved precision (95%% CI half-width): %.4f%%\n", achieved * 100.0);

    if (achieved < TARGET_ERROR) {
        printf("  Stability: %sEXCELLENT%s (%.4f%% < %.1f%% target with %d runs)\n",
               TERMINAL_COLOR_GREEN, TERMINAL_COLOR_RESET,
               achieved * 100.0, TARGET_ERROR * 100.0, n);
    } else {
        printf("  Stability: %sNOISY%s (%.4f%% > %.1f%% target - run %d times)\n",
               TERMINAL_COLOR_RED, TERMINAL_COLOR_RESET,
               achieved * 100.0, TARGET_ERROR * 100.0, n_suggested);
    }
}

#if AHE_ENABLE_BENCH_CORRECTNESS
static int g_generated_correctness_skipped = 0;

static int verify_implementation(const benchmark_impl_t *impl) {
    int N = VERIFY_N, M = VERIFY_M, R = VERIFY_R;
    uint64_t G = VERIFY_G;
    size_t num_pixels = (size_t)N * (size_t)M;

#if AHE_USE_GENERATED_KERNEL
    if (impl->is_generated && !ahe_generated_config_matches(N, M, R, G)) {
        g_generated_correctness_skipped = 1;
        printf("%s[SKIP]%s local fixed-size correctness check skipped for %s "
               "(generated for %dx%d R=%d G=%llu). Use ITK verification for this shape.\n",
               TERMINAL_COLOR_BLUE, TERMINAL_COLOR_RESET,
               impl->name,
               AHE_GENERATED_N, AHE_GENERATED_M, AHE_GENERATED_R,
               (unsigned long long)AHE_GENERATED_G);
        return 1;
    }
#endif

    uint8_t *X = (uint8_t *)malloc(num_pixels);
    uint8_t *Y_oracle = (uint8_t *)malloc(num_pixels);
    uint8_t *Y_f = (uint8_t *)malloc(num_pixels);
    ahe_hist_t *hist = (ahe_hist_t *)calloc(G, sizeof(ahe_hist_t));

    if (!X || !Y_oracle || !Y_f || !hist) {
        fprintf(stderr, "Error: Failed to allocate verification buffers\n");
        free(X); free(Y_oracle); free(Y_f); free(hist);
        return 0;
    }

    srand(42);
    for (size_t i = 0; i < NUM_RANDOM_TESTS; i++) {
        for (size_t j = 0; j < num_pixels; j++) {
            X[j] = (uint8_t)(rand() % (int)G);
        }

        ahe_baseline_row_by_row(X, Y_oracle, hist, N, M, R, G);
        memset(hist, 0, G * sizeof(ahe_hist_t));
        impl->function(X, Y_f, hist, N, M, R, G);
        memset(hist, 0, G * sizeof(ahe_hist_t));

        for (size_t j = 0; j < num_pixels; j++) {
            if (Y_oracle[j] != Y_f[j]) {
                printf("%s[FAIL]%s local benchmark correctness check failed at pixel %zu\n",
                       TERMINAL_COLOR_RED, TERMINAL_COLOR_RESET, j);
                free(X); free(Y_oracle); free(Y_f); free(hist);
                return 0;
            }
        }
    }

    free(X); free(Y_oracle); free(Y_f); free(hist);
    return 1;
}
#endif

/* ---------------------------------------------------------------------------
 * Per-phase time-budget watchdog
 *
 * SIGALRM fires when a phase's wall-clock budget expires; the handler jumps
 * back out of the (possibly still-running) kernel via siglongjmp so a single
 * slow run can be aborted mid-execution. The alarm is armed only around the
 * kernel call itself, so stdio between runs is never interrupted.
 * ------------------------------------------------------------------------- */
static sigjmp_buf g_bench_timeout_jmp;
static volatile sig_atomic_t g_bench_timed_out = 0;

static void bench_timeout_handler(int sig) {
    (void)sig;
    g_bench_timed_out = 1;
    siglongjmp(g_bench_timeout_jmp, 1);
}

static double monotonic_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

// Runs f(), killing it via SIGALRM if the absolute deadline passes.
// Returns 1 if f completed within the budget, 0 if it was killed.
static int run_kernel_with_deadline(ahe_func f, const uint8_t *X, uint8_t *Y_f,
                                    ahe_hist_t *hist, int N, int M, int R,
                                    uint64_t G, double deadline_sec) {
    double remaining = deadline_sec - monotonic_seconds();
    if (remaining <= 0.0) return 0;

    unsigned int secs = (unsigned int)ceil(remaining);
    if (secs == 0) secs = 1;

    if (sigsetjmp(g_bench_timeout_jmp, 1) != 0) {
        alarm(0);
        return 0;  // killed by SIGALRM
    }
    alarm(secs);
    f(X, Y_f, hist, N, M, R, G);
    alarm(0);
    return 1;
}

// Fills result with median timing data. Returns 1 on success.
static int benchmark_ahe(const uint8_t *X,
                         uint8_t *Y_f,
                         ahe_hist_t *hist,
                         size_t num_pixels,
                         int N,
                         int M,
                         int R,
                         uint64_t G,
                         ahe_func f,
                         int cold_cache,
                         int pmu_status,
                         bench_result_t *result) {
#if !PMU_ENABLED && !LINUX_PMU_ENABLED
    (void)pmu_status;
#endif

    result->cycles_median = NAN;
    result->seconds_median = NAN;
    result->pmu_cycles_median = NAN;
    result->pmu_ref_cycles_median = NAN;
    result->pmu_instructions_median = NAN;
    result->pmu_running_ratio_median = NAN;
    result->ipc = NAN;
    result->has_pmu = 0;
    result->timed_out = 0;
    result->has_data = 0;
    result->intop_count = 0;

    printf("%s--- Performance Benchmarking (%d Runs | %s) ---%s\n",
           TERMINAL_COLOR_GREEN, g_num_runs,
           cold_cache ? "COLD CACHE" : "WARM CACHE",
           TERMINAL_COLOR_RESET);

    uint8_t *flush_buffer = NULL;
    if (cold_cache) {
#if defined(__APPLE__)
        flush_buffer = (uint8_t *)malloc(CACHE_FLUSH_SIZE);
        if (!flush_buffer) {
            fprintf(stderr, "Error: Failed to allocate cache flush buffer!\n");
            return 0;
        }
#endif
    }

    timer_context_t timer_ctx;
    double *hw_cycles_arr = (double *)malloc((size_t)g_num_runs * sizeof(double));
    double *os_sec_arr = (double *)malloc((size_t)g_num_runs * sizeof(double));
    if (!hw_cycles_arr || !os_sec_arr) {
        fprintf(stderr, "Error: Failed to allocate timing buffers\n");
        if (flush_buffer) free(flush_buffer);
        free(hw_cycles_arr);
        free(os_sec_arr);
        return 0;
    }

#if PMU_ENABLED || LINUX_PMU_ENABLED
    double *pmu_cycles_arr = NULL;
    double *pmu_ref_cycles_arr = NULL;
    double *pmu_instructions_arr = NULL;
    double *pmu_running_ratio_arr = NULL;
#endif
#if PMU_ENABLED
    struct performance_counters pmu_start, pmu_end;
#endif
#if LINUX_PMU_ENABLED
    linux_pmu_group_t linux_pmu;
    int linux_pmu_active = 0;
#endif
#if PMU_ENABLED || LINUX_PMU_ENABLED
    if (pmu_status) {
        pmu_cycles_arr = (double *)malloc((size_t)g_num_runs * sizeof(double));
        pmu_ref_cycles_arr = (double *)malloc((size_t)g_num_runs * sizeof(double));
        pmu_instructions_arr = (double *)malloc((size_t)g_num_runs * sizeof(double));
        pmu_running_ratio_arr = (double *)malloc((size_t)g_num_runs * sizeof(double));
        if (!pmu_cycles_arr || !pmu_ref_cycles_arr ||
            !pmu_instructions_arr || !pmu_running_ratio_arr) {
            fprintf(stderr, "Error: Failed to allocate PMU timing buffers\n");
            if (flush_buffer) free(flush_buffer);
            free(hw_cycles_arr);
            free(os_sec_arr);
            free(pmu_cycles_arr);
            free(pmu_ref_cycles_arr);
            free(pmu_instructions_arr);
            free(pmu_running_ratio_arr);
            return 0;
        }
#if LINUX_PMU_ENABLED
        linux_pmu_active = linux_pmu_open(&linux_pmu);
        if (!linux_pmu_active) {
            free(pmu_cycles_arr);
            free(pmu_ref_cycles_arr);
            free(pmu_instructions_arr);
            free(pmu_running_ratio_arr);
            pmu_cycles_arr = NULL;
            pmu_ref_cycles_arr = NULL;
            pmu_instructions_arr = NULL;
            pmu_running_ratio_arr = NULL;
        }
#endif
    }
#endif

    /* Budget covers warmup + measured runs of this phase. A single slow run is
     * interrupted mid-execution by SIGALRM (see run_kernel_with_deadline). */
    double phase_deadline = monotonic_seconds() + PHASE_TIME_BUDGET_SECONDS;
    int timed_out = 0;
    int n_done = 0;

    printf("Running %d warmup run%s...\n",
           g_num_warmup_runs,
           g_num_warmup_runs == 1 ? "" : "s");

    for (int w = 0; w < g_num_warmup_runs; ++w) {
        memset(Y_f, 0, num_pixels * sizeof(uint8_t));
        memset(hist, 0, G * sizeof(ahe_hist_t));

        if (!run_kernel_with_deadline(f, X, Y_f, hist, N, M, R, G, phase_deadline)) {
            timed_out = 1;
            break;
        }
        benchmark_global_sink += checksum_u8(Y_f, num_pixels);
    }

    printf("Warmup complete. Starting %d benchmark run%s...\n",
           g_num_runs, g_num_runs == 1 ? "" : "s");

    for (int i = 0; !timed_out && i < g_num_runs; i++) {
        INTOP_RESET();
        memset(Y_f, 0, num_pixels * sizeof(uint8_t));
        memset(hist, 0, G * sizeof(ahe_hist_t));

        if (cold_cache) {
#if defined(__APPLE__)
            volatile uint8_t *volatile_flush_buffer = flush_buffer;
            for (size_t k = 0; k < CACHE_FLUSH_SIZE; k += 64) {
                volatile_flush_buffer[k] = (uint8_t)(k & 0xFF);
            }
#else
            flush_memory_range(X, num_pixels * sizeof(uint8_t));
            flush_memory_range(Y_f, num_pixels * sizeof(uint8_t));
            flush_memory_range(hist, G * sizeof(ahe_hist_t));
#endif
        }

#if PMU_ENABLED
        if (pmu_status) {
            pmu_start = kperf_get_counters();
        }
#endif
#if LINUX_PMU_ENABLED
        if (linux_pmu_active) {
            linux_pmu_start(&linux_pmu);
        }
#endif

        start_timer(&timer_ctx);
        if (!run_kernel_with_deadline(f, X, Y_f, hist, N, M, R, G, phase_deadline)) {
            timed_out = 1;
            break;
        }
        stop_timer(&timer_ctx);

#if LINUX_PMU_ENABLED
        if (linux_pmu_active) {
            linux_pmu_counts_t counts;
            if (linux_pmu_stop_read(&linux_pmu, &counts)) {
                pmu_cycles_arr[i] = (double)counts.cycles;
                pmu_ref_cycles_arr[i] = (double)counts.ref_cycles;
                pmu_instructions_arr[i] = (double)counts.instructions;
                pmu_running_ratio_arr[i] = counts.running_ratio;
            } else {
                pmu_cycles_arr[i] = NAN;
                pmu_ref_cycles_arr[i] = NAN;
                pmu_instructions_arr[i] = NAN;
                pmu_running_ratio_arr[i] = NAN;
            }
        }
#endif
#if PMU_ENABLED
        if (pmu_status) {
            pmu_end = kperf_get_counters();
            pmu_cycles_arr[i] = (double)(pmu_end.cycles - pmu_start.cycles);
            pmu_ref_cycles_arr[i] = NAN;
            pmu_instructions_arr[i] = (double)(pmu_end.instructions - pmu_start.instructions);
            pmu_running_ratio_arr[i] = 1.0;
        }
#endif

        benchmark_global_sink += checksum_u8(Y_f, num_pixels);

#ifdef INTOP_COUNTING
        if (i == 0)
            result->intop_count = INTOP_GET();
#endif

        hw_cycles_arr[i] = get_elapsed_hw_cycles(
            &timer_ctx,
            APPLE_M1_TICK_FREQ_MHZ,
            APPLE_M1_BASE_FREQ_GHZ
        );
        os_sec_arr[i] = get_elapsed_os_sec(&timer_ctx);
        n_done = i + 1;
    }

    if (flush_buffer) free(flush_buffer);

    result->timed_out = timed_out;
    result->has_data = (n_done > 0);
    if (timed_out) {
        printf("%s[TIMEOUT]%s phase exceeded %d s budget; killed after %d of %d "
               "measured run%s — moving on.\n",
               TERMINAL_COLOR_RED, TERMINAL_COLOR_RESET,
               PHASE_TIME_BUDGET_SECONDS, n_done, g_num_runs,
               g_num_runs == 1 ? "" : "s");
    }

#ifdef INTOP_COUNTING
    result->has_intop = 1;
#else
    result->has_intop = 0;
    result->intop_count = 0;
#endif

    qsort(hw_cycles_arr, (size_t)n_done, sizeof(double), compare_doubles);
    qsort(os_sec_arr, (size_t)n_done, sizeof(double), compare_doubles);

    result->cycles_median = median_sorted(hw_cycles_arr, n_done);
    result->seconds_median = median_sorted(os_sec_arr, n_done);

    double final_cycles_median = result->cycles_median;
    double *stat_source_arr = hw_cycles_arr;

    printf("%s=== Benchmark Results ===\n%s", TERMINAL_COLOR_GREEN, TERMINAL_COLOR_RESET);

    printf("Hardware Counter (Estimated CPU Cycles):\n");
    printf("  Median : %.2f cycles\n", result->cycles_median);

    printf("\nOS Timer Wall Time:\n");
    printf("  Median : %.6f s (%.2f ms)\n",
           result->seconds_median,
           result->seconds_median * 1000.0);

#if LINUX_PMU_ENABLED
    if (linux_pmu_active) {
        linux_pmu_close(&linux_pmu);
    }
#endif
#if PMU_ENABLED || LINUX_PMU_ENABLED
    int pmu_ready = pmu_status;
#if LINUX_PMU_ENABLED
    pmu_ready = linux_pmu_active;
#endif
    if (pmu_ready) {
        qsort(pmu_cycles_arr, (size_t)n_done, sizeof(double), compare_doubles);
        qsort(pmu_ref_cycles_arr, (size_t)n_done, sizeof(double), compare_doubles);
        qsort(pmu_instructions_arr, (size_t)n_done, sizeof(double), compare_doubles);
        qsort(pmu_running_ratio_arr, (size_t)n_done, sizeof(double), compare_doubles);

        result->pmu_cycles_median = median_sorted(pmu_cycles_arr, n_done);
        result->pmu_ref_cycles_median = median_sorted(pmu_ref_cycles_arr, n_done);
        result->pmu_instructions_median = median_sorted(pmu_instructions_arr, n_done);
        result->ipc = (result->pmu_cycles_median > 0.0)
                      ? (result->pmu_instructions_median / result->pmu_cycles_median)
                      : 0.0;
        result->pmu_running_ratio_median =
            median_sorted(pmu_running_ratio_arr, n_done);
        result->has_pmu = (n_done > 0) && isfinite(result->pmu_cycles_median);

        if (result->has_pmu) {
            final_cycles_median = result->pmu_cycles_median;
            stat_source_arr = pmu_cycles_arr;
        }

#if LINUX_PMU_ENABLED
        if (linux_pmu_active) {
            printf("\nLinux PMU (true user core cycles):\n");
            printf("  Core cycles  : %.2f median\n", result->pmu_cycles_median);
            printf("  Ref cycles   : %.2f median\n", result->pmu_ref_cycles_median);
            printf("  Instructions : %.2f median\n", result->pmu_instructions_median);
            printf("  Core/ref     : %.4f\n",
                   result->pmu_ref_cycles_median > 0.0
                       ? result->pmu_cycles_median / result->pmu_ref_cycles_median
                       : 0.0);
            printf("  IPC          : %.3f\n", result->ipc);
            printf("  Active ratio : %.4f\n", result->pmu_running_ratio_median);
        } else
#endif
        {
        printf("\nARM PMU (True CPU Cycles):\n");
        printf("  Cycles       : %.2f median\n", result->pmu_cycles_median);
        printf("  Instructions : %.2f median\n", result->pmu_instructions_median);
        printf("  IPC          : %.3f\n", result->ipc);
        }
    }
#endif

    calculate_suggested_reps(stat_source_arr, n_done, final_cycles_median);

    free(hw_cycles_arr);
    free(os_sec_arr);
#if PMU_ENABLED || LINUX_PMU_ENABLED
    free(pmu_cycles_arr);
    free(pmu_ref_cycles_arr);
    free(pmu_instructions_arr);
    free(pmu_running_ratio_arr);
#endif

    return 1;
}

int main(int argc, char *argv[]) {
    if (argc < 2 || argc > 6) {
        fprintf(stderr, "Usage: %s <image_path> [radius] [G] [runs] [warmup_runs]\n", argv[0]);
        return 1;
    }

#if defined(__linux__) && (defined(__x86_64__) || defined(__i386__))
    int pinned_core = pin_to_core(AHE_BENCH_CPU);
    if (pinned_core >= 0) {
        printf("%s[INFO]%s Pinned benchmark process to CPU core %d.\n\n",
               TERMINAL_COLOR_BLUE, TERMINAL_COLOR_RESET, pinned_core);
    } else {
        printf("%s[INFO]%s Running unpinned (no CPU core available to pin).\n\n",
               TERMINAL_COLOR_BLUE, TERMINAL_COLOR_RESET);
    }
#endif

    const char *image_path = argv[1];
    int R = (argc >= 3) ? parse_positive_int_arg(argv[2], "radius", 0) : 5;
    uint64_t G = (uint64_t)((argc >= 4) ? parse_positive_int_arg(argv[3], "G", 1) : 256);
    g_num_runs = (argc >= 5) ? parse_positive_int_arg(argv[4], "runs", 1) : NUM_RUNS;
    g_num_warmup_runs = (argc >= 6) ? parse_positive_int_arg(argv[5], "warmup_runs", 0) : NUM_WARMUP_RUNS;

    printf("SIMD backend: %s\n", ahe_simd_backend());

    if ((g_num_runs & 1) == 0) {
        printf("%s[WARN]%s Even measured run count (%d): median will be the average of two runs. "
               "Use an odd count for final plots.\n\n",
               TERMINAL_COLOR_RED, TERMINAL_COLOR_RESET, g_num_runs);
    }

    if (G != 256) {
        fprintf(stderr, "Error: this uint8_t benchmark expects G = 256\n");
        return 1;
    }

    int M = 0, N = 0;
    uint8_t *X_raw = load_png_to_grayscale(image_path, &M, &N);
    if (!X_raw) {
        fprintf(stderr, "Error: Failed to load image %s\n", image_path);
        return 1;
    }

    size_t num_pixels = (size_t)N * (size_t)M;

    /* Allocate all large buffers with 2MB superpages to reduce TLB pressure. */
    superpage_buf_t X_buf    = superpage_alloc(num_pixels * sizeof(uint8_t));
    superpage_buf_t Y_buf    = superpage_alloc(num_pixels * sizeof(uint8_t));
    superpage_buf_t hist_buf = superpage_alloc(G * sizeof(ahe_hist_t));

    if (!X_buf.ptr || !Y_buf.ptr || !hist_buf.ptr) {
        fprintf(stderr, "Error: Failed to allocate benchmark buffers\n");
        free(X_raw);
        superpage_free(&X_buf);
        superpage_free(&Y_buf);
        superpage_free(&hist_buf);
        return 1;
    }

    /* Copy image into superpage-backed buffer and release the plain allocation. */
    memcpy(X_buf.ptr, X_raw, num_pixels * sizeof(uint8_t));
    free(X_raw);

    uint8_t  *X    = (uint8_t  *)X_buf.ptr;
    uint8_t  *Y_f  = (uint8_t  *)Y_buf.ptr;
    ahe_hist_t *hist = (ahe_hist_t *)hist_buf.ptr;
    /* mmap gives zero pages; for the malloc fallback, zero hist explicitly. */
    if (!hist_buf.mapped_size) memset(hist, 0, G * sizeof(ahe_hist_t));

    printf("%s[INFO]%s Loaded one benchmark image: %s\n",
           TERMINAL_COLOR_BLUE, TERMINAL_COLOR_RESET, image_path);
    printf("       Dimensions: %dx%d (%zu pixels), R=%d, G=%llu\n",
           M, N, num_pixels, R, (unsigned long long)G);
    printf("       Runs: %d measured, %d warmup\n", g_num_runs, g_num_warmup_runs);
    printf("       Superpage backing: %s\n\n",
           X_buf.mapped_size ? "enabled (2MB pages)" : "disabled (malloc fallback)");

#if !AHE_ENABLE_BENCH_CORRECTNESS
    printf("%s[INFO]%s Benchmark correctness checks are disabled. Use make run-itk for ITK verification.\n\n",
           TERMINAL_COLOR_BLUE, TERMINAL_COLOR_RESET);
#endif
    
    #define AHE_BENCH_ENTRY(function, name) {name, function, 0},
    const benchmark_impl_t implementations[] = {
        AHE_IMPLEMENTATIONS(AHE_BENCH_ENTRY)
#if AHE_USE_GENERATED_KERNEL
        #define AHE_GENERATED_BENCH_ENTRY(label, function, cdf_strategy, rl_scan, use_lut) \
            {label, function##_benchmark_adapter, 1},
        AHE_GENERATED_VARIANTS(AHE_GENERATED_BENCH_ENTRY)
        #undef AHE_GENERATED_BENCH_ENTRY
#endif
    };
    #undef AHE_BENCH_ENTRY
    
    int num_impls = sizeof(implementations) / sizeof(implementations[0]);
    bench_result_t results_cold[num_impls];
    bench_result_t results_hot[num_impls];
    const char *bench_filter = getenv("AHE_BENCH_FILTER");
    int num_selected_impls = 0;
    for (int i = 0; i < num_impls; i++) {
        if (implementation_matches_filter(implementations[i].name, bench_filter)) {
            num_selected_impls++;
        }
    }
    if (num_selected_impls == 0) {
        fprintf(stderr, "Error: AHE_BENCH_FILTER matched no implementations: %s\n",
                bench_filter ? bench_filter : "");
        superpage_free(&X_buf);
        superpage_free(&Y_buf);
        superpage_free(&hist_buf);
        return 1;
    }
    if (bench_filter && *bench_filter) {
        printf("%s[INFO]%s Benchmark filter: %s (%d of %d implementations)\n\n",
               TERMINAL_COLOR_BLUE, TERMINAL_COLOR_RESET,
               bench_filter, num_selected_impls, num_impls);
    }

#if AHE_USE_GENERATED_KERNEL
    if (!ahe_generated_config_matches(N, M, R, G)) {
        fflush(stdout);
        fprintf(stderr,
                "Error: generated kernels were compiled for %dx%d R=%d G=%llu, "
                "but benchmark input is %dx%d R=%d G=%llu.\n"
                "Regenerate with AHE_GEN_N=%d AHE_GEN_M=%d AHE_GEN_R=%d AHE_GEN_G=%llu "
                "or build with AHE_USE_GENERATED_KERNEL=0.\n",
                (int)AHE_GENERATED_N, (int)AHE_GENERATED_M, (int)AHE_GENERATED_R,
                (unsigned long long)(uint64_t)AHE_GENERATED_G,
                N, M, R, (unsigned long long)G,
                N, M, R, (unsigned long long)G);
        superpage_free(&X_buf);
        superpage_free(&Y_buf);
        superpage_free(&hist_buf);
        return 1;
    }

    printf("%s[INFO]%s Generated kernel suite: %dx%d, R=%d, G=%llu (%d variants)\n\n",
           TERMINAL_COLOR_BLUE, TERMINAL_COLOR_RESET,
           (int)AHE_GENERATED_N, (int)AHE_GENERATED_M, (int)AHE_GENERATED_R,
           (unsigned long long)(uint64_t)AHE_GENERATED_G,
           AHE_GENERATED_VARIANT_COUNT);
#endif

    // ========================================================================
    // OS Warning
    // ========================================================================
    #if defined(__APPLE__)
        printf("\n%s[WARNING]%s macOS restricts hardware cache flushing instructions.\n", TERMINAL_COLOR_RED, TERMINAL_COLOR_RESET);
        printf("Using software Cache Thrashing (64MB) for Cold Cache simulation instead.\n\n");
    #endif

    #if PMU_ENABLED
        printf("%s[INFO]%s ARM PMU enabled. Run with sudo for true CPU cycle counts.\n\n",
               TERMINAL_COLOR_BLUE, TERMINAL_COLOR_RESET);

        int pmu_status = kperf_init();
        if (!pmu_status) {
            printf("%s[WARN]%s PMU init failed (run with sudo). Skipping PMU measurements.\n\n",
                   TERMINAL_COLOR_RED, TERMINAL_COLOR_RESET);
        }
    #elif LINUX_PMU_ENABLED
        int pmu_status = linux_pmu_probe();
        if (pmu_status) {
            printf("%s[INFO]%s Linux PMU enabled: using user-space cpu_core cycles inside timed kernels.\n\n",
                   TERMINAL_COLOR_BLUE, TERMINAL_COLOR_RESET);
            printf("%s[INFO]%s Final summary cycle columns use PMU core cycles when available; "
                   "the per-run TSC estimate is still printed for comparison.\n\n",
                   TERMINAL_COLOR_BLUE, TERMINAL_COLOR_RESET);
        } else {
            printf("%s[WARN]%s Linux PMU init failed; falling back to TSC ticks. "
                   "Try lowering /proc/sys/kernel/perf_event_paranoid.\n\n",
                   TERMINAL_COLOR_RED, TERMINAL_COLOR_RESET);
        }
    #else
        int pmu_status = 0;
    #endif

#ifdef INTOP_COUNTING
    printf("%s[WARN]%s INTOP_COUNTING is enabled. Intop counts reflect one run; "
           "timing results may be slightly inflated.\n\n",
           TERMINAL_COLOR_RED, TERMINAL_COLOR_RESET);
#endif

#if AHE_ENABLE_BENCH_CORRECTNESS
    printf("%s--- Optional Local Correctness Verification (%d Random Tests) ---%s\n",
           TERMINAL_COLOR_GREEN, NUM_RANDOM_TESTS, TERMINAL_COLOR_RESET);
    for (int i = 0; i < num_impls; i++) {
        if (!implementation_matches_filter(implementations[i].name, bench_filter)) continue;
        if (!verify_implementation(&implementations[i])) {
            superpage_free(&X_buf);
            superpage_free(&Y_buf);
            superpage_free(&hist_buf);
            return 1;
        }
    }
    if (g_generated_correctness_skipped) {
        printf("%s[PASS]%s Local benchmark correctness checks passed for checked implementations.\n",
               TERMINAL_COLOR_GREEN, TERMINAL_COLOR_RESET);
        printf("%s[SKIP]%s Generated kernel was not locally verified by benchmark.c; use ITK verification.\n\n",
               TERMINAL_COLOR_BLUE, TERMINAL_COLOR_RESET);
    } else {
        printf("%s[PASS]%s Local benchmark correctness checks passed.\n\n",
               TERMINAL_COLOR_GREEN, TERMINAL_COLOR_RESET);
    }
#endif

    // ========================================================================
    // Execution Loop
    // ========================================================================
    /* Install the per-phase time-budget watchdog (no SA_RESTART so the SIGALRM
     * interrupts a running kernel rather than restarting the syscall). */
    struct sigaction sa_timeout;
    memset(&sa_timeout, 0, sizeof(sa_timeout));
    sa_timeout.sa_handler = bench_timeout_handler;
    sigemptyset(&sa_timeout.sa_mask);
    sa_timeout.sa_flags = 0;
    sigaction(SIGALRM, &sa_timeout, NULL);
    printf("%s[INFO]%s Per-phase time budget: %d s (cold + warm => <= %d s per variant).\n\n",
           TERMINAL_COLOR_BLUE, TERMINAL_COLOR_RESET,
           PHASE_TIME_BUDGET_SECONDS, 2 * PHASE_TIME_BUDGET_SECONDS);

    for (int i = 0; i < num_impls; i++) {
        if (!implementation_matches_filter(implementations[i].name, bench_filter)) continue;
        printf("%s==================================================\n", TERMINAL_COLOR_CYAN);
        printf(" -> Benchmarking %s (COLD CACHE)\n", implementations[i].name);
        printf("==================================================%s\n", TERMINAL_COLOR_RESET);
        if (!benchmark_ahe(X, Y_f, hist, num_pixels, N, M, R, G,
                           implementations[i].function, 1, pmu_status, &results_cold[i])) {
            superpage_free(&X_buf);
            superpage_free(&Y_buf);
            superpage_free(&hist_buf);
            return 1;
        }
        printf("\n");

        printf("%s==================================================\n", TERMINAL_COLOR_CYAN);
        printf(" -> Benchmarking %s (WARM CACHE)\n", implementations[i].name);
        printf("==================================================%s\n", TERMINAL_COLOR_RESET);
        if (!benchmark_ahe(X, Y_f, hist, num_pixels, N, M, R, G,
                           implementations[i].function, 0, pmu_status, &results_hot[i])) {
            superpage_free(&X_buf);
            superpage_free(&Y_buf);
            superpage_free(&hist_buf);
            return 1;
        }
        printf("\n\n");
    }

    // ========================================================================
    // Final Summary Table
    // ========================================================================
    printf("%s=== Final Performance Summary ===%s\n", TERMINAL_COLOR_BLUE, TERMINAL_COLOR_RESET);
    printf("Benchmark parameters: N=%d, M=%d, R=%d, G=%llu\n\n",
           N, M, R, (unsigned long long)G);
#ifdef INTOP_COUNTING
    printf("%-35s | %-12s | %-20s | %-12s | %-20s | %-12s | %-20s | %-16s\n",
           "Implementation", "vs Base", "Cold Cycles", "Cold Seconds", "Warm Cycles", "Warm Seconds", "Intops", "Intops/Cycle");
    printf("--------------------------------------------------------------------------------------------------------------------------------------------------------------------\n");
#else
    printf("%-35s | %-12s | %-20s | %-12s | %-20s | %-12s\n",
           "Implementation", "vs Base", "Cold Cycles", "Cold Seconds", "Warm Cycles", "Warm Seconds");
    printf("-------------------------------------------------------------------------------------------------------------------------\n");
#endif
    int best_impl_idx = -1;
    int baseline_impl_idx = -1;
    double best_cold_cycles = 0.0;
    double baseline_cold_cycles = 0.0;
    for (int i = 0; i < num_impls; i++) {
        if (!implementation_matches_filter(implementations[i].name, bench_filter)) continue;
        double cold_cycles = results_cold[i].has_pmu
                             ? results_cold[i].pmu_cycles_median
                             : results_cold[i].cycles_median;
        if (!results_cold[i].has_data) continue;  // phase killed with no data
        if (strcmp(implementations[i].name, "Baseline Row-by-Row") == 0) {
            baseline_impl_idx = i;
            baseline_cold_cycles = cold_cycles;
        }
        if (best_impl_idx < 0 || cold_cycles < best_cold_cycles) {
            best_impl_idx = i;
            best_cold_cycles = cold_cycles;
        }
    }
    for (int i = 0; i < num_impls; i++) {
        if (!implementation_matches_filter(implementations[i].name, bench_filter)) continue;
        int is_best = (i == best_impl_idx);
        char speedup_text[32] = "";
        double cold_cycles = results_cold[i].has_pmu
                             ? results_cold[i].pmu_cycles_median
                             : results_cold[i].cycles_median;
        double warm_cycles = results_hot[i].has_pmu
                             ? results_hot[i].pmu_cycles_median
                             : results_hot[i].cycles_median;
        if (baseline_impl_idx >= 0 && results_cold[i].has_data && cold_cycles > 0.0) {
            snprintf(speedup_text, sizeof(speedup_text), "%.2fx", baseline_cold_cycles / cold_cycles);
        }

        char cold_cyc_cell[24], cold_sec_cell[24], warm_cyc_cell[24], warm_sec_cell[24];
        format_cycles_cell(cold_cyc_cell, sizeof(cold_cyc_cell), results_cold[i].has_data, cold_cycles);
        format_seconds_cell(cold_sec_cell, sizeof(cold_sec_cell), results_cold[i].has_data, results_cold[i].seconds_median);
        format_cycles_cell(warm_cyc_cell, sizeof(warm_cyc_cell), results_hot[i].has_data, warm_cycles);
        format_seconds_cell(warm_sec_cell, sizeof(warm_sec_cell), results_hot[i].has_data, results_hot[i].seconds_median);
#ifdef INTOP_COUNTING
        if (results_cold[i].has_intop) {
            double perf = (results_cold[i].has_data && cold_cycles > 0.0)
                          ? (double)results_cold[i].intop_count / cold_cycles : 0.0;
            print_summary_name(&implementations[i], is_best);
            print_summary_metrics_prefix(&implementations[i], is_best);
            printf("%-12s | %-20s | %-12s | %-20s | %-12s | %-20llu | %-16.4f",
                   speedup_text,
                   cold_cyc_cell,
                   cold_sec_cell,
                   warm_cyc_cell,
                   warm_sec_cell,
                   (unsigned long long)results_cold[i].intop_count,
                   perf);
            print_summary_metrics_suffix(&implementations[i], is_best);
            printf("\n");
        } else {
            print_summary_name(&implementations[i], is_best);
            print_summary_metrics_prefix(&implementations[i], is_best);
            printf("%-12s | %-20s | %-12s | %-20s | %-12s | %-20s | %-16s",
                   speedup_text,
                   cold_cyc_cell,
                   cold_sec_cell,
                   warm_cyc_cell,
                   warm_sec_cell,
                   "N/A",
                   "N/A");
            print_summary_metrics_suffix(&implementations[i], is_best);
            printf("\n");
        }
#else
        print_summary_name(&implementations[i], is_best);
        print_summary_metrics_prefix(&implementations[i], is_best);
        printf("%-12s | %-20s | %-12s | %-20s | %-12s",
               speedup_text,
               cold_cyc_cell,
               cold_sec_cell,
               warm_cyc_cell,
               warm_sec_cell);
        print_summary_metrics_suffix(&implementations[i], is_best);
        printf("\n");
#endif
    }
    printf("\nBenchmark sink: %llu\n", (unsigned long long)benchmark_global_sink);
    printf("\n");


    superpage_free(&X_buf);
    superpage_free(&Y_buf);
    superpage_free(&hist_buf);

    return 0;
}
