#include "ahe.h"
#include "ahe_internals.h"
#include "intop_counter.h"
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

// ----- Intop counter -----
#ifdef INTOP_COUNTING
uint64_t intop_count = 0;
#endif


// ----- Blocking / tiling helpers -----
#ifndef AHE_BLOCKED_MAX_COLS
#define AHE_BLOCKED_MAX_COLS 16
#endif

#ifndef AHE_BLOCKED_DEFAULT_COLS
#define AHE_BLOCKED_DEFAULT_COLS 4
#endif

#ifndef AHE_HIST_ALIGNMENT
#define AHE_HIST_ALIGNMENT 64
#endif

static inline ahe_hist_t *ahe_block_hist_at(ahe_hist_t *hists, uint64_t G, int lane) {
    return hists + (size_t)lane * (size_t)G;
}

static inline const ahe_hist_t *ahe_const_block_hist_at(const ahe_hist_t *hists,
                                                        uint64_t G,
                                                        int lane) {
    return hists + (size_t)lane * (size_t)G;
}

static inline void ahe_hist_copy_local(ahe_hist_t *restrict dst,
                                       const ahe_hist_t *restrict src,
                                       uint64_t G) {
    memcpy(dst, src, (size_t)G * sizeof(*dst));
}

static inline void ahe_compute_col_window(int j, int M, int R, int *min_c, int *width) {
    int lo = AHE_MAX(0, j - R);
    int hi = AHE_MIN(M - 1, j + R);
    *min_c = lo;
    *width = hi - lo + 1;
}

static inline void ahe_compute_row_window(int i, int N, int R, int *min_r, int *height) {
    int lo = AHE_MAX(0, i - R);
    int hi = AHE_MIN(N - 1, i + R);
    *min_r = lo;
    *height = hi - lo + 1;
}

static inline void ahe_hist_shift_right_fixed_rows(ahe_hist_t *hist,
                                                   const ahe_pixel_t *X,
                                                   int old_j,
                                                   int min_r,
                                                   int height,
                                                   int M,
                                                   int R) {
    int add_col = old_j + R + 1;
    int remove_col = old_j - R;

    if (add_col < M) {
        hist_add_col_segment(hist, X, add_col, min_r, height, M);
    }
    if (remove_col >= 0) {
        hist_remove_col_segment(hist, X, remove_col, min_r, height, M);
    }
}

static void ahe_init_first_blocked_tile_top(const ahe_pixel_t *restrict X,
                                            ahe_hist_t *restrict hists,
                                            int N,
                                            int M,
                                            int R,
                                            uint64_t G,
                                            int tile_w) {
    int min_r = 0;
    int height = AHE_MIN(N - 1, R) + 1;

    int min_c0 = 0;
    int width0 = AHE_MIN(M - 1, R) + 1;

    ahe_hist_t *h0 = ahe_block_hist_at(hists, G, 0);
    hist_clear(h0, G);
    for (int r = min_r; r < min_r + height; ++r) {
        hist_add_row_segment(h0, X, r, min_c0, width0, M);
    }

    for (int lane = 1; lane < tile_w; ++lane) {
        ahe_hist_t *dst = ahe_block_hist_at(hists, G, lane);
        const ahe_hist_t *src = ahe_const_block_hist_at(hists, G, lane - 1);
        ahe_hist_copy_local(dst, src, G);
        ahe_hist_shift_right_fixed_rows(dst, X, lane - 1, min_r, height, M, R);
    }
}

static void ahe_prepare_tile_col_windows(int j0,
                                         int tile_w,
                                         int M,
                                         int R,
                                         int min_cols[AHE_BLOCKED_MAX_COLS],
                                         int widths[AHE_BLOCKED_MAX_COLS]) {
    for (int lane = 0; lane < tile_w; ++lane) {
        ahe_compute_col_window(j0 + lane, M, R, &min_cols[lane], &widths[lane]);
    }
}

static void ahe_process_blocked_tile_top_down(const ahe_pixel_t *restrict X,
                                              ahe_pixel_t *restrict Y,
                                              ahe_hist_t *restrict hists,
                                              int j0,
                                              int tile_w,
                                              int N,
                                              int M,
                                              int R,
                                              uint64_t G,
                                              const int min_cols[AHE_BLOCKED_MAX_COLS],
                                              const int widths[AHE_BLOCKED_MAX_COLS]) {
    for (int i = 0; i < N; ++i) {
        int min_r;
        int height;
        ahe_compute_row_window(i, N, R, &min_r, &height);

        for (int lane = 0; lane < tile_w; ++lane) {
            int j = j0 + lane;
            uint64_t area = (uint64_t)height * (uint64_t)widths[lane];
            INTOP(1);  
            emit_pixel(ahe_block_hist_at(hists, G, lane), X, Y, i, j, M, area, G);
        }

        if (i + 1 < N) {
            int add_row = i + R + 1;
            int remove_row = i - R;
            for (int lane = 0; lane < tile_w; ++lane) {
                ahe_hist_t *h = ahe_block_hist_at(hists, G, lane);
                if (add_row < N) {
                    hist_add_row_segment(h, X, add_row, min_cols[lane], widths[lane], M);
                }
                if (remove_row >= 0) {
                    hist_remove_row_segment(h, X, remove_row, min_cols[lane], widths[lane], M);
                }
            }
        }
    }
}

static void ahe_process_blocked_tile_bottom_up(const ahe_pixel_t *restrict X,
                                               ahe_pixel_t *restrict Y,
                                               ahe_hist_t *restrict hists,
                                               int j0,
                                               int tile_w,
                                               int N,
                                               int M,
                                               int R,
                                               uint64_t G,
                                               const int min_cols[AHE_BLOCKED_MAX_COLS],
                                               const int widths[AHE_BLOCKED_MAX_COLS]) {
    for (int i = N - 1; i >= 0; --i) {
        int min_r;
        int height;
        ahe_compute_row_window(i, N, R, &min_r, &height);

        for (int lane = 0; lane < tile_w; ++lane) {
            int j = j0 + lane;
            uint64_t area = (uint64_t)height * (uint64_t)widths[lane];
            INTOP(1); 
            emit_pixel(ahe_block_hist_at(hists, G, lane), X, Y, i, j, M, area, G);
        }

        if (i > 0) {
            int add_row = i - R - 1;
            int remove_row = i + R;
            for (int lane = 0; lane < tile_w; ++lane) {
                ahe_hist_t *h = ahe_block_hist_at(hists, G, lane);
                if (add_row >= 0) {
                    hist_add_row_segment(h, X, add_row, min_cols[lane], widths[lane], M);
                }
                if (remove_row < N) {
                    hist_remove_row_segment(h, X, remove_row, min_cols[lane], widths[lane], M);
                }
            }
        }
    }
}

static void ahe_shift_blocked_tile_right(const ahe_pixel_t *restrict X,
                                         ahe_hist_t *restrict hists,
                                         int j0,
                                         int cur_w,
                                         int next_w,
                                         int min_r,
                                         int height,
                                         int M,
                                         int R,
                                         uint64_t G) {
    int old_last_j = j0 + cur_w - 1;

    ahe_hist_t *h0 = ahe_block_hist_at(hists, G, 0);
    const ahe_hist_t *h_last = ahe_const_block_hist_at(hists, G, cur_w - 1);
    if (h0 != h_last) {
        ahe_hist_copy_local(h0, h_last, G);
    }
    ahe_hist_shift_right_fixed_rows(h0, X, old_last_j, min_r, height, M, R);

    for (int lane = 1; lane < next_w; ++lane) {
        ahe_hist_t *dst = ahe_block_hist_at(hists, G, lane);
        const ahe_hist_t *src = ahe_const_block_hist_at(hists, G, lane - 1);
        ahe_hist_copy_local(dst, src, G);
        ahe_hist_shift_right_fixed_rows(dst, X, old_last_j + lane, min_r, height, M, R);
    }
}

static void ahe_col_blocked_cols_impl(const ahe_pixel_t *restrict X,
                                      ahe_pixel_t *restrict Y,
                                      ahe_hist_t *restrict hist,
                                      int N,
                                      int M,
                                      int R,
                                      uint64_t G,
                                      int block_cols) {
    if (N <= 0 || M <= 0 || G == 0) {
        return;
    }

    if (block_cols < 2) {
        ahe_col_left_right(X, Y, hist, N, M, R, G);
        return;
    }
    if (block_cols > AHE_BLOCKED_MAX_COLS) {
        block_cols = AHE_BLOCKED_MAX_COLS;
    }
    if (block_cols > M) {
        block_cols = M;
    }

    if (G > (uint64_t)SIZE_MAX / sizeof(ahe_hist_t) / (uint64_t)block_cols) {
        ahe_col_left_right(X, Y, hist, N, M, R, G);
        return;
    }

    ahe_hist_t *hists = (ahe_hist_t *)malloc((size_t)block_cols * (size_t)G * sizeof(*hists));
    if (hists == NULL) {
        ahe_col_left_right(X, Y, hist, N, M, R, G);
        return;
    }

    int tile_w = AHE_MIN(block_cols, M);
    ahe_init_first_blocked_tile_top(X, hists, N, M, R, G, tile_w);

    int min_cols[AHE_BLOCKED_MAX_COLS];
    int widths[AHE_BLOCKED_MAX_COLS];

    int top_down = 1;
    for (int j0 = 0; j0 < M; ) {
        tile_w = AHE_MIN(block_cols, M - j0);
        ahe_prepare_tile_col_windows(j0, tile_w, M, R, min_cols, widths);

        if (top_down) {
            ahe_process_blocked_tile_top_down(X, Y, hists, j0, tile_w, N, M, R, G,
                                              min_cols, widths);
        } else {
            ahe_process_blocked_tile_bottom_up(X, Y, hists, j0, tile_w, N, M, R, G,
                                               min_cols, widths);
        }

        int next_j0 = j0 + tile_w;
        if (next_j0 >= M) {
            break;
        }

        int extreme_i = top_down ? (N - 1) : 0;
        int min_r;
        int height;
        ahe_compute_row_window(extreme_i, N, R, &min_r, &height);

        int next_w = AHE_MIN(block_cols, M - next_j0);
        ahe_shift_blocked_tile_right(X, hists, j0, tile_w, next_w, min_r, height, M, R, G);

        j0 = next_j0;
        top_down = !top_down;
    }

    free(hists);
}

static inline ahe_hist_t *ahe_colhist_at(ahe_hist_t *colhist, int col, uint64_t G) {
    return colhist + (size_t)col * (size_t)G;
}

static inline const ahe_hist_t *ahe_const_colhist_at(const ahe_hist_t *colhist,
                                                     int col,
                                                     uint64_t G) {
    return colhist + (size_t)col * (size_t)G;
}

static inline void ahe_hist_add_hist(ahe_hist_t *restrict dst,
                                     const ahe_hist_t *restrict src,
                                     uint64_t G) {
    for (uint64_t k = 0; k < G; ++k) {
        dst[k] += src[k];
    }
    INTOP(G);
}

static inline void ahe_hist_sub_hist(ahe_hist_t *restrict dst,
                                     const ahe_hist_t *restrict src,
                                     uint64_t G) {
    for (uint64_t k = 0; k < G; ++k) {
        dst[k] -= src[k];
    }
    INTOP(G);
}

static void ahe_colhist_update_down(ahe_hist_t *restrict colhist,
                                    const ahe_pixel_t *restrict X,
                                    int add_row,
                                    int remove_row,
                                    int N,
                                    int M,
                                    uint64_t G) {
    if (add_row < N) {
        const ahe_pixel_t *row = X + (size_t)add_row * (size_t)M;
        for (int c = 0; c < M; ++c) {
            ahe_colhist_at(colhist, c, G)[row[c]]++;
        }
        INTOP(M);
    }
    if (remove_row >= 0) {
        const ahe_pixel_t *row = X + (size_t)remove_row * (size_t)M;
        for (int c = 0; c < M; ++c) {
            ahe_colhist_at(colhist, c, G)[row[c]]--;
        }
        INTOP(M);
    }
}

static void *ahe_aligned_calloc(size_t count, size_t size) {
    if (count != 0 && size > SIZE_MAX / count) {
        return NULL;
    }

    size_t bytes = count * size;
    void *ptr = NULL;

    if (posix_memalign(&ptr, AHE_HIST_ALIGNMENT, bytes == 0 ? AHE_HIST_ALIGNMENT : bytes) != 0) {
        return NULL;
    }

    memset(ptr, 0, bytes);
    return ptr;
}

static inline uint16_t *ahe_colhist16_at(uint16_t *colhist, int col, uint64_t G) {
    return colhist + (size_t)col * (size_t)G;
}

static inline const uint16_t *ahe_const_colhist16_at(const uint16_t *colhist,
                                                     int col,
                                                     uint64_t G) {
    return colhist + (size_t)col * (size_t)G;
}

static inline void ahe_hist32_add_hist16(uint32_t *restrict dst,
                                         const uint16_t *restrict src,
                                         uint64_t G) {
    for (uint64_t k = 0; k < G; ++k) {
        dst[k] += (uint32_t)src[k];
    }
    INTOP(G);
}

static inline uint64_t ahe_rank2_scan_u32(const uint32_t *hist,
                                          ahe_pixel_t pixel,
                                          uint64_t G) {
    uint64_t p = (uint64_t)pixel;
    uint64_t less = 0;

    for (uint64_t k = 0; k < p && k < G; ++k) {
        less += (uint64_t)hist[k];
    }

    uint64_t equal = (p < G) ? (uint64_t)hist[p] : 0;
    INTOP(p + 2);
    return 2ULL * less + equal;
}

static inline void ahe_emit_pixel_u32(const uint32_t *hist,
                                      const ahe_pixel_t *X,
                                      ahe_pixel_t *Y,
                                      int i,
                                      int j,
                                      int M,
                                      uint64_t area,
                                      uint64_t G) {
    size_t idx = (size_t)i * (size_t)M + (size_t)j;
    uint64_t rank2 = ahe_rank2_scan_u32(hist, X[idx], G);

    Y[idx] = ahe_scale_rank2_div(rank2, 2ULL * area, G);
}

#if defined(__AVX2__)
static inline void hist_add_colhist_u16_u32_256_avx2(uint32_t *restrict hist,
                                                     const uint16_t *restrict add) {
    for (int k = 0; k < 256; k += 16) {
        __m256i add16 = _mm256_loadu_si256((const __m256i *)(const void *)(add + k));
        __m128i add_lo16 = _mm256_castsi256_si128(add16);
        __m128i add_hi16 = _mm256_extracti128_si256(add16, 1);

        __m256i add_lo32 = _mm256_cvtepu16_epi32(add_lo16);
        __m256i add_hi32 = _mm256_cvtepu16_epi32(add_hi16);

        __m256i h0 = _mm256_loadu_si256((const __m256i *)(const void *)(hist + k));
        __m256i h1 = _mm256_loadu_si256((const __m256i *)(const void *)(hist + k + 8));

        h0 = _mm256_add_epi32(h0, add_lo32);
        h1 = _mm256_add_epi32(h1, add_hi32);

        _mm256_storeu_si256((__m256i *)(void *)(hist + k), h0);
        _mm256_storeu_si256((__m256i *)(void *)(hist + k + 8), h1);
    }
}

static inline void hist_sub_colhist_u16_u32_256_avx2(uint32_t *restrict hist,
                                                     const uint16_t *restrict rem) {
    for (int k = 0; k < 256; k += 16) {
        __m256i rem16 = _mm256_loadu_si256((const __m256i *)(const void *)(rem + k));
        __m128i rem_lo16 = _mm256_castsi256_si128(rem16);
        __m128i rem_hi16 = _mm256_extracti128_si256(rem16, 1);

        __m256i rem_lo32 = _mm256_cvtepu16_epi32(rem_lo16);
        __m256i rem_hi32 = _mm256_cvtepu16_epi32(rem_hi16);

        __m256i h0 = _mm256_loadu_si256((const __m256i *)(const void *)(hist + k));
        __m256i h1 = _mm256_loadu_si256((const __m256i *)(const void *)(hist + k + 8));

        h0 = _mm256_sub_epi32(h0, rem_lo32);
        h1 = _mm256_sub_epi32(h1, rem_hi32);

        _mm256_storeu_si256((__m256i *)(void *)(hist + k), h0);
        _mm256_storeu_si256((__m256i *)(void *)(hist + k + 8), h1);
    }
}

static inline void hist_addsub_colhist_u16_u32_256_avx2(uint32_t *restrict hist,
                                                        const uint16_t *restrict add,
                                                        const uint16_t *restrict rem) {
    for (int k = 0; k < 256; k += 16) {
        __m256i add16 = _mm256_loadu_si256((const __m256i *)(const void *)(add + k));
        __m256i rem16 = _mm256_loadu_si256((const __m256i *)(const void *)(rem + k));

        __m128i add_lo16 = _mm256_castsi256_si128(add16);
        __m128i add_hi16 = _mm256_extracti128_si256(add16, 1);
        __m128i rem_lo16 = _mm256_castsi256_si128(rem16);
        __m128i rem_hi16 = _mm256_extracti128_si256(rem16, 1);

        __m256i add_lo32 = _mm256_cvtepu16_epi32(add_lo16);
        __m256i add_hi32 = _mm256_cvtepu16_epi32(add_hi16);
        __m256i rem_lo32 = _mm256_cvtepu16_epi32(rem_lo16);
        __m256i rem_hi32 = _mm256_cvtepu16_epi32(rem_hi16);

        __m256i h0 = _mm256_loadu_si256((const __m256i *)(const void *)(hist + k));
        __m256i h1 = _mm256_loadu_si256((const __m256i *)(const void *)(hist + k + 8));

        h0 = _mm256_add_epi32(h0, add_lo32);
        h0 = _mm256_sub_epi32(h0, rem_lo32);
        h1 = _mm256_add_epi32(h1, add_hi32);
        h1 = _mm256_sub_epi32(h1, rem_hi32);

        _mm256_storeu_si256((__m256i *)(void *)(hist + k), h0);
        _mm256_storeu_si256((__m256i *)(void *)(hist + k + 8), h1);
    }
}

static inline void ahe_hist32_add_hist16_256_avx2(uint32_t *restrict dst,
                                                  const uint16_t *restrict src) {
    hist_add_colhist_u16_u32_256_avx2(dst, src);
    INTOP(256);
}

static inline void ahe_hist32_update_hist16_256_avx2(uint32_t *restrict hist,
                                                     const uint16_t *restrict add,
                                                     const uint16_t *restrict rem) {
    if (add != NULL && rem != NULL) {
        hist_addsub_colhist_u16_u32_256_avx2(hist, add, rem);
    } else if (add != NULL) {
        hist_add_colhist_u16_u32_256_avx2(hist, add);
    } else if (rem != NULL) {
        hist_sub_colhist_u16_u32_256_avx2(hist, rem);
    }
}
#endif

static int ahe_row_colhist_u16_supported(int N, int M, int R, uint64_t G) {
    uint64_t span = 2ULL * (uint64_t)R + 1ULL;
    uint64_t max_height = (uint64_t)N < span ? (uint64_t)N : span;
    uint64_t max_width = (uint64_t)M < span ? (uint64_t)M : span;

    if (N <= 0 || M <= 0 || G == 0) {
        return 0;
    }
    if (max_height > UINT16_MAX) {
        return 0;
    }
    if (max_height != 0 && max_width > UINT32_MAX / max_height) {
        return 0;
    }
    if (G > (uint64_t)SIZE_MAX / sizeof(uint16_t) / (uint64_t)M) {
        return 0;
    }

    return 1;
}

static void ahe_precompute_window_lengths(uint32_t *restrict heights,
                                          uint32_t *restrict widths,
                                          int N,
                                          int M,
                                          int R) {
    for (int i = 0; i < N; ++i) {
        int min_r;
        int height;
        ahe_compute_row_window(i, N, R, &min_r, &height);
        heights[i] = (uint32_t)height;
    }

    for (int j = 0; j < M; ++j) {
        int min_c;
        int width;
        ahe_compute_col_window(j, M, R, &min_c, &width);
        widths[j] = (uint32_t)width;
    }
}

static int ahe_row_colhist_u16_fused_impl(const ahe_pixel_t *restrict X,
                                          ahe_pixel_t *restrict Y,
                                          int N,
                                          int M,
                                          int R,
                                          uint64_t G) {
    int initial_width = AHE_MIN(M - 1, R) + 1;

    uint16_t *colhist =
        (uint16_t *)ahe_aligned_calloc((size_t)M * (size_t)G, sizeof(*colhist));
    uint32_t *win_hist = (uint32_t *)ahe_aligned_calloc((size_t)G, sizeof(*win_hist));
    uint32_t *start_hist = (uint32_t *)ahe_aligned_calloc((size_t)G, sizeof(*start_hist));
    uint32_t *heights = (uint32_t *)malloc((size_t)N * sizeof(*heights));
    uint32_t *widths = (uint32_t *)malloc((size_t)M * sizeof(*widths));

    if (colhist == NULL || win_hist == NULL || start_hist == NULL ||
        heights == NULL || widths == NULL) {
        free(colhist);
        free(win_hist);
        free(start_hist);
        free(heights);
        free(widths);
        return 0;
    }

    ahe_precompute_window_lengths(heights, widths, N, M, R);

    int initial_max_r = AHE_MIN(N - 1, R);
    for (int r = 0; r <= initial_max_r; ++r) {
        const ahe_pixel_t *row = X + (size_t)r * (size_t)M;
        for (int c = 0; c < M; ++c) {
            ahe_colhist16_at(colhist, c, G)[row[c]]++;
        }
    }
    INTOP((uint64_t)(initial_max_r + 1) * (uint64_t)M);

    for (int c = 0; c < initial_width; ++c) {
        ahe_hist32_add_hist16(start_hist, ahe_const_colhist16_at(colhist, c, G), G);
    }

    for (int i = 0; i < N; ++i) {
        memcpy(win_hist, start_hist, (size_t)G * sizeof(*win_hist));

        uint64_t height = (uint64_t)heights[i];
        uint64_t area0 = height * (uint64_t)widths[0];
        INTOP(1); 
        ahe_emit_pixel_u32(win_hist, X, Y, i, 0, M, area0, G);

        for (int j = 0; j + 1 < M; ++j) {
            int next_j = j + 1;
            int remove_col = j - R;
            int add_col = j + R + 1;
            const uint16_t *remove_hist =
                (remove_col >= 0) ? ahe_const_colhist16_at(colhist, remove_col, G) : NULL;
            const uint16_t *add_hist =
                (add_col < M) ? ahe_const_colhist16_at(colhist, add_col, G) : NULL;

            size_t idx = (size_t)i * (size_t)M + (size_t)next_j;
            uint64_t pixel = (uint64_t)X[idx];
            uint64_t less = 0;
            uint64_t equal = 0;

            #ifdef INTOP_COUNTING
            int n_updates = (remove_hist != NULL ? 1 : 0) + (add_hist != NULL ? 1 : 0);
            #endif
            for (uint64_t k = 0; k < G; ++k) {
                uint32_t v = win_hist[k];
                if (remove_hist != NULL) {
                    v -= (uint32_t)remove_hist[k];
                }
                if (add_hist != NULL) {
                    v += (uint32_t)add_hist[k];
                }
                win_hist[k] = v;

                if (k < pixel) {
                    less += (uint64_t)v;
                } else if (k == pixel) {
                    equal = (uint64_t)v;
                }
            }
            INTOP((uint64_t)n_updates * G + pixel + 2);

            uint64_t area = height * (uint64_t)widths[next_j];
            INTOP(1);
            uint64_t rank2 = 2ULL * less + equal;

            Y[idx] = ahe_scale_rank2_div(rank2, 2ULL * area, G);
        }

        if (i + 1 < N) {
            int add_row = i + R + 1;
            int remove_row = i - R;
            const ahe_pixel_t *add_ptr =
                (add_row < N) ? X + (size_t)add_row * (size_t)M : NULL;
            const ahe_pixel_t *remove_ptr =
                (remove_row >= 0) ? X + (size_t)remove_row * (size_t)M : NULL;

            #ifdef INTOP_COUNTING
            int n_row_updates = (add_ptr != NULL ? 1 : 0) + (remove_ptr != NULL ? 1 : 0);
            #endif

            for (int c = 0; c < initial_width; ++c) {
                uint16_t *col_h = ahe_colhist16_at(colhist, c, G);

                if (add_ptr != NULL) {
                    ahe_pixel_t v = add_ptr[c];
                    col_h[v]++;
                    start_hist[v]++;
                }

                if (remove_ptr != NULL) {
                    ahe_pixel_t v = remove_ptr[c];
                    col_h[v]--;
                    start_hist[v]--;
                }
            }

            for (int c = initial_width; c < M; ++c) {
                uint16_t *col_h = ahe_colhist16_at(colhist, c, G);

                if (add_ptr != NULL) {
                    col_h[add_ptr[c]]++;
                }

                if (remove_ptr != NULL) {
                    col_h[remove_ptr[c]]--;
                }
            }
            INTOP((uint64_t)n_row_updates * (uint64_t)(initial_width + M));
        }
    }

    free(widths);
    free(heights);
    free(start_hist);
    free(win_hist);
    free(colhist);
    return 1;
}

#if defined(__AVX2__)
static int ahe_row_colhist_u16_fused_avx2_impl(const ahe_pixel_t *restrict X,
                                               ahe_pixel_t *restrict Y,
                                               int N,
                                               int M,
                                               int R,
                                               uint64_t G) {
    if (G != 256) {
        return 0;
    }

    int initial_width = AHE_MIN(M - 1, R) + 1;

    uint16_t *colhist =
        (uint16_t *)ahe_aligned_calloc((size_t)M * (size_t)G, sizeof(*colhist));
    uint32_t *win_hist = (uint32_t *)ahe_aligned_calloc((size_t)G, sizeof(*win_hist));
    uint32_t *start_hist = (uint32_t *)ahe_aligned_calloc((size_t)G, sizeof(*start_hist));
    uint32_t *heights = (uint32_t *)malloc((size_t)N * sizeof(*heights));
    uint32_t *widths = (uint32_t *)malloc((size_t)M * sizeof(*widths));

    if (colhist == NULL || win_hist == NULL || start_hist == NULL ||
        heights == NULL || widths == NULL) {
        free(colhist);
        free(win_hist);
        free(start_hist);
        free(heights);
        free(widths);
        return 0;
    }

    ahe_precompute_window_lengths(heights, widths, N, M, R);

    int initial_max_r = AHE_MIN(N - 1, R);
    for (int r = 0; r <= initial_max_r; ++r) {
        const ahe_pixel_t *row = X + (size_t)r * (size_t)M;
        for (int c = 0; c < M; ++c) {
            ahe_colhist16_at(colhist, c, G)[row[c]]++;
        }
    }
    INTOP((uint64_t)(initial_max_r + 1) * (uint64_t)M);

    for (int c = 0; c < initial_width; ++c) {
        ahe_hist32_add_hist16_256_avx2(start_hist, ahe_const_colhist16_at(colhist, c, G));
    }

    for (int i = 0; i < N; ++i) {
        memcpy(win_hist, start_hist, 256U * sizeof(*win_hist));

        uint64_t height = (uint64_t)heights[i];
        uint64_t area0 = height * (uint64_t)widths[0];
        INTOP(1); 
        ahe_emit_pixel_u32(win_hist, X, Y, i, 0, M, area0, G);

        for (int j = 0; j + 1 < M; ++j) {
            int next_j = j + 1;
            int remove_col = j - R;
            int add_col = j + R + 1;
            const uint16_t *remove_hist =
                (remove_col >= 0) ? ahe_const_colhist16_at(colhist, remove_col, G) : NULL;
            const uint16_t *add_hist =
                (add_col < M) ? ahe_const_colhist16_at(colhist, add_col, G) : NULL;

            #ifdef INTOP_COUNTING
            int n_updates = (add_hist != NULL ? 1 : 0) + (remove_hist != NULL ? 1 : 0);
            #endif
            ahe_hist32_update_hist16_256_avx2(win_hist, add_hist, remove_hist);
            INTOP((uint64_t)n_updates * 256);

            size_t idx = (size_t)i * (size_t)M + (size_t)next_j;
            uint64_t area = height * (uint64_t)widths[next_j];
            INTOP(1); 
            uint64_t rank2 = ahe_rank2_scan_u32(win_hist, X[idx], G);

            Y[idx] = ahe_scale_rank2_div(rank2, 2ULL * area, G);
        }

        if (i + 1 < N) {
            int add_row = i + R + 1;
            int remove_row = i - R;
            const ahe_pixel_t *add_ptr =
                (add_row < N) ? X + (size_t)add_row * (size_t)M : NULL;
            const ahe_pixel_t *remove_ptr =
                (remove_row >= 0) ? X + (size_t)remove_row * (size_t)M : NULL;

            #ifdef INTOP_COUNTING
            int n_row_updates = (add_ptr != NULL ? 1 : 0) + (remove_ptr != NULL ? 1 : 0);
            #endif

            for (int c = 0; c < initial_width; ++c) {
                uint16_t *col_h = ahe_colhist16_at(colhist, c, G);

                if (add_ptr != NULL) {
                    ahe_pixel_t v = add_ptr[c];
                    col_h[v]++;
                    start_hist[v]++;
                }

                if (remove_ptr != NULL) {
                    ahe_pixel_t v = remove_ptr[c];
                    col_h[v]--;
                    start_hist[v]--;
                }
            }

            for (int c = initial_width; c < M; ++c) {
                uint16_t *col_h = ahe_colhist16_at(colhist, c, G);

                if (add_ptr != NULL) {
                    col_h[add_ptr[c]]++;
                }

                if (remove_ptr != NULL) {
                    col_h[remove_ptr[c]]--;
                }
            }
            INTOP((uint64_t)n_row_updates * (uint64_t)(initial_width + M));
        }
    }

    free(widths);
    free(heights);
    free(start_hist);
    free(win_hist);
    free(colhist);
    return 1;
}
#endif

// ----- AHE Implementations -----
void ahe_col_blocked4(const ahe_pixel_t *restrict X,
                      ahe_pixel_t *restrict Y,
                      ahe_hist_t *restrict hist,
                      int N,
                      int M,
                      int R,
                      uint64_t G) {
    ahe_col_blocked_cols_impl(X, Y, hist, N, M, R, G, 4);
}

void ahe_col_blocked8(const ahe_pixel_t *restrict X,
                      ahe_pixel_t *restrict Y,
                      ahe_hist_t *restrict hist,
                      int N,
                      int M,
                      int R,
                      uint64_t G) {
    ahe_col_blocked_cols_impl(X, Y, hist, N, M, R, G, 8);
}

void ahe_col_blocked_auto(const ahe_pixel_t *restrict X,
                          ahe_pixel_t *restrict Y,
                          ahe_hist_t *restrict hist,
                          int N,
                          int M,
                          int R,
                          uint64_t G) {
    int block_cols = AHE_BLOCKED_DEFAULT_COLS;

    if (G <= 256) {
        block_cols = 8;
    } else if (G <= 1024) {
        block_cols = 4;
    } else {
        block_cols = 2;
    }

    ahe_col_blocked_cols_impl(X, Y, hist, N, M, R, G, block_cols);
}

void ahe_row_colhist(const ahe_pixel_t *restrict X,
                     ahe_pixel_t *restrict Y,
                     ahe_hist_t *restrict hist,
                     int N,
                     int M,
                     int R,
                     uint64_t G) {
    if (N <= 0 || M <= 0 || G == 0) {
        return;
    }

    if (G > (uint64_t)SIZE_MAX / sizeof(ahe_hist_t) / (uint64_t)M) {
        ahe_col_left_right(X, Y, hist, N, M, R, G);
        return;
    }

    ahe_hist_t *colhist = (ahe_hist_t *)calloc((size_t)M * (size_t)G, sizeof(*colhist));
    if (colhist == NULL) {
        ahe_col_left_right(X, Y, hist, N, M, R, G);
        return;
    }

    int initial_max_r = AHE_MIN(N - 1, R);
    for (int r = 0; r <= initial_max_r; ++r) {
        const ahe_pixel_t *row = X + (size_t)r * (size_t)M;
        for (int c = 0; c < M; ++c) {
            ahe_colhist_at(colhist, c, G)[row[c]]++;
        }
    }
    INTOP((uint64_t)(initial_max_r + 1) * (uint64_t)M);

    for (int i = 0; i < N; ++i) {
        int min_r;
        int height;
        ahe_compute_row_window(i, N, R, &min_r, &height);

        hist_clear(hist, G);
        int initial_width = AHE_MIN(M - 1, R) + 1;
        for (int c = 0; c < initial_width; ++c) {
            ahe_hist_add_hist(hist, ahe_const_colhist_at(colhist, c, G), G);
        }

        for (int j = 0; j < M; ++j) {
            int min_c;
            int width;
            ahe_compute_col_window(j, M, R, &min_c, &width);
            uint64_t area = (uint64_t)height * (uint64_t)width;
            INTOP(1);

            emit_pixel(hist, X, Y, i, j, M, area, G);

            if (j + 1 < M) {
                int remove_col = j - R;
                int add_col = j + R + 1;
                if (remove_col >= 0) {
                    ahe_hist_sub_hist(hist, ahe_const_colhist_at(colhist, remove_col, G), G);
                }
                if (add_col < M) {
                    ahe_hist_add_hist(hist, ahe_const_colhist_at(colhist, add_col, G), G);
                }
            }
        }

        if (i + 1 < N) {
            int add_row = i + R + 1;
            int remove_row = i - R;
            ahe_colhist_update_down(colhist, X, add_row, remove_row, N, M, G);
        }
    }

    free(colhist);
}

void ahe_row_colhist_u16_fused(const ahe_pixel_t *restrict X,
                               ahe_pixel_t *restrict Y,
                               ahe_hist_t *restrict hist,
                               int N,
                               int M,
                               int R,
                               uint64_t G) {
    if (!ahe_row_colhist_u16_supported(N, M, R, G) ||
        !ahe_row_colhist_u16_fused_impl(X, Y, N, M, R, G)) {
        ahe_row_colhist(X, Y, hist, N, M, R, G);
    }
}

void ahe_row_colhist_u16_fused_avx2(const ahe_pixel_t *restrict X,
                                    ahe_pixel_t *restrict Y,
                                    ahe_hist_t *restrict hist,
                                    int N,
                                    int M,
                                    int R,
                                    uint64_t G) {
#if defined(__AVX2__)
    if (!ahe_row_colhist_u16_supported(N, M, R, G) ||
        !ahe_row_colhist_u16_fused_avx2_impl(X, Y, N, M, R, G)) {
        ahe_row_colhist_u16_fused(X, Y, hist, N, M, R, G);
    }
#else
    ahe_row_colhist_u16_fused(X, Y, hist, N, M, R, G);
#endif
}

// ============================================================
// restrict to prevent aliasing and allow for better compiler optimizations
// added to the left/right CDF implementation
// ============================================================
void ahe_col_left_right_restrict_multiacc(const ahe_pixel_t * restrict X, ahe_pixel_t * restrict Y, ahe_hist_t * restrict hist, int N, int M, int R, uint64_t G) {
    if (N < 2 * R + 1 || M < 2 * R + 1) {
        ahe_basic_zigzag(X, Y, hist, N, M, R, G);
        return;
    }

    // init histogram with the top-left most block (of size (R+1) x (R+1))
    hist_clear(hist, G);
    for (int r = 0; r <= R; r++) {
        for (int c = 0; c <= R; c++) hist[X[r * M + c]]++;
    }
    INTOP((R+1) * (R+1));

    // Outer loop traverses columns
    for (int j = 0; j < M - 1; j += 2) {
        // ==========================================
        // -> first pass top-down
        // ==========================================
        int min_c_0 = AHE_MAX(0, j - R);
        int max_c_0 = AHE_MIN(M - 1, j + R);
        int window_width_0 = max_c_0 - min_c_0 + 1;
        uint64_t area_base_0 = window_width_0;
        column_top_down_fast_right_left_restrict_multiacc(X, Y, hist, j, N, M, R, G, min_c_0, window_width_0, area_base_0);

        // shift right
        shift_right_at_bottom_right_left_restrict(hist, X, j, N, M, R);


        // ==========================================
        // -> then pass bottom-up
        // ==========================================
        int j_next = j + 1;
        int min_c_1 = AHE_MAX(0, j_next - R);
        int max_c_1 = AHE_MIN(M - 1, j_next + R);
        int window_width_1 = max_c_1 - min_c_1 + 1;
        uint64_t area_base_1 = window_width_1;
        column_bottom_up_fast_right_left_restrict_multiacc(X, Y, hist, j_next, N, M, R, G, min_c_1, window_width_1, area_base_1);

        // shift right
        if (j_next < M - 1) shift_right_at_top_right_left_restrict(hist, X, j_next, N, M, R);

    }

    // ==========================================
    // -> clean up the last column if M is odd
    //    we go top-down for the last col
    // ==========================================
    if (M & 1) {
        int j = M - 1;
        int min_c = AHE_MAX(0, j - R);
        int max_c = AHE_MIN(M - 1, j + R);
        int window_width = max_c - min_c + 1;
        uint64_t area_base = window_width;
        column_top_down_fast_right_left_restrict_multiacc(X, Y, hist, j, N, M, R, G, min_c, window_width, area_base);
    }


}


// ============================================================
// restrict to prevent aliasing and allow for better compiler optimizations
// added to the left/right CDF implementation
// ============================================================
void ahe_col_left_right_restrict(const ahe_pixel_t * restrict X, ahe_pixel_t * restrict Y, ahe_hist_t * restrict hist, int N, int M, int R, uint64_t G) {
    if (N < 2 * R + 1 || M < 2 * R + 1) {
        ahe_basic_zigzag(X, Y, hist, N, M, R, G);
        return;
    }

    // init histogram with the top-left most block (of size (R+1) x (R+1))
    hist_clear(hist, G);
    for (int r = 0; r <= R; r++) {
        for (int c = 0; c <= R; c++) hist[X[r * M + c]]++;
    }
    INTOP((R+1) * (R+1));

    // Outer loop traverses columns
    for (int j = 0; j < M - 1; j += 2) {
        // ==========================================
        // -> first pass top-down
        // ==========================================
        int min_c_0 = AHE_MAX(0, j - R);
        int max_c_0 = AHE_MIN(M - 1, j + R);
        int window_width_0 = max_c_0 - min_c_0 + 1;
        uint64_t area_base_0 = window_width_0;
        column_top_down_fast_right_left_restrict(X, Y, hist, j, N, M, R, G, min_c_0, window_width_0, area_base_0);

        // shift right
        shift_right_at_bottom_right_left_restrict(hist, X, j, N, M, R);


        // ==========================================
        // -> then pass bottom-up
        // ==========================================
        int j_next = j + 1;
        int min_c_1 = AHE_MAX(0, j_next - R);
        int max_c_1 = AHE_MIN(M - 1, j_next + R);
        int window_width_1 = max_c_1 - min_c_1 + 1;
        uint64_t area_base_1 = window_width_1;
        column_bottom_up_fast_right_left_restrict(X, Y, hist, j_next, N, M, R, G, min_c_1, window_width_1, area_base_1);

        // shift right
        if (j_next < M - 1) shift_right_at_top_right_left_restrict(hist, X, j_next, N, M, R);

    }

    // ==========================================
    // -> clean up the last column if M is odd
    //    we go top-down for the last col
    // ==========================================
    if (M & 1) {
        int j = M - 1;
        int min_c = AHE_MAX(0, j - R);
        int max_c = AHE_MIN(M - 1, j + R);
        int window_width = max_c - min_c + 1;
        uint64_t area_base = window_width;
        column_top_down_fast_right_left_restrict(X, Y, hist, j, N, M, R, G, min_c, window_width, area_base);
    }


}

// ============================================================
// zig-zag implementation with unrolling and left/right cdf optimization
// PLUS sqrt-decomposition ("bucketed") two-level histogram for CDF.
// Worst-case CDF cost drops from O(G/2) -> O(sqrt(G)) per pixel.
// ============================================================
void ahe_col_left_right_bucketed(const ahe_pixel_t *X, ahe_pixel_t *Y, ahe_hist_t *hist, int N, int M, int R, uint64_t G) {
    if (N < 2 * R + 1 || M < 2 * R + 1) {
        ahe_basic_zigzag(X, Y, hist, N, M, R, G);
        return;
    }

    // Coarse companion histogram (stack VLA). For G=256 this is 16 entries.
    uint64_t num_buckets = AHE_NUM_BUCKETS(G);
    ahe_hist_t coarse[num_buckets];

    // init fine + coarse with the top-left most block (of size (R+1) x (R+1))
    for (uint64_t k = 0; k < G; k++) hist[k] = 0;
    for (uint64_t b = 0; b < num_buckets; b++) coarse[b] = 0;
    for (int r = 0; r <= R; r++) {
        for (int c = 0; c <= R; c++) {
            ahe_pixel_t v = X[r * M + c];
            hist[v]++;
            coarse[v >> AHE_BUCKET_LOG2]++;
        }
    }
    INTOP(2 * (R+1) * (R+1));

    // Outer loop traverses columns (two at a time: top-down, then bottom-up)
    for (int j = 0; j < M - 1; j += 2) {
        int min_c_0 = AHE_MAX(0, j - R);
        int max_c_0 = AHE_MIN(M - 1, j + R);
        int window_width_0 = max_c_0 - min_c_0 + 1;
        uint64_t area_base_0 = window_width_0;
        column_top_down_fast_bucketed(X, Y, hist, coarse, j, N, M, R, G, min_c_0, window_width_0, area_base_0);

        shift_right_at_bottom_bucketed(hist, coarse, X, j, N, M, R);

        int j_next = j + 1;
        int min_c_1 = AHE_MAX(0, j_next - R);
        int max_c_1 = AHE_MIN(M - 1, j_next + R);
        int window_width_1 = max_c_1 - min_c_1 + 1;
        uint64_t area_base_1 = window_width_1;
        column_bottom_up_fast_bucketed(X, Y, hist, coarse, j_next, N, M, R, G, min_c_1, window_width_1, area_base_1);

        if (j_next < M - 1) shift_right_at_top_bucketed(hist, coarse, X, j_next, N, M, R);
    }

    // clean up the last column if M is odd
    if (M & 1) {
        int j = M - 1;
        int min_c = AHE_MAX(0, j - R);
        int max_c = AHE_MIN(M - 1, j + R);
        int window_width = max_c - min_c + 1;
        uint64_t area_base = window_width;
        column_top_down_fast_bucketed(X, Y, hist, coarse, j, N, M, R, G, min_c, window_width, area_base);
    }
}

// ============================================================
// bucketed right/left CDF with lookup-table scaling for
// full-size interior windows.
// ============================================================
void ahe_col_left_right_bucketed_lut(const ahe_pixel_t *X, ahe_pixel_t *Y, ahe_hist_t *hist, int N, int M, int R, uint64_t G) {
    if (N < 2 * R + 1 || M < 2 * R + 1) {
        ahe_basic_zigzag(X, Y, hist, N, M, R, G);
        return;
    }

    uint64_t full_area = 0;
    ahe_pixel_t *scale_lut = ahe_build_full_area_scale_lut(R, G, &full_area);

    if (scale_lut == NULL) {
        ahe_col_left_right_bucketed(X, Y, hist, N, M, R, G);
        return;
    }

    uint64_t num_buckets = AHE_NUM_BUCKETS(G);
    ahe_hist_t coarse[num_buckets];

    for (uint64_t k = 0; k < G; k++) hist[k] = 0;
    for (uint64_t b = 0; b < num_buckets; b++) coarse[b] = 0;

    for (int r = 0; r <= R; r++) {
        for (int c = 0; c <= R; c++) {
            ahe_pixel_t v = X[(size_t)r * (size_t)M + (size_t)c];
            hist[v]++;
            coarse[v >> AHE_BUCKET_LOG2]++;
        }
    }
    INTOP(2 * (R+1) * (R+1));

    for (int j = 0; j < M - 1; j += 2) {
        int min_c_0 = AHE_MAX(0, j - R);
        int max_c_0 = AHE_MIN(M - 1, j + R);
        int window_width_0 = max_c_0 - min_c_0 + 1;
        uint64_t area_base_0 = (uint64_t)window_width_0;

        column_top_down_fast_bucketed_lut(
            X, Y, hist, coarse, scale_lut,
            j, N, M, R, G,
            min_c_0, window_width_0, area_base_0, full_area
        );

        shift_right_at_bottom_bucketed(hist, coarse, X, j, N, M, R);

        int j_next = j + 1;
        int min_c_1 = AHE_MAX(0, j_next - R);
        int max_c_1 = AHE_MIN(M - 1, j_next + R);
        int window_width_1 = max_c_1 - min_c_1 + 1;
        uint64_t area_base_1 = (uint64_t)window_width_1;

        column_bottom_up_fast_bucketed_lut(
            X, Y, hist, coarse, scale_lut,
            j_next, N, M, R, G,
            min_c_1, window_width_1, area_base_1, full_area
        );

        if (j_next < M - 1) shift_right_at_top_bucketed(hist, coarse, X, j_next, N, M, R);
    }

    if (M & 1) {
        int j = M - 1;
        int min_c = AHE_MAX(0, j - R);
        int max_c = AHE_MIN(M - 1, j + R);
        int window_width = max_c - min_c + 1;
        uint64_t area_base = (uint64_t)window_width;

        column_top_down_fast_bucketed_lut(
            X, Y, hist, coarse, scale_lut,
            j, N, M, R, G,
            min_c, window_width, area_base, full_area
        );
    }

    free(scale_lut);
}

// ============================================================
// zig-zag implementation with unrolling, left/right CDF,
// and lookup-table scaling for full-size interior windows.
// ============================================================
void ahe_col_left_right_lut(const ahe_pixel_t *restrict X,
                            ahe_pixel_t *restrict Y,
                            ahe_hist_t *restrict hist,
                            int N,
                            int M,
                            int R,
                            uint64_t G) {
    if (N < 2 * R + 1 || M < 2 * R + 1) {
        ahe_basic_zigzag(X, Y, hist, N, M, R, G);
        return;
    }

    uint64_t full_area = 0;
    ahe_pixel_t *scale_lut = ahe_build_full_area_scale_lut(R, G, &full_area);

    if (scale_lut == NULL) {
        ahe_col_left_right(X, Y, hist, N, M, R, G);
        return;
    }

    // init histogram with the top-left most block (of size (R+1) x (R+1))
    hist_clear(hist, G);
    for (int r = 0; r <= R; r++) {
        for (int c = 0; c <= R; c++) hist[X[(size_t)r * (size_t)M + (size_t)c]]++;
    }
    INTOP((R+1) * (R+1));

    // Outer loop traverses columns
    for (int j = 0; j < M - 1; j += 2) {
        int min_c_0 = AHE_MAX(0, j - R);
        int max_c_0 = AHE_MIN(M - 1, j + R);
        int window_width_0 = max_c_0 - min_c_0 + 1;
        uint64_t area_base_0 = (uint64_t)window_width_0;

        column_top_down_fast_right_left_lut(
            X, Y, hist, scale_lut, j, N, M, R, G,
            min_c_0, window_width_0, area_base_0, full_area
        );

        shift_right_at_bottom_right_left_restrict(hist, X, j, N, M, R);

        int j_next = j + 1;
        int min_c_1 = AHE_MAX(0, j_next - R);
        int max_c_1 = AHE_MIN(M - 1, j_next + R);
        int window_width_1 = max_c_1 - min_c_1 + 1;
        uint64_t area_base_1 = (uint64_t)window_width_1;

        column_bottom_up_fast_right_left_lut(
            X, Y, hist, scale_lut, j_next, N, M, R, G,
            min_c_1, window_width_1, area_base_1, full_area
        );

        if (j_next < M - 1) shift_right_at_top_right_left_restrict(hist, X, j_next, N, M, R);
    }

    // clean up the last column if M is odd
    if (M & 1) {
        int j = M - 1;
        int min_c = AHE_MAX(0, j - R);
        int max_c = AHE_MIN(M - 1, j + R);
        int window_width = max_c - min_c + 1;
        uint64_t area_base = (uint64_t)window_width;

        column_top_down_fast_right_left_lut(
            X, Y, hist, scale_lut, j, N, M, R, G,
            min_c, window_width, area_base, full_area
        );
    }

    free(scale_lut);
}


// ============================================================
// zig-zag implementation with unrolling and left/right cdf optimization
// ============================================================
void ahe_col_left_right(const ahe_pixel_t *X, ahe_pixel_t *Y, ahe_hist_t *hist, int N, int M, int R, uint64_t G) {
    if (N < 2 * R + 1 || M < 2 * R + 1) {
        ahe_basic_zigzag(X, Y, hist, N, M, R, G);
        return;
    }

    // init histogram with the top-left most block (of size (R+1) x (R+1))
    hist_clear(hist, G);
    for (int r = 0; r <= R; r++) {
        for (int c = 0; c <= R; c++) hist[X[r * M + c]]++;
    }
    INTOP((R+1) * (R+1));

    // Outer loop traverses columns
    for (int j = 0; j < M - 1; j += 2) {
        // ==========================================
        // -> first pass top-down
        // ==========================================
        int min_c_0 = AHE_MAX(0, j - R);
        int max_c_0 = AHE_MIN(M - 1, j + R);
        int window_width_0 = max_c_0 - min_c_0 + 1;
        uint64_t area_base_0 = window_width_0;
        column_top_down_fast_right_left(X, Y, hist, j, N, M, R, G, min_c_0, window_width_0, area_base_0);

        // shift right
        shift_right_at_bottom_right_left(hist, X, j, N, M, R);


        // ==========================================
        // -> then pass bottom-up
        // ==========================================
        int j_next = j + 1;
        int min_c_1 = AHE_MAX(0, j_next - R);
        int max_c_1 = AHE_MIN(M - 1, j_next + R);
        int window_width_1 = max_c_1 - min_c_1 + 1;
        uint64_t area_base_1 = window_width_1;
        column_bottom_up_fast_right_left(X, Y, hist, j_next, N, M, R, G, min_c_1, window_width_1, area_base_1);

        // shift right
        if (j_next < M - 1) shift_right_at_top_right_left(hist, X, j_next, N, M, R);

    }

    // ==========================================
    // -> clean up the last column if M is odd
    //    we go top-down for the last col
    // ==========================================
    if (M & 1) {
        int j = M - 1;
        int min_c = AHE_MAX(0, j - R);
        int max_c = AHE_MIN(M - 1, j + R);
        int window_width = max_c - min_c + 1;
        uint64_t area_base = window_width;
        column_top_down_fast_right_left(X, Y, hist, j, N, M, R, G, min_c, window_width, area_base);
    }


}


// ============================================================
// zig-zag implementation unrolling twice
// ============================================================
void ahe_col_zigzag_unroll_twice(const ahe_pixel_t *X, ahe_pixel_t *Y, ahe_hist_t *hist, int N, int M, int R, uint64_t G) {
    if (N < 2 * R + 1 || M < 2 * R + 1) {
        ahe_basic_zigzag(X, Y, hist, N, M, R, G);
        return;
    }

    // init histogram with the top-left most block (of size (R+1) x (R+1))
    hist_clear(hist, G);
    for (int r = 0; r <= R; r++) {
        for (int c = 0; c <= R; c++) hist[X[r * M + c]]++;
    }
    INTOP((R+1) * (R+1));

    // Outer loop traverses columns
    for (int j = 0; j < M - 1; j += 2) {
        // ==========================================
        // -> first pass top-down
        // ==========================================
        int min_c_0 = AHE_MAX(0, j - R);
        int max_c_0 = AHE_MIN(M - 1, j + R);
        int window_width_0 = max_c_0 - min_c_0 + 1;
        uint64_t area_base_0 = window_width_0;
        column_top_down_fast(X, Y, hist, j, N, M, R, G, min_c_0, window_width_0, area_base_0);

        // shift right
        shift_right_at_bottom(hist, X, j, N, M, R);


        // ==========================================
        // -> then pass bottom-up
        // ==========================================
        int j_next = j + 1;
        int min_c_1 = AHE_MAX(0, j_next - R);
        int max_c_1 = AHE_MIN(M - 1, j_next + R);
        int window_width_1 = max_c_1 - min_c_1 + 1;
        uint64_t area_base_1 = window_width_1;
        column_bottom_up_fast(X, Y, hist, j_next, N, M, R, G, min_c_1, window_width_1, area_base_1);

        // shift right
        if (j_next < M - 1) shift_right_at_top(hist, X, j_next, N, M, R);

    }

    // ==========================================
    // -> clean up the last column if M is odd
    //    we go top-down for the last col
    // ==========================================
    if (M & 1) {
        int j = M - 1;
        int min_c = AHE_MAX(0, j - R);
        int max_c = AHE_MIN(M - 1, j + R);
        int window_width = max_c - min_c + 1;
        uint64_t area_base = window_width;
        column_top_down_fast(X, Y, hist, j, N, M, R, G, min_c, window_width, area_base);
    }


}


// ============================================================
// zig-zag implementation (column-by-column) with less branching
// ============================================================
void ahe_col_zigzag_less_branching(const ahe_pixel_t *restrict X,
                                   ahe_pixel_t *restrict Y,
                                   ahe_hist_t *restrict hist,
                                   int N,
                                   int M,
                                   int R,
                                   uint64_t G) {
    // we need to have at least 2R+1 rows and 2R+1 columns
    if (N < 2 * R + 1 || M < 2 * R + 1) {
        ahe_basic_zigzag(X, Y, hist, N, M, R, G);
        return;
    }

    // init histogram with the top-left most block (of size (R+1) x (R+1))
    hist_clear(hist, G);
    for (int r = 0; r <= R; r++) {
        for (int c = 0; c <= R; c++) hist[X[r * M + c]]++;
    }
    INTOP((R+1) * (R+1));

    int iterate_top_to_bottom = 1;

    // Outer loop traverses columns
    for (int j = 0; j < M; j++) {
        int min_c = AHE_MAX(0, j - R);
        int max_c = AHE_MIN(M - 1, j + R);
        int window_width = max_c - min_c + 1;
        uint64_t area_base = window_width;

        // use specialized loops for all special cases to remove branching
        if (iterate_top_to_bottom) {
            column_top_down_fast(X, Y, hist, j, N, M, R, G, min_c, window_width, area_base);
            // shift right
            if (j < M - 1) shift_right_at_bottom(hist, X, j, N, M, R);
        } else {
            column_bottom_up_fast(X, Y, hist, j, N, M, R, G, min_c, window_width, area_base);
            // shift right
            if (j < M - 1) shift_right_at_top(hist, X, j, N, M, R);
        }

        // flip direction for the next column
        iterate_top_to_bottom = !iterate_top_to_bottom;
    }
}


// ============================================================
// zig-zag implementation (column-by-column)
// ============================================================
void ahe_col_zigzag(const ahe_pixel_t *X, ahe_pixel_t *Y, ahe_hist_t *hist, int N, int M, int R, uint64_t G) {
    hist_clear(hist, G);

    // init histogram with the first block (top-left)
    int initial_r_max = AHE_MIN(R, N - 1);
    int initial_c_max = AHE_MIN(R, M - 1);
    for (int r = 0; r <= initial_r_max; r++) {
        for (int c = 0; c <= initial_c_max; c++) {
            hist[X[r * M + c]]++;
        }
    }
    INTOP((uint64_t)(initial_r_max + 1) * (uint64_t)(initial_c_max + 1));

    // iterate over the input image in a vertical zig-zag manner (column-by-column)
    int iterate_top_to_bottom = 1;
    int i = 0; // i tracks the current row

    // Outer loop traverses columns
    for (int j = 0; j < M; j++) {
        int min_c = AHE_MAX(0, j - R);
        int max_c = AHE_MIN(M - 1, j + R);
        int window_width = max_c - min_c + 1;

        // Inner loop traverses rows vertically
        while (1) {
            int min_r = AHE_MAX(0, i - R);
            int max_r = AHE_MIN(N - 1, i + R);
            int window_height = max_r - min_r + 1;
            uint64_t area = (uint64_t)window_height * (uint64_t)window_width;
            INTOP(1);

            emit_pixel(hist, X, Y, i, j, M, area, G);

            // update histogram for the next pixel in the vertical column
            if (iterate_top_to_bottom) {
                if (i < N - 1) {
                    // move down
                    int add_row = i + R + 1;
                    int remove_row = i - R;

                    if (add_row < N) {
                        hist_add_row_segment(hist, X, add_row, min_c, window_width, M);
                    }
                    if (remove_row >= 0) {
                        hist_remove_row_segment(hist, X, remove_row, min_c, window_width, M);
                    }
                    i++;
                } else {
                    break; // reached the bottom of the column
                }

            } else {
                if (i > 0) {
                    // move up
                    int add_row = i - R - 1;
                    int remove_row = i + R;

                    if (add_row >= 0) {
                        hist_add_row_segment(hist, X, add_row, min_c, window_width, M);
                    }
                    if (remove_row < N) {
                        hist_remove_row_segment(hist, X, remove_row, min_c, window_width, M);
                    }
                    i--;
                } else {
                    break; // reached the top of the column
                }
            }
        }

        // reached the end of the column: shift right to the next column
        if (j < M - 1) {
            int add_col = j + R + 1;
            int remove_col = j - R;

            // i is currently resting at either N-1 (bottom) or 0 (top)
            int current_min_r = AHE_MAX(0, i - R);
            int current_max_r = AHE_MIN(N - 1, i + R);
            int current_window_height = current_max_r - current_min_r + 1;

            if (add_col < M) {
                hist_add_col_segment(hist, X, add_col, current_min_r, current_window_height, M);
            }
            if (remove_col >= 0) {
                hist_remove_col_segment(hist, X, remove_col, current_min_r, current_window_height, M);
            }
        }

        // flip direction for the next column
        iterate_top_to_bottom = !iterate_top_to_bottom;
    }
}


// ============================================================
// zig-zag implementation (row-by-row)
// ============================================================
void ahe_basic_zigzag(const ahe_pixel_t *X, ahe_pixel_t *Y, ahe_hist_t *hist, int N, int M, int R, uint64_t G) {
    hist_clear(hist, G);

    // init histogram with the first block
    int initial_r_max = AHE_MIN(R, N - 1);
    int initial_c_max = AHE_MIN(R, M - 1);
    for (int r = 0; r <= initial_r_max; r++) {
        for (int c = 0; c <= initial_c_max; c++) {
            hist[X[r * M + c]]++;
        }
    }
    INTOP((uint64_t)(initial_r_max + 1) * (uint64_t)(initial_c_max + 1));


    // iterate over the input image in zig-zag manner
    int iterate_left_to_right = 1;
    int j = 0;
    for (int i = 0; i < N; i++) {
        int min_r = AHE_MAX(0, i - R);
        int max_r = AHE_MIN(N - 1, i + R);
        int window_height = max_r - min_r + 1;
        while (1) {
            int min_c = AHE_MAX(0, j - R);
            int max_c = AHE_MIN(M - 1, j + R);
            int window_width = max_c - min_c + 1;
            uint64_t area = (uint64_t)window_height * (uint64_t)window_width;
            INTOP(1);
            emit_pixel(hist, X, Y, i, j, M, area, G);

            // update histogram for the next pixel
            if (iterate_left_to_right) {
                if (j < M - 1) {
                    // move right
                    int add_col = j + R + 1;
                    int remove_col = j - R;
                    if (add_col < M) {
                        hist_add_col_segment(hist, X, add_col, min_r, window_height, M);
                    }
                    if (remove_col >= 0) {
                        hist_remove_col_segment(hist, X, remove_col, min_r, window_height, M);
                    }
                    j++;
                } else {
                    break;
                }

            } else {
                if (j > 0) {
                    // move left
                    int add_col = j - R - 1;
                    int remove_col = j + R;
                    if (add_col >= 0) {
                        hist_add_col_segment(hist, X, add_col, min_r, window_height, M);
                    }
                    if (remove_col < M) {
                        hist_remove_col_segment(hist, X, remove_col, min_r, window_height, M);
                    }
                    j--;
                } else {
                    break;
                }
            }

        }

        // go down to the next row and reset column index
        if (i < N - 1) {
            int add_row = i + R + 1;
            int remove_row = i - R;
            int min_c = iterate_left_to_right ? AHE_MAX(0, j - R) : 0;
            int max_c = iterate_left_to_right ? M - 1 : AHE_MIN(M - 1, j + R);
            int window_width = max_c - min_c + 1;
            if (add_row < N) {
                hist_add_row_segment(hist, X, add_row, min_c, window_width, M);
            }
            if (remove_row >= 0) {
                hist_remove_row_segment(hist, X, remove_row, min_c, window_width, M);
            }
        }

        iterate_left_to_right  = !iterate_left_to_right;
    }

    return;
}


// ============================================================
// row-by-row implementation
// ============================================================
void ahe_baseline_row_by_row(const ahe_pixel_t *X, ahe_pixel_t *Y, ahe_hist_t *hist, int N, int M, int R, uint64_t G) {
    for (int i = 0; i < N; ++i) {
        int min_y = AHE_MAX(0, i - R);
        int max_y = AHE_MIN(N - 1, i + R);
        int initial_height = max_y - min_y + 1;

        hist_clear(hist, G);

        int min_x = 0;
        int max_x = AHE_MIN(M - 1, R);
        int initial_width = max_x - min_x + 1;
        for (int y = min_y; y <= max_y; ++y) {
            hist_add_row_segment(hist, X, y, min_x, initial_width, M);
        }

        for (int j = 0; j < M; ++j) {
            int current_min_x = AHE_MAX(0, j - R);
            int current_max_x = AHE_MIN(M - 1, j + R);
            uint64_t area = (uint64_t) (initial_height) * (current_max_x - current_min_x + 1);
            INTOP(1);

            emit_pixel(hist, X, Y, i, j, M, area, G);

            // --- THE SLIDE: Update the histogram for the NEXT pixel (j + 1) ---
            if (j + 1 < M) {
                // If the left-most column of the old window is falling behind, remove it
                if (j - R >= 0) {
                    hist_remove_col_segment(hist, X, j - R, min_y, initial_height, M);
                }

                // If a new column is entering the window from the right, add it
                if (j + 1 + R < M) {
                    hist_add_col_segment(hist, X, j + 1 + R, min_y, initial_height, M);
                }
            }
        }
    }
    return;
}
