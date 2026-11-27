#ifndef AHE_INTERNALS_H
#define AHE_INTERNALS_H

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include "ahe_types.h"
#include "intop_counter.h"

#ifndef AHE_ALWAYS_INLINE
#define AHE_ALWAYS_INLINE inline __attribute__((always_inline))
#endif


#define AHE_MAX(a, b) ((a) > (b) ? (a) : (b))
#define AHE_MIN(a, b) ((a) < (b) ? (a) : (b))

/* =======================================================================
 * Histogram Manipulation Functions
 * =======================================================================
 * These are the operations we need to perform when we slide the window
 * across the image to update the histogram.
 * =======================================================================*/

/* zero out the histogram bins from 0 to G-1 */
AHE_ALWAYS_INLINE
static void hist_clear(ahe_hist_t *hist, uint64_t G)
{
    for (uint64_t k = 0; k < G; k++) hist[k] = 0;
}


/* add a horizontal segment of pixels to the histogram
 * pixels [min_c .. min_c + width - 1] */
AHE_ALWAYS_INLINE
static void hist_add_row_segment(ahe_hist_t *hist, const ahe_pixel_t *X,
                         int row, int min_c, int widht, int M)
{
    const ahe_pixel_t *p = X + (size_t) row * M + min_c;
    for (int c = 0; c < widht; c++) hist[p[c]]++;
    INTOP(widht);
}

/* remove a horizontal segment of pixels to the histogram
 * pixels [min_c .. min_c + width - 1] */
AHE_ALWAYS_INLINE
static void hist_remove_row_segment(ahe_hist_t *hist, const ahe_pixel_t *X,
                            int row, int min_c, int widht, int M)
{
    const ahe_pixel_t *p = X + (size_t) row * M + min_c;
    for (int c = 0; c < widht; c++) hist[p[c]]--;
    INTOP(widht);
}

/* add a horizontal segment of pixels to the histogram and
 * remove another horizontal segment of pixels from the histogram
 * pixels [min_c .. min_c + width - 1] */
AHE_ALWAYS_INLINE
static void hist_add_remove_segment(ahe_hist_t *hist, const ahe_pixel_t *X,
                            int add_row, int remove_row, int min_c, int width, int M)
{
    const ahe_pixel_t *p_add    = X + (size_t) add_row    * M + min_c;
    const ahe_pixel_t *p_remove = X + (size_t) remove_row * M + min_c;
    for (int c = 0; c < width; c++) {
        hist[p_add[c]]++;
        hist[p_remove[c]]--;
    }
    INTOP(2 * width);
}

/* add a vertical segment of pixels to the histogram
 * pixels [min_r .. min_r + height - 1] */
AHE_ALWAYS_INLINE
static void hist_add_col_segment(ahe_hist_t *hist, const ahe_pixel_t *X,
                         int col, int min_r, int height, int M)
{
    for (int r = 0; r < height; r++) hist[X[(size_t)(min_r + r) * M + col]]++;
    INTOP(height);
}

/* remove a vertical segment of pixels to the histogram
 * pixels [min_r .. min_r + height - 1] */
AHE_ALWAYS_INLINE
static void hist_remove_col_segment(ahe_hist_t *hist, const ahe_pixel_t *X,
                            int col, int min_r, int height, int M)
{
    for (int r = 0; r < height; r++) hist[X[(size_t)(min_r + r) * M + col]]--;
    INTOP(height);
}

// add restrict to remove potential aliasing and allow for better compiler optimizations
AHE_ALWAYS_INLINE
static void hist_add_row_segment_restrict(ahe_hist_t * restrict hist, const ahe_pixel_t * restrict X,
                         int row, int min_c, int widht, int M)
{
    const ahe_pixel_t *p = X + (size_t) row * M + min_c;
    for (int c = 0; c < widht; c++) hist[p[c]]++;
    INTOP(widht);
}

AHE_ALWAYS_INLINE
static void hist_remove_row_segment_restrict(ahe_hist_t * restrict hist, const ahe_pixel_t * restrict X,
                            int row, int min_c, int widht, int M)
{
    const ahe_pixel_t *p = X + (size_t) row * M + min_c;
    for (int c = 0; c < widht; c++) hist[p[c]]--;
    INTOP(widht);
}

AHE_ALWAYS_INLINE
static void hist_add_remove_segment_restrict(ahe_hist_t * restrict hist, const ahe_pixel_t * restrict X,
                            int add_row, int remove_row, int min_c, int width, int M)
{
    const ahe_pixel_t *p_add    = X + (size_t) add_row    * M + min_c;
    const ahe_pixel_t *p_remove = X + (size_t) remove_row * M + min_c;
    for (int c = 0; c < width; c++) {
        hist[p_add[c]]++;
        hist[p_remove[c]]--;
    }
    INTOP(2 * width);
}

AHE_ALWAYS_INLINE
static void hist_add_col_segment_restrict(ahe_hist_t * restrict hist, const ahe_pixel_t * restrict X,
                         int col, int min_r, int height, int M)
{
    for (int r = 0; r < height; r++) hist[X[(size_t)(min_r + r) * M + col]]++;
    INTOP(height);
}

AHE_ALWAYS_INLINE
static void hist_remove_col_segment_restrict(ahe_hist_t * restrict hist, const ahe_pixel_t * restrict X,
                            int col, int min_r, int height, int M)
{
    for (int r = 0; r < height; r++) hist[X[(size_t)(min_r + r) * M + col]]--;
    INTOP(height);
}


/* ======================================================================
 * Pixel Computation Function
 * =======================================================================
 * This function computes the CDF value for a given pixel value based on
 * the current histogram and the area of the window.
 * The CDF uses weights of 1 for all pixels in the window, except for the
 * current pixel which has a weight of 0.5
 * =======================================================================*/


AHE_ALWAYS_INLINE
static ahe_pixel_t compute_y(const ahe_hist_t *hist, ahe_pixel_t pixel_value,
                                uint64_t area, uint64_t G)
{
    ahe_cdf_t cdf = 0;
    for (int k = 0; k < (int)pixel_value; k++) {
        cdf += hist[k];
    }
    cdf = 2ULL * cdf + hist[pixel_value];

    cdf = (cdf * (uint64_t)(G - 1)) / (2ULL * area);

    INTOP(pixel_value + 5);
    return (ahe_pixel_t)cdf;
}

AHE_ALWAYS_INLINE
static ahe_pixel_t compute_y_right_left(const ahe_hist_t *hist, ahe_pixel_t pixel_value,
                                uint64_t area, uint64_t G)
{
    ahe_cdf_t cdf = 0;
    if (pixel_value < G/2) {
        for (int k = 0; k < (int)pixel_value; k++) {
            cdf += hist[k];
        }
        cdf = 2ULL * cdf + hist[pixel_value];
        INTOP(pixel_value + 2);
    } else {
        for (int k = (int)G - 1; k > (int)pixel_value; k--) {
            cdf += hist[k];
        }
        cdf = 2ULL * area - hist[pixel_value] - 2ULL * cdf;
        INTOP((int)G - 1 - (int)pixel_value + 4);
    }

    cdf = (cdf * (uint64_t)(G - 1)) / (2ULL * area);
    INTOP(3);
    return (ahe_pixel_t)cdf;
}

AHE_ALWAYS_INLINE
static ahe_pixel_t compute_y_right_left_multiacc(const ahe_hist_t *hist, ahe_pixel_t pixel_value,
                                uint64_t area, uint64_t G)
{
    ahe_cdf_t cdf0 = 0, cdf1 = 0, cdf2 = 0, cdf3 = 0;

    if (pixel_value < G / 2) {
        int k = 0;
        for (; k + 3 < (int)pixel_value; k += 4) {
            cdf0 += hist[k];
            cdf1 += hist[k + 1];
            cdf2 += hist[k + 2];
            cdf3 += hist[k + 3];
        }
        for (; k < (int)pixel_value; k++) cdf0 += hist[k];
        ahe_cdf_t cdf = (cdf0 + cdf1) + (cdf2 + cdf3);
        cdf = 2ULL * cdf + hist[pixel_value];
        INTOP((int)pixel_value + 5);
        cdf = (cdf * (uint64_t)(G - 1)) / (2ULL * area);
        INTOP(3);
        return (ahe_pixel_t)cdf;
    } else {
        int k = (int)G - 1;
        for (; k - 3 > (int)pixel_value; k -= 4) {
            cdf0 += hist[k];
            cdf1 += hist[k - 1];
            cdf2 += hist[k - 2];
            cdf3 += hist[k - 3];
        }
        for (; k > (int)pixel_value; k--) cdf0 += hist[k];
        ahe_cdf_t cdf = (cdf0 + cdf1) + (cdf2 + cdf3);
        cdf = 2ULL * area - hist[pixel_value] - 2ULL * cdf;
        INTOP((int)G - 1 - (int)pixel_value + 7);
        cdf = (cdf * (uint64_t)(G - 1)) / (2ULL * area);
        INTOP(3);
        return (ahe_pixel_t)cdf;
    }
}

AHE_ALWAYS_INLINE
static void emit_pixel(const ahe_hist_t *hist, const ahe_pixel_t *X, ahe_pixel_t *Y,
                    int i, int j, int M, uint64_t area, uint64_t G)
{
    size_t idx = (size_t)i * M + j;
    Y[idx] = compute_y(hist, X[idx], area, G);
}

AHE_ALWAYS_INLINE
static void emit_pixel_right_left(const ahe_hist_t *hist, const ahe_pixel_t *X, ahe_pixel_t *Y,
                    int i, int j, int M, uint64_t area, uint64_t G)
{
    size_t idx = (size_t)i * M + j;
    Y[idx] = compute_y_right_left(hist, X[idx], area, G);
}

AHE_ALWAYS_INLINE
static void emit_pixel_right_left_restrict(const ahe_hist_t * restrict hist, const ahe_pixel_t * restrict X, ahe_pixel_t * restrict Y,
                    int i, int j, int M, uint64_t area, uint64_t G)
{
    size_t idx = (size_t)i * M + j;
    Y[idx] = compute_y_right_left(hist, X[idx], area, G);
}

AHE_ALWAYS_INLINE
static void emit_pixel_right_left_multiacc(const ahe_hist_t * restrict hist, const ahe_pixel_t * restrict X, ahe_pixel_t * restrict Y,
                    int i, int j, int M, uint64_t area, uint64_t G)
{
    size_t idx = (size_t)i * M + j;
    Y[idx] = compute_y_right_left_multiacc(hist, X[idx], area, G);
}

AHE_ALWAYS_INLINE
static ahe_pixel_t ahe_scale_rank2_div_raw(uint64_t rank2, uint64_t denom2, uint64_t G)
{
#if defined(__SIZEOF_INT128__)
    ahe_pixel_t y = (ahe_pixel_t)(((__uint128_t)rank2 * (uint64_t)(G - 1)) / denom2);
#else
    ahe_pixel_t y = (ahe_pixel_t)((rank2 * (uint64_t)(G - 1)) / denom2);
#endif
    return y;
}

AHE_ALWAYS_INLINE
static ahe_pixel_t ahe_scale_rank2_div(uint64_t rank2, uint64_t denom2, uint64_t G)
{
    ahe_pixel_t y = ahe_scale_rank2_div_raw(rank2, denom2, G);
    INTOP(3);
    return y;
}

/*
 * Mid-rank:
 *
 * rank2 = 2 * (# smaller) + (# equal)
 *
 * If scanning from the right:
 *
 * rank2 = 2 * area - 2 * (# greater) - (# equal)
 */
AHE_ALWAYS_INLINE
static uint64_t ahe_rank2_right_left(const ahe_hist_t *hist, ahe_pixel_t pixel,
                                     uint64_t area, uint64_t G)
{
    uint64_t p = (uint64_t)pixel;

    if (p <= (G - 1) / 2) {
        uint64_t less = 0;

        for (uint64_t k = 0; k < p; ++k) {
            less += hist[k];
        }

        INTOP(p + 2);
        return 2ULL * less + (uint64_t)hist[p];
    }

    uint64_t greater = 0;

    for (uint64_t k = p + 1; k < G; ++k) {
        greater += hist[k];
    }

    INTOP((G - 1 - p) + 4);
    return 2ULL * area - 2ULL * greater - (uint64_t)hist[p];
}

AHE_ALWAYS_INLINE
static void emit_pixel_right_left_div(const ahe_hist_t *restrict hist,
                                      const ahe_pixel_t *restrict X,
                                      ahe_pixel_t *restrict Y,
                                      int i, int j, int M,
                                      uint64_t area, uint64_t G)
{
    size_t idx = (size_t)i * (size_t)M + (size_t)j;
    ahe_pixel_t pixel = X[idx];
    uint64_t rank2 = ahe_rank2_right_left(hist, pixel, area, G);
    uint64_t denom2 = 2ULL * area;

    Y[idx] = ahe_scale_rank2_div(rank2, denom2, G);
}

AHE_ALWAYS_INLINE
static void emit_pixel_right_left_lut_full(const ahe_hist_t *restrict hist,
                                           const ahe_pixel_t *restrict X,
                                           ahe_pixel_t *restrict Y,
                                           const ahe_pixel_t *restrict scale_lut,
                                           int i, int j, int M,
                                           uint64_t full_area,
                                           uint64_t G)
{
    size_t idx = (size_t)i * (size_t)M + (size_t)j;
    ahe_pixel_t pixel = X[idx];
    uint64_t rank2 = ahe_rank2_right_left(hist, pixel, full_area, G);

    Y[idx] = scale_lut[rank2];
}

AHE_ALWAYS_INLINE
static void hist_update_row_segments(ahe_hist_t *restrict hist,
                                     const ahe_pixel_t *restrict X,
                                     int remove_row,
                                     int add_row,
                                     int min_c,
                                     int window_width,
                                     int M)
{
    const ahe_pixel_t *remove_ptr =
        X + (size_t)remove_row * (size_t)M + (size_t)min_c;
    const ahe_pixel_t *add_ptr =
        X + (size_t)add_row * (size_t)M + (size_t)min_c;

    for (int c = 0; c < window_width; ++c) {
        hist[remove_ptr[c]]--;
        hist[add_ptr[c]]++;
    }

    INTOP(2 * window_width);
}

static ahe_pixel_t *ahe_build_full_area_scale_lut(int R, uint64_t G, uint64_t *full_area_out)
{
    uint64_t B = 2ULL * (uint64_t)R + 1ULL;
    uint64_t full_area = B * B;
    uint64_t denom2 = 2ULL * full_area;

    ahe_pixel_t *lut = (ahe_pixel_t *)malloc((size_t)(denom2 + 1ULL) * sizeof(ahe_pixel_t));
    if (lut == NULL) {
        return NULL;
    }

    for (uint64_t rank2 = 0; rank2 <= denom2; ++rank2) {
        lut[rank2] = ahe_scale_rank2_div_raw(rank2, denom2, G);
    }

    *full_area_out = full_area;
    return lut;
}


/* =======================================================================
 * Iteration Control Functions
 * =======================================================================*/

/* area_base is the window width; compute_y applies the factor of 2 itself. */
AHE_ALWAYS_INLINE
static void column_bottom_up_fast(const ahe_pixel_t *X, ahe_pixel_t *Y, ahe_hist_t *hist,
                             int j, int N, int M, int R, uint64_t G,
                             int min_c, int window_width, uint64_t area_base)
{
    // add a row until window height goes: R+1 -> 2R+1
    for (int i = N - 1; i > N - 1 - R; i--) {
        emit_pixel(hist, X, Y, i, j, M, area_base * (N - i + R), G);
        hist_add_row_segment(hist, X, i - R - 1, min_c, window_width, M);
        INTOP(1);
    }
    // add a row and remove a row (keep window height constant at 2R+1)
    for (int i = N - 1 - R; i > R; i--) {
        emit_pixel(hist, X, Y, i, j, M, area_base * (2 * R + 1), G);
        hist_add_remove_segment(hist, X, i - R - 1, i + R, min_c, window_width, M);
    }
    INTOP(1);
    // remove a row until window height goes: 2R+1 -> R+1
    for (int i = R; i > 0; i--) {
        emit_pixel(hist, X, Y, i, j, M, area_base * (i + R + 1), G);
        hist_remove_row_segment(hist, X, i + R, min_c, window_width, M);
        INTOP(1);
    }
    // last pixel
    emit_pixel(hist, X, Y, 0, j, M, area_base * (R + 1), G);
    INTOP(1);
}

AHE_ALWAYS_INLINE
static void column_top_down_fast(const ahe_pixel_t *X, ahe_pixel_t *Y, ahe_hist_t *hist,
                             int j, int N, int M, int R, uint64_t G,
                             int min_c, int window_width, uint64_t area_base)
{
    // add a row until window height goes: R+1 -> 2R+1
    for (int i = 0; i < R; i++) {
        emit_pixel(hist, X, Y, i, j, M, area_base * (i + R + 1), G);
        hist_add_row_segment(hist, X, i + R + 1, min_c, window_width, M);
        INTOP(1);
    }
    // add a row and remove a row (keep window height constant at 2R+1)
    for (int i = R; i < N - R - 1; i++) {
        emit_pixel(hist, X, Y, i, j, M, area_base * (2 * R + 1), G);
        hist_add_remove_segment(hist, X, i + R + 1, i - R, min_c, window_width, M);
    }
    INTOP(1);
    // remove a row until window height goes: 2R+1 -> R+1
    for (int i = N - R - 1; i < N - 1; i++) {
        emit_pixel(hist, X, Y, i, j, M, area_base * (N - i + R), G);
        hist_remove_row_segment(hist, X, i - R, min_c, window_width, M);
        INTOP(1);
    }
    // last pixel
    emit_pixel(hist, X, Y, N - 1 , j , M , area_base * (R + 1), G);
    INTOP(1);
}

AHE_ALWAYS_INLINE
static void shift_right_at_top(ahe_hist_t *hist, const ahe_pixel_t *X,
                                       int j, int N, int M, int R)
{
    (void)N;
    int add_col = j + R + 1;
    int remove_col = j - R;
    if (add_col < M) {
        for (int k = 0; k <= R; k++) hist[X[k * M + add_col]]++;
        INTOP(R+1);
    }
    if (remove_col >= 0) {
        for (int k = 0; k <= R; k++) hist[X[k * M + remove_col]]--;
        INTOP(R+1);
    }
}

AHE_ALWAYS_INLINE
static void shift_right_at_bottom(ahe_hist_t *hist, const ahe_pixel_t *X,
                                       int j, int N, int M, int R)
{
    int add_col = j + R + 1;
    int remove_col = j - R;
    if (add_col < M) {
        for (int k = 0; k <= R; k++) hist[X[(N - 1 - k) * M + add_col]]++;
        INTOP(R+1);
    }
    if (remove_col >= 0) {
        for (int k = 0; k <= R; k++) hist[X[(N - 1 - k) * M + remove_col]]--;
        INTOP(R+1);
    }
}

// Right-left version of iteration control functions
AHE_ALWAYS_INLINE
static void column_bottom_up_fast_right_left(const ahe_pixel_t *X, ahe_pixel_t *Y, ahe_hist_t *hist,
                             int j, int N, int M, int R, uint64_t G,
                             int min_c, int window_width, uint64_t area_base)
{
    // add a row until window height goes: R+1 -> 2R+1
    for (int i = N - 1; i > N - 1 - R; i--) {
        emit_pixel_right_left(hist, X, Y, i, j, M, area_base * (N - i + R), G);
        hist_add_row_segment(hist, X, i - R - 1, min_c, window_width, M);
        INTOP(1);
    }
    // add a row and remove a row (keep window height constant at 2R+1)
    for (int i = N - 1 - R; i > R; i--) {
        emit_pixel_right_left(hist, X, Y, i, j, M, area_base * (2 * R + 1), G);
        hist_add_remove_segment(hist, X, i - R - 1, i + R, min_c, window_width, M);
    }
    INTOP(1);
    // remove a row until window height goes: 2R+1 -> R+1
    for (int i = R; i > 0; i--) {
        emit_pixel_right_left(hist, X, Y, i, j, M, area_base * (i + R + 1), G);
        hist_remove_row_segment(hist, X, i + R, min_c, window_width, M);
        INTOP(1);
    }
    // last pixel
    emit_pixel_right_left(hist, X, Y, 0, j, M, area_base * (R + 1), G);
    INTOP(1);
}

AHE_ALWAYS_INLINE
static void column_top_down_fast_right_left(const ahe_pixel_t *X, ahe_pixel_t *Y, ahe_hist_t *hist,
                             int j, int N, int M, int R, uint64_t G,
                             int min_c, int window_width, uint64_t area_base)
{
    // add a row until window height goes: R+1 -> 2R+1
    for (int i = 0; i < R; i++) {
        emit_pixel_right_left(hist, X, Y, i, j, M, area_base * (i + R + 1), G);
        hist_add_row_segment(hist, X, i + R + 1, min_c, window_width, M);
        INTOP(1);
    }
    // add a row and remove a row (keep window height constant at 2R+1)
    for (int i = R; i < N - R - 1; i++) {
        emit_pixel_right_left(hist, X, Y, i, j, M, area_base * (2 * R + 1), G);
        hist_add_remove_segment(hist, X, i + R + 1, i - R, min_c, window_width, M);
    }
    INTOP(1);
    // remove a row until window height goes: 2R+1 -> R+1
    for (int i = N - R - 1; i < N - 1; i++) {
        emit_pixel_right_left(hist, X, Y, i, j, M, area_base * (N - i + R), G);
        hist_remove_row_segment(hist, X, i - R, min_c, window_width, M);
        INTOP(1);
    }
    // last pixel
    emit_pixel_right_left(hist, X, Y, N - 1 , j , M , area_base * (R + 1), G);
    INTOP(1);
}


AHE_ALWAYS_INLINE
static void shift_right_at_top_right_left(ahe_hist_t *hist, const ahe_pixel_t *X,
                                       int j, int N, int M, int R)
{
    (void)N;
    int add_col = j + R + 1;
    int remove_col = j - R;
    if (add_col < M) {
        for (int k = 0; k <= R; k++) hist[X[k * M + add_col]]++;
        INTOP(R+1);
    }
    if (remove_col >= 0) {
        for (int k = 0; k <= R; k++) hist[X[k * M + remove_col]]--;
        INTOP(R+1);
    }
}

AHE_ALWAYS_INLINE
static void shift_right_at_bottom_right_left(ahe_hist_t *hist, const ahe_pixel_t *X,
                                       int j, int N, int M, int R)
{
    int add_col = j + R + 1;
    int remove_col = j - R;
    if (add_col < M) {
        for (int k = 0; k <= R; k++) hist[X[(N - 1 - k) * M + add_col]]++;
        INTOP(R+1);
    }
    if (remove_col >= 0) {
        for (int k = 0; k <= R; k++) hist[X[(N - 1 - k) * M + remove_col]]--;
        INTOP(R+1);
    }
}

// restrict on right-left version of iteration control functions
AHE_ALWAYS_INLINE
static void column_bottom_up_fast_right_left_restrict(const ahe_pixel_t * restrict X, ahe_pixel_t * restrict Y, ahe_hist_t * restrict hist,
                             int j, int N, int M, int R, uint64_t G,
                             int min_c, int window_width, uint64_t area_base)
{
    // add a row until window height goes: R+1 -> 2R+1
    for (int i = N - 1; i > N - 1 - R; i--) {
        emit_pixel_right_left_restrict(hist, X, Y, i, j, M, area_base * (N - i + R), G);
        hist_add_row_segment_restrict(hist, X, i - R - 1, min_c, window_width, M);
        INTOP(1);
    }
    // add a row and remove a row (keep window height constant at 2R+1)
    for (int i = N - 1 - R; i > R; i--) {
        emit_pixel_right_left_restrict(hist, X, Y, i, j, M, area_base * (2 * R + 1), G);
        hist_add_remove_segment_restrict(hist, X, i - R - 1, i + R, min_c, window_width, M);
    }
    INTOP(1);
    // remove a row until window height goes: 2R+1 -> R+1
    for (int i = R; i > 0; i--) {
        emit_pixel_right_left_restrict(hist, X, Y, i, j, M, area_base * (i + R + 1), G);
        hist_remove_row_segment_restrict(hist, X, i + R, min_c, window_width, M);
        INTOP(1);
    }
    // last pixel
    emit_pixel_right_left_restrict(hist, X, Y, 0, j, M, area_base * (R + 1), G);
    INTOP(1);
}


AHE_ALWAYS_INLINE
static void column_top_down_fast_right_left_restrict(const ahe_pixel_t * restrict X, ahe_pixel_t * restrict Y, ahe_hist_t * restrict hist,
                             int j, int N, int M, int R, uint64_t G,
                             int min_c, int window_width, uint64_t area_base)
{
    // add a row until window height goes: R+1 -> 2R+1
    for (int i = 0; i < R; i++) {
        emit_pixel_right_left_restrict(hist, X, Y, i, j, M, area_base * (i + R + 1), G);
        hist_add_row_segment_restrict(hist, X, i + R + 1, min_c, window_width, M);
        INTOP(1);
    }
    // add a row and remove a row (keep window height constant at 2R+1)
    for (int i = R; i < N - R - 1; i++) {
        emit_pixel_right_left_restrict(hist, X, Y, i, j, M, area_base * (2 * R + 1), G);
        hist_add_remove_segment_restrict(hist, X, i + R + 1, i - R, min_c, window_width, M);
    }
    INTOP(1);
    // remove a row until window height goes: 2R+1 -> R+1
    for (int i = N - R - 1; i < N - 1; i++) {
        emit_pixel_right_left_restrict(hist, X, Y, i, j, M, area_base * (N - i + R), G);
        hist_remove_row_segment_restrict(hist, X, i - R, min_c, window_width, M);
        INTOP(1);
    }
    // last pixel
    emit_pixel_right_left_restrict(hist, X, Y, N - 1 , j , M , area_base * (R + 1), G);
    INTOP(1);
}


AHE_ALWAYS_INLINE
static void shift_right_at_top_right_left_restrict(ahe_hist_t * restrict hist, const ahe_pixel_t * restrict X,
                                       int j, int N, int M, int R)
{
    (void)N;
    int add_col = j + R + 1;
    int remove_col = j - R;
    if (add_col < M) {
        for (int k = 0; k <= R; k++) hist[X[k * M + add_col]]++;
        INTOP(R+1);
    }
    if (remove_col >= 0) {
        for (int k = 0; k <= R; k++) hist[X[k * M + remove_col]]--;
        INTOP(R+1);
    }
}

AHE_ALWAYS_INLINE
static void shift_right_at_bottom_right_left_restrict(ahe_hist_t * restrict hist, const ahe_pixel_t * restrict X,
                                       int j, int N, int M, int R)
{
    int add_col = j + R + 1;
    int remove_col = j - R;
    if (add_col < M) {
        for (int k = 0; k <= R; k++) hist[X[(N - 1 - k) * M + add_col]]++;
        INTOP(R+1);
    }
    if (remove_col >= 0) {
        for (int k = 0; k <= R; k++) hist[X[(N - 1 - k) * M + remove_col]]--;
        INTOP(R+1);
    }
}

AHE_ALWAYS_INLINE
static void column_top_down_fast_right_left_lut(const ahe_pixel_t *restrict X,
                                                ahe_pixel_t *restrict Y,
                                                ahe_hist_t *restrict hist,
                                                const ahe_pixel_t *restrict scale_lut,
                                                int j, int N, int M, int R,
                                                uint64_t G,
                                                int min_c,
                                                int window_width,
                                                uint64_t area_base,
                                                uint64_t full_area)
{
    int B = 2 * R + 1;

    for (int i = 0; i < R; ++i) {
        uint64_t area = area_base * (uint64_t)(i + R + 1);

        emit_pixel_right_left_div(hist, X, Y, i, j, M, area, G);
        hist_add_row_segment_restrict(hist, X, i + R + 1, min_c, window_width, M);
        INTOP(1);
    }

    if (window_width == B) {
        for (int i = R; i < N - R - 1; ++i) {
            emit_pixel_right_left_lut_full(hist, X, Y, scale_lut, i, j, M, full_area, G);
            hist_update_row_segments(hist, X, i - R, i + R + 1, min_c, window_width, M);
        }
    } else {
        uint64_t area = area_base * (uint64_t)B;
        INTOP(1); 

        for (int i = R; i < N - R - 1; ++i) {
            emit_pixel_right_left_div(hist, X, Y, i, j, M, area, G);
            hist_update_row_segments(hist, X, i - R, i + R + 1, min_c, window_width, M);
        }
    }

    for (int i = N - R - 1; i < N - 1; ++i) {
        uint64_t area = area_base * (uint64_t)(N - i + R);

        emit_pixel_right_left_div(hist, X, Y, i, j, M, area, G);
        hist_remove_row_segment_restrict(hist, X, i - R, min_c, window_width, M);
        INTOP(1);
    }

    emit_pixel_right_left_div(hist, X, Y, N - 1, j, M, area_base * (uint64_t)(R + 1), G);
    INTOP(1);
}

AHE_ALWAYS_INLINE
static void column_bottom_up_fast_right_left_lut(const ahe_pixel_t *restrict X,
                                                 ahe_pixel_t *restrict Y,
                                                 ahe_hist_t *restrict hist,
                                                 const ahe_pixel_t *restrict scale_lut,
                                                 int j, int N, int M, int R,
                                                 uint64_t G,
                                                 int min_c,
                                                 int window_width,
                                                 uint64_t area_base,
                                                 uint64_t full_area)
{
    int B = 2 * R + 1;

    for (int i = N - 1; i > N - 1 - R; --i) {
        uint64_t area = area_base * (uint64_t)(N - i + R);

        emit_pixel_right_left_div(hist, X, Y, i, j, M, area, G);
        hist_add_row_segment_restrict(hist, X, i - R - 1, min_c, window_width, M);
        INTOP(1);
    }

    if (window_width == B) {
        for (int i = N - 1 - R; i > R; --i) {
            emit_pixel_right_left_lut_full(hist, X, Y, scale_lut, i, j, M, full_area, G);
            hist_update_row_segments(hist, X, i + R, i - R - 1, min_c, window_width, M);
        }
    } else {
        uint64_t area = area_base * (uint64_t)B;
        INTOP(1);

        for (int i = N - 1 - R; i > R; --i) {
            emit_pixel_right_left_div(hist, X, Y, i, j, M, area, G);
            hist_update_row_segments(hist, X, i + R, i - R - 1, min_c, window_width, M);
        }
    }

    for (int i = R; i > 0; --i) {
        uint64_t area = area_base * (uint64_t)(i + R + 1);

        emit_pixel_right_left_div(hist, X, Y, i, j, M, area, G);
        hist_remove_row_segment_restrict(hist, X, i + R, min_c, window_width, M);
        INTOP(1);
    }

    emit_pixel_right_left_div(hist, X, Y, 0, j, M, area_base * (uint64_t)(R + 1), G);
    INTOP(1);
}

// Multiple accumulator version of column_top_down_fast_right_left
AHE_ALWAYS_INLINE
static void column_top_down_fast_right_left_restrict_multiacc(const ahe_pixel_t * restrict X, ahe_pixel_t * restrict Y, ahe_hist_t * restrict hist,
                             int j, int N, int M, int R, uint64_t G,
                             int min_c, int window_width, uint64_t area_base)
{
    // add a row until window height goes: R+1 -> 2R+1
    for (int i = 0; i < R; i++) {
        emit_pixel_right_left_multiacc(hist, X, Y, i, j, M, area_base * (i + R + 1), G);
        hist_add_row_segment_restrict(hist, X, i + R + 1, min_c, window_width, M);
        INTOP(1);
    }
    // add a row and remove a row (keep window height constant at 2R+1)
    for (int i = R; i < N - R - 1; i++) {
        emit_pixel_right_left_multiacc(hist, X, Y, i, j, M, area_base * (2 * R + 1), G);
        hist_add_remove_segment_restrict(hist, X, i + R + 1, i - R, min_c, window_width, M);
    }
    INTOP(1);
    // remove a row until window height goes: 2R+1 -> R+1
    for (int i = N - R - 1; i < N - 1; i++) {
        emit_pixel_right_left_multiacc(hist, X, Y, i, j, M, area_base * (N - i + R), G);
        hist_remove_row_segment_restrict(hist, X, i - R, min_c, window_width, M);
        INTOP(1);
    }
    // last pixel
    emit_pixel_right_left_multiacc(hist, X, Y, N - 1 , j , M , area_base * (R + 1), G);
    INTOP(1);
}

AHE_ALWAYS_INLINE
static void column_bottom_up_fast_right_left_restrict_multiacc(const ahe_pixel_t * restrict X, ahe_pixel_t * restrict Y, ahe_hist_t * restrict hist,
                             int j, int N, int M, int R, uint64_t G,
                             int min_c, int window_width, uint64_t area_base)
{
    // add a row until window height goes: R+1 -> 2R+1
    for (int i = N - 1; i > N - 1 - R; i--) {
        emit_pixel_right_left_multiacc(hist, X, Y, i, j, M, area_base * (N - i + R), G);
        hist_add_row_segment_restrict(hist, X, i - R - 1, min_c, window_width, M);
        INTOP(1);
    }
    // add a row and remove a row (keep window height constant at 2R+1)
    for (int i = N - 1 - R; i > R; i--) {
        emit_pixel_right_left_multiacc(hist, X, Y, i, j, M, area_base * (2 * R + 1), G);
        hist_add_remove_segment_restrict(hist, X, i - R - 1, i + R, min_c, window_width, M);
    }
    INTOP(1);
    // remove a row until window height goes: 2R+1 -> R+1
    for (int i = R; i > 0; i--) {
        emit_pixel_right_left_multiacc(hist, X, Y, i, j, M, area_base * (i + R + 1), G);
        hist_remove_row_segment_restrict(hist, X, i + R, min_c, window_width, M);
        INTOP(1);
    }
    // last pixel
    emit_pixel_right_left_multiacc(hist, X, Y, 0, j, M, area_base * (R + 1), G);
    INTOP(1);
}


/* =======================================================================
 * Two-level / sqrt-decomposition ("bucketed") histogram
 * =======================================================================
 * Coarse companion array alongside `hist`: each entry sums AHE_BUCKET_SIZE
 * consecutive hist bins. A CDF query then reads a handful of coarse entries
 * plus the partial bin around v, costing O(G/B + B) instead of O(G).
 * Minimized at B ~ sqrt(G).
 * =======================================================================*/
#ifndef AHE_BUCKET_LOG2
#define AHE_BUCKET_LOG2 4u
#endif
#define AHE_BUCKET_SIZE   (1u << AHE_BUCKET_LOG2)
#define AHE_NUM_BUCKETS(G) (((uint64_t)(G) + AHE_BUCKET_SIZE - 1u) >> AHE_BUCKET_LOG2)

AHE_ALWAYS_INLINE
static void hist_b_add_row_segment(ahe_hist_t *hist, ahe_hist_t *coarse,
                                   const ahe_pixel_t *X,
                                   int row, int min_c, int width, int M)
{
    const ahe_pixel_t *p = X + (size_t)row * M + min_c;
    for (int c = 0; c < width; c++) {
        ahe_pixel_t v = p[c];
        hist[v]++;
        coarse[v >> AHE_BUCKET_LOG2]++;
    }
    INTOP(2 * width);
}

AHE_ALWAYS_INLINE
static void hist_b_remove_row_segment(ahe_hist_t *hist, ahe_hist_t *coarse,
                                      const ahe_pixel_t *X,
                                      int row, int min_c, int width, int M)
{
    const ahe_pixel_t *p = X + (size_t)row * M + min_c;
    for (int c = 0; c < width; c++) {
        ahe_pixel_t v = p[c];
        hist[v]--;
        coarse[v >> AHE_BUCKET_LOG2]--;
    }
    INTOP(2 * width);
}

AHE_ALWAYS_INLINE
static void hist_b_add_remove_segment(ahe_hist_t *hist, ahe_hist_t *coarse,
                                      const ahe_pixel_t *X,
                                      int add_row, int remove_row,
                                      int min_c, int width, int M)
{
    const ahe_pixel_t *p_add    = X + (size_t)add_row    * M + min_c;
    const ahe_pixel_t *p_remove = X + (size_t)remove_row * M + min_c;
    for (int c = 0; c < width; c++) {
        ahe_pixel_t va = p_add[c];
        ahe_pixel_t vr = p_remove[c];
        hist[va]++;
        hist[vr]--;
        coarse[va >> AHE_BUCKET_LOG2]++;
        coarse[vr >> AHE_BUCKET_LOG2]--;
    }
    INTOP(4 * width);
}

AHE_ALWAYS_INLINE
static uint64_t rank2_bucketed_right_left(const ahe_hist_t *hist,
                                          const ahe_hist_t *coarse,
                                          ahe_pixel_t pixel_value,
                                          uint64_t area, uint64_t G)
{
    ahe_cdf_t cdf = 0;
    uint32_t v_bucket = (uint32_t)pixel_value >> AHE_BUCKET_LOG2;
    uint32_t bucket_start = v_bucket << AHE_BUCKET_LOG2;

    if (pixel_value < G / 2) {
        for (uint32_t b = 0; b < v_bucket; b++) cdf += coarse[b];
        for (uint32_t k = bucket_start; k < pixel_value; k++) cdf += hist[k];
        INTOP(v_bucket + (pixel_value - bucket_start) + 2);
        return 2ULL * cdf + hist[pixel_value];
    } else {
        uint64_t nb = AHE_NUM_BUCKETS(G);
        for (uint64_t b = v_bucket + 1; b < nb; b++) cdf += coarse[b];
        uint32_t partial_end = bucket_start + AHE_BUCKET_SIZE - 1u;
        if (partial_end > G - 1u) partial_end = (uint32_t)G - 1u;
        for (uint32_t k = (uint32_t)pixel_value + 1u; k <= partial_end; k++) cdf += hist[k];
        INTOP((nb - v_bucket - 1) + (partial_end - pixel_value) + 4);
        return 2ULL * area - hist[pixel_value] - 2ULL * cdf;
    }
}

AHE_ALWAYS_INLINE
static ahe_pixel_t compute_y_bucketed_right_left(const ahe_hist_t *hist,
                                                 const ahe_hist_t *coarse,
                                                 ahe_pixel_t pixel_value,
                                                 uint64_t area, uint64_t G)
{
    uint64_t rank2 = rank2_bucketed_right_left(hist, coarse, pixel_value, area, G);

    return ahe_scale_rank2_div(rank2, 2ULL * area, G);
}

AHE_ALWAYS_INLINE
static ahe_pixel_t compute_y_bucketed_right_left_lut_full(const ahe_hist_t *hist,
                                                          const ahe_hist_t *coarse,
                                                          const ahe_pixel_t *scale_lut,
                                                          ahe_pixel_t pixel_value,
                                                          uint64_t full_area,
                                                          uint64_t G)
{
    uint64_t rank2 = rank2_bucketed_right_left(hist, coarse, pixel_value, full_area, G);

    return scale_lut[rank2];
}

AHE_ALWAYS_INLINE
static void column_bottom_up_fast_bucketed(const ahe_pixel_t *X, ahe_pixel_t *Y,
                                            ahe_hist_t *hist, ahe_hist_t *coarse,
                                            int j, int N, int M, int R, uint64_t G,
                                            int min_c, int window_width, uint64_t area_base)
{
    for (int i = N - 1; i > N - 1 - R; i--) {
        Y[(size_t)i * M + j] = compute_y_bucketed_right_left(hist, coarse, X[(size_t)i * M + j], area_base * (N - i + R), G);
        hist_b_add_row_segment(hist, coarse, X, i - R - 1, min_c, window_width, M);
        INTOP(1);
    }
    for (int i = N - 1 - R; i > R; i--) {
        Y[(size_t)i * M + j] = compute_y_bucketed_right_left(hist, coarse, X[(size_t)i * M + j], area_base * (2 * R + 1), G);
        hist_b_add_remove_segment(hist, coarse, X, i - R - 1, i + R, min_c, window_width, M);
    }
    INTOP(1);
    for (int i = R; i > 0; i--) {
        Y[(size_t)i * M + j] = compute_y_bucketed_right_left(hist, coarse, X[(size_t)i * M + j], area_base * (i + R + 1), G);
        hist_b_remove_row_segment(hist, coarse, X, i + R, min_c, window_width, M);
        INTOP(1);
    }
    Y[(size_t)0 * M + j] = compute_y_bucketed_right_left(hist, coarse, X[(size_t)0 * M + j], area_base * (R + 1), G);
    INTOP(1);
}

AHE_ALWAYS_INLINE
static void column_top_down_fast_bucketed(const ahe_pixel_t *X, ahe_pixel_t *Y,
                                           ahe_hist_t *hist, ahe_hist_t *coarse,
                                           int j, int N, int M, int R, uint64_t G,
                                           int min_c, int window_width, uint64_t area_base)
{
    for (int i = 0; i < R; i++) {
        Y[(size_t)i * M + j] = compute_y_bucketed_right_left(hist, coarse, X[(size_t)i * M + j], area_base * (i + R + 1), G);
        hist_b_add_row_segment(hist, coarse, X, i + R + 1, min_c, window_width, M);
        INTOP(1);
    }
    for (int i = R; i < N - R - 1; i++) {
        Y[(size_t)i * M + j] = compute_y_bucketed_right_left(hist, coarse, X[(size_t)i * M + j], area_base * (2 * R + 1), G);
        hist_b_add_remove_segment(hist, coarse, X, i + R + 1, i - R, min_c, window_width, M);
    }
    INTOP(1);
    for (int i = N - R - 1; i < N - 1; i++) {
        Y[(size_t)i * M + j] = compute_y_bucketed_right_left(hist, coarse, X[(size_t)i * M + j], area_base * (N - i + R), G);
        hist_b_remove_row_segment(hist, coarse, X, i - R, min_c, window_width, M);
        INTOP(1);
    }
    Y[(size_t)(N - 1) * M + j] = compute_y_bucketed_right_left(hist, coarse, X[(size_t)(N - 1) * M + j], area_base * (R + 1), G);
    INTOP(1);
}

AHE_ALWAYS_INLINE
static void column_bottom_up_fast_bucketed_lut(const ahe_pixel_t *X,
                                               ahe_pixel_t *Y,
                                               ahe_hist_t *hist,
                                               ahe_hist_t *coarse,
                                               const ahe_pixel_t *scale_lut,
                                               int j, int N, int M, int R,
                                               uint64_t G,
                                               int min_c,
                                               int window_width,
                                               uint64_t area_base,
                                               uint64_t full_area)
{
    int B = 2 * R + 1;

    for (int i = N - 1; i > N - 1 - R; i--) {
        size_t idx = (size_t)i * (size_t)M + (size_t)j;
        uint64_t area = area_base * (uint64_t)(N - i + R);

        Y[idx] = compute_y_bucketed_right_left(hist, coarse, X[idx], area, G);
        hist_b_add_row_segment(hist, coarse, X, i - R - 1, min_c, window_width, M);
        INTOP(1);
    }

    if (window_width == B) {
        for (int i = N - 1 - R; i > R; i--) {
            size_t idx = (size_t)i * (size_t)M + (size_t)j;

            Y[idx] = compute_y_bucketed_right_left_lut_full(
                hist, coarse, scale_lut, X[idx], full_area, G
            );
            hist_b_add_remove_segment(hist, coarse, X, i - R - 1, i + R, min_c, window_width, M);
        }
    } else {
        uint64_t area = area_base * (uint64_t)B;
        INTOP(1); 

        for (int i = N - 1 - R; i > R; i--) {
            size_t idx = (size_t)i * (size_t)M + (size_t)j;

            Y[idx] = compute_y_bucketed_right_left(hist, coarse, X[idx], area, G);
            hist_b_add_remove_segment(hist, coarse, X, i - R - 1, i + R, min_c, window_width, M);
        }
    }

    for (int i = R; i > 0; i--) {
        size_t idx = (size_t)i * (size_t)M + (size_t)j;
        uint64_t area = area_base * (uint64_t)(i + R + 1);

        Y[idx] = compute_y_bucketed_right_left(hist, coarse, X[idx], area, G);
        hist_b_remove_row_segment(hist, coarse, X, i + R, min_c, window_width, M);
        INTOP(1);
    }

    {
        int i = 0;
        size_t idx = (size_t)i * (size_t)M + (size_t)j;

        Y[idx] = compute_y_bucketed_right_left(
            hist, coarse, X[idx], area_base * (uint64_t)(R + 1), G
        );
        INTOP(1);
    }
}

AHE_ALWAYS_INLINE
static void column_top_down_fast_bucketed_lut(const ahe_pixel_t *X,
                                              ahe_pixel_t *Y,
                                              ahe_hist_t *hist,
                                              ahe_hist_t *coarse,
                                              const ahe_pixel_t *scale_lut,
                                              int j, int N, int M, int R,
                                              uint64_t G,
                                              int min_c,
                                              int window_width,
                                              uint64_t area_base,
                                              uint64_t full_area)
{
    int B = 2 * R + 1;

    for (int i = 0; i < R; i++) {
        size_t idx = (size_t)i * (size_t)M + (size_t)j;
        uint64_t area = area_base * (uint64_t)(i + R + 1);

        Y[idx] = compute_y_bucketed_right_left(hist, coarse, X[idx], area, G);
        hist_b_add_row_segment(hist, coarse, X, i + R + 1, min_c, window_width, M);
        INTOP(1);
    }

    if (window_width == B) {
        for (int i = R; i < N - R - 1; i++) {
            size_t idx = (size_t)i * (size_t)M + (size_t)j;

            Y[idx] = compute_y_bucketed_right_left_lut_full(
                hist, coarse, scale_lut, X[idx], full_area, G
            );
            hist_b_add_remove_segment(hist, coarse, X, i + R + 1, i - R, min_c, window_width, M);
        }
    } else {
        uint64_t area = area_base * (uint64_t)B;
        INTOP(1); 

        for (int i = R; i < N - R - 1; i++) {
            size_t idx = (size_t)i * (size_t)M + (size_t)j;

            Y[idx] = compute_y_bucketed_right_left(hist, coarse, X[idx], area, G);
            hist_b_add_remove_segment(hist, coarse, X, i + R + 1, i - R, min_c, window_width, M);
        }
    }

    for (int i = N - R - 1; i < N - 1; i++) {
        size_t idx = (size_t)i * (size_t)M + (size_t)j;
        uint64_t area = area_base * (uint64_t)(N - i + R);

        Y[idx] = compute_y_bucketed_right_left(hist, coarse, X[idx], area, G);
        hist_b_remove_row_segment(hist, coarse, X, i - R, min_c, window_width, M);
        INTOP(1);
    }

    {
        int i = N - 1;
        size_t idx = (size_t)i * (size_t)M + (size_t)j;

        Y[idx] = compute_y_bucketed_right_left(
            hist, coarse, X[idx], area_base * (uint64_t)(R + 1), G
        );
        INTOP(1);
    }
}

AHE_ALWAYS_INLINE
static void shift_right_at_top_bucketed(ahe_hist_t *hist, ahe_hist_t *coarse,
                                         const ahe_pixel_t *X,
                                         int j, int N, int M, int R)
{
    (void)N;
    int add_col = j + R + 1;
    int remove_col = j - R;
    if (add_col < M) {
        for (int k = 0; k <= R; k++) {
            ahe_pixel_t v = X[k * M + add_col];
            hist[v]++;
            coarse[v >> AHE_BUCKET_LOG2]++;
        }
        INTOP(2 * (R + 1));
    }
    if (remove_col >= 0) {
        for (int k = 0; k <= R; k++) {
            ahe_pixel_t v = X[k * M + remove_col];
            hist[v]--;
            coarse[v >> AHE_BUCKET_LOG2]--;
        }
        INTOP(2 * (R + 1));
    }
}

AHE_ALWAYS_INLINE
static void shift_right_at_bottom_bucketed(ahe_hist_t *hist, ahe_hist_t *coarse,
                                            const ahe_pixel_t *X,
                                            int j, int N, int M, int R)
{
    int add_col = j + R + 1;
    int remove_col = j - R;
    if (add_col < M) {
        for (int k = 0; k <= R; k++) {
            ahe_pixel_t v = X[(N - 1 - k) * M + add_col];
            hist[v]++;
            coarse[v >> AHE_BUCKET_LOG2]++;
        }
        INTOP(2 * (R + 1));
    }
    if (remove_col >= 0) {
        for (int k = 0; k <= R; k++) {
            ahe_pixel_t v = X[(N - 1 - k) * M + remove_col];
            hist[v]--;
            coarse[v >> AHE_BUCKET_LOG2]--;
        }
        INTOP(2 * (R + 1));
    }
}


#endif // AHE_INTERNALS_H
