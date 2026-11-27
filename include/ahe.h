#ifndef AHE_H
#define AHE_H

#include <stdlib.h>
#include <stdint.h>
#include "ahe_types.h"

#ifdef __cplusplus
#define AHE_RESTRICT __restrict__
extern "C" {
#else
#define AHE_RESTRICT restrict
#endif

/*
 * Adaptive Histogram Equalization (AHE) for image contrast enhancement
 * Below are the function prototypes for both the basic and optimized
 * implementations of AHE. Also included is the assumptions on the parameters.
 * The implementations assumes that around the borders of the image, the block
 * is truncated to fit within the image boundaries. The histogram is computed
 * for each pixel based on the block of pixels centered around it with a radius
 * R (i.e., block size B = 2R + 1). The pixel values in the output image Y are
 * computed based on the cumulative distribution function (CDF) of the histogram
 * for the corresponding block, and are scaled to the range [0, G-1] where G is the
 * number of possible pixel values (e.g., 256 for 8-bit images).
 *
 *
 * @param X: input image (8-bit) of size N x M stored in row-major order and
 *           of pixel values in the range [0, G-1]
 * @param Y: output image (8-bit) of size N x M stored in row-major order and
 *           of pixel values in the range [0, G-1]
 * @param hist: histogram array of size G
 * @param N: number of rows in the image
 * @param M: number of columns in the image
 * @param R: radius of the block used for histogram computation (i.e., block size B = 2R + 1)
 * @param G: number of possible pixel values (e.g., 256 for 8-bit images)
 */


/*
 * General function pointer type for AHE implementations, useful for benchmarking
 * different implementations with the same interface.
 */
typedef void (*ahe_func)(const ahe_pixel_t *, ahe_pixel_t *, ahe_hist_t *, int, int, int, uint64_t);

/*
 * We use the sliding window technique to update the histogram as we move across the
 * image. Sliding window is reset at the beginning of each row.
 * Complexity: O(N * B^2 + N * M * MAX(B, G))
 */
void ahe_baseline_row_by_row(const ahe_pixel_t *X, ahe_pixel_t *Y, ahe_hist_t *hist, int N, int M, int R, uint64_t G);


/*
 * Processing the image in a zig-zag manner, which allows us to update the histogram
 * incrementally as we move across the image, rather than reinitializing it for each
 * row.
 * Complexity: O(N * M * MAX(B, G))
 */
void ahe_basic_zigzag(const ahe_pixel_t *X, ahe_pixel_t *Y, ahe_hist_t *hist, int N, int M, int R, uint64_t G);


/*
 * Similar zig-zag approach but processes the image column-by-column instead of row-by-row.
 * The difference here is that the sliding window moves vertically down and then up each
 * column before shifting right to the next column. This will perform better as adding/removing
 * rows to the window is more efficient than adding/removing columns due to better spatial locality
 * within cache lines.
 */
void ahe_col_zigzag(const ahe_pixel_t *X, ahe_pixel_t *Y, ahe_hist_t *hist, int N, int M, int R, uint64_t G);

/*
 * We treat the special cases alone like corners in specialized for loops in order to
 * remove extra branching.
 */
void ahe_col_zigzag_less_branching(const ahe_pixel_t * AHE_RESTRICT X, ahe_pixel_t * AHE_RESTRICT Y, ahe_hist_t * AHE_RESTRICT hist, int N, int M, int R, uint64_t G);


/*
 * In the previous part we still have an annoying if statement over all the code that is flipped every
 * new column. That is because we iterate top-down -> bottom-up -> top-down -> bottom-up -> etc...
 * We can get rid of this branching issue by unrolling twice so that in the same iter
 * we go top-down on one column and bottom-up on the next column.
 */
void ahe_col_zigzag_unroll_twice(const ahe_pixel_t *X, ahe_pixel_t *Y, ahe_hist_t *hist, int N, int M, int R, uint64_t G);

/*
 * Column-blocked traversal keeps several neighboring column-window histograms
 * live at once, sliding them down/up together within a small tile. The auto
 * variant chooses the number of live histograms from G.
 */
void ahe_col_blocked_auto(const ahe_pixel_t * AHE_RESTRICT X, ahe_pixel_t * AHE_RESTRICT Y, ahe_hist_t * AHE_RESTRICT hist, int N, int M, int R, uint64_t G);

/*
 * Alternative exact row traversal backed by one vertical histogram per image
 * column. It trades extra M*G storage and O(N*M*G) horizontal updates for
 * contiguous histogram-combine loops.
 */
void ahe_row_colhist(const ahe_pixel_t * AHE_RESTRICT X, ahe_pixel_t * AHE_RESTRICT Y, ahe_hist_t * AHE_RESTRICT hist, int N, int M, int R, uint64_t G);
void ahe_row_colhist_u16_fused(const ahe_pixel_t * AHE_RESTRICT X, ahe_pixel_t * AHE_RESTRICT Y, ahe_hist_t * AHE_RESTRICT hist, int N, int M, int R, uint64_t G);
void ahe_row_colhist_u16_fused_avx2(const ahe_pixel_t * AHE_RESTRICT X, ahe_pixel_t * AHE_RESTRICT Y, ahe_hist_t * AHE_RESTRICT hist, int N, int M, int R, uint64_t G);

/*
 * For each pixel, compute the mid-rank either by summing histogram bins
 * below the pixel value or by summing bins above it, whichever scans fewer
 * histogram bins. This reduces the worst-case CDF scan from O(G) to O(G/2).
 */
void ahe_col_left_right(const ahe_pixel_t *X, ahe_pixel_t *Y, ahe_hist_t *hist, int N, int M, int R, uint64_t G);

/*
 * Same right/left CDF optimization as ahe_col_left_right.
 * For full-size interior windows, the final scaling
 *
 *     Y = rank2 * (G - 1) / (2 * B * B)
 *
 * is replaced by a lookup table.
 *
 * The rank/CDF computation itself is unchanged.
 */
void ahe_col_left_right_lut(const ahe_pixel_t * AHE_RESTRICT X, ahe_pixel_t * AHE_RESTRICT Y, ahe_hist_t * AHE_RESTRICT hist, int N, int M, int R, uint64_t G);

/*
 * Sqrt-decomposition ("bucketed") two-level histogram on top of the
 * right/left CDF trick. A coarse companion array stores partial sums over
 * fixed-size groups of fine histogram bins.
 */
void ahe_col_left_right_bucketed(const ahe_pixel_t *X, ahe_pixel_t *Y, ahe_hist_t *hist, int N, int M, int R, uint64_t G);
void ahe_col_left_right_bucketed_lut(const ahe_pixel_t *X, ahe_pixel_t *Y, ahe_hist_t *hist, int N, int M, int R, uint64_t G);

/*
 * Adds restrict qualifiers to the right/left CDF implementation to remove
 * potential aliasing and allow better compiler optimizations.
 */
void ahe_col_left_right_restrict(const ahe_pixel_t * AHE_RESTRICT X, ahe_pixel_t * AHE_RESTRICT Y, ahe_hist_t * AHE_RESTRICT hist, int N, int M, int R, uint64_t G);

/*
 * Adds multiple accumulators to the right/left CDF computation.
 */
void ahe_col_left_right_restrict_multiacc(const ahe_pixel_t * AHE_RESTRICT X, ahe_pixel_t * AHE_RESTRICT Y, ahe_hist_t * AHE_RESTRICT hist, int N, int M, int R, uint64_t G);


/*
 * Register implementations here to include them in both ITK verification and
 * performance benchmarking.
 */
#define AHE_IMPLEMENTATIONS(APPLY) \
    APPLY(ahe_baseline_row_by_row, "Baseline Row-by-Row") \
    APPLY(ahe_basic_zigzag, "Row Zigzag") \
    APPLY(ahe_col_zigzag_less_branching, "Column Zigzag") \
    APPLY(ahe_col_left_right_restrict, "Column Zigzag + optCDF") \
    APPLY(ahe_col_left_right_lut, "Column Zigzag + optCDF + LUT") \
    APPLY(ahe_col_left_right_bucketed, "Column Zigzag + optCDF + bucket") \
    APPLY(ahe_col_left_right_bucketed_lut, "Column Zigzag + optCDF + bucket+LUT") \
    APPLY(ahe_col_left_right_restrict_multiacc, "Column Zigzag + optCDF + multiacc") \
    APPLY(ahe_col_blocked_auto, "Column Blocked (4/8 histograms)") \
    APPLY(ahe_row_colhist, "Row ColHist") \
    APPLY(ahe_row_colhist_u16_fused_avx2, "Row ColHist AVX2")



#ifdef __cplusplus
}
#endif

#endif
