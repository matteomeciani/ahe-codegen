#ifndef AHE_GENERATED_SUITE_H
#define AHE_GENERATED_SUITE_H

#include <stdint.h>
#include "ahe_types.h"

#ifndef AHE_GENERATED_N
#error "AHE_GENERATED_N must be defined by the build system"
#endif
#ifndef AHE_GENERATED_M
#error "AHE_GENERATED_M must be defined by the build system"
#endif
#ifndef AHE_GENERATED_R
#error "AHE_GENERATED_R must be defined by the build system"
#endif
#ifndef AHE_GENERATED_G
#error "AHE_GENERATED_G must be defined by the build system"
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef ahe_pixel_t ahe_generated_pixel_t;

void ahe_gen_auto_avx(const ahe_generated_pixel_t *X, ahe_generated_pixel_t *Y);

#ifdef AHE_GEN_PROGRESSION_SUITE
void ahe_gen_row_avx(const ahe_generated_pixel_t *X, ahe_generated_pixel_t *Y);
void ahe_gen_row_fused_sym_avx(const ahe_generated_pixel_t *X, ahe_generated_pixel_t *Y);
void ahe_gen_row_fused_sym_stride288_avx(const ahe_generated_pixel_t *X, ahe_generated_pixel_t *Y);
void ahe_gen_row_fused_sym_mask_stride288_avx(const ahe_generated_pixel_t *X, ahe_generated_pixel_t *Y);
#define AHE_GENERATED_PROGRESSION_VARIANT_COUNT 4
#define AHE_GENERATED_PROGRESSION_VARIANTS(APPLY) \
    APPLY("Gen Row ColHist AVX", ahe_gen_row_avx, "scan", 1, 0) \
    APPLY("Gen Row ColHist AVX + fused-sym", ahe_gen_row_fused_sym_avx, "scan", 1, 0) \
    APPLY("Gen Row ColHist AVX + fused-sym stride288", ahe_gen_row_fused_sym_stride288_avx, "scan", 1, 0) \
    APPLY("Gen Row ColHist AVX + fused-sym masked stride288", ahe_gen_row_fused_sym_mask_stride288_avx, "scan", 1, 0)
#else
#define AHE_GENERATED_PROGRESSION_VARIANT_COUNT 0
#define AHE_GENERATED_PROGRESSION_VARIANTS(APPLY)
#endif

/* Optimisation experiment variants (enabled with -DAHE_OPT_SUITE):
 * u8 colhist + unroll=8 with software prefetch distances 8 and 16. */
#ifdef AHE_OPT_SUITE
void ahe_gen_opt_u8_pf8_avx(const ahe_generated_pixel_t *X, ahe_generated_pixel_t *Y);
void ahe_gen_opt_u8_pf16_avx(const ahe_generated_pixel_t *X, ahe_generated_pixel_t *Y);
#define AHE_OPT_VARIANT_COUNT 2
#define AHE_OPT_VARIANTS(APPLY) \
    APPLY("Gen Opt u8 unroll=8 pf=8",  ahe_gen_opt_u8_pf8_avx,  "scan", 1, 0) \
    APPLY("Gen Opt u8 unroll=8 pf=16", ahe_gen_opt_u8_pf16_avx, "scan", 1, 0)
#else
#define AHE_OPT_VARIANT_COUNT 0
#define AHE_OPT_VARIANTS(APPLY)
#endif

/* Extra variants for the large-G / wide-image experiments (enabled with
 * -DAHE_GEN_KLEVEL_SUITE): a 3-level colhist kernel, no-colhist kernels at
 * k = 2, 3, 4, and a column-tiled colhist kernel for wide images. */
#ifdef AHE_GEN_KLEVEL_SUITE
void ahe_gen_row_bucket_k3(const ahe_generated_pixel_t *X, ahe_generated_pixel_t *Y);
void ahe_gen_row_nc_bucket_k2(const ahe_generated_pixel_t *X, ahe_generated_pixel_t *Y);
void ahe_gen_row_nc_bucket_k3(const ahe_generated_pixel_t *X, ahe_generated_pixel_t *Y);
void ahe_gen_row_nc_bucket_k4(const ahe_generated_pixel_t *X, ahe_generated_pixel_t *Y);
void ahe_gen_row_bucket_tiled(const ahe_generated_pixel_t *X, ahe_generated_pixel_t *Y);
#define AHE_GENERATED_KLEVEL_VARIANT_COUNT 5
#define AHE_GENERATED_KLEVEL_VARIANTS(APPLY) \
    APPLY("Gen Row ColHist bucket k=3", ahe_gen_row_bucket_k3, "bucketed", 1, 0) \
    APPLY("Gen Row NoColHist bucket k=2", ahe_gen_row_nc_bucket_k2, "bucketed", 1, 0) \
    APPLY("Gen Row NoColHist bucket k=3", ahe_gen_row_nc_bucket_k3, "bucketed", 1, 0) \
    APPLY("Gen Row NoColHist bucket k=4", ahe_gen_row_nc_bucket_k4, "bucketed", 1, 0) \
    APPLY("Gen Row ColHist bucket tiled", ahe_gen_row_bucket_tiled, "bucketed", 1, 0)
#else
#define AHE_GENERATED_KLEVEL_VARIANT_COUNT 0
#define AHE_GENERATED_KLEVEL_VARIANTS(APPLY)
#endif

#define AHE_GENERATED_VARIANT_COUNT \
    (1 + AHE_GENERATED_PROGRESSION_VARIANT_COUNT + AHE_GENERATED_KLEVEL_VARIANT_COUNT + AHE_OPT_VARIANT_COUNT)

#define AHE_GENERATED_VARIANTS(APPLY) \
    APPLY("Gen Auto Grid", ahe_gen_auto_avx, "auto", 1, 0) \
    AHE_GENERATED_PROGRESSION_VARIANTS(APPLY) \
    AHE_GENERATED_KLEVEL_VARIANTS(APPLY) \
    AHE_OPT_VARIANTS(APPLY)

#ifdef __cplusplus
}
#endif

#endif
