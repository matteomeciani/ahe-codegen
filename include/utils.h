#ifndef UTILS_H
#define UTILS_H

#include <stdlib.h>
#include <stdio.h>
#include <png.h>


#ifdef __cplusplus
extern "C" {
#endif

static inline int compare_buffers(const uint8_t* my_out, const uint8_t* oracle_out, int N, int M, int R) {
    int non_corner_pixels_differences = 0;
    int non_corner_pixels_max_diff = 0;
    printf("----------------------- Verification -----------------------\n");

    for (int i = R; i < N - R; i++) {
        for (int j = R; j < M - R; j++) {
            int diff = abs((int)my_out[i * M + j] - (int)oracle_out[i * M + j]);
            if (diff > non_corner_pixels_max_diff) {
                non_corner_pixels_max_diff = diff;
            }
            // Allow a tolerance of 1 
            if (diff > 1) { 
                non_corner_pixels_differences++;
            }
        }
    }
    
    printf(" -> Checked inner pixels (excluding R-pixel border).\n");
    if (non_corner_pixels_differences == 0) {
        printf("      ✅Inner pixels match within a tolerance of 1.\n");
        printf("      ✅Maximum inner pixel difference: %d\n", non_corner_pixels_max_diff);
    } else {
        printf("      ❌Inner pixels differ at %d locations (tolerance > 1).\n", non_corner_pixels_differences);
        printf("      ❌Maximum inner pixel difference: %d.\n", non_corner_pixels_max_diff);
    }


    int differences = 0;
    int max_diff = 0;

    for (int i = 0; i < N; i++) {
        for (int j = 0; j < M; j++) {
            int diff = abs((int)my_out[i * M + j] - (int)oracle_out[i * M + j]);
            
            if (diff > max_diff) {
                max_diff = diff;
            }
            // Allow a tolerance of 1 
            if (diff > 1) { 
                differences++;
            }
        }
    }

    printf(" -> Checked all pixels (including boundaries).\n");
    if (differences == 0) {
        printf("      ✅Outputs match within a tolerance of 1.\n");
        printf("      ✅Maximum pixel difference: %d.\n", max_diff);
    } else {
        printf("      ❌Outputs differ at %d pixels (tolerance > 1).\n", differences);
        printf("      ❌Maximum pixel difference: %d.\n", max_diff);
    }
    return differences;
}

/*
 * Too complicated library function to read PNG files, took it from the internet 
 */
static inline uint8_t* load_png_to_grayscale(const char *filename, int *width, int *height) {
    FILE *fp = fopen(filename, "rb");
    if (!fp) {
        fprintf(stderr, "Error: Could not open %s\n", filename);
        return NULL;
    }

    png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, NULL, NULL, NULL);
    if (!png) { fclose(fp); return NULL; }

    png_infop info = png_create_info_struct(png);
    if (!info) { png_destroy_read_struct(&png, NULL, NULL); fclose(fp); return NULL; }

    if (setjmp(png_jmpbuf(png))) {
        fprintf(stderr, "Error: libpng encountered a read failure.\n");
        png_destroy_read_struct(&png, &info, NULL);
        fclose(fp);
        return NULL;
    }

    png_init_io(png, fp);
    png_read_info(png, info);

    *width = png_get_image_width(png, info);
    *height = png_get_image_height(png, info);
    png_byte color_type = png_get_color_type(png, info);
    png_byte bit_depth = png_get_bit_depth(png, info);

    if (bit_depth == 16) png_set_strip_16(png);
    if (color_type == PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(png);
    if (color_type == PNG_COLOR_TYPE_GRAY && bit_depth < 8) png_set_expand_gray_1_2_4_to_8(png);
    if (png_get_valid(png, info, PNG_INFO_tRNS)) png_set_tRNS_to_alpha(png);
    if (color_type == PNG_COLOR_TYPE_RGB || color_type == PNG_COLOR_TYPE_RGB_ALPHA) {
        png_set_rgb_to_gray_fixed(png, 1, -1, -1);
    }
    if (color_type & PNG_COLOR_MASK_ALPHA) png_set_strip_alpha(png);

    png_read_update_info(png, info);

    png_bytep *row_pointers = (png_bytep*)malloc(sizeof(png_bytep) * (*height));
    for (int y = 0; y < *height; y++) {
        row_pointers[y] = (png_byte*)malloc(png_get_rowbytes(png, info));
    }

    png_read_image(png, row_pointers);

    size_t num_pixels = (size_t)(*width) * (*height);
    uint8_t *flat_image = (uint8_t*)malloc(num_pixels);
    
    for (int y = 0; y < *height; y++) {
        for (int x = 0; x < *width; x++) {
            flat_image[y * (*width) + x] = row_pointers[y][x];
        }
        free(row_pointers[y]); // Free the row as we go
    }
    free(row_pointers);

    png_destroy_read_struct(&png, &info, NULL);
    fclose(fp);

    return flat_image;
}

#ifdef __cplusplus
}
#endif

#endif
