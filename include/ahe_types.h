#ifndef AHE_TYPES_H
#define AHE_TYPES_H

#include <stdint.h>

/* ======================================================================
*  Configurable Types and Constants
*  ======================================================================
*  AHE_PIXEL_TYPE: the data type for pixel values (default: uint8_t)
*                  worst case: uint64_t, as G <= 2^64
*
*  AHE_HIST_TYPE: the data type for histogram counts (default: uint64_t)
*                 worst case: uint64_t, we suppose that the number 
*                 of pixels in the window is smaller than 2^64
*
*  AHE_CDF_TYPE: the data type for CDF values (default: uint64_t)
*              worst case: uint64_t, as G <= 2^64
* =======================================================================*/


#ifndef AHE_PIXEL_TYPE
#define AHE_PIXEL_TYPE uint8_t
#endif // AHE_PIXEL_TYPE

#ifndef AHE_HIST_TYPE
#define AHE_HIST_TYPE uint64_t
#endif // AHE_HIST_TYPE

#ifndef AHE_CDF_TYPE
#define AHE_CDF_TYPE uint64_t
#endif // AHE_CDF_TYPE

typedef AHE_PIXEL_TYPE ahe_pixel_t;
typedef AHE_HIST_TYPE ahe_hist_t;
typedef AHE_CDF_TYPE ahe_cdf_t;


#endif // AHE_TYPES_H
