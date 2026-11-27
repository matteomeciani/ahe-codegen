from __future__ import annotations
from ..config import AHEConfig
from ..utils import _block


# ============================================================
# Includes / typedefs
# ============================================================
def emit_includes_and_types(c: AHEConfig) -> str:
    coarse_macros = ""
    if c.cdf_strategy == "bucketed":
        lines = [f"#define AHE_BUCKET_LEVELS  {c.bucket_levels_resolved}"]
        for i in range(1, c.bucket_levels_resolved):
            # CUMSHIFT_i: shift applied directly to v to index level i.
            # LEVEL_SHIFT_i: incremental shift from level i-1 to level i.
            lines.append(f"#define AHE_CUMSHIFT_{i}      {c.level_cumshift[i]}u")
            lines.append(f"#define AHE_LEVEL_SHIFT_{i}   {c.level_shifts[i-1]}u")
            lines.append(f"#define AHE_LEVEL_FANOUT_{i}  (1 << AHE_LEVEL_SHIFT_{i})")
            lines.append(f"#define AHE_LEVEL_OFFSET_{i}  {c.level_offsets[i]}")
            lines.append(f"#define AHE_LEVEL_SIZE_{i}    {c.level_sizes[i]}")
        lines.append(f"#define AHE_SLAB_LEN_TOTAL {c.slab_len}")
        # Back-compat aliases: level 1 == the classic single coarse level.
        # Used by the col_zigzag coarse-rebuild path (which stays 2-level).
        lines.append("#define AHE_BUCKET_LOG2 AHE_CUMSHIFT_1")
        lines.append("#define AHE_BUCKET_SIZE (1u << AHE_BUCKET_LOG2)")
        lines.append("#define AHE_NUM_BUCKETS AHE_LEVEL_SIZE_1")
        coarse_macros = "\n" + "\n".join(lines)
    return _block(f"""
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#include "intop_counter.h"

typedef {c.pixel_t}   pixel_t;
typedef {c.colhist_t} colhist_t;
typedef {c.winhist_t} winhist_t;
typedef {c.accum_t}   accum_t;

#define AHE_N      ((int){c.N})
#define AHE_M      ((int){c.M})
#define AHE_R      ((int){c.R})
#define AHE_G      ((int){c.G})
#define AHE_B      ((int)(2 * AHE_R + 1))
#define AHE_COLHIST_STRIDE ((int){c.colhist_stride_resolved})
{coarse_macros}

#ifndef AHE_PROFILE_SKIP_SLAB
#define AHE_PROFILE_SKIP_SLAB 0
#endif
#ifndef AHE_PROFILE_SKIP_RANK
#define AHE_PROFILE_SKIP_RANK 0
#endif
#ifndef AHE_PROFILE_SKIP_VERTICAL
#define AHE_PROFILE_SKIP_VERTICAL 0
#endif

#define AHE_INLINE static inline __attribute__((always_inline))
""")


# ============================================================
# Aligned-alloc helper
# ============================================================
def emit_alloc_helpers() -> str:
    return _block("""
#define AHE_ALIGN 64u

static void *ahe_aligned_calloc(size_t count, size_t elem) {
    if (count != 0 && elem > (size_t)-1 / count) return NULL;
    size_t bytes = count * elem;
    size_t rounded = (bytes + (AHE_ALIGN - 1u)) & ~(size_t)(AHE_ALIGN - 1u);
    if (rounded == 0) rounded = AHE_ALIGN;
    void *p = aligned_alloc(AHE_ALIGN, rounded);
    if (p) memset(p, 0, bytes);
    return p;
}
""")
