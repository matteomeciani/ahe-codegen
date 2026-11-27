from __future__ import annotations
from ..config import AHEConfig
from ..utils import _block


# ============================================================
# LUT
# ============================================================
def emit_lut_builder(c: AHEConfig) -> str:
    full_area = (2 * c.R + 1) ** 2
    denom2 = 2 * full_area
    return _block(f"""
/* Build LUT[rank2] = Y for the steady-state interior (full_area = (2R+1)^2). */
#define AHE_FULL_AREA  ((uint64_t){full_area})
#define AHE_DENOM2     ((uint64_t){denom2})
#define AHE_LUT_LEN    (AHE_DENOM2 + 1u)

static pixel_t *ahe_build_lut(void) {{
    pixel_t *lut = (pixel_t *)malloc(AHE_LUT_LEN * sizeof(pixel_t));
    if (!lut) abort();
    for (uint64_t r2 = 0; r2 <= AHE_DENOM2; r2++) {{
        lut[r2] = (pixel_t)((r2 * (uint64_t)(AHE_G - 1)) / AHE_DENOM2);
    }}
    return lut;
}}
""")


# ============================================================
# Emit helpers
# ============================================================
def emit_emit_helpers(c: AHEConfig) -> str:
    R_ = c.R_()
    parts = [f"""
AHE_INLINE void ahe_emit_div(const winhist_t *{R_}hist,
                             const pixel_t *{R_}X, pixel_t *{R_}Y,
                             int i, int j, uint64_t area) {{
    size_t idx = (size_t)i * AHE_M + j;
    accum_t r2 = ahe_rank2(hist, X[idx], area);
    Y[idx] = (pixel_t)((r2 * (uint64_t)(AHE_G - 1)) / (2 * area));
    INTOP(3);
}}
"""]
    if c.use_lut:
        parts.append(f"""
AHE_INLINE void ahe_emit_lut(const winhist_t *{R_}hist,
                             const pixel_t *{R_}X, pixel_t *{R_}Y,
                             const pixel_t *{R_}lut, int i, int j) {{
    size_t idx = (size_t)i * AHE_M + j;
    accum_t r2 = ahe_rank2(hist, X[idx], AHE_FULL_AREA);
    Y[idx] = lut[r2];
}}
""")
    return _block("/* ---- per-pixel emit helpers ---- */\n" + "\n".join(parts))
