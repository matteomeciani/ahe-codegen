from __future__ import annotations
from ..config import AHEConfig
from ..utils import _block


# ============================================================
# Aux histogram pixel ops
# ============================================================
def _level_update_lines(arr: str, c: AHEConfig, op: str) -> str:
    """Per-pixel update of all k levels (fine bin + one bin per coarser level)."""
    out = [f"{arr}[v]{op};"]
    for i in range(1, c.bucket_levels_resolved):
        out.append(
            f"{arr}[AHE_LEVEL_OFFSET_{i} + ((int)v >> AHE_CUMSHIFT_{i})]{op};")
    return "\n    ".join(out)


def emit_aux_pixel_ops(c: AHEConfig) -> str:
    R_ = c.R_()
    if c.cdf_strategy == "bucketed":
        return _block(f"""
/* ---- per-pixel update of an auxiliary (col- or row-) histogram ---- */
AHE_INLINE void ahe_aux_add(colhist_t *{R_}aux, pixel_t v) {{
    {_level_update_lines("aux", c, "++")}
    INTOP(AHE_BUCKET_LEVELS);
}}
AHE_INLINE void ahe_aux_sub(colhist_t *{R_}aux, pixel_t v) {{
    {_level_update_lines("aux", c, "--")}
    INTOP(AHE_BUCKET_LEVELS);
}}
""")
    return _block(f"""
AHE_INLINE void ahe_aux_add(colhist_t *{R_}aux, pixel_t v) {{ aux[v]++; INTOP(1); }}
AHE_INLINE void ahe_aux_sub(colhist_t *{R_}aux, pixel_t v) {{ aux[v]--; INTOP(1); }}
""")


def emit_win_pixel_ops(c: AHEConfig) -> str:
    """No-colhist path: per-pixel updates act directly on the window state
    (winhist_t array), including its coarse part when bucketed. Also emits
    AHE_SLAB_LEN since the slab primitives that normally define it are
    skipped in this configuration."""
    R_ = c.R_()
    if c.cdf_strategy == "bucketed":
        slab_len_expr = "AHE_SLAB_LEN_TOTAL"
        body = f"""
/* ---- per-pixel update of the window state (no precomputed colhist) ---- */
#define AHE_SLAB_LEN {slab_len_expr}
AHE_INLINE void ahe_win_add(winhist_t *{R_}win, pixel_t v) {{
    {_level_update_lines("win", c, "++")}
    INTOP(AHE_BUCKET_LEVELS);
}}
AHE_INLINE void ahe_win_sub(winhist_t *{R_}win, pixel_t v) {{
    {_level_update_lines("win", c, "--")}
    INTOP(AHE_BUCKET_LEVELS);
}}
"""
    else:
        slab_len_expr = "AHE_G"
        body = f"""
#define AHE_SLAB_LEN {slab_len_expr}
AHE_INLINE void ahe_win_add(winhist_t *{R_}win, pixel_t v) {{ win[v]++; INTOP(1); }}
AHE_INLINE void ahe_win_sub(winhist_t *{R_}win, pixel_t v) {{ win[v]--; INTOP(1); }}
"""
    return _block(body)


def emit_winhist_pixel_ops(c: AHEConfig) -> str:
    """Per-pixel updates for winhist_t state when the colhist path also needs
    to maintain a seed/window histogram incrementally."""
    R_ = c.R_()
    if c.cdf_strategy == "bucketed":
        return _block(f"""
/* ---- per-pixel update of a window histogram ---- */
AHE_INLINE void ahe_winhist_add(winhist_t *{R_}win, pixel_t v) {{
    {_level_update_lines("win", c, "++")}
    INTOP(AHE_BUCKET_LEVELS);
}}
AHE_INLINE void ahe_winhist_sub(winhist_t *{R_}win, pixel_t v) {{
    {_level_update_lines("win", c, "--")}
    INTOP(AHE_BUCKET_LEVELS);
}}
""")
    return _block(f"""
/* ---- per-pixel update of a window histogram ---- */
AHE_INLINE void ahe_winhist_add(winhist_t *{R_}win, pixel_t v) {{ win[v]++; INTOP(1); }}
AHE_INLINE void ahe_winhist_sub(winhist_t *{R_}win, pixel_t v) {{ win[v]--; INTOP(1); }}
""")
