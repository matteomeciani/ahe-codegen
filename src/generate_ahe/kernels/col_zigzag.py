from __future__ import annotations
from ..config import AHEConfig
from ..utils import _block


# ============================================================
# col_zigzag kernel — top_to_bottom flag removed by unrolling twice
# ============================================================
def emit_col_zigzag_kernel(c: AHEConfig) -> str:
    if c.use_colhist:
        return _emit_col_zigzag_colhist(c)
    return _emit_col_zigzag_nocolhist(c)


def _emit_col_zigzag_colhist_k1(c: AHEConfig) -> str:
    """K=1 col_zigzag with a carried live window histogram.

    The generic K-blocked colhist path rebuilds the window histogram at the
    top/bottom anchor for every block. For K=1, we can behave like the scalar
    column zigzag instead: after finishing a column, shift the row_hist state
    one column right and patch only the anchor rows in win_hist. The vertical
    walk itself is split into top/middle/bottom bands so the hot middle loop
    has no row-border conditionals.
    """
    R_ = c.R_()

    slot_stride = "AHE_COLHIST_STRIDE"

    if c.use_lut:
        lut_alloc = _block("""
    pixel_t *lut = ahe_build_lut();
    if (!lut) abort();
""")
        lut_free = "    free(lut);\n"
        lut_param = f", const pixel_t *{R_}lut"
        lut_arg = ", lut"
        middle_emit_lut = "ahe_emit_lut(wh, X, Y, lut, i, j);"
        middle_emit_div = (
            "ahe_emit_div(wh, X, Y, i, j, "
            "(uint64_t)AHE_B * (uint64_t)j_width);"
        )
    else:
        lut_alloc = ""
        lut_free = ""
        lut_param = ""
        lut_arg = ""
        middle_emit_lut = (
            "ahe_emit_div(wh, X, Y, i, j, "
            "(uint64_t)AHE_B * (uint64_t)j_width);"
        )
        middle_emit_div = middle_emit_lut

    top_emit = (
        "ahe_emit_div(wh, X, Y, i, j, "
        "(uint64_t)(i + AHE_R + 1) * (uint64_t)j_width);"
    )
    bottom_emit = (
        "ahe_emit_div(wh, X, Y, i, j, "
        "(uint64_t)(AHE_N - i + AHE_R) * (uint64_t)j_width);"
    )

    if c.use_lut:
        topdown_middle = f"""
    if (j_width == AHE_B) {{
        for (int i = AHE_R; i < AHE_N - AHE_R - 1; i++) {{
            {middle_emit_lut}
            ahe_slab_addsub(wh,
                            ahe_rh_c(rowhist, i + AHE_R + 1),
                            ahe_rh_c(rowhist, i - AHE_R));
        }}
        {{
            int i = AHE_N - AHE_R - 1;
            {middle_emit_lut}
            ahe_slab_sub(wh, ahe_rh_c(rowhist, i - AHE_R));
        }}
    }} else {{
        for (int i = AHE_R; i < AHE_N - AHE_R - 1; i++) {{
            {middle_emit_div}
            ahe_slab_addsub(wh,
                            ahe_rh_c(rowhist, i + AHE_R + 1),
                            ahe_rh_c(rowhist, i - AHE_R));
        }}
        {{
            int i = AHE_N - AHE_R - 1;
            {middle_emit_div}
            ahe_slab_sub(wh, ahe_rh_c(rowhist, i - AHE_R));
        }}
    }}"""
        bottomup_middle = f"""
    if (j_width == AHE_B) {{
        for (int i = AHE_N - AHE_R - 1; i > AHE_R; i--) {{
            {middle_emit_lut}
            ahe_slab_addsub(wh,
                            ahe_rh_c(rowhist, i - AHE_R - 1),
                            ahe_rh_c(rowhist, i + AHE_R));
        }}
        {{
            int i = AHE_R;
            {middle_emit_lut}
            ahe_slab_sub(wh, ahe_rh_c(rowhist, i + AHE_R));
        }}
    }} else {{
        for (int i = AHE_N - AHE_R - 1; i > AHE_R; i--) {{
            {middle_emit_div}
            ahe_slab_addsub(wh,
                            ahe_rh_c(rowhist, i - AHE_R - 1),
                            ahe_rh_c(rowhist, i + AHE_R));
        }}
        {{
            int i = AHE_R;
            {middle_emit_div}
            ahe_slab_sub(wh, ahe_rh_c(rowhist, i + AHE_R));
        }}
    }}"""
    else:
        topdown_middle = f"""
    for (int i = AHE_R; i < AHE_N - AHE_R - 1; i++) {{
        {middle_emit_div}
        ahe_slab_addsub(wh,
                        ahe_rh_c(rowhist, i + AHE_R + 1),
                        ahe_rh_c(rowhist, i - AHE_R));
    }}
    {{
        int i = AHE_N - AHE_R - 1;
        {middle_emit_div}
        ahe_slab_sub(wh, ahe_rh_c(rowhist, i - AHE_R));
    }}"""
        bottomup_middle = f"""
    for (int i = AHE_N - AHE_R - 1; i > AHE_R; i--) {{
        {middle_emit_div}
        ahe_slab_addsub(wh,
                        ahe_rh_c(rowhist, i - AHE_R - 1),
                        ahe_rh_c(rowhist, i + AHE_R));
    }}
    {{
        int i = AHE_R;
        {middle_emit_div}
        ahe_slab_sub(wh, ahe_rh_c(rowhist, i + AHE_R));
    }}"""

    if c.R >= 1:
        topdown_body = f"""
    /* Top border: height grows from R+1 to B-1. */
    for (int i = 0; i < AHE_R; i++) {{
        {top_emit}
        ahe_slab_add(wh, ahe_rh_c(rowhist, i + AHE_R + 1));
    }}

    /* Middle rows: full-height window. */
{topdown_middle}

    /* Bottom border: height shrinks from B-1 to R+1. */
    for (int i = AHE_N - AHE_R; i < AHE_N - 1; i++) {{
        {bottom_emit}
        ahe_slab_sub(wh, ahe_rh_c(rowhist, i - AHE_R));
    }}
    {{
        int i = AHE_N - 1;
        {bottom_emit}
    }}"""
        bottomup_body = f"""
    /* Bottom border: height grows from R+1 to B-1 while walking upward. */
    for (int i = AHE_N - 1; i >= AHE_N - AHE_R; i--) {{
        {bottom_emit}
        ahe_slab_add(wh, ahe_rh_c(rowhist, i - AHE_R - 1));
    }}

    /* Middle rows: full-height window. */
{bottomup_middle}

    /* Top border: height shrinks from B-1 to R+1. */
    for (int i = AHE_R - 1; i > 0; i--) {{
        {top_emit}
        ahe_slab_sub(wh, ahe_rh_c(rowhist, i + AHE_R));
    }}
    {{
        int i = 0;
        {top_emit}
    }}"""
    else:
        topdown_body = f"""
    for (int i = 0; i < AHE_N - 1; i++) {{
        {middle_emit_lut}
        ahe_slab_addsub(wh, ahe_rh_c(rowhist, i + 1), ahe_rh_c(rowhist, i));
    }}
    {{
        int i = AHE_N - 1;
        {middle_emit_lut}
    }}"""
        bottomup_body = f"""
    for (int i = AHE_N - 1; i > 0; i--) {{
        {middle_emit_lut}
        ahe_slab_addsub(wh, ahe_rh_c(rowhist, i - 1), ahe_rh_c(rowhist, i));
    }}
    {{
        int i = 0;
        {middle_emit_lut}
    }}"""

    return _block(f"""
/* ============================================================
 *  COL ZIGZAG kernel — K=1, region-specialized
 * ============================================================
 *
 * Aux state: rowhist[r][0..G-1] for each image row, restricted to the
 * current column window. win_hist is the live vertical window histogram.
 *
 * Unlike the K-blocked walker, this K=1 path carries win_hist across
 * columns. At a column wall it shifts rowhist one column right and patches
 * win_hist only for the top/bottom anchor rows. The vertical pass is split
 * into top, middle, and bottom bands so the hot middle loop has no
 * add/remove border checks.
 * ============================================================ */

#define AHE_K 1

AHE_INLINE int ahe_winlen(int pos, int limit) {{
    int lo = pos - AHE_R; if (lo < 0) lo = 0;
    int hi = pos + AHE_R; if (hi > limit - 1) hi = limit - 1;
    return hi - lo + 1;
}}

AHE_INLINE colhist_t *ahe_rh(colhist_t *{R_}rh, int r) {{
    return rh + (size_t)r * (size_t){slot_stride};
}}
AHE_INLINE const colhist_t *ahe_rh_c(const colhist_t *{R_}rh, int r) {{
    return rh + (size_t)r * (size_t){slot_stride};
}}

static void ahe_build_initial_rowhist(colhist_t *{R_}rowhist,
                                      const pixel_t *{R_}X)
{{
    for (int r = 0; r < AHE_N; r++) {{
        colhist_t *p = ahe_rh(rowhist, r);
        for (int q = 0; q < {slot_stride}; q++) p[q] = 0;
        const pixel_t *xr = X + (size_t)r * AHE_M;
        for (int c = 0; c <= AHE_R; c++) ahe_aux_add(p, xr[c]);
    }}
}}

static void ahe_init_winhist_top(winhist_t *{R_}wh,
                                 const colhist_t *{R_}rowhist)
{{
    for (int q = 0; q < AHE_SLAB_LEN; q++) wh[q] = 0;
    for (int r = 0; r <= AHE_R; r++) {{
        ahe_slab_add(wh, ahe_rh_c(rowhist, r));
    }}
}}

AHE_INLINE void ahe_shift_rowhist_add_only(colhist_t *{R_}rowhist,
                                           const pixel_t *{R_}X,
                                           int add_col)
{{
    for (int r = 0; r < AHE_N; r++) {{
        const pixel_t *xr = X + (size_t)r * AHE_M;
        ahe_aux_add(ahe_rh(rowhist, r), xr[add_col]);
    }}
}}

AHE_INLINE void ahe_shift_rowhist_sub_only(colhist_t *{R_}rowhist,
                                           const pixel_t *{R_}X,
                                           int rm_col)
{{
    for (int r = 0; r < AHE_N; r++) {{
        const pixel_t *xr = X + (size_t)r * AHE_M;
        ahe_aux_sub(ahe_rh(rowhist, r), xr[rm_col]);
    }}
}}

AHE_INLINE void ahe_shift_rowhist_addsub(colhist_t *{R_}rowhist,
                                         const pixel_t *{R_}X,
                                         int add_col, int rm_col)
{{
    for (int r = 0; r < AHE_N; r++) {{
        const pixel_t *xr = X + (size_t)r * AHE_M;
        colhist_t *p = ahe_rh(rowhist, r);
        ahe_aux_add(p, xr[add_col]);
        ahe_aux_sub(p, xr[rm_col]);
    }}
}}

AHE_INLINE void ahe_patch_winhist_add_only(winhist_t *{R_}wh,
                                           const pixel_t *{R_}X,
                                           int add_col, int top_anchor)
{{
    int r_lo = top_anchor ? 0 : (AHE_N - AHE_R - 1);
    int r_hi = top_anchor ? AHE_R : (AHE_N - 1);
    for (int r = r_lo; r <= r_hi; r++) {{
        const pixel_t *xr = X + (size_t)r * AHE_M;
        ahe_winhist_add(wh, xr[add_col]);
    }}
}}

AHE_INLINE void ahe_patch_winhist_sub_only(winhist_t *{R_}wh,
                                           const pixel_t *{R_}X,
                                           int rm_col, int top_anchor)
{{
    int r_lo = top_anchor ? 0 : (AHE_N - AHE_R - 1);
    int r_hi = top_anchor ? AHE_R : (AHE_N - 1);
    for (int r = r_lo; r <= r_hi; r++) {{
        const pixel_t *xr = X + (size_t)r * AHE_M;
        ahe_winhist_sub(wh, xr[rm_col]);
    }}
}}

AHE_INLINE void ahe_patch_winhist_addsub(winhist_t *{R_}wh,
                                         const pixel_t *{R_}X,
                                         int add_col, int rm_col,
                                         int top_anchor)
{{
    int r_lo = top_anchor ? 0 : (AHE_N - AHE_R - 1);
    int r_hi = top_anchor ? AHE_R : (AHE_N - 1);
    for (int r = r_lo; r <= r_hi; r++) {{
        const pixel_t *xr = X + (size_t)r * AHE_M;
        ahe_winhist_add(wh, xr[add_col]);
        ahe_winhist_sub(wh, xr[rm_col]);
    }}
}}

AHE_INLINE void ahe_shift_right_and_patch_anchor(
        colhist_t *{R_}rowhist, winhist_t *{R_}wh,
        const pixel_t *{R_}X, int j, int top_anchor)
{{
    int add_col = j + AHE_R + 1;
    int rm_col  = j - AHE_R;
    if (rm_col < 0) {{
        ahe_shift_rowhist_add_only(rowhist, X, add_col);
        ahe_patch_winhist_add_only(wh, X, add_col, top_anchor);
    }} else if (add_col >= AHE_M) {{
        ahe_shift_rowhist_sub_only(rowhist, X, rm_col);
        ahe_patch_winhist_sub_only(wh, X, rm_col, top_anchor);
    }} else {{
        ahe_shift_rowhist_addsub(rowhist, X, add_col, rm_col);
        ahe_patch_winhist_addsub(wh, X, add_col, rm_col, top_anchor);
    }}
}}

AHE_INLINE void ahe_column_topdown(
        const pixel_t *{R_}X, pixel_t *{R_}Y,
        winhist_t *{R_}wh,
        const colhist_t *{R_}rowhist{lut_param},
        int j, int j_width)
{{
{topdown_body}
}}

AHE_INLINE void ahe_column_bottomup(
        const pixel_t *{R_}X, pixel_t *{R_}Y,
        winhist_t *{R_}wh,
        const colhist_t *{R_}rowhist{lut_param},
        int j, int j_width)
{{
{bottomup_body}
}}

void {c.kernel_name}(const pixel_t *{R_}X, pixel_t *{R_}Y) {{
    colhist_t *rowhist = (colhist_t *)ahe_aligned_calloc(
        (size_t)AHE_N * (size_t){slot_stride}, sizeof(colhist_t));
    winhist_t *win_hist = (winhist_t *)ahe_aligned_calloc(
        (size_t)AHE_SLAB_LEN, sizeof(winhist_t));
    if (!rowhist || !win_hist) abort();
{lut_alloc}

    ahe_build_initial_rowhist(rowhist, X);
    ahe_init_winhist_top(win_hist, rowhist);

    for (int j = 0; j < AHE_M; j++) {{
        int j_width = ahe_winlen(j, AHE_M);
        if ((j & 1) == 0) {{
            ahe_column_topdown(X, Y, win_hist, rowhist{lut_arg}, j, j_width);
            if (j + 1 < AHE_M) {{
                ahe_shift_right_and_patch_anchor(rowhist, win_hist, X, j, 0);
            }}
        }} else {{
            ahe_column_bottomup(X, Y, win_hist, rowhist{lut_arg}, j, j_width);
            if (j + 1 < AHE_M) {{
                ahe_shift_right_and_patch_anchor(rowhist, win_hist, X, j, 1);
            }}
        }}
    }}

{lut_free}    free(win_hist); free(rowhist);
}}
""")


def _emit_col_zigzag_colhist(c: AHEConfig) -> str:
    R_ = c.R_()
    K = c.k_block_resolved
    if K == 1:
        return _emit_col_zigzag_colhist_k1(c)

    slot_stride = "AHE_COLHIST_STRIDE"

    if c.use_lut:
        emit_steady = """
                if (j_width == AHE_B && height == AHE_B) {
                    ahe_emit_lut(wh, X, Y, lut, i, jcol);
                } else {
                    INTOP(1); 
                    ahe_emit_div(wh, X, Y, i, jcol,
                                 (uint64_t)height * (uint64_t)j_width);
                }"""
        lut_alloc = _block("""
    pixel_t *lut = ahe_build_lut();
    if (!lut) abort();
""")
        lut_free = "    free(lut);\n"
        lut_param = f", const pixel_t *{R_}lut"
        lut_arg   = ", lut"
    else:
        emit_steady = """
                INTOP(1); 
                ahe_emit_div(wh, X, Y, i, jcol,
                             (uint64_t)height * (uint64_t)j_width);"""
        lut_alloc = ""
        lut_free  = ""
        lut_param = ""
        lut_arg   = ""

    # Coarse-rebuild helper (only emitted when bucketed)
    if c.cdf_strategy == "bucketed":
        rebuild_coarse = _block(f"""
AHE_INLINE void ahe_winhist_rebuild_coarse(winhist_t *{R_}wh) {{
    winhist_t *coarse = wh + AHE_G;
    for (int b = 0; b < (int)AHE_NUM_BUCKETS; b++) coarse[b] = 0;
    for (int k = 0; k < AHE_G; k++) coarse[k >> AHE_BUCKET_LOG2] += wh[k];
    INTOP(AHE_G); 
}}
""")
        coarse_fixup = f"""    for (int k = 0; k < kn; k++) {{
        ahe_winhist_rebuild_coarse(winhists + (size_t)k * AHE_SLAB_LEN);
    }}
"""
    else:
        rebuild_coarse = ""
        coarse_fixup = ""

    return _block(f"""
/* ============================================================
 *  COL ZIGZAG kernel  (K = {K} columns per block)
 * ============================================================
 *
 * Aux state: K row_hist sets, each N x slot_stride. row_hist_k[r] is the
 * histogram of row r restricted to columns [j_lo + k - R, j_lo + k + R]
 * (clamped). win_hist[k] for column j_lo + k = sum over rows [i-R..i+R]
 * of row_hist_k[r]. Vertical traversal = slab-add row_hist_k[i+R+1],
 * slab-sub row_hist_k[i-R]. Horizontal shift = per-pixel update of all
 * K row_hist sets.
 *
 * Driver loop is unrolled twice (top-down then bottom-up in one
 * iteration); a tail pass handles the odd-block case.
 * ============================================================ */

#define AHE_K {K}

AHE_INLINE int ahe_winlen(int pos, int limit) {{
    int lo = pos - AHE_R; if (lo < 0) lo = 0;
    int hi = pos + AHE_R; if (hi > limit - 1) hi = limit - 1;
    return hi - lo + 1;
}}

AHE_INLINE colhist_t *ahe_rh(colhist_t *{R_}rh, int k, int r) {{
    return rh + ((size_t)k * AHE_N + (size_t)r) * (size_t){slot_stride};
}}
AHE_INLINE const colhist_t *ahe_rh_c(const colhist_t *{R_}rh, int k, int r) {{
    return rh + ((size_t)k * AHE_N + (size_t)r) * (size_t){slot_stride};
}}

{rebuild_coarse}

/* Build row_hist for window k of block starting at j_lo, all rows. */
static void ahe_build_rowhist_for_window(
        colhist_t *{R_}rh, const pixel_t *{R_}X,
        int k, int j_lo)
{{
    int j = j_lo + k;
    int c_lo = j - AHE_R; if (c_lo < 0) c_lo = 0;
    int c_hi = j + AHE_R; if (c_hi > AHE_M - 1) c_hi = AHE_M - 1;
    for (int r = 0; r < AHE_N; r++) {{
        colhist_t *p = ahe_rh(rh, k, r);
        for (int q = 0; q < {slot_stride}; q++) p[q] = 0;
        const pixel_t *xr = X + (size_t)r * AHE_M;
        for (int c = c_lo; c <= c_hi; c++) ahe_aux_add(p, xr[c]);
    }}
}}

/* Shift one window's row_hist by K columns to the right. */
static void ahe_shift_rowhist_right_by_K(
        colhist_t *{R_}rh, const pixel_t *{R_}X,
        int k, int j_old_in_block, int block_j_lo)
{{
    int j_old = block_j_lo + j_old_in_block;
    int add_lo = j_old + AHE_R + 1;
    int add_hi = j_old + AHE_R + AHE_K;
    int rm_lo  = j_old - AHE_R;
    int rm_hi  = j_old - AHE_R + AHE_K - 1;
    if (add_hi > AHE_M - 1) add_hi = AHE_M - 1;
    if (rm_lo  < 0)         rm_lo  = 0;
    if (rm_hi  > AHE_M - 1) rm_hi  = AHE_M - 1;
    for (int r = 0; r < AHE_N; r++) {{
        const pixel_t *xr = X + (size_t)r * AHE_M;
        colhist_t *p = ahe_rh(rh, k, r);
        for (int c = add_lo; c <= add_hi; c++) ahe_aux_add(p, xr[c]);
        for (int c = rm_lo;  c <= rm_hi;  c++) ahe_aux_sub(p, xr[c]);
    }}
}}

/* Build a winhist at row anchor (top or bottom) for window k of a block.
 * top=1 -> rows [0..R]; top=0 -> rows [N-1-R..N-1]. */
static void ahe_init_winhist(
        winhist_t *{R_}wh, const colhist_t *{R_}rh,
        int k, int top)
{{
    for (int q = 0; q < AHE_SLAB_LEN; q++) wh[q] = 0;
    int r_lo = top ? 0 : (AHE_N - 1 - AHE_R);
    int r_hi = top ? AHE_R : (AHE_N - 1);
    for (int r = r_lo; r <= r_hi; r++) {{
        ahe_slab_add(wh, ahe_rh_c(rh, k, r));
    }}
}}

/* ---- block walkers: one top-down, one bottom-up ----
 * Each walks all K windows in lockstep down (or up) the full image, using
 * the K row_hist sets currently associated with block at j_lo.
 * Before the walk, winhists are initialized; coarse parts are rebuilt
 * once if bucketed (since init_winhist's slab_adds keep coarse in sync,
 * but we rebuild here as a safety to keep init simple). */

AHE_INLINE void ahe_block_topdown(
        const pixel_t *{R_}X, pixel_t *{R_}Y,
        winhist_t *{R_}winhists,
        const colhist_t *{R_}rowhist,
        const int *{R_}heights, const int *{R_}widths{lut_param},
        int j_lo, int kn)
{{
    for (int k = 0; k < kn; k++) {{
        ahe_init_winhist(winhists + (size_t)k * AHE_SLAB_LEN, rowhist, k, 1);
    }}
{coarse_fixup}    for (int i = 0; i < AHE_N; i++) {{
        int height = heights[i];
        for (int k = 0; k < kn; k++) {{
            int jcol = j_lo + k;
            int j_width = widths[jcol];
            winhist_t *wh = winhists + (size_t)k * AHE_SLAB_LEN;
{emit_steady}
        }}
        if (i + 1 < AHE_N) {{
            int add_r = i + AHE_R + 1;
            int rm_r  = i - AHE_R;
            for (int k = 0; k < kn; k++) {{
                winhist_t *wh = winhists + (size_t)k * AHE_SLAB_LEN;
                const colhist_t *ap = (add_r < AHE_N) ? ahe_rh_c(rowhist, k, add_r) : NULL;
                const colhist_t *rp = (rm_r  >= 0)    ? ahe_rh_c(rowhist, k, rm_r)  : NULL;
                if      (ap && rp) ahe_slab_addsub(wh, ap, rp);
                else if (ap)       ahe_slab_add   (wh, ap);
                else if (rp)       ahe_slab_sub   (wh, rp);
            }}
        }}
    }}
}}

AHE_INLINE void ahe_block_bottomup(
        const pixel_t *{R_}X, pixel_t *{R_}Y,
        winhist_t *{R_}winhists,
        const colhist_t *{R_}rowhist,
        const int *{R_}heights, const int *{R_}widths{lut_param},
        int j_lo, int kn)
{{
    for (int k = 0; k < kn; k++) {{
        ahe_init_winhist(winhists + (size_t)k * AHE_SLAB_LEN, rowhist, k, 0);
    }}
{coarse_fixup}    for (int i = AHE_N - 1; i >= 0; i--) {{
        int height = heights[i];
        for (int k = 0; k < kn; k++) {{
            int jcol = j_lo + k;
            int j_width = widths[jcol];
            winhist_t *wh = winhists + (size_t)k * AHE_SLAB_LEN;
{emit_steady}
        }}
        if (i - 1 >= 0) {{
            int add_r = i - AHE_R - 1;
            int rm_r  = i + AHE_R;
            for (int k = 0; k < kn; k++) {{
                winhist_t *wh = winhists + (size_t)k * AHE_SLAB_LEN;
                const colhist_t *ap = (add_r >= 0)    ? ahe_rh_c(rowhist, k, add_r) : NULL;
                const colhist_t *rp = (rm_r  < AHE_N) ? ahe_rh_c(rowhist, k, rm_r)  : NULL;
                if      (ap && rp) ahe_slab_addsub(wh, ap, rp);
                else if (ap)       ahe_slab_add   (wh, ap);
                else if (rp)       ahe_slab_sub   (wh, rp);
            }}
        }}
    }}
}}

AHE_INLINE int ahe_block_kn(int j_lo) {{
    int j_hi = j_lo + AHE_K - 1;
    if (j_hi > AHE_M - 1) j_hi = AHE_M - 1;
    return j_hi - j_lo + 1;
}}

void {c.kernel_name}(const pixel_t *{R_}X, pixel_t *{R_}Y) {{
    colhist_t *rowhist = (colhist_t *)ahe_aligned_calloc(
        (size_t)AHE_K * (size_t)AHE_N * (size_t){slot_stride}, sizeof(colhist_t));
    winhist_t *winhists = (winhist_t *)ahe_aligned_calloc(
        (size_t)AHE_K * (size_t)AHE_SLAB_LEN, sizeof(winhist_t));
    int *heights = (int *)malloc((size_t)AHE_N * sizeof(int));
    int *widths  = (int *)malloc((size_t)AHE_M * sizeof(int));
    if (!rowhist || !winhists || !heights || !widths) abort();
{lut_alloc}

    for (int i = 0; i < AHE_N; i++) heights[i] = ahe_winlen(i, AHE_N);
    for (int j = 0; j < AHE_M; j++) widths[j]  = ahe_winlen(j, AHE_M);

    /* Build row_hists for block 0. */
    for (int k = 0; k < AHE_K; k++) {{
        ahe_build_rowhist_for_window(rowhist, X, k, 0);
    }}

    /* Main driver, unrolled twice: top-down then bottom-up per iteration.
     * Loop guard requires two FULL K-blocks remain; partial last block
     * (and the case of odd total block count) is handled by the tail. */
    int j_lo = 0;
    while (j_lo + 2 * AHE_K <= AHE_M) {{
        /* --- top-down on block at j_lo (kn == AHE_K, full) --- */
        ahe_block_topdown(X, Y, winhists, rowhist, heights, widths{lut_arg},
                          j_lo, AHE_K);

        /* shift row_hists by K columns to set up the next block */
        for (int k = 0; k < AHE_K; k++) {{
            ahe_shift_rowhist_right_by_K(rowhist, X, k, k, j_lo);
        }}
        j_lo += AHE_K;

        /* --- bottom-up on block at new j_lo (kn == AHE_K, full) --- */
        ahe_block_bottomup(X, Y, winhists, rowhist, heights, widths{lut_arg},
                           j_lo, AHE_K);

        /* shift again if any further blocks remain */
        if (j_lo + AHE_K < AHE_M) {{
            for (int k = 0; k < AHE_K; k++) {{
                ahe_shift_rowhist_right_by_K(rowhist, X, k, k, j_lo);
            }}
        }}
        j_lo += AHE_K;
    }}

    /* Tail: 0 or 1 block remains (possibly partial). Run top-down. */
    if (j_lo < AHE_M) {{
        int kn = ahe_block_kn(j_lo);
        ahe_block_topdown(X, Y, winhists, rowhist, heights, widths{lut_arg},
                          j_lo, kn);
    }}

{lut_free}    free(widths); free(heights);
    free(winhists); free(rowhist);
}}
""")


def _emit_col_zigzag_nocolhist(c: AHEConfig) -> str:
    """No-colhist col_zigzag.

    Per K-column block, build K win_hists fresh at row 0 (covering rows
    [0..R] × each window's column span), then walk all K windows top-down
    in lockstep. Vertical advance: each of the K windows does scalar
    add of pixels at row i+R+1 (within its column span) and scalar sub
    at row i-R. No row_hist storage. Memory: K win_hists.

    Because there is no row_hist state to share between blocks, the
    zigzag between blocks buys nothing here — we just walk each block
    top-down. (K>1 also doesn't speed things up without slab updates,
    but it's preserved for uniformity with the colhist path.)
    """
    R_ = c.R_()
    K = c.k_block_resolved

    if c.use_lut:
        emit_steady = """
                if (j_width == AHE_B && height == AHE_B) {
                    ahe_emit_lut(wh, X, Y, lut, i, jcol);
                } else {
                    INTOP(1); 
                    ahe_emit_div(wh, X, Y, i, jcol,
                                 (uint64_t)height * (uint64_t)j_width);
                }"""
        lut_alloc = _block("""
    pixel_t *lut = ahe_build_lut();
    if (!lut) abort();
""")
        lut_free = "    free(lut);\n"
    else:
        emit_steady = """
                INTOP(1); 
                ahe_emit_div(wh, X, Y, i, jcol,
                             (uint64_t)height * (uint64_t)j_width);"""
        lut_alloc = ""
        lut_free = ""

    return _block(f"""
/* ============================================================
 *  COL ZIGZAG kernel  (K = {K}, use_colhist=false: scalar slow path)
 * ============================================================
 *
 * No row_hist storage. For each K-column block, build K fresh win_hists at
 * row 0, walk all K down in lockstep with per-pixel scalar updates.
 * Memory: K * AHE_SLAB_LEN winhist_t entries.
 *
 * Per-pixel cost (per output pixel): O(R) scalar updates per window
 * (the entering and leaving row's pixels at the window's column span).
 * ============================================================ */

#define AHE_K {K}

AHE_INLINE int ahe_winlen(int pos, int limit) {{
    int lo = pos - AHE_R; if (lo < 0) lo = 0;
    int hi = pos + AHE_R; if (hi > limit - 1) hi = limit - 1;
    return hi - lo + 1;
}}

/* Build win_hist for the window centred at column j (rows [0..R]). */
static void ahe_build_winhist_top(winhist_t *{R_}wh,
                                  const pixel_t *{R_}X, int j)
{{
    for (int q = 0; q < AHE_SLAB_LEN; q++) wh[q] = 0;
    int c_lo = j - AHE_R; if (c_lo < 0) c_lo = 0;
    int c_hi = j + AHE_R; if (c_hi > AHE_M - 1) c_hi = AHE_M - 1;
    int r_hi = AHE_R; if (r_hi > AHE_N - 1) r_hi = AHE_N - 1;
    for (int r = 0; r <= r_hi; r++) {{
        const pixel_t *row = X + (size_t)r * AHE_M;
        for (int c = c_lo; c <= c_hi; c++) ahe_win_add(wh, row[c]);
    }}
}}

void {c.kernel_name}(const pixel_t *{R_}X, pixel_t *{R_}Y) {{
    winhist_t *winhists = (winhist_t *)ahe_aligned_calloc(
        (size_t)AHE_K * (size_t)AHE_SLAB_LEN, sizeof(winhist_t));
    int *heights = (int *)malloc((size_t)AHE_N * sizeof(int));
    int *widths  = (int *)malloc((size_t)AHE_M * sizeof(int));
    if (!winhists || !heights || !widths) abort();
{lut_alloc}

    for (int i = 0; i < AHE_N; i++) heights[i] = ahe_winlen(i, AHE_N);
    for (int j = 0; j < AHE_M; j++) widths[j]  = ahe_winlen(j, AHE_M);

    for (int j_lo = 0; j_lo < AHE_M; j_lo += AHE_K) {{
        int j_hi = j_lo + AHE_K - 1;
        if (j_hi > AHE_M - 1) j_hi = AHE_M - 1;
        int kn = j_hi - j_lo + 1;

        /* Build K win_hists for the top of this block. */
        for (int k = 0; k < kn; k++) {{
            ahe_build_winhist_top(winhists + (size_t)k * AHE_SLAB_LEN,
                                  X, j_lo + k);
        }}

        for (int i = 0; i < AHE_N; i++) {{
            int height = heights[i];
            for (int k = 0; k < kn; k++) {{
                int jcol = j_lo + k;
                int j_width = widths[jcol];
                winhist_t *wh = winhists + (size_t)k * AHE_SLAB_LEN;
{emit_steady}
            }}
            /* Vertical advance: add row (i+R+1), remove row (i-R) — each
             * window restricted to its column span. */
            if (i + 1 < AHE_N) {{
                int add_row = i + AHE_R + 1;
                int rm_row  = i - AHE_R;
                const pixel_t *add_p = (add_row < AHE_N) ? X + (size_t)add_row * AHE_M : NULL;
                const pixel_t *rm_p  = (rm_row  >= 0)    ? X + (size_t)rm_row  * AHE_M : NULL;
                for (int k = 0; k < kn; k++) {{
                    int jcol = j_lo + k;
                    int c_lo = jcol - AHE_R; if (c_lo < 0) c_lo = 0;
                    int c_hi = jcol + AHE_R; if (c_hi > AHE_M - 1) c_hi = AHE_M - 1;
                    winhist_t *wh = winhists + (size_t)k * AHE_SLAB_LEN;
                    if (add_p) for (int c = c_lo; c <= c_hi; c++) ahe_win_add(wh, add_p[c]);
                    if (rm_p)  for (int c = c_lo; c <= c_hi; c++) ahe_win_sub(wh, rm_p[c]);
                }}
            }}
        }}
    }}

{lut_free}    free(widths); free(heights); free(winhists);
}}
""")
