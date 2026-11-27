from __future__ import annotations
from ..config import AHEConfig
from ..utils import _block

# ============================================================
# row_zigzag kernel
# ============================================================
def emit_row_zigzag_kernel(c: AHEConfig) -> str:
    if c.use_colhist:
        if c.tiled:
            return _emit_row_zigzag_colhist_tiled(c)
        return _emit_row_zigzag_colhist(c)
    return _emit_row_zigzag_nocolhist(c)


def _emit_row_zigzag_colhist(c: AHEConfig) -> str:
    R_ = c.R_()

    slot_stride = "AHE_COLHIST_STRIDE"

    full_area = (2 * c.R + 1) ** 2

    if c.use_lut:
        full_emit = "ahe_emit_lut(win_hist, X, Y, lut, i, j);"
        lut_alloc = _block("""
    pixel_t *lut = ahe_build_lut();
    if (!lut) abort();
""")
        lut_free = "    free(lut);\n"
    else:
        full_emit = f"ahe_emit_div(win_hist, X, Y, i, j, (uint64_t){full_area});"
        lut_alloc = ""
        lut_free = ""

    def emit_div_call(h_expr, w_expr):
        # INTOP(1) accounts for the h * w area mul; LUT path skips this site.
        return (f"INTOP(1); "
                f"ahe_emit_div(win_hist, X, Y, i, j, "
                f"(uint64_t)({h_expr}) * (uint64_t)({w_expr}));")

    def emit_fused_full_call():
        if c.use_lut:
            scale = "Y[idx] = lut[r2];"
        else:
            scale = (f"Y[idx] = (pixel_t)((r2 * (uint64_t)(AHE_G - 1)) / "
                     f"(uint64_t)(2 * {full_area}));\n"
                     "                INTOP(3);")
        return f"""
            {{
                size_t idx = (size_t)i * AHE_M + j;
                accum_t r2 = ahe_slab_addsub_rank2(
                    win_hist,
                    ahe_colhist_at_c(colhist, j + AHE_R),
                    ahe_colhist_at_c(colhist, j - AHE_R - 1),
                    X[idx], (uint64_t){full_area});
                {scale}
            }}"""

    # Build one row body (5 column phases).
    #   h_expr   : C expression for the height of this row.
    #   interior : True for middle row band (height == B); phases 2/3 use
    #              full_emit (LUT or constant divisor). False for top/bottom.
    def row_body(h_expr, interior):
        full_window_emit = full_emit if interior else emit_div_call(h_expr, "AHE_B")
        emit_p0 = emit_div_call(h_expr, "(AHE_R + 1)")
        emit_p1 = emit_div_call(h_expr, "(j + AHE_R + 1)")
        emit_p4 = emit_div_call(h_expr, "(AHE_M - j + AHE_R)")

        if c.R > 1:
            phase1_code = f"""
        for (int j = 1; j < AHE_R; j++) {{
            ahe_slab_add(win_hist, ahe_colhist_at_c(colhist, j + AHE_R));
            {emit_p1}
        }}"""
        else:
            phase1_code = ""

        if c.R >= 1:
            phase2_code = f"""
        {{
            int j = AHE_R;
            ahe_slab_add(win_hist, ahe_colhist_at_c(colhist, j + AHE_R));
            {full_window_emit}
        }}"""
        else:
            # R == 0: phase 2 would emit at j=0, duplicating phase 0.
            phase2_code = ""

        if c.fused_rank != "none" and interior:
            phase3_code = emit_fused_full_call()
        else:
            phase3_code = f"""
            ahe_slab_addsub(win_hist,
                            ahe_colhist_at_c(colhist, j + AHE_R),
                            ahe_colhist_at_c(colhist, j - AHE_R - 1));
            {full_window_emit}"""

        return f"""
        /* phase 0: j=0, no slide, partial width = R+1 */
        memcpy(win_hist, seed_hist, (size_t)AHE_SLAB_LEN * sizeof(winhist_t));
        {{
            int j = 0;
            {emit_p0}
        }}
        /* phase 1: j=1..R-1, slab_add, partial width */{phase1_code}
        /* phase 2: j=R, slab_add, full width */{phase2_code}
        /* phase 3: j=R+1..M-R-1, slab_addsub, full width (HOT) */
        for (int j = AHE_R + 1; j <= AHE_M - AHE_R - 1; j++) {{{phase3_code}
        }}
        /* phase 4: j=M-R..M-1, slab_sub, partial width */
        for (int j = AHE_M - AHE_R; j < AHE_M; j++) {{
            ahe_slab_sub(win_hist, ahe_colhist_at_c(colhist, j - AHE_R - 1));
            {emit_p4}
        }}"""

    # Vertical advance: specialized by which rows enter/leave the band.
    # The cc loop is split: for cc in [0..R], we also patch seed_hist
    # incrementally (since seed_hist = sum of colhists[0..R]); for the
    # remaining columns we only touch colhist. This avoids the O(R*G)
    # memset+rebuild at the end of every advance.
    def vertical_both_colhist_loop():
        U = c.vertical_unroll

        def combined_update(expr: str) -> str:
            if c.vertical_skip_equal:
                return f"""                {{
                    pixel_t av = add_p[{expr}];
                    pixel_t rv = rm_p[{expr}];
                    if (av != rv) {{
                        colhist_t *cp = ahe_colhist_at(colhist, {expr});
                        ahe_aux_add(cp, av);
                        ahe_aux_sub(cp, rv);
                    }}
                }}"""
            return f"""                {{
                    colhist_t *cp = ahe_colhist_at(colhist, {expr});
                    ahe_aux_add(cp, add_p[{expr}]);
                    ahe_aux_sub(cp, rm_p[{expr}]);
                }}"""

        def separate_add(expr: str) -> str:
            return f"""                ahe_aux_add(ahe_colhist_at(colhist, {expr}), add_p[{expr}]);"""

        def separate_sub(expr: str) -> str:
            return f"""                ahe_aux_sub(ahe_colhist_at(colhist, {expr}), rm_p[{expr}]);"""

        def emit_unrolled_loop(var: str, update_fn) -> str:
            updates = "\n".join(update_fn(f"{var} + {t}") for t in range(U))
            return f"""
            int {var} = AHE_R + 1;
            for (; {var} + {U - 1} < AHE_M; {var} += {U}) {{
{updates}
            }}
            for (; {var} < AHE_M; {var}++) {{
{update_fn(var)}
            }}"""

        if c.vertical_style == "separate":
            return emit_unrolled_loop("cc_add", separate_add) + emit_unrolled_loop("cc_rm", separate_sub)

        prefetch = ""
        if c.vertical_prefetch:
            prefetch_lines = []
            for t in range(U):
                pf_off = c.vertical_prefetch + t
                prefetch_lines.append(f"""
                {{
                    int pf = cc + {pf_off};
                    if (pf < AHE_M) {{
                        colhist_t *hp = ahe_colhist_at(colhist, pf);
                        pixel_t ap = add_p[pf];
                        pixel_t rp = rm_p[pf];
                        __builtin_prefetch(&hp[ap], 1, 1);
                        __builtin_prefetch(&hp[rp], 1, 1);
                    }}
                }}""")
            prefetch = "\n".join(prefetch_lines)

        updates = "\n".join(combined_update(f"cc + {t}") for t in range(U))
        return f"""
            int cc = AHE_R + 1;
            for (; cc + {U - 1} < AHE_M; cc += {U}) {{{prefetch}
{updates}
            }}
            for (; cc < AHE_M; cc++) {{
{combined_update("cc")}
            }}"""

    def advance(kind):
        if kind == "add_only":
            body = """
            const pixel_t *add_p = X + (size_t)(i + AHE_R + 1) * AHE_M;
            for (int cc = 0; cc <= AHE_R; cc++) {
                ahe_aux_add(ahe_colhist_at(colhist, cc), add_p[cc]);
                ahe_winhist_add(seed_hist, add_p[cc]);
            }
            for (int cc = AHE_R + 1; cc < AHE_M; cc++) {
                ahe_aux_add(ahe_colhist_at(colhist, cc), add_p[cc]);
            }"""
        elif kind == "both":
            body = """
            const pixel_t *add_p = X + (size_t)(i + AHE_R + 1) * AHE_M;
            const pixel_t *rm_p  = X + (size_t)(i - AHE_R) * AHE_M;
            for (int cc = 0; cc <= AHE_R; cc++) {
                colhist_t *cp = ahe_colhist_at(colhist, cc);
                ahe_aux_add(cp, add_p[cc]);
                ahe_aux_sub(cp, rm_p[cc]);
                ahe_winhist_add(seed_hist, add_p[cc]);
                ahe_winhist_sub(seed_hist, rm_p[cc]);
            }
""" + vertical_both_colhist_loop()
        else:  # rm_only
            body = """
            const pixel_t *rm_p = X + (size_t)(i - AHE_R) * AHE_M;
            for (int cc = 0; cc <= AHE_R; cc++) {
                ahe_aux_sub(ahe_colhist_at(colhist, cc), rm_p[cc]);
                ahe_winhist_sub(seed_hist, rm_p[cc]);
            }
            for (int cc = AHE_R + 1; cc < AHE_M; cc++) {
                ahe_aux_sub(ahe_colhist_at(colhist, cc), rm_p[cc]);
            }"""
        return f"""
        /* vertical advance ({kind}) + incremental seed_hist patch */
#if AHE_PROFILE_SKIP_VERTICAL
        /* profiling only: leave colhist/seed_hist at the previous row band */
#else
        {{{body}
        }}
#endif"""

    # Assemble the three row bands. R == 0 has no top/bottom band; middle
    # handles every row, and the last middle row gets no advance (since
    # there's no next row, regardless of R).
    if c.R >= 1:
        top_loop = f"""
    /* === TOP row band: i = 0..R-1 (height < B) === */
    for (int i = 0; i < AHE_R; i++) {{{row_body('(i + AHE_R + 1)', interior=False)}{advance('add_only')}
    }}"""
        bottom_loop = f"""
    /* === BOTTOM row band: i = N-R..N-1 (height < B) === */
    for (int i = AHE_N - AHE_R; i < AHE_N - 1; i++) {{{row_body('(AHE_N - i + AHE_R)', interior=False)}{advance('rm_only')}
    }}
    /* last bottom row (i = N-1): no advance after */
    {{
        int i = AHE_N - 1;{row_body('(AHE_N - i + AHE_R)', interior=False)}
    }}"""
        last_middle_advance = advance("rm_only")
    else:
        top_loop = "    /* === TOP band empty (R == 0) === */"
        bottom_loop = "    /* === BOTTOM band empty (R == 0) === */"
        last_middle_advance = ""

    middle_loop = f"""
    /* === MIDDLE row band: i = R..N-R-1 (height == B, HOT) === */
    for (int i = AHE_R; i < AHE_N - AHE_R - 1; i++) {{{row_body('AHE_B', interior=True)}{advance('both')}
    }}
    /* last middle row (i = N-R-1): transition to bottom band */
    {{
        int i = AHE_N - AHE_R - 1;{row_body('AHE_B', interior=True)}{last_middle_advance}
    }}"""

    return _block(f"""
/* ============================================================
 *  ROW ZIGZAG kernel — region-specialized (interior + borders)
 * ============================================================
 *
 * Aux state: colhist[c][0..G-1] for each column 0..M-1, summed over the
 * current row band. Memory: M * slot_stride * sizeof(colhist_t).
 *
 * The kernel is split into 3 row bands x 5 column phases. In the middle
 * row band (height == B), the full-window phases (2, 3) use a constant
 * area — when use_lut is set, they're a single LUT lookup with no width
 * fetch and no per-pixel branch. In the top/bottom bands, every phase
 * uses ahe_emit_div with the runtime height implied by the band.
 *
 * Vertical advance is specialized by transition: add-only (top->below),
 * add+remove (middle->middle), remove-only (middle->bottom, bottom->bottom).
 * ============================================================ */

AHE_INLINE colhist_t *ahe_colhist_at(colhist_t *{R_}colhist, int c) {{
    return colhist + (size_t){slot_stride} * (size_t)c;
}}
AHE_INLINE const colhist_t *ahe_colhist_at_c(const colhist_t *{R_}colhist, int c) {{
    return colhist + (size_t){slot_stride} * (size_t)c;
}}

void {c.kernel_name}(const pixel_t *{R_}X, pixel_t *{R_}Y) {{
    colhist_t *colhist = (colhist_t *)ahe_aligned_calloc(
        (size_t)AHE_M * (size_t){slot_stride}, sizeof(colhist_t));
    winhist_t *win_hist = (winhist_t *)ahe_aligned_calloc(
        (size_t)AHE_SLAB_LEN, sizeof(winhist_t));
    winhist_t *seed_hist = (winhist_t *)ahe_aligned_calloc(
        (size_t)AHE_SLAB_LEN, sizeof(winhist_t));
    if (!colhist || !win_hist || !seed_hist) abort();
{lut_alloc}

    /* Initial colhist build: rows [0..R] for every column. */
    for (int r = 0; r <= AHE_R; r++) {{
        const pixel_t *row = X + (size_t)r * AHE_M;
        for (int c = 0; c < AHE_M; c++) {{
            ahe_aux_add(ahe_colhist_at(colhist, c), row[c]);
        }}
    }}
    /* seed_hist = window for pixel (0, 0) = sum of colhists[0..R]. */
    for (int c = 0; c <= AHE_R && c < AHE_M; c++) {{
        ahe_slab_add(seed_hist, ahe_colhist_at_c(colhist, c));
    }}
{top_loop}
{middle_loop}
{bottom_loop}

{lut_free}    free(seed_hist); free(win_hist); free(colhist);
}}
""")


def _emit_row_zigzag_colhist_tiled(c: AHEConfig) -> str:
    R_ = c.R_()
    T = c.col_tile_resolved
    if c.use_lut:
        lut_alloc = "    pixel_t *lut = ahe_build_lut();\n    if (!lut) abort();\n"
        lut_free = "    free(lut);\n"
        emit_one = """            if (h == AHE_B && wj == AHE_B) {
                ahe_emit_lut(win_hist, X, Y, lut, i, j);
            } else {
                INTOP(1);
                ahe_emit_div(win_hist, X, Y, i, j, (uint64_t)h * (uint64_t)wj);
            }"""
    else:
        lut_alloc = ""
        lut_free = ""
        emit_one = """            INTOP(1);
            ahe_emit_div(win_hist, X, Y, i, j, (uint64_t)h * (uint64_t)wj);"""
    return _block(f"""
/* ============================================================
 *  ROW kernel, column-tiled (TILE = {T} output cols / strip)
 * ============================================================
 *
 * Processes one vertical strip at a time. Per-strip aux state is colhist for
 * TILE + 2R columns, which fits L2; the untiled kernel keeps all M columns and
 * spills to L3/DRAM on wide images. win_hist is rebuilt from the strip's
 * colhists at each row's first column, then slid across the strip.
 * ============================================================ */
AHE_INLINE colhist_t *ahe_colhist_at(colhist_t *{R_}ch, int c) {{
    return ch + (size_t)AHE_SLAB_LEN * (size_t)c;
}}
AHE_INLINE const colhist_t *ahe_colhist_at_c(const colhist_t *{R_}ch, int c) {{
    return ch + (size_t)AHE_SLAB_LEN * (size_t)c;
}}

void {c.kernel_name}(const pixel_t *{R_}X, pixel_t *{R_}Y) {{
    enum {{ AHE_TILE = {T} }};
    colhist_t *colhist = (colhist_t *)ahe_aligned_calloc(
        (size_t)(AHE_TILE + 2 * AHE_R) * (size_t)AHE_SLAB_LEN, sizeof(colhist_t));
    winhist_t *win_hist = (winhist_t *)ahe_aligned_calloc(
        (size_t)AHE_SLAB_LEN, sizeof(winhist_t));
    if (!colhist || !win_hist) abort();
{lut_alloc}
    for (int c0 = 0; c0 < AHE_M; c0 += AHE_TILE) {{
        int c1 = c0 + AHE_TILE; if (c1 > AHE_M) c1 = AHE_M;
        int il = c0 - AHE_R; if (il < 0) il = 0;
        int ir = c1 - 1 + AHE_R; if (ir > AHE_M - 1) ir = AHE_M - 1;
        int nc = ir - il + 1;
        memset(colhist, 0, (size_t)nc * (size_t)AHE_SLAB_LEN * sizeof(colhist_t));

        /* initial vertical window: rows [0..min(R,N-1)] for cols [il..ir] */
        {{
            int rhi = AHE_R < AHE_N - 1 ? AHE_R : AHE_N - 1;
            for (int r = 0; r <= rhi; r++) {{
                const pixel_t *row = X + (size_t)r * AHE_M;
                for (int cc = il; cc <= ir; cc++)
                    ahe_aux_add(ahe_colhist_at(colhist, cc - il), row[cc]);
            }}
        }}

        for (int i = 0; i < AHE_N; i++) {{
            int hlo = i - AHE_R; if (hlo < 0) hlo = 0;
            int hhi = i + AHE_R; if (hhi > AHE_N - 1) hhi = AHE_N - 1;
            int h = hhi - hlo + 1;

            /* win_hist = sum of colhists over window cols [c0-R..c0+R] (clamped) */
            memset(win_hist, 0, (size_t)AHE_SLAB_LEN * sizeof(winhist_t));
            {{
                int wlo = c0 - AHE_R; if (wlo < 0) wlo = 0;
                int whi = c0 + AHE_R; if (whi > AHE_M - 1) whi = AHE_M - 1;
                for (int cc = wlo; cc <= whi; cc++)
                    ahe_slab_add(win_hist, ahe_colhist_at_c(colhist, cc - il));
            }}

            for (int j = c0; j < c1; j++) {{
                if (j > c0) {{
                    int ac = j + AHE_R, rc = j - AHE_R - 1;
                    if (ac <= AHE_M - 1 && rc >= 0)
                        ahe_slab_addsub(win_hist, ahe_colhist_at_c(colhist, ac - il),
                                        ahe_colhist_at_c(colhist, rc - il));
                    else if (ac <= AHE_M - 1)
                        ahe_slab_add(win_hist, ahe_colhist_at_c(colhist, ac - il));
                    else if (rc >= 0)
                        ahe_slab_sub(win_hist, ahe_colhist_at_c(colhist, rc - il));
                }}
                int jlo = j - AHE_R; if (jlo < 0) jlo = 0;
                int jhi = j + AHE_R; if (jhi > AHE_M - 1) jhi = AHE_M - 1;
                int wj = jhi - jlo + 1;
{emit_one}
            }}

            /* advance vertical window to row i+1 */
            if (i + 1 < AHE_N) {{
                int ar = i + AHE_R + 1, rr = i - AHE_R;
                if (ar < AHE_N) {{
                    const pixel_t *row = X + (size_t)ar * AHE_M;
                    for (int cc = il; cc <= ir; cc++)
                        ahe_aux_add(ahe_colhist_at(colhist, cc - il), row[cc]);
                }}
                if (rr >= 0) {{
                    const pixel_t *row = X + (size_t)rr * AHE_M;
                    for (int cc = il; cc <= ir; cc++)
                        ahe_aux_sub(ahe_colhist_at(colhist, cc - il), row[cc]);
                }}
            }}
        }}
    }}
{lut_free}    free(win_hist); free(colhist);
}}
""")


def _emit_row_zigzag_nocolhist(c: AHEConfig) -> str:
    """No-colhist row_zigzag.

    For each output row i, build win_hist from scratch on column 0 (covers
    the (2R+1) x (R+1..2R+1) box of pixels), then walk right. Sliding right
    by one column = add the new column's pixels (height = row-band) and
    remove the leaving column's pixels — both scalar, ~ 2*(2R+1) updates
    per emit. No M*G aux storage.

    To avoid rebuilding from scratch on every row, we zigzag: row i walks
    L->R, row i+1 walks R->L, sharing the win_hist. Between rows, we only
    update by the vertical column at the rightmost (or leftmost) cursor.
    """
    R_ = c.R_()
    if c.use_lut:
        emit_steady_inline = """
            if (j_width == AHE_B && heights[i] == AHE_B) {
                ahe_emit_lut(win_hist, X, Y, lut, i, j);
            } else {
                INTOP(1); 
                ahe_emit_div(win_hist, X, Y, i, j,
                             (uint64_t)heights[i] * (uint64_t)j_width);
            }"""
        lut_alloc = _block("""
    pixel_t *lut = ahe_build_lut();
    if (!lut) abort();
""")
        lut_free = "    free(lut);\n"
    else:
        emit_steady_inline = """
            INTOP(1); 
            ahe_emit_div(win_hist, X, Y, i, j,
                         (uint64_t)heights[i] * (uint64_t)j_width);"""
        lut_alloc = ""
        lut_free = ""

    return _block(f"""
/* ============================================================
 *  ROW ZIGZAG kernel  (use_colhist=false: single window, slow path)
 * ============================================================
 *
 * No precomputed aux histograms — the window is slid one column at a time
 * by per-pixel scalar add/remove of the entering/leaving column segments.
 * Memory: just one win_hist (AHE_SLAB_LEN winhist_t entries).
 *
 * Horizontal traversal alternates direction per row (zigzag) so the window
 * carries over between rows. Vertical advance at the wall = scalar add of
 * the entering row's cell at the wall column, remove of the leaving row's
 * cell — kept as part of the loop body to avoid a separate full rebuild.
 *
 * Per-pixel cost: ~ 2*(2R+1) scalar updates + 1 rank2 query + 1 emit.
 * ============================================================ */

AHE_INLINE int ahe_winlen(int pos, int limit) {{
    int lo = pos - AHE_R; if (lo < 0) lo = 0;
    int hi = pos + AHE_R; if (hi > limit - 1) hi = limit - 1;
    return hi - lo + 1;
}}

/* Add the column segment X[(rlo..rhi), col] to win_hist (pixel-by-pixel). */
AHE_INLINE void ahe_add_col_segment(winhist_t *{R_}win_hist,
                                    const pixel_t *{R_}X,
                                    int col, int rlo, int rhi) {{
    for (int r = rlo; r <= rhi; r++)
        ahe_win_add(win_hist, X[(size_t)r * AHE_M + col]);
}}
AHE_INLINE void ahe_sub_col_segment(winhist_t *{R_}win_hist,
                                    const pixel_t *{R_}X,
                                    int col, int rlo, int rhi) {{
    for (int r = rlo; r <= rhi; r++)
        ahe_win_sub(win_hist, X[(size_t)r * AHE_M + col]);
}}

void {c.kernel_name}(const pixel_t *{R_}X, pixel_t *{R_}Y) {{
    winhist_t *win_hist = (winhist_t *)ahe_aligned_calloc(
        (size_t)AHE_SLAB_LEN, sizeof(winhist_t));
    int *heights = (int *)malloc((size_t)AHE_N * sizeof(int));
    int *widths  = (int *)malloc((size_t)AHE_M * sizeof(int));
    if (!win_hist || !heights || !widths) abort();
{lut_alloc}

    for (int i = 0; i < AHE_N; i++) heights[i] = ahe_winlen(i, AHE_N);
    for (int j = 0; j < AHE_M; j++) widths[j]  = ahe_winlen(j, AHE_M);

    /* Initialise win_hist for pixel (0, 0): cols [0..R], rows [0..R]. */
    {{
        int c_hi = AHE_R; if (c_hi > AHE_M - 1) c_hi = AHE_M - 1;
        int r_hi = AHE_R; if (r_hi > AHE_N - 1) r_hi = AHE_N - 1;
        for (int r = 0; r <= r_hi; r++) {{
            const pixel_t *row = X + (size_t)r * AHE_M;
            for (int c = 0; c <= c_hi; c++) ahe_win_add(win_hist, row[c]);
        }}
    }}

    /* For each row i, walk j alternately L->R or R->L. After the walk the
     * window is at the wall column (M-1 or 0). Then advance vertically
     * with a single full-height column refresh at the wall: remove the
     * row leaving (i-R) at the wall column, add the row entering (i+R+1).
     * Wait — that's wrong; what changes between rows is not just one
     * column. We need to remove ALL columns currently in the window for
     * row i-R and add ALL for row i+R+1.
     *
     * The cheapest correct refresh is: scalar swap of all pixels in the
     * wall-anchored window between the two rows. That's (2R+1) adds and
     * (2R+1) subs — proportional to window width, once per row.
     */

    int j = 0;
    int dir = +1;  /* +1 = L->R, -1 = R->L */
    for (int i = 0; i < AHE_N; i++) {{
        /* Emit pixel (i, j) (the wall, or column 0 on the very first row). */
        int j_width = widths[j];
{emit_steady_inline.replace("i, j", "i, j")}
        /* Walk this row, sliding the window one column at a time. */
        for (int step = 1; step < AHE_M; step++) {{
            int j_next = j + dir;
            /* Slide window: add the column entering, remove the one leaving. */
            int add_col = (dir > 0) ? (j + AHE_R + 1) : (j - AHE_R - 1);
            int rm_col  = (dir > 0) ? (j - AHE_R)     : (j + AHE_R);
            int rlo = i - AHE_R; if (rlo < 0) rlo = 0;
            int rhi = i + AHE_R; if (rhi > AHE_N - 1) rhi = AHE_N - 1;
            if (add_col >= 0 && add_col < AHE_M)
                ahe_add_col_segment(win_hist, X, add_col, rlo, rhi);
            if (rm_col  >= 0 && rm_col  < AHE_M)
                ahe_sub_col_segment(win_hist, X, rm_col,  rlo, rhi);
            j = j_next;
            j_width = widths[j];
{emit_steady_inline}
        }}

        /* Vertical advance to row i+1: at the wall column j, swap row
         * (i-R) for row (i+R+1) across all columns currently in the
         * window: [j-R..j+R] clamped. */
        if (i + 1 < AHE_N) {{
            int add_row = i + AHE_R + 1;
            int rm_row  = i - AHE_R;
            int c_lo = j - AHE_R; if (c_lo < 0) c_lo = 0;
            int c_hi = j + AHE_R; if (c_hi > AHE_M - 1) c_hi = AHE_M - 1;
            if (add_row < AHE_N) {{
                const pixel_t *row = X + (size_t)add_row * AHE_M;
                for (int c = c_lo; c <= c_hi; c++) ahe_win_add(win_hist, row[c]);
            }}
            if (rm_row >= 0) {{
                const pixel_t *row = X + (size_t)rm_row * AHE_M;
                for (int c = c_lo; c <= c_hi; c++) ahe_win_sub(win_hist, row[c]);
            }}
            dir = -dir;  /* flip direction for next row */
        }}
    }}

{lut_free}    free(widths); free(heights); free(win_hist);
}}
""")
