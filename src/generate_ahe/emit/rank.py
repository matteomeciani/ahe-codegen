from __future__ import annotations
from ..config import AHEConfig, _uint_bytes
from ..utils import _block


# ============================================================
# rank2 query
# ============================================================
def emit_rank_query(c: AHEConfig) -> str:
    if c.cdf_strategy == "scan":
        if c.rank_avx and c.winhist_t in ("uint16_t", "uint32_t", "uint64_t"):
            return _emit_rank_scan_avx(c)
        return _emit_rank_scan(c)
    # Bucketed: a single k-level emitter handles both the scalar and AVX2
    # range-sum helpers and any number of levels.
    return _emit_rank_bucketed(c)


def _emit_rank_scan(c: AHEConfig) -> str:
    R_ = c.R_()
    if c.rl_scan:
        return _block(f"""
/* ---- rank2 query (scan, symmetric L/R, 4-accumulator hand-unrolled) ---- */
AHE_INLINE accum_t ahe_rank2(const winhist_t *{R_}hist, pixel_t v, uint64_t area) {{
#if AHE_PROFILE_SKIP_RANK
    (void)hist; (void)area; return (accum_t)v;
#endif
    if ((int)v <= (AHE_G - 1) / 2) {{
        /* Scan hist[0..v) - sum into 4 accumulators, 4-way unrolled. */
        int k = 0;
        accum_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
        for (; k + 3 < (int)v; k += 4) {{
            acc0 += hist[k];
            acc1 += hist[k + 1];
            acc2 += hist[k + 2];
            acc3 += hist[k + 3];
        }}
        for (; k < (int)v; k++) acc0 += hist[k];
        accum_t acc = (acc0 + acc1) + (acc2 + acc3);
        INTOP((int)v + 5);
        return 2 * acc + (accum_t)hist[v];
    }} else {{
        /* Scan hist[v+1..G) - symmetric, then derive less from area. */
        int k = (int)v + 1;
        accum_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
        for (; k + 3 < AHE_G; k += 4) {{
            acc0 += hist[k];
            acc1 += hist[k + 1];
            acc2 += hist[k + 2];
            acc3 += hist[k + 3];
        }}
        for (; k < AHE_G; k++) acc0 += hist[k];
        accum_t acc = (acc0 + acc1) + (acc2 + acc3);
        INTOP((AHE_G - 1 - (int)v) + 7);
        return 2 * area - 2 * acc - (accum_t)hist[v];
    }}
}}
""")
    else:
        return _block(f"""
/* ---- rank2 query (scan, left-only, 4-accumulator hand-unrolled) ---- */
AHE_INLINE accum_t ahe_rank2(const winhist_t *{R_}hist, pixel_t v, uint64_t area) {{
#if AHE_PROFILE_SKIP_RANK
    (void)hist; (void)area; return (accum_t)v;
#endif
    (void)area;
    int k = 0;
    accum_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
    for (; k + 3 < (int)v; k += 4) {{
        acc0 += hist[k];
        acc1 += hist[k + 1];
        acc2 += hist[k + 2];
        acc3 += hist[k + 3];
    }}
    for (; k < (int)v; k++) acc0 += hist[k];
    accum_t acc = (acc0 + acc1) + (acc2 + acc3);
    INTOP((int)v + 5);
    return 2 * acc + (accum_t)hist[v];
}}
""")


def _neon_sum_hist_range(c: AHEConfig, R_: str) -> str:
    """NEON ahe_sum_hist_range: sum of hist[start..end). accumulates in-type
    (per-lane sum <= window area, fits winhist_t) then a widening reduce."""
    ww = _uint_bytes(c.winhist_t)
    wsuf  = {2: "u16", 4: "u32", 8: "u64"}[ww]
    acc_t = {2: "uint16x8_t", 4: "uint32x4_t", 8: "uint64x2_t"}[ww]
    g = 16 // ww  # 8, 4 or 2 entries per 128-bit group
    reduce = {2: "vaddlvq_u16(acc)", 4: "vaddlvq_u32(acc)", 8: "vaddvq_u64(acc)"}[ww]
    extra = 3 if ww == 8 else 7
    return f"""
AHE_INLINE accum_t ahe_sum_hist_range(const winhist_t *{R_}hist, int start, int end) {{
    int k = start;
    {acc_t} acc = vdupq_n_{wsuf}(0);
    for (; k + {g - 1} < end; k += {g})
        acc = vaddq_{wsuf}(acc, vld1q_{wsuf}(hist + k));
    accum_t a = (accum_t){reduce};
    for (; k < end; k++) a += hist[k];
    INTOP((end - start) + {extra});
    return a;
}}
"""


def _emit_rank_scan_avx(c: AHEConfig) -> str:
    R_ = c.R_()
    scalar_sum = f"""
AHE_INLINE accum_t ahe_sum_hist_range(const winhist_t *{R_}hist, int start, int end) {{
    int k = start;
    accum_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
    for (; k + 3 < end; k += 4) {{
        acc0 += hist[k];
        acc1 += hist[k + 1];
        acc2 += hist[k + 2];
        acc3 += hist[k + 3];
    }}
    for (; k < end; k++) acc0 += hist[k];
    INTOP((end - start) + 3); 
    return (acc0 + acc1) + (acc2 + acc3);
}}
"""
    if c.winhist_t == "uint16_t":
        avx_sum = f"""
AHE_INLINE accum_t ahe_sum_hist_range(const winhist_t *{R_}hist, int start, int end) {{
    int k = start;
    __m256i acc16 = _mm256_setzero_si256();
    for (; k + 15 < end; k += 16) {{
        __m256i x = _mm256_loadu_si256((const __m256i *)(const void *)(hist + k));
        acc16 = _mm256_add_epi16(acc16, x);
    }}
    __m256i acc_vec = _mm256_add_epi32(
        _mm256_cvtepu16_epi32(_mm256_castsi256_si128(acc16)),
        _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc16, 1)));
    accum_t acc;
    {{ __m128i lo = _mm256_castsi256_si128(acc_vec);
    __m128i hi = _mm256_extracti128_si256(acc_vec, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    acc = (accum_t)(uint32_t)_mm_cvtsi128_si32(s); }}
    for (; k < end; k++) acc += hist[k];
    INTOP((end - start) + 7);
    return acc;
}}
"""
    elif c.winhist_t == "uint32_t":
        avx_sum = f"""
AHE_INLINE accum_t ahe_sum_hist_range(const winhist_t *{R_}hist, int start, int end) {{
    int k = start;
    __m256i acc_vec = _mm256_setzero_si256();
    for (; k + 7 < end; k += 8) {{
        __m256i x = _mm256_loadu_si256((const __m256i *)(const void *)(hist + k));
        acc_vec = _mm256_add_epi32(acc_vec, x);
    }}
    accum_t acc;
    {{ __m128i lo = _mm256_castsi256_si128(acc_vec);
    __m128i hi = _mm256_extracti128_si256(acc_vec, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    acc = (accum_t)(uint32_t)_mm_cvtsi128_si32(s); }}
    for (; k < end; k++) acc += hist[k];
    INTOP((end - start) + 7);
    return acc;
}}
"""
    else:
        avx_sum = f"""
AHE_INLINE accum_t ahe_sum_hist_range(const winhist_t *{R_}hist, int start, int end) {{
    int k = start;
    __m256i acc_vec = _mm256_setzero_si256();
    for (; k + 3 < end; k += 4) {{
        __m256i x = _mm256_loadu_si256((const __m256i *)(const void *)(hist + k));
        acc_vec = _mm256_add_epi64(acc_vec, x);
    }}
    accum_t acc;
    {{ __m128i lo = _mm256_castsi256_si128(acc_vec);
    __m128i hi = _mm256_extracti128_si256(acc_vec, 1);
    __m128i s = _mm_add_epi64(lo, hi);
    s = _mm_add_epi64(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    acc = (accum_t)(uint64_t)_mm_cvtsi128_si64(s); }}
    for (; k < end; k++) acc += hist[k];
    INTOP((end - start) + 3);
    return acc;
}}
"""

    if c.rl_scan:
        rank_body = f"""
/* ---- rank2 query (scan, symmetric L/R, AVX2 range reduction) ---- */
AHE_INLINE accum_t ahe_rank2(const winhist_t *{R_}hist, pixel_t v, uint64_t area) {{
#if AHE_PROFILE_SKIP_RANK
    (void)hist; (void)area; return (accum_t)v;
#endif
    if ((int)v <= (AHE_G - 1) / 2) {{
        accum_t acc = ahe_sum_hist_range(hist, 0, (int)v);
        INTOP(2);
        return 2 * acc + (accum_t)hist[v];
    }} else {{
        accum_t acc = ahe_sum_hist_range(hist, (int)v + 1, AHE_G);
        INTOP(4);
        return 2 * area - 2 * acc - (accum_t)hist[v];
    }}
}}
"""
    else:
        rank_body = f"""
/* ---- rank2 query (scan, left-only, AVX2 range reduction) ---- */
AHE_INLINE accum_t ahe_rank2(const winhist_t *{R_}hist, pixel_t v, uint64_t area) {{
#if AHE_PROFILE_SKIP_RANK
    (void)hist; (void)area; return (accum_t)v;
#endif
    (void)area;
    accum_t acc = ahe_sum_hist_range(hist, 0, (int)v);
    INTOP(2);
    return 2 * acc + (accum_t)hist[v];
}}
"""
    neon_sum = _neon_sum_hist_range(c, R_)
    return _block(f"""
/* ---- AVX2/NEON rank scan helper; scalar fallback otherwise ---- */
#if defined(__AVX2__)
{avx_sum}
#elif defined(__ARM_NEON)
{neon_sum}
#else
{scalar_sum}
#endif

{rank_body}
""")


def _rank_sum_range_helper(c: AHEConfig) -> str:
    """Emit ahe_sum_hist_range(hist, start, end) = sum of hist[start..end).
    AVX2 range reduction when rank_avx is set and winhist is wide enough;
    scalar 4-accumulator otherwise (also the non-AVX2 fallback)."""
    R_ = c.R_()
    scalar_sum = f"""
AHE_INLINE accum_t ahe_sum_hist_range(const winhist_t *{R_}hist, int start, int end) {{
    int k = start;
    accum_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
    for (; k + 3 < end; k += 4) {{
        acc0 += hist[k];
        acc1 += hist[k + 1];
        acc2 += hist[k + 2];
        acc3 += hist[k + 3];
    }}
    for (; k < end; k++) acc0 += hist[k];
    INTOP((end - start) + 3);
    return (acc0 + acc1) + (acc2 + acc3);
}}
"""
    if not (c.rank_avx and c.winhist_t in ("uint16_t", "uint32_t", "uint64_t")):
        return scalar_sum
    if c.winhist_t == "uint16_t":
        avx_sum = f"""
AHE_INLINE accum_t ahe_sum_hist_range(const winhist_t *{R_}hist, int start, int end) {{
    int k = start;
    __m256i acc16 = _mm256_setzero_si256();
    for (; k + 15 < end; k += 16) {{
        __m256i x = _mm256_loadu_si256((const __m256i *)(const void *)(hist + k));
        acc16 = _mm256_add_epi16(acc16, x);
    }}
    __m256i acc_vec = _mm256_add_epi32(
        _mm256_cvtepu16_epi32(_mm256_castsi256_si128(acc16)),
        _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc16, 1)));
    accum_t acc;
    {{ __m128i lo = _mm256_castsi256_si128(acc_vec);
    __m128i hi = _mm256_extracti128_si256(acc_vec, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    acc = (accum_t)(uint32_t)_mm_cvtsi128_si32(s); }}
    for (; k < end; k++) acc += hist[k];
    INTOP((end - start) + 7);
    return acc;
}}
"""
    elif c.winhist_t == "uint32_t":
        avx_sum = f"""
AHE_INLINE accum_t ahe_sum_hist_range(const winhist_t *{R_}hist, int start, int end) {{
    int k = start;
    __m256i acc_lo = _mm256_setzero_si256();
    __m256i acc_hi = _mm256_setzero_si256();
    for (; k + 7 < end; k += 8) {{
        __m256i x = _mm256_loadu_si256((const __m256i *)(const void *)(hist + k));
        acc_lo = _mm256_add_epi64(
            acc_lo,
            _mm256_cvtepu32_epi64(_mm256_castsi256_si128(x)));
        acc_hi = _mm256_add_epi64(
            acc_hi,
            _mm256_cvtepu32_epi64(_mm256_extracti128_si256(x, 1)));
    }}
    __m256i acc_vec = _mm256_add_epi64(acc_lo, acc_hi);
    accum_t acc;
    {{ __m128i lo = _mm256_castsi256_si128(acc_vec);
    __m128i hi = _mm256_extracti128_si256(acc_vec, 1);
    __m128i s = _mm_add_epi64(lo, hi);
    s = _mm_add_epi64(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    acc = (accum_t)(uint64_t)_mm_cvtsi128_si64(s); }}
    for (; k < end; k++) acc += hist[k];
    INTOP((end - start) + 7);
    return acc;
}}
"""
    else:
        avx_sum = f"""
AHE_INLINE accum_t ahe_sum_hist_range(const winhist_t *{R_}hist, int start, int end) {{
    int k = start;
    __m256i acc_vec = _mm256_setzero_si256();
    for (; k + 3 < end; k += 4) {{
        __m256i x = _mm256_loadu_si256((const __m256i *)(const void *)(hist + k));
        acc_vec = _mm256_add_epi64(acc_vec, x);
    }}
    accum_t acc;
    {{ __m128i lo = _mm256_castsi256_si128(acc_vec);
    __m128i hi = _mm256_extracti128_si256(acc_vec, 1);
    __m128i s = _mm_add_epi64(lo, hi);
    s = _mm_add_epi64(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    acc = (accum_t)(uint64_t)_mm_cvtsi128_si64(s); }}
    for (; k < end; k++) acc += hist[k];
    INTOP((end - start) + 3);
    return acc;
}}
"""
    neon_sum = _neon_sum_hist_range(c, R_)
    return f"""
#if defined(__AVX2__)
{avx_sum}
#elif defined(__ARM_NEON)
{neon_sum}
#else
{scalar_sum}
#endif
"""


def _rank_scan_lines(c: AHEConfig, side: str) -> list:
    """Per-level scan statements for the mass below (left) / above (right) v."""
    k = c.bucket_levels_resolved
    top = k - 1
    lines = []
    # Coarsest level: from the level start (left) or up to the level end (right).
    child_top = f"((int)v >> AHE_CUMSHIFT_{top})"
    base_top = f"hist + AHE_LEVEL_OFFSET_{top}"
    if side == "left":
        lines.append(f"acc += ahe_sum_hist_range({base_top}, 0, {child_top});")
    else:
        lines.append(
            f"acc += ahe_sum_hist_range({base_top}, {child_top} + 1, "
            f"AHE_LEVEL_SIZE_{top});")
    # Finer levels i = k-2 .. 0: scan within v's parent bucket (level i+1).
    #   parent's first child in level-i index space = (v >> cumshift_{i+1}) << shift_{i+1}
    #   v's own child in level-i index space        = v >> cumshift_i   (== v at i==0)
    for i in range(top - 1, -1, -1):
        base = "hist" if i == 0 else f"hist + AHE_LEVEL_OFFSET_{i}"
        child = "(int)v" if i == 0 else f"((int)v >> AHE_CUMSHIFT_{i})"
        pstart = f"(((int)v >> AHE_CUMSHIFT_{i+1}) << AHE_LEVEL_SHIFT_{i+1})"
        if side == "left":
            lines.append(f"acc += ahe_sum_hist_range({base}, {pstart}, {child});")
        else:
            level_size = "AHE_G" if i == 0 else f"AHE_LEVEL_SIZE_{i}"
            lines.append(
                f"{{ int pe = {pstart} + AHE_LEVEL_FANOUT_{i+1}; "
                f"if (pe > {level_size}) pe = {level_size}; "
                f"acc += ahe_sum_hist_range({base}, {child} + 1, pe); }}")
    return lines


def _emit_rank_bucketed(c: AHEConfig) -> str:
    R_ = c.R_()
    k = c.bucket_levels_resolved
    if k == 2:
        # k=2 fast path: branchless masked sums over fixed NUM_BUCKETS/BUCKET_SIZE
        # loops (no data-dependent branch).
        return _block(f"""
/* ---- rank2 query (bucketed, branchless fixed-iteration masked sums) ---- */
AHE_INLINE accum_t ahe_rank2(const winhist_t *{R_}hist, pixel_t v, uint64_t area) {{
    (void)area;
    const winhist_t *coarse = hist + AHE_G;
    int vb = (int)v >> AHE_BUCKET_LOG2;
    int bstart = vb << AHE_BUCKET_LOG2;
    accum_t acc = 0;
    for (int b = 0; b < (int)AHE_NUM_BUCKETS; b++)
        acc += (accum_t)coarse[b] & (accum_t)(-(accum_t)(b < vb));
    for (int t = 0; t < (int)AHE_BUCKET_SIZE; t++) {{
        int kk = bstart + t;
        int kc = kk < AHE_G ? kk : (AHE_G - 1);
        acc += (accum_t)hist[kc] & (accum_t)(-(accum_t)(kk < (int)v));
    }}
    INTOP((int)AHE_NUM_BUCKETS + (int)AHE_BUCKET_SIZE + 5);
    return 2 * acc + (accum_t)hist[v];
}}
""")
    helper = _rank_sum_range_helper(c)
    left = "\n        ".join(_rank_scan_lines(c, "left"))
    li = 2 * k
    if c.rl_scan:
        right = "\n        ".join(_rank_scan_lines(c, "right"))
        ri = 4 * k - 2
        rank_body = f"""
/* ---- rank2 query (bucketed {k}-level tree, symmetric L/R) ---- */
AHE_INLINE accum_t ahe_rank2(const winhist_t *{R_}hist, pixel_t v, uint64_t area) {{
    if ((int)v <= (AHE_G - 1) / 2) {{
        accum_t acc = 0;
        {left}
        INTOP({li});
        return 2 * acc + (accum_t)hist[v];
    }} else {{
        accum_t acc = 0;
        {right}
        INTOP({ri});
        return 2 * area - 2 * acc - (accum_t)hist[v];
    }}
}}
"""
    else:
        rank_body = f"""
/* ---- rank2 query (bucketed {k}-level tree, left-only) ---- */
AHE_INLINE accum_t ahe_rank2(const winhist_t *{R_}hist, pixel_t v, uint64_t area) {{
    (void)area;
    accum_t acc = 0;
    {left}
    INTOP({li});
    return 2 * acc + (accum_t)hist[v];
}}
"""
    return _block(f"""
/* ---- bucketed rank: range-sum helper + k-level CDF walk ----
 * ahe_rank2 returns a doubled rank (2*below + hist[v]); the LUT depends on it. */
{helper}
{rank_body}
""")
