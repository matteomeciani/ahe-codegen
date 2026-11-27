from __future__ import annotations
from ..config import AHEConfig, _uint_bytes
from ..utils import _block


# ============================================================
# fused hot row slab+rank helper
# ============================================================
def emit_fused_rank_helpers(c: AHEConfig) -> str:
    if c.fused_rank == "symmetric_masked":
        return _emit_fused_rank_helpers_masked(c)
    return _emit_fused_rank_helpers_legacy(c)


def _emit_neon_masked(c: AHEConfig, R_: str) -> str:
    # u8 winhist accumulates via vpadalq_u8 (a byte sum overflows u8); u16/u32
    # accumulate in-type (vaddq) then a widening reduce.
    cw, ww = _uint_bytes(c.colhist_t), _uint_bytes(c.winhist_t)
    suf  = {1: "u8", 2: "u16", 4: "u32"}
    wsuf, csuf = suf[ww], suf[cw]
    wlane = {1: "uint8x16_t", 2: "uint16x8_t", 4: "uint32x4_t"}[ww]
    g = 16 // ww   # winhist entries per 128-bit group: 16, 8 or 4
    mask_all = {1: "0xffu", 2: "0xffffu", 4: "0xffffffffu"}[ww]

    if ww == 1:
        acc_t, acc0, reduce = "uint16x8_t", "vdupq_n_u16(0)", "vaddvq_u16(acc)"
        def accum(x): return f"acc = vpadalq_u8(acc, {x});"
    elif ww == 2:
        acc_t, acc0, reduce = "uint16x8_t", "vdupq_n_u16(0)", "vaddlvq_u16(acc)"
        def accum(x): return f"acc = vaddq_u16(acc, {x});"
    else:
        acc_t, acc0, reduce = "uint32x4_t", "vdupq_n_u32(0)", "vaddlvq_u32(acc)"
        def accum(x): return f"acc = vaddq_u32(acc, {x});"

    if cw == ww:
        def loadcol(p): return f"vld1q_{wsuf}({p})"
    else:  # ratio-2 widening on load (u8 -> u16, u16 -> u32)
        def loadcol(p): return f"vmovl_{csuf}(vld1_{csuf}({p}))"

    def hblk(ind):
        return (f"{ind}{wlane} h = vld1q_{wsuf}(dst + k);\n"
                f"{ind}h = vaddq_{wsuf}(h, {loadcol('add + k')});\n"
                f"{ind}h = vsubq_{wsuf}(h, {loadcol('rem + k')});\n"
                f"{ind}vst1q_{wsuf}(dst + k, h);")

    hb = hblk("            ")
    acc_full = accum("h")
    acc_mask = accum(f"vandq_{wsuf}(h, boundary_mask)")  # mask off the lanes past v
    mask_less = ",\n    ".join(
        "{ " + ", ".join(mask_all if l < n else "0u" for l in range(g)) + " }"
        for n in range(g))
    mask_greater = ",\n    ".join(
        "{ " + ", ".join(mask_all if l > n else "0u" for l in range(g)) + " }"
        for n in range(g))

    return f"""static const {c.winhist_t} ahe_mask_less_lanes[{g}][{g}] __attribute__((aligned(16))) = {{
    {mask_less}
}};

static const {c.winhist_t} ahe_mask_greater_lanes[{g}][{g}] __attribute__((aligned(16))) = {{
    {mask_greater}
}};

AHE_INLINE accum_t ahe_slab_addsub_rank2(winhist_t *{R_}dst,
                                         const colhist_t *{R_}add,
                                         const colhist_t *{R_}rem,
                                         pixel_t v, uint64_t area) {{
#if AHE_PROFILE_SKIP_RANK
    ahe_slab_addsub(dst, add, rem);
    (void)area;
    return (accum_t)v;
#endif
#if AHE_PROFILE_SKIP_SLAB
    (void)add; (void)rem;
    return ahe_rank2(dst, v, area);
#else
    int vi = (int)v;
    int aligned_end = AHE_G & ~{g - 1};
    int boundary = vi & ~{g - 1};   // group containing v
    int lane = vi & {g - 1};
    winhist_t equal = (winhist_t)((accum_t)dst[vi] + (accum_t)add[vi] - (accum_t)rem[vi]);
    {acc_t} acc = {acc0};
    if (vi <= (AHE_G - 1) / 2) {{
        {wlane} boundary_mask = vld1q_{wsuf}(ahe_mask_less_lanes[lane]);
        for (int k = 0; k < boundary; k += {g}) {{
{hb}
            {acc_full}
        }}
        {{
            int k = boundary;
{hb}
            {acc_mask}
        }}
        for (int k = boundary + {g}; k < aligned_end; k += {g}) {{
{hb}
        }}
        accum_t less = (accum_t){reduce};
        for (int k = aligned_end; k < AHE_G; k++) {{
            winhist_t h = (winhist_t)((accum_t)dst[k] + (accum_t)add[k] - (accum_t)rem[k]);
            dst[k] = h;
            if (k < vi) less += (accum_t)h;
        }}
        INTOP(2 * AHE_G + 8);
        return 2 * less + (accum_t)equal;
    }} else {{
        {wlane} boundary_mask = vld1q_{wsuf}(ahe_mask_greater_lanes[lane]);
        for (int k = 0; k < boundary; k += {g}) {{
{hb}
        }}
        {{
            int k = boundary;
{hb}
            {acc_mask}
        }}
        for (int k = boundary + {g}; k < aligned_end; k += {g}) {{
{hb}
            {acc_full}
        }}
        accum_t greater = (accum_t){reduce};
        for (int k = aligned_end; k < AHE_G; k++) {{
            winhist_t h = (winhist_t)((accum_t)dst[k] + (accum_t)add[k] - (accum_t)rem[k]);
            dst[k] = h;
            if (k > vi) greater += (accum_t)h;
        }}
        INTOP(2 * AHE_G + 10);
        return 2 * area - 2 * greater - (accum_t)equal;
    }}
#endif
}}
"""


def _emit_fused_rank_helpers_masked(c: AHEConfig) -> str:
    R_ = c.R_()
    scalar = f"""
AHE_INLINE accum_t ahe_slab_addsub_rank2(winhist_t *{R_}dst,
                                         const colhist_t *{R_}add,
                                         const colhist_t *{R_}rem,
                                         pixel_t v, uint64_t area) {{
#if AHE_PROFILE_SKIP_RANK
    ahe_slab_addsub(dst, add, rem);
    (void)area;
    return (accum_t)v;
#endif
#if AHE_PROFILE_SKIP_SLAB
    (void)add; (void)rem;
#else
    for (int k = 0; k < AHE_SLAB_LEN; k++)
        dst[k] += (winhist_t)add[k] - (winhist_t)rem[k];
    INTOP(2 * AHE_SLAB_LEN);
#endif
    return ahe_rank2(dst, v, area);
}}
"""

    if c.winhist_t == "uint8_t":
        lanes = 32
        mask_type = "uint8_t"
        mask_all = "0xffu"
        mask_zero = "0u"
        acc_name = "acc_sad"
        hsum_name = "ahe_hsum_u8sad"
        hsum_body = """
    __m128i lo = _mm256_castsi256_si128(x);
    __m128i hi = _mm256_extracti128_si256(x, 1);
    __m128i s = _mm_add_epi64(lo, hi);
    s = _mm_add_epi64(s, _mm_unpackhi_epi64(s, s));
    return (accum_t)(uint64_t)_mm_cvtsi128_si64(s);"""
        hsum_func = f"""
AHE_INLINE accum_t {hsum_name}(__m256i x) {{
{hsum_body}
}}
"""
        load_add_rem = """
            __m256i a = _mm256_loadu_si256((const __m256i *)(const void *)(add + k));
            __m256i r = _mm256_loadu_si256((const __m256i *)(const void *)(rem + k));"""
        load_h = '            __m256i h = _mm256_loadu_si256((const __m256i *)(const void *)(dst + k));'
        store_h = '            _mm256_storeu_si256((__m256i *)(void *)(dst + k), h);'
        add_h = "h = _mm256_add_epi8(h, a);"
        sub_h = "h = _mm256_sub_epi8(h, r);"
        add_acc = (f"{acc_name} = _mm256_add_epi64({acc_name},"
                   f" _mm256_sad_epu8(h, _mm256_setzero_si256()));")
        add_masked = (f"{acc_name} = _mm256_add_epi64({acc_name},"
                      f" _mm256_sad_epu8(_mm256_and_si256(h, boundary_mask),"
                      f" _mm256_setzero_si256()));")
        acc_init = f"    __m256i {acc_name} = _mm256_setzero_si256();"
    elif c.winhist_t == "uint16_t":
        lanes = 16
        mask_type = "uint16_t"
        mask_all = "0xffffu"
        mask_zero = "0u"
        acc_name = "acc16"
        hsum_name = "ahe_hsum_u16x16"
        max_win = (2 * c.R + 1) ** 2
        if max_win <= (1 << 15) - 1:
            hsum_body = """
    __m256i pair32 = _mm256_madd_epi16(x, _mm256_set1_epi16(1));
    __m128i lo = _mm256_castsi256_si128(pair32);
    __m128i hi = _mm256_extracti128_si256(pair32, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return (accum_t)(uint32_t)_mm_cvtsi128_si32(s);"""
        else:
            hsum_body = """
    __m256i sum32 = _mm256_add_epi32(
        _mm256_cvtepu16_epi32(_mm256_castsi256_si128(x)),
        _mm256_cvtepu16_epi32(_mm256_extracti128_si256(x, 1)));
    __m128i lo = _mm256_castsi256_si128(sum32);
    __m128i hi = _mm256_extracti128_si256(sum32, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return (accum_t)(uint32_t)_mm_cvtsi128_si32(s);"""
        hsum_func = f"""
AHE_INLINE accum_t {hsum_name}(__m256i x) {{
{hsum_body}
}}
"""
        if c.colhist_t == "uint8_t":
            load_add_rem = """
            __m128i a8 = _mm_loadu_si128((const __m128i *)(const void *)(add + k));
            __m128i r8 = _mm_loadu_si128((const __m128i *)(const void *)(rem + k));
            __m256i a = _mm256_cvtepu8_epi16(a8);
            __m256i r = _mm256_cvtepu8_epi16(r8);"""
        else:
            load_add_rem = """
            __m256i a = _mm256_loadu_si256((const __m256i *)(const void *)(add + k));
            __m256i r = _mm256_loadu_si256((const __m256i *)(const void *)(rem + k));"""
        load_h = '            __m256i h = _mm256_loadu_si256((const __m256i *)(const void *)(dst + k));'
        store_h = '            _mm256_storeu_si256((__m256i *)(void *)(dst + k), h);'
        add_h = "h = _mm256_add_epi16(h, a);"
        sub_h = "h = _mm256_sub_epi16(h, r);"
        add_acc = f"{acc_name} = _mm256_add_epi16({acc_name}, h);"
        add_masked = f"{acc_name} = _mm256_add_epi16({acc_name}, _mm256_and_si256(h, boundary_mask));"
        acc_init = f"    __m256i {acc_name} = _mm256_setzero_si256();"
    else:
        lanes = 8
        mask_type = "uint32_t"
        mask_all = "0xffffffffu"
        mask_zero = "0u"
        acc_name = "acc32"
        hsum_name = "ahe_hsum_u32x8"
        hsum_func = f"""
AHE_INLINE accum_t {hsum_name}(__m256i x) {{
    __m128i lo = _mm256_castsi256_si128(x);
    __m128i hi = _mm256_extracti128_si256(x, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return (accum_t)(uint32_t)_mm_cvtsi128_si32(s);
}}
"""
        if c.colhist_t == "uint16_t":
            load_add_rem = """
            __m128i a16 = _mm_loadu_si128((const __m128i *)(const void *)(add + k));
            __m128i r16 = _mm_loadu_si128((const __m128i *)(const void *)(rem + k));
            __m256i a = _mm256_cvtepu16_epi32(a16);
            __m256i r = _mm256_cvtepu16_epi32(r16);"""
        else:
            load_add_rem = """
            __m256i a = _mm256_loadu_si256((const __m256i *)(const void *)(add + k));
            __m256i r = _mm256_loadu_si256((const __m256i *)(const void *)(rem + k));"""
        load_h = '            __m256i h = _mm256_loadu_si256((const __m256i *)(const void *)(dst + k));'
        store_h = '            _mm256_storeu_si256((__m256i *)(void *)(dst + k), h);'
        add_h = "h = _mm256_add_epi32(h, a);"
        sub_h = "h = _mm256_sub_epi32(h, r);"
        add_acc = f"{acc_name} = _mm256_add_epi32({acc_name}, h);"
        add_masked = f"{acc_name} = _mm256_add_epi32({acc_name}, _mm256_and_si256(h, boundary_mask));"
        acc_init = f"    __m256i {acc_name} = _mm256_setzero_si256();"

    mask_less_vals = ",\n    ".join(
        "{ " + ", ".join(mask_all if lane < n else mask_zero for lane in range(lanes)) + " }"
        for n in range(lanes)
    )
    mask_greater_vals = ",\n    ".join(
        "{ " + ", ".join(mask_all if lane > n else mask_zero for lane in range(lanes)) + " }"
        for n in range(lanes)
    )
    mask_tables = f"""static const {mask_type} ahe_mask_less_lanes[{lanes}][{lanes}] __attribute__((aligned(32))) = {{
    {mask_less_vals}
}};

static const {mask_type} ahe_mask_greater_lanes[{lanes}][{lanes}] __attribute__((aligned(32))) = {{
    {mask_greater_vals}
}};
"""

    avx_body = f"""
AHE_INLINE accum_t ahe_slab_addsub_rank2(winhist_t *{R_}dst,
                                         const colhist_t *{R_}add,
                                         const colhist_t *{R_}rem,
                                         pixel_t v, uint64_t area) {{
#if AHE_PROFILE_SKIP_RANK
    ahe_slab_addsub(dst, add, rem);
    (void)area;
    return (accum_t)v;
#endif
#if AHE_PROFILE_SKIP_SLAB
    (void)add; (void)rem;
    return ahe_rank2(dst, v, area);
#else
    int vi = (int)v;
    int aligned_end = AHE_G & ~({lanes} - 1);
    int boundary = vi & ~({lanes} - 1);
    int lane = vi & ({lanes} - 1);
    winhist_t equal = (winhist_t)((accum_t)dst[vi] + (accum_t)add[vi] - (accum_t)rem[vi]);
{acc_init}
    if (vi <= (AHE_G - 1) / 2) {{
        __m256i boundary_mask = _mm256_load_si256(
            (const __m256i *)(const void *)ahe_mask_less_lanes[lane]);
        for (int k = 0; k < boundary; k += {lanes}) {{
{load_h}
{load_add_rem}
            {add_h}
            {sub_h}
{store_h}
            {add_acc}
        }}
        {{
            int k = boundary;
{load_h}
{load_add_rem}
            {add_h}
            {sub_h}
{store_h}
            {add_masked}
        }}
        for (int k = boundary + {lanes}; k < aligned_end; k += {lanes}) {{
{load_h}
{load_add_rem}
            {add_h}
            {sub_h}
{store_h}
        }}
        accum_t less = {hsum_name}({acc_name});
        for (int k = aligned_end; k < AHE_G; k++) {{
            winhist_t h = (winhist_t)((accum_t)dst[k] + (accum_t)add[k] - (accum_t)rem[k]);
            dst[k] = h;
            if (k < vi) less += (accum_t)h;
        }}
        INTOP(2 * AHE_G + 8);
        return 2 * less + (accum_t)equal;
    }} else {{
        __m256i boundary_mask = _mm256_load_si256(
            (const __m256i *)(const void *)ahe_mask_greater_lanes[lane]);
        for (int k = 0; k < boundary; k += {lanes}) {{
{load_h}
{load_add_rem}
            {add_h}
            {sub_h}
{store_h}
        }}
        {{
            int k = boundary;
{load_h}
{load_add_rem}
            {add_h}
            {sub_h}
{store_h}
            {add_masked}
        }}
        for (int k = boundary + {lanes}; k < aligned_end; k += {lanes}) {{
{load_h}
{load_add_rem}
            {add_h}
            {sub_h}
{store_h}
            {add_acc}
        }}
        accum_t greater = {hsum_name}({acc_name});
        for (int k = aligned_end; k < AHE_G; k++) {{
            winhist_t h = (winhist_t)((accum_t)dst[k] + (accum_t)add[k] - (accum_t)rem[k]);
            dst[k] = h;
            if (k > vi) greater += (accum_t)h;
        }}
        INTOP(2 * AHE_G + 10);
        return 2 * area - 2 * greater - (accum_t)equal;
    }}
#endif
}}
"""

    # NEON arm: 16/8/4-wide masked rank for u8/u16/u32 winhist.
    neon_block = _emit_neon_masked(c, R_)
    neon_arm = f"#elif defined(__ARM_NEON)\n{neon_block}\n" if neon_block else ""
    return _block(f"""
/* ---- fused hot slab add/sub + masked rank2 query ----
 * Handles dense scan row-colhist for u16 and u32 window histograms. Vector
 * groups update the histogram and accumulate full rank blocks; a scalar tail
 * covers arbitrary G. The 16/8/4-wide NEON arm is the AArch64 path.
 */
#if defined(__AVX2__)
{mask_tables}
{hsum_func}
{avx_body}
{neon_arm}#else
{scalar}
#endif
""")


def _emit_neon_legacy(c: AHEConfig, R_: str) -> str:
    # left/symmetric idx-compare rank, u16 winhist, G % 16 == 0.
    # 8-wide: vcgtq_u16 builds the lane mask, vaddlvq_u16 reduces.
    if c.fused_rank not in ("left", "symmetric", "none"):
        return ""
    cw = 1 if c.colhist_t == "uint8_t" else 2
    if cw == 2:
        def loadcol(p): return f"vld1q_u16({p})"
    else:
        def loadcol(p): return f"vmovl_u8(vld1_u8({p}))"
    idx_vals = ", ".join(str(i) for i in range(256))
    idx_table = f"""static const uint16_t ahe_idx_u16_256[256] __attribute__((aligned(16))) = {{
    {idx_vals}
}};
"""
    hupd = (f"            uint16x8_t h = vld1q_u16(dst + k);\n"
            f"            h = vaddq_u16(h, {loadcol('add + k')});\n"
            f"            h = vsubq_u16(h, {loadcol('rem + k')});\n"
            f"            vst1q_u16(dst + k, h);")
    head = f"""
AHE_INLINE accum_t ahe_slab_addsub_rank2(winhist_t *{R_}dst,
                                         const colhist_t *{R_}add,
                                         const colhist_t *{R_}rem,
                                         pixel_t v, uint64_t area) {{
#if AHE_PROFILE_SKIP_RANK
    ahe_slab_addsub(dst, add, rem);
    (void)area;
    return (accum_t)v;
#endif
#if AHE_PROFILE_SKIP_SLAB
    (void)add; (void)rem;
    return ahe_rank2(dst, v, area);
#else"""
    if c.fused_rank == "left":
        body = f"""{head}
    (void)area;
    int vi = (int)v;
    winhist_t equal = (winhist_t)((accum_t)dst[vi] + (accum_t)add[vi] - (accum_t)rem[vi]);
    uint16x8_t vv = vdupq_n_u16((uint16_t)vi);
    uint16x8_t acc = vdupq_n_u16(0);
    for (int k = 0; k < AHE_G; k += 8) {{
{hupd}
        uint16x8_t idx = vld1q_u16(ahe_idx_u16_256 + k);
        acc = vaddq_u16(acc, vandq_u16(h, vcgtq_u16(vv, idx)));
    }}
    INTOP(4 * AHE_G + 8);
    return 2 * (accum_t)vaddlvq_u16(acc) + (accum_t)equal;
#endif
}}
"""
    else:  # symmetric (and the unused "none")
        body = f"""{head}
    int vi = (int)v;
    winhist_t equal = (winhist_t)((accum_t)dst[vi] + (accum_t)add[vi] - (accum_t)rem[vi]);
    uint16x8_t vv = vdupq_n_u16((uint16_t)vi);
    uint16x8_t acc = vdupq_n_u16(0);
    if (vi <= (AHE_G - 1) / 2) {{
        for (int k = 0; k < AHE_G; k += 8) {{
{hupd}
            if (k < vi) {{
                uint16x8_t idx = vld1q_u16(ahe_idx_u16_256 + k);
                acc = vaddq_u16(acc, vandq_u16(h, vcgtq_u16(vv, idx)));
            }}
        }}
        INTOP(3 * AHE_G + 8);
        return 2 * (accum_t)vaddlvq_u16(acc) + (accum_t)equal;
    }} else {{
        for (int k = 0; k < AHE_G; k += 8) {{
{hupd}
            if (k + 7 > vi) {{
                uint16x8_t idx = vld1q_u16(ahe_idx_u16_256 + k);
                acc = vaddq_u16(acc, vandq_u16(h, vcgtq_u16(idx, vv)));
            }}
        }}
        INTOP(3 * AHE_G + 10);
        return 2 * area - 2 * (accum_t)vaddlvq_u16(acc) - (accum_t)equal;
    }}
#endif
}}
"""
    return idx_table + body


def _emit_fused_rank_helpers_legacy(c: AHEConfig) -> str:
    R_ = c.R_()
    idx_vals = ", ".join(str(i) for i in range(256))
    mask_less_vals = ",\n    ".join(
        "{ " + ", ".join("0xffffu" if lane < n else "0u" for lane in range(16)) + " }"
        for n in range(16)
    )
    mask_greater_vals = ",\n    ".join(
        "{ " + ", ".join("0xffffu" if lane > n else "0u" for lane in range(16)) + " }"
        for n in range(16)
    )
    if c.colhist_t == "uint8_t":
        load_add_rem = """
        __m128i a8 = _mm_loadu_si128((const __m128i *)(const void *)(add + k));
        __m128i r8 = _mm_loadu_si128((const __m128i *)(const void *)(rem + k));
        __m256i a = _mm256_cvtepu8_epi16(a8);
        __m256i r = _mm256_cvtepu8_epi16(r8);"""
    else:
        load_add_rem = """
        __m256i a = _mm256_load_si256((const __m256i *)(const void *)(add + k));
        __m256i r = _mm256_load_si256((const __m256i *)(const void *)(rem + k));"""
    max_win = (2 * c.R + 1) ** 2
    if max_win <= (1 << 15) - 1:
        hsum_body = """
    __m256i pair32 = _mm256_madd_epi16(x, _mm256_set1_epi16(1));
    __m128i lo = _mm256_castsi256_si128(pair32);
    __m128i hi = _mm256_extracti128_si256(pair32, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return (accum_t)(uint32_t)_mm_cvtsi128_si32(s);"""
    else:
        hsum_body = """
    __m256i sum32 = _mm256_add_epi32(
        _mm256_cvtepu16_epi32(_mm256_castsi256_si128(x)),
        _mm256_cvtepu16_epi32(_mm256_extracti128_si256(x, 1)));
    __m128i lo = _mm256_castsi256_si128(sum32);
    __m128i hi = _mm256_extracti128_si256(sum32, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return (accum_t)(uint32_t)_mm_cvtsi128_si32(s);"""

    scalar = f"""
AHE_INLINE accum_t ahe_slab_addsub_rank2(winhist_t *{R_}dst,
                                         const colhist_t *{R_}add,
                                         const colhist_t *{R_}rem,
                                         pixel_t v, uint64_t area) {{
#if AHE_PROFILE_SKIP_RANK
    ahe_slab_addsub(dst, add, rem);
    (void)area;
    return (accum_t)v;
#endif
#if AHE_PROFILE_SKIP_SLAB
    (void)add; (void)rem;
#else
    for (int k = 0; k < AHE_SLAB_LEN; k++)
        dst[k] += (winhist_t)add[k] - (winhist_t)rem[k];
    INTOP(2 * AHE_SLAB_LEN);
#endif
    return ahe_rank2(dst, v, area);
}}
"""

    if c.fused_rank == "left":
        avx_body = f"""
AHE_INLINE accum_t ahe_slab_addsub_rank2(winhist_t *{R_}dst,
                                         const colhist_t *{R_}add,
                                         const colhist_t *{R_}rem,
                                         pixel_t v, uint64_t area) {{
#if AHE_PROFILE_SKIP_RANK
    ahe_slab_addsub(dst, add, rem);
    (void)area;
    return (accum_t)v;
#endif
#if AHE_PROFILE_SKIP_SLAB
    (void)add; (void)rem;
    return ahe_rank2(dst, v, area);
#else
    (void)area;
    int vi = (int)v;
    winhist_t equal = (winhist_t)((int)dst[vi] + (int)add[vi] - (int)rem[vi]);
    __m256i vv = _mm256_set1_epi16((short)vi);
    __m256i acc16 = _mm256_setzero_si256();
    for (int k = 0; k < 256; k += 16) {{
        __m256i h = _mm256_load_si256((const __m256i *)(const void *)(dst + k));
{load_add_rem}
        h = _mm256_add_epi16(h, a);
        h = _mm256_sub_epi16(h, r);
        _mm256_store_si256((__m256i *)(void *)(dst + k), h);

        __m256i idx = _mm256_load_si256((const __m256i *)(const void *)(ahe_idx_u16_256 + k));
        __m256i mask = _mm256_cmpgt_epi16(vv, idx);
        acc16 = _mm256_add_epi16(acc16, _mm256_and_si256(h, mask));
    }}
    accum_t less = ahe_hsum_u16x16(acc16);
    INTOP(4 * AHE_G + 8);
    return 2 * less + (accum_t)equal;
#endif
}}
"""
    elif c.fused_rank == "symmetric_masked":
        avx_body = f"""
AHE_INLINE accum_t ahe_slab_addsub_rank2(winhist_t *{R_}dst,
                                         const colhist_t *{R_}add,
                                         const colhist_t *{R_}rem,
                                         pixel_t v, uint64_t area) {{
#if AHE_PROFILE_SKIP_RANK
    ahe_slab_addsub(dst, add, rem);
    (void)area;
    return (accum_t)v;
#endif
#if AHE_PROFILE_SKIP_SLAB
    (void)add; (void)rem;
    return ahe_rank2(dst, v, area);
#else
    int vi = (int)v;
    int boundary = vi & ~15;
    int lane = vi & 15;
    winhist_t equal = (winhist_t)((int)dst[vi] + (int)add[vi] - (int)rem[vi]);
    __m256i acc16 = _mm256_setzero_si256();
    if (vi <= (AHE_G - 1) / 2) {{
        __m256i boundary_mask = _mm256_load_si256(
            (const __m256i *)(const void *)ahe_mask_less_u16_16[lane]);
        for (int k = 0; k < AHE_G; k += 16) {{
            __m256i h = _mm256_load_si256((const __m256i *)(const void *)(dst + k));
{load_add_rem}
            h = _mm256_add_epi16(h, a);
            h = _mm256_sub_epi16(h, r);
            _mm256_store_si256((__m256i *)(void *)(dst + k), h);

            if (k < boundary) {{
                acc16 = _mm256_add_epi16(acc16, h);
            }} else if (k == boundary) {{
                acc16 = _mm256_add_epi16(acc16, _mm256_and_si256(h, boundary_mask));
            }}
        }}
        accum_t less = ahe_hsum_u16x16(acc16);
        INTOP(2 * AHE_G + 8);
        return 2 * less + (accum_t)equal;
    }} else {{
        __m256i boundary_mask = _mm256_load_si256(
            (const __m256i *)(const void *)ahe_mask_greater_u16_16[lane]);
        for (int k = 0; k < AHE_G; k += 16) {{
            __m256i h = _mm256_load_si256((const __m256i *)(const void *)(dst + k));
{load_add_rem}
            h = _mm256_add_epi16(h, a);
            h = _mm256_sub_epi16(h, r);
            _mm256_store_si256((__m256i *)(void *)(dst + k), h);

            if (k == boundary) {{
                acc16 = _mm256_add_epi16(acc16, _mm256_and_si256(h, boundary_mask));
            }} else if (k > boundary) {{
                acc16 = _mm256_add_epi16(acc16, h);
            }}
        }}
        accum_t greater = ahe_hsum_u16x16(acc16);
        INTOP(2 * AHE_G + 10);
        return 2 * area - 2 * greater - (accum_t)equal;
    }}
#endif
}}
"""
    else:
        avx_body = f"""
AHE_INLINE accum_t ahe_slab_addsub_rank2(winhist_t *{R_}dst,
                                         const colhist_t *{R_}add,
                                         const colhist_t *{R_}rem,
                                         pixel_t v, uint64_t area) {{
#if AHE_PROFILE_SKIP_RANK
    ahe_slab_addsub(dst, add, rem);
    (void)area;
    return (accum_t)v;
#endif
#if AHE_PROFILE_SKIP_SLAB
    (void)add; (void)rem;
    return ahe_rank2(dst, v, area);
#else
    int vi = (int)v;
    winhist_t equal = (winhist_t)((int)dst[vi] + (int)add[vi] - (int)rem[vi]);
    __m256i vv = _mm256_set1_epi16((short)vi);
    __m256i acc16 = _mm256_setzero_si256();
    if (vi <= (AHE_G - 1) / 2) {{
        for (int k = 0; k < 256; k += 16) {{
            __m256i h = _mm256_load_si256((const __m256i *)(const void *)(dst + k));
{load_add_rem}
            h = _mm256_add_epi16(h, a);
            h = _mm256_sub_epi16(h, r);
            _mm256_store_si256((__m256i *)(void *)(dst + k), h);

            if (k < vi) {{
                __m256i idx = _mm256_load_si256((const __m256i *)(const void *)(ahe_idx_u16_256 + k));
                __m256i mask = _mm256_cmpgt_epi16(vv, idx);
                acc16 = _mm256_add_epi16(acc16, _mm256_and_si256(h, mask));
            }}
        }}
        accum_t less = ahe_hsum_u16x16(acc16);
        INTOP(3 * AHE_G + 8);
        return 2 * less + (accum_t)equal;
    }} else {{
        for (int k = 0; k < 256; k += 16) {{
            __m256i h = _mm256_load_si256((const __m256i *)(const void *)(dst + k));
{load_add_rem}
            h = _mm256_add_epi16(h, a);
            h = _mm256_sub_epi16(h, r);
            _mm256_store_si256((__m256i *)(void *)(dst + k), h);

            if (k + 15 > vi) {{
                __m256i idx = _mm256_load_si256((const __m256i *)(const void *)(ahe_idx_u16_256 + k));
                __m256i mask = _mm256_cmpgt_epi16(idx, vv);
                acc16 = _mm256_add_epi16(acc16, _mm256_and_si256(h, mask));
            }}
        }}
        accum_t greater = ahe_hsum_u16x16(acc16);
        INTOP(3 * AHE_G + 10);
        return 2 * area - 2 * greater - (accum_t)equal;
    }}
#endif
}}
"""

    idx_table = ""
    if c.fused_rank != "symmetric_masked":
        idx_table = f"""static const uint16_t ahe_idx_u16_256[256] __attribute__((aligned(32))) = {{
    {idx_vals}
}};
"""
    mask_tables = ""
    if c.fused_rank == "symmetric_masked":
        mask_tables = f"""static const uint16_t ahe_mask_less_u16_16[16][16] __attribute__((aligned(32))) = {{
    {mask_less_vals}
}};

static const uint16_t ahe_mask_greater_u16_16[16][16] __attribute__((aligned(32))) = {{
    {mask_greater_vals}
}};
"""

    neon_legacy = _emit_neon_legacy(c, R_)
    neon_arm = f"#elif defined(__ARM_NEON)\n{neon_legacy}\n" if neon_legacy else ""
    return _block(f"""
/* ---- fused hot slab add/sub + rank2 query (u16, G multiple of 16) ----
 * Used only in the row-zigzag full-interior addsub phase. Border pixels
 * and non-addsub phases keep the normal rank path. The 8-wide NEON arm is
 * the AArch64 path.
 */
#if defined(__AVX2__)
{idx_table}{mask_tables}

AHE_INLINE accum_t ahe_hsum_u16x16(__m256i x) {{
{hsum_body}
}}

{avx_body}
{neon_arm}#else
{scalar}
#endif
""")
