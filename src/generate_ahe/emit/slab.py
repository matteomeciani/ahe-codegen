from __future__ import annotations
from ..config import AHEConfig, _uint_bytes
from ..utils import _block


# ============================================================
# AVX2 slab add/sub primitives (with scalar tail; no G%lanes restriction)
# ============================================================
# For each (colhist_t, winhist_t) pair we emit:
#   ahe_slab_add(dst, src)         dst += src     over AHE_SLAB_LEN entries
#   ahe_slab_sub(dst, src)         dst -= src
#   ahe_slab_addsub(dst, add, rem) dst += add - rem
#
# AHE_SLAB_LEN = G   (scan) or G + NUM_BUCKETS (bucketed). The AVX loop
# processes whole vector groups; a scalar tail handles the remainder so we
# don't need AHE_SLAB_LEN to be a multiple of the vector group size.
#
# Vector group sizes:
#   (u16, u16) : 16 entries per group (one __m256i of 16x u16)
#   (u16, u32) : 16 entries per group (two __m256i of 8x u32)
#   (u16, u64) : 16 entries per group (four __m256i of 4x u64)
#   (u32, u32) : 8  entries per group (one __m256i of 8x u32)
#   (u32, u64) : 8  entries per group (two __m256i of 4x u64)

def emit_slab_primitives(c: AHEConfig) -> str:
    R_ = c.R_()
    if c.cdf_strategy == "bucketed":
        slab_len_expr = "AHE_SLAB_LEN_TOTAL"
    else:
        slab_len_expr = "AHE_G"

    pair = (c.colhist_t, c.winhist_t)
    if pair == ("uint8_t", "uint8_t"):
        avx2 = _emit_avx_u8_u8(R_)
    elif pair == ("uint8_t", "uint16_t"):
        avx2 = _emit_avx_u8_u16(R_)
    elif pair == ("uint16_t", "uint16_t"):
        avx2 = _emit_avx_u16_u16(R_)
    elif pair == ("uint16_t", "uint32_t"):
        avx2 = _emit_avx_u16_u32(R_)
    elif pair == ("uint16_t", "uint64_t"):
        avx2 = _emit_avx_u16_u64(R_)
    elif pair == ("uint32_t", "uint32_t"):
        avx2 = _emit_avx_u32_u32(R_)
    elif pair == ("uint32_t", "uint64_t"):
        avx2 = _emit_avx_u32_u64(R_)
    else:
        avx2 = ""

    # NEON path: same pairs as the AVX2 fast path, widening narrow colhist.
    if avx2:
        neon = _emit_neon_slab(_uint_bytes(c.colhist_t), _uint_bytes(c.winhist_t), R_)
    else:
        neon = ""

    scalar = _emit_slab_scalar(R_)
    if avx2:
        neon_arm = f"#elif defined(__ARM_NEON)\n{neon}\n" if neon else ""
        return _block(f"""
/* ---- slab add/sub: dst += src, dst -= src, dst += add - rem ----
 * Operates on AHE_SLAB_LEN entries (G for scan, G+NUM_BUCKETS for bucketed).
 * AVX2 path processes vector groups; a scalar tail handles the remainder
 * so AHE_SLAB_LEN need not be a multiple of the group size. The 16-wide
 * NEON arm is the AArch64 path; scalar otherwise.
 */
#define AHE_SLAB_LEN {slab_len_expr}

#if defined(__AVX2__)
{avx2}
{neon_arm}#else
{scalar}
#endif
""")
    return _block(f"""
/* ---- slab add/sub (scalar only - type pair not in AVX2 fast path) ---- */
#define AHE_SLAB_LEN {slab_len_expr}
{scalar}
""")


def _emit_slab_scalar(R_: str) -> str:
    return _block(f"""
AHE_INLINE void ahe_slab_add(winhist_t *{R_}dst, const colhist_t *{R_}src) {{
#if AHE_PROFILE_SKIP_SLAB
    (void)dst; (void)src; return;
#endif
    for (int k = 0; k < AHE_SLAB_LEN; k++) dst[k] += (winhist_t)src[k];
    INTOP(AHE_SLAB_LEN);
}}
AHE_INLINE void ahe_slab_sub(winhist_t *{R_}dst, const colhist_t *{R_}src) {{
#if AHE_PROFILE_SKIP_SLAB
    (void)dst; (void)src; return;
#endif
    for (int k = 0; k < AHE_SLAB_LEN; k++) dst[k] -= (winhist_t)src[k];
    INTOP(AHE_SLAB_LEN);
}}
AHE_INLINE void ahe_slab_addsub(winhist_t *{R_}dst,
                                const colhist_t *{R_}add,
                                const colhist_t *{R_}rem) {{
#if AHE_PROFILE_SKIP_SLAB
    (void)dst; (void)add; (void)rem; return;
#endif
    for (int k = 0; k < AHE_SLAB_LEN; k++)
        dst[k] += (winhist_t)add[k] - (winhist_t)rem[k];
    INTOP(2 * AHE_SLAB_LEN);
}}
""")


def _emit_avx_u8_u8(R_: str) -> str:
    # group = 32; u8 ok: max_intermediate 132 <= 255 for R<=7
    return _block(f"""
AHE_INLINE void ahe_slab_add(winhist_t *{R_}dst, const colhist_t *{R_}src) {{
#if AHE_PROFILE_SKIP_SLAB
    (void)dst; (void)src; return;
#endif
    int k = 0;
    int aligned_end = AHE_SLAB_LEN & ~31;
    for (; k < aligned_end; k += 32) {{
        __m256i s = _mm256_loadu_si256((const __m256i *)(const void *)(src + k));
        __m256i d = _mm256_loadu_si256((const __m256i *)(const void *)(dst + k));
        _mm256_storeu_si256((__m256i *)(void *)(dst + k), _mm256_add_epi8(d, s));
    }}
    for (; k < AHE_SLAB_LEN; k++) dst[k] += (winhist_t)src[k];
    INTOP(AHE_SLAB_LEN);
}}
AHE_INLINE void ahe_slab_sub(winhist_t *{R_}dst, const colhist_t *{R_}src) {{
#if AHE_PROFILE_SKIP_SLAB
    (void)dst; (void)src; return;
#endif
    int k = 0;
    int aligned_end = AHE_SLAB_LEN & ~31;
    for (; k < aligned_end; k += 32) {{
        __m256i s = _mm256_loadu_si256((const __m256i *)(const void *)(src + k));
        __m256i d = _mm256_loadu_si256((const __m256i *)(const void *)(dst + k));
        _mm256_storeu_si256((__m256i *)(void *)(dst + k), _mm256_sub_epi8(d, s));
    }}
    for (; k < AHE_SLAB_LEN; k++) dst[k] -= (winhist_t)src[k];
    INTOP(AHE_SLAB_LEN);
}}
AHE_INLINE void ahe_slab_addsub(winhist_t *{R_}dst,
                                const colhist_t *{R_}add,
                                const colhist_t *{R_}rem) {{
#if AHE_PROFILE_SKIP_SLAB
    (void)dst; (void)add; (void)rem; return;
#endif
    int k = 0;
    int aligned_end = AHE_SLAB_LEN & ~31;
    for (; k < aligned_end; k += 32) {{
        __m256i a = _mm256_loadu_si256((const __m256i *)(const void *)(add + k));
        __m256i r = _mm256_loadu_si256((const __m256i *)(const void *)(rem + k));
        __m256i d = _mm256_loadu_si256((const __m256i *)(const void *)(dst + k));
        d = _mm256_add_epi8(d, a);
        d = _mm256_sub_epi8(d, r);
        _mm256_storeu_si256((__m256i *)(void *)(dst + k), d);
    }}
    for (; k < AHE_SLAB_LEN; k++)
        dst[k] = (winhist_t)((int)dst[k] + (int)add[k] - (int)rem[k]);
    INTOP(2 * AHE_SLAB_LEN);
}}
""")


# NEON 128-bit lanes by element bytes: (vector type, intrinsic suffix, count)
_NEON_LANE = {
    1: ("uint8x16_t", "u8", 16),
    2: ("uint16x8_t", "u16", 8),
    4: ("uint32x4_t", "u32", 4),
    8: ("uint64x2_t", "u64", 2),
}


def _neon_widen_lines(src_var: str, cw: int, ww: int, tag: str):
    # Widen a cw-byte colhist vector to a list of ww-byte winhist vectors
    # (ascending order); same-width returns it unchanged.
    if cw == ww:
        return [], [src_var]
    lines, cur, w, n = [], [src_var], cw, 0
    while w < ww:
        _, suf, _ = _NEON_LANE[w]
        wide_t = _NEON_LANE[w * 2][0]
        nxt = []
        for v in cur:
            lo, hi = f"{tag}{n}lo", f"{tag}{n}hi"
            n += 1
            lines.append(f"{wide_t} {lo} = vmovl_{suf}(vget_low_{suf}({v}));")
            lines.append(f"{wide_t} {hi} = vmovl_{suf}(vget_high_{suf}({v}));")
            nxt += [lo, hi]
        cur, w = nxt, w * 2
    return lines, cur


def _emit_neon_slab(cw: int, ww: int, R_: str) -> str:
    # 128-bit groups; colhist loaded narrow, widened to winhist width; scalar tail.
    cw_lane, csuf, ce = _NEON_LANE[cw]
    ww_lane, wsuf, wl = _NEON_LANE[ww]
    wv = ce // wl  # winhist vectors produced per colhist group

    def loop(kind: str) -> str:
        out = ["    int k = 0;",
               f"    int aligned_end = AHE_SLAB_LEN & ~{ce - 1};",
               f"    for (; k < aligned_end; k += {ce}) {{"]
        if kind == "addsub":
            out.append(f"        {cw_lane} a = vld1q_{csuf}(add + k);")
            out.append(f"        {cw_lane} r = vld1q_{csuf}(rem + k);")
            ad, av = _neon_widen_lines("a", cw, ww, "a")
            rd, rv = _neon_widen_lines("r", cw, ww, "r")
            out += ["        " + ln for ln in ad + rd]
            for j in range(wv):
                off = "" if j == 0 else f" + {j * wl}"
                out.append(f"        {ww_lane} d{j} = vld1q_{wsuf}(dst + k{off});")
                out.append(f"        d{j} = vaddq_{wsuf}(d{j}, {av[j]});")
                out.append(f"        d{j} = vsubq_{wsuf}(d{j}, {rv[j]});")
                out.append(f"        vst1q_{wsuf}(dst + k{off}, d{j});")
        else:
            vop = "vaddq" if kind == "add" else "vsubq"
            out.append(f"        {cw_lane} s = vld1q_{csuf}(src + k);")
            sd, sv = _neon_widen_lines("s", cw, ww, "s")
            out += ["        " + ln for ln in sd]
            for j in range(wv):
                off = "" if j == 0 else f" + {j * wl}"
                out.append(f"        {ww_lane} d{j} = vld1q_{wsuf}(dst + k{off});")
                out.append(f"        vst1q_{wsuf}(dst + k{off}, {vop}_{wsuf}(d{j}, {sv[j]}));")
        out.append("    }")
        return "\n".join(out)

    return _block(f"""
AHE_INLINE void ahe_slab_add(winhist_t *{R_}dst, const colhist_t *{R_}src) {{
#if AHE_PROFILE_SKIP_SLAB
    (void)dst; (void)src; return;
#endif
{loop("add")}
    for (; k < AHE_SLAB_LEN; k++) dst[k] += (winhist_t)src[k];
    INTOP(AHE_SLAB_LEN);
}}
AHE_INLINE void ahe_slab_sub(winhist_t *{R_}dst, const colhist_t *{R_}src) {{
#if AHE_PROFILE_SKIP_SLAB
    (void)dst; (void)src; return;
#endif
{loop("sub")}
    for (; k < AHE_SLAB_LEN; k++) dst[k] -= (winhist_t)src[k];
    INTOP(AHE_SLAB_LEN);
}}
AHE_INLINE void ahe_slab_addsub(winhist_t *{R_}dst,
                                const colhist_t *{R_}add,
                                const colhist_t *{R_}rem) {{
#if AHE_PROFILE_SKIP_SLAB
    (void)dst; (void)add; (void)rem; return;
#endif
{loop("addsub")}
    for (; k < AHE_SLAB_LEN; k++)
        dst[k] = (winhist_t)((accum_t)dst[k] + (accum_t)add[k] - (accum_t)rem[k]);
    INTOP(2 * AHE_SLAB_LEN);
}}
""")


def _emit_avx_u8_u16(R_: str) -> str:
    # Group = 16 entries: load 16 u8 counts, widen to 16 u16 lanes.
    return _block(f"""
AHE_INLINE void ahe_slab_add(winhist_t *{R_}dst, const colhist_t *{R_}src) {{
#if AHE_PROFILE_SKIP_SLAB
    (void)dst; (void)src; return;
#endif
    int k = 0;
    int aligned_end = AHE_SLAB_LEN & ~15;
    for (; k < aligned_end; k += 16) {{
        __m128i s8 = _mm_loadu_si128((const __m128i *)(const void *)(src + k));
        __m256i s = _mm256_cvtepu8_epi16(s8);
        __m256i d = _mm256_loadu_si256((const __m256i *)(const void *)(dst + k));
        _mm256_storeu_si256((__m256i *)(void *)(dst + k), _mm256_add_epi16(d, s));
    }}
    for (; k < AHE_SLAB_LEN; k++) dst[k] += (winhist_t)src[k];
    INTOP(AHE_SLAB_LEN);
}}
AHE_INLINE void ahe_slab_sub(winhist_t *{R_}dst, const colhist_t *{R_}src) {{
#if AHE_PROFILE_SKIP_SLAB
    (void)dst; (void)src; return;
#endif
    int k = 0;
    int aligned_end = AHE_SLAB_LEN & ~15;
    for (; k < aligned_end; k += 16) {{
        __m128i s8 = _mm_loadu_si128((const __m128i *)(const void *)(src + k));
        __m256i s = _mm256_cvtepu8_epi16(s8);
        __m256i d = _mm256_loadu_si256((const __m256i *)(const void *)(dst + k));
        _mm256_storeu_si256((__m256i *)(void *)(dst + k), _mm256_sub_epi16(d, s));
    }}
    for (; k < AHE_SLAB_LEN; k++) dst[k] -= (winhist_t)src[k];
    INTOP(AHE_SLAB_LEN);
}}
AHE_INLINE void ahe_slab_addsub(winhist_t *{R_}dst,
                                const colhist_t *{R_}add,
                                const colhist_t *{R_}rem) {{
#if AHE_PROFILE_SKIP_SLAB
    (void)dst; (void)add; (void)rem; return;
#endif
    int k = 0;
    int aligned_end = AHE_SLAB_LEN & ~15;
    for (; k < aligned_end; k += 16) {{
        __m128i a8 = _mm_loadu_si128((const __m128i *)(const void *)(add + k));
        __m128i r8 = _mm_loadu_si128((const __m128i *)(const void *)(rem + k));
        __m256i a = _mm256_cvtepu8_epi16(a8);
        __m256i r = _mm256_cvtepu8_epi16(r8);
        __m256i d = _mm256_loadu_si256((const __m256i *)(const void *)(dst + k));
        d = _mm256_add_epi16(d, a);
        d = _mm256_sub_epi16(d, r);
        _mm256_storeu_si256((__m256i *)(void *)(dst + k), d);
    }}
    for (; k < AHE_SLAB_LEN; k++)
        dst[k] += (winhist_t)add[k] - (winhist_t)rem[k];
    INTOP(2 * AHE_SLAB_LEN);
}}
""")


def _emit_avx_u16_u16(R_: str) -> str:
    # Group = 16 entries
    return _block(f"""
AHE_INLINE void ahe_slab_add(winhist_t *{R_}dst, const colhist_t *{R_}src) {{
#if AHE_PROFILE_SKIP_SLAB
    (void)dst; (void)src; return;
#endif
    int k = 0;
    int aligned_end = AHE_SLAB_LEN & ~15;  /* multiple of 16 */
    for (; k < aligned_end; k += 16) {{
        __m256i s = _mm256_loadu_si256((const __m256i *)(const void *)(src + k));
        __m256i d = _mm256_loadu_si256((const __m256i *)(const void *)(dst + k));
        _mm256_storeu_si256((__m256i *)(void *)(dst + k), _mm256_add_epi16(d, s));
    }}
    for (; k < AHE_SLAB_LEN; k++) dst[k] += (winhist_t)src[k];
    INTOP(AHE_SLAB_LEN);
}}
AHE_INLINE void ahe_slab_sub(winhist_t *{R_}dst, const colhist_t *{R_}src) {{
#if AHE_PROFILE_SKIP_SLAB
    (void)dst; (void)src; return;
#endif
    int k = 0;
    int aligned_end = AHE_SLAB_LEN & ~15;
    for (; k < aligned_end; k += 16) {{
        __m256i s = _mm256_loadu_si256((const __m256i *)(const void *)(src + k));
        __m256i d = _mm256_loadu_si256((const __m256i *)(const void *)(dst + k));
        _mm256_storeu_si256((__m256i *)(void *)(dst + k), _mm256_sub_epi16(d, s));
    }}
    for (; k < AHE_SLAB_LEN; k++) dst[k] -= (winhist_t)src[k];
    INTOP(AHE_SLAB_LEN);
}}
AHE_INLINE void ahe_slab_addsub(winhist_t *{R_}dst,
                                const colhist_t *{R_}add,
                                const colhist_t *{R_}rem) {{
#if AHE_PROFILE_SKIP_SLAB
    (void)dst; (void)add; (void)rem; return;
#endif
    int k = 0;
    int aligned_end = AHE_SLAB_LEN & ~15;
    for (; k < aligned_end; k += 16) {{
        __m256i a = _mm256_loadu_si256((const __m256i *)(const void *)(add + k));
        __m256i r = _mm256_loadu_si256((const __m256i *)(const void *)(rem + k));
        __m256i d = _mm256_loadu_si256((const __m256i *)(const void *)(dst + k));
        d = _mm256_add_epi16(d, a);
        d = _mm256_sub_epi16(d, r);
        _mm256_storeu_si256((__m256i *)(void *)(dst + k), d);
    }}
    for (; k < AHE_SLAB_LEN; k++)
        dst[k] += (winhist_t)add[k] - (winhist_t)rem[k];
    INTOP(2 * AHE_SLAB_LEN);
}}
""")


def _emit_avx_u16_u32(R_: str) -> str:
    # Group = 16 entries
    return _block(f"""
AHE_INLINE void ahe_slab_add(winhist_t *{R_}dst, const colhist_t *{R_}src) {{
#if AHE_PROFILE_SKIP_SLAB
    (void)dst; (void)src; return;
#endif
    int k = 0;
    int aligned_end = AHE_SLAB_LEN & ~15;  /* multiple of 16 */
    for (; k < aligned_end; k += 16) {{
        __m256i s16 = _mm256_loadu_si256((const __m256i *)(src + k));
        __m256i lo  = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(s16));
        __m256i hi  = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(s16, 1));
        __m256i d0  = _mm256_loadu_si256((const __m256i *)(dst + k));
        __m256i d1  = _mm256_loadu_si256((const __m256i *)(dst + k + 8));
        _mm256_storeu_si256((__m256i *)(dst + k),     _mm256_add_epi32(d0, lo));
        _mm256_storeu_si256((__m256i *)(dst + k + 8), _mm256_add_epi32(d1, hi));
    }}
    for (; k < AHE_SLAB_LEN; k++) dst[k] += (winhist_t)src[k];
    INTOP(AHE_SLAB_LEN);
}}
AHE_INLINE void ahe_slab_sub(winhist_t *{R_}dst, const colhist_t *{R_}src) {{
#if AHE_PROFILE_SKIP_SLAB
    (void)dst; (void)src; return;
#endif
    int k = 0;
    int aligned_end = AHE_SLAB_LEN & ~15;
    for (; k < aligned_end; k += 16) {{
        __m256i s16 = _mm256_loadu_si256((const __m256i *)(src + k));
        __m256i lo  = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(s16));
        __m256i hi  = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(s16, 1));
        __m256i d0  = _mm256_loadu_si256((const __m256i *)(dst + k));
        __m256i d1  = _mm256_loadu_si256((const __m256i *)(dst + k + 8));
        _mm256_storeu_si256((__m256i *)(dst + k),     _mm256_sub_epi32(d0, lo));
        _mm256_storeu_si256((__m256i *)(dst + k + 8), _mm256_sub_epi32(d1, hi));
    }}
    for (; k < AHE_SLAB_LEN; k++) dst[k] -= (winhist_t)src[k];
    INTOP(AHE_SLAB_LEN);
}}
AHE_INLINE void ahe_slab_addsub(winhist_t *{R_}dst,
                                const colhist_t *{R_}add,
                                const colhist_t *{R_}rem) {{
#if AHE_PROFILE_SKIP_SLAB
    (void)dst; (void)add; (void)rem; return;
#endif
    int k = 0;
    int aligned_end = AHE_SLAB_LEN & ~15;
    for (; k < aligned_end; k += 16) {{
        __m256i a16 = _mm256_loadu_si256((const __m256i *)(add + k));
        __m256i r16 = _mm256_loadu_si256((const __m256i *)(rem + k));
        __m256i alo = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(a16));
        __m256i ahi = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(a16, 1));
        __m256i rlo = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(r16));
        __m256i rhi = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(r16, 1));
        __m256i d0  = _mm256_loadu_si256((const __m256i *)(dst + k));
        __m256i d1  = _mm256_loadu_si256((const __m256i *)(dst + k + 8));
        d0 = _mm256_add_epi32(d0, alo);
        d0 = _mm256_sub_epi32(d0, rlo);
        d1 = _mm256_add_epi32(d1, ahi);
        d1 = _mm256_sub_epi32(d1, rhi);
        _mm256_storeu_si256((__m256i *)(dst + k),     d0);
        _mm256_storeu_si256((__m256i *)(dst + k + 8), d1);
    }}
    for (; k < AHE_SLAB_LEN; k++)
        dst[k] += (winhist_t)add[k] - (winhist_t)rem[k];
    INTOP(2 * AHE_SLAB_LEN);
}}
""")


def _emit_avx_u16_u64(R_: str) -> str:
    return _block(f"""
AHE_INLINE void ahe_slab_add(winhist_t *{R_}dst, const colhist_t *{R_}src) {{
#if AHE_PROFILE_SKIP_SLAB
    (void)dst; (void)src; return;
#endif
    int k = 0;
    int aligned_end = AHE_SLAB_LEN & ~15;
    for (; k < aligned_end; k += 16) {{
        __m256i s16 = _mm256_loadu_si256((const __m256i *)(src + k));
        __m256i lo32 = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(s16));
        __m256i hi32 = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(s16, 1));
        __m256i lo64a = _mm256_cvtepu32_epi64(_mm256_castsi256_si128(lo32));
        __m256i lo64b = _mm256_cvtepu32_epi64(_mm256_extracti128_si256(lo32, 1));
        __m256i hi64a = _mm256_cvtepu32_epi64(_mm256_castsi256_si128(hi32));
        __m256i hi64b = _mm256_cvtepu32_epi64(_mm256_extracti128_si256(hi32, 1));
        __m256i d0 = _mm256_loadu_si256((const __m256i *)(dst + k));
        __m256i d1 = _mm256_loadu_si256((const __m256i *)(dst + k + 4));
        __m256i d2 = _mm256_loadu_si256((const __m256i *)(dst + k + 8));
        __m256i d3 = _mm256_loadu_si256((const __m256i *)(dst + k + 12));
        _mm256_storeu_si256((__m256i *)(dst + k),      _mm256_add_epi64(d0, lo64a));
        _mm256_storeu_si256((__m256i *)(dst + k + 4),  _mm256_add_epi64(d1, lo64b));
        _mm256_storeu_si256((__m256i *)(dst + k + 8),  _mm256_add_epi64(d2, hi64a));
        _mm256_storeu_si256((__m256i *)(dst + k + 12), _mm256_add_epi64(d3, hi64b));
    }}
    for (; k < AHE_SLAB_LEN; k++) dst[k] += (winhist_t)src[k];
    INTOP(AHE_SLAB_LEN);
}}
AHE_INLINE void ahe_slab_sub(winhist_t *{R_}dst, const colhist_t *{R_}src) {{
#if AHE_PROFILE_SKIP_SLAB
    (void)dst; (void)src; return;
#endif
    int k = 0;
    int aligned_end = AHE_SLAB_LEN & ~15;
    for (; k < aligned_end; k += 16) {{
        __m256i s16 = _mm256_loadu_si256((const __m256i *)(src + k));
        __m256i lo32 = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(s16));
        __m256i hi32 = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(s16, 1));
        __m256i lo64a = _mm256_cvtepu32_epi64(_mm256_castsi256_si128(lo32));
        __m256i lo64b = _mm256_cvtepu32_epi64(_mm256_extracti128_si256(lo32, 1));
        __m256i hi64a = _mm256_cvtepu32_epi64(_mm256_castsi256_si128(hi32));
        __m256i hi64b = _mm256_cvtepu32_epi64(_mm256_extracti128_si256(hi32, 1));
        __m256i d0 = _mm256_loadu_si256((const __m256i *)(dst + k));
        __m256i d1 = _mm256_loadu_si256((const __m256i *)(dst + k + 4));
        __m256i d2 = _mm256_loadu_si256((const __m256i *)(dst + k + 8));
        __m256i d3 = _mm256_loadu_si256((const __m256i *)(dst + k + 12));
        _mm256_storeu_si256((__m256i *)(dst + k),      _mm256_sub_epi64(d0, lo64a));
        _mm256_storeu_si256((__m256i *)(dst + k + 4),  _mm256_sub_epi64(d1, lo64b));
        _mm256_storeu_si256((__m256i *)(dst + k + 8),  _mm256_sub_epi64(d2, hi64a));
        _mm256_storeu_si256((__m256i *)(dst + k + 12), _mm256_sub_epi64(d3, hi64b));
    }}
    for (; k < AHE_SLAB_LEN; k++) dst[k] -= (winhist_t)src[k];
    INTOP(AHE_SLAB_LEN);
}}
AHE_INLINE void ahe_slab_addsub(winhist_t *{R_}dst,
                                const colhist_t *{R_}add,
                                const colhist_t *{R_}rem) {{
#if AHE_PROFILE_SKIP_SLAB
    (void)dst; (void)add; (void)rem; return;
#endif
    ahe_slab_add(dst, add);
    ahe_slab_sub(dst, rem);
}}
""")


def _emit_avx_u32_u32(R_: str) -> str:
    return _block(f"""
AHE_INLINE void ahe_slab_add(winhist_t *{R_}dst, const colhist_t *{R_}src) {{
#if AHE_PROFILE_SKIP_SLAB
    (void)dst; (void)src; return;
#endif
    int k = 0;
    int aligned_end = AHE_SLAB_LEN & ~7;
    for (; k < aligned_end; k += 8) {{
        __m256i s = _mm256_loadu_si256((const __m256i *)(src + k));
        __m256i d = _mm256_loadu_si256((const __m256i *)(dst + k));
        _mm256_storeu_si256((__m256i *)(dst + k), _mm256_add_epi32(d, s));
    }}
    for (; k < AHE_SLAB_LEN; k++) dst[k] += (winhist_t)src[k];
    INTOP(AHE_SLAB_LEN);
}}
AHE_INLINE void ahe_slab_sub(winhist_t *{R_}dst, const colhist_t *{R_}src) {{
#if AHE_PROFILE_SKIP_SLAB
    (void)dst; (void)src; return;
#endif
    int k = 0;
    int aligned_end = AHE_SLAB_LEN & ~7;
    for (; k < aligned_end; k += 8) {{
        __m256i s = _mm256_loadu_si256((const __m256i *)(src + k));
        __m256i d = _mm256_loadu_si256((const __m256i *)(dst + k));
        _mm256_storeu_si256((__m256i *)(dst + k), _mm256_sub_epi32(d, s));
    }}
    for (; k < AHE_SLAB_LEN; k++) dst[k] -= (winhist_t)src[k];
    INTOP(AHE_SLAB_LEN);
}}
AHE_INLINE void ahe_slab_addsub(winhist_t *{R_}dst,
                                const colhist_t *{R_}add,
                                const colhist_t *{R_}rem) {{
#if AHE_PROFILE_SKIP_SLAB
    (void)dst; (void)add; (void)rem; return;
#endif
    int k = 0;
    int aligned_end = AHE_SLAB_LEN & ~7;
    for (; k < aligned_end; k += 8) {{
        __m256i a = _mm256_loadu_si256((const __m256i *)(add + k));
        __m256i r = _mm256_loadu_si256((const __m256i *)(rem + k));
        __m256i d = _mm256_loadu_si256((const __m256i *)(dst + k));
        d = _mm256_add_epi32(d, a);
        d = _mm256_sub_epi32(d, r);
        _mm256_storeu_si256((__m256i *)(dst + k), d);
    }}
    for (; k < AHE_SLAB_LEN; k++)
        dst[k] += (winhist_t)add[k] - (winhist_t)rem[k];
    INTOP(2 * AHE_SLAB_LEN);
}}
""")

def _emit_avx_u32_u64(R_: str) -> str:
    return _block(f"""
AHE_INLINE void ahe_slab_add(winhist_t *{R_}dst, const colhist_t *{R_}src) {{
#if AHE_PROFILE_SKIP_SLAB
    (void)dst; (void)src; return;
#endif
    int k = 0;
    int aligned_end = AHE_SLAB_LEN & ~7;
    for (; k < aligned_end; k += 8) {{
        __m256i s32 = _mm256_loadu_si256((const __m256i *)(src + k));
        __m256i lo = _mm256_cvtepu32_epi64(_mm256_castsi256_si128(s32));
        __m256i hi = _mm256_cvtepu32_epi64(_mm256_extracti128_si256(s32, 1));
        __m256i d0 = _mm256_loadu_si256((const __m256i *)(dst + k));
        __m256i d1 = _mm256_loadu_si256((const __m256i *)(dst + k + 4));
        _mm256_storeu_si256((__m256i *)(dst + k),     _mm256_add_epi64(d0, lo));
        _mm256_storeu_si256((__m256i *)(dst + k + 4), _mm256_add_epi64(d1, hi));
    }}
    for (; k < AHE_SLAB_LEN; k++) dst[k] += (winhist_t)src[k];
    INTOP(AHE_SLAB_LEN);
}}
AHE_INLINE void ahe_slab_sub(winhist_t *{R_}dst, const colhist_t *{R_}src) {{
#if AHE_PROFILE_SKIP_SLAB
    (void)dst; (void)src; return;
#endif
    int k = 0;
    int aligned_end = AHE_SLAB_LEN & ~7;
    for (; k < aligned_end; k += 8) {{
        __m256i s32 = _mm256_loadu_si256((const __m256i *)(src + k));
        __m256i lo = _mm256_cvtepu32_epi64(_mm256_castsi256_si128(s32));
        __m256i hi = _mm256_cvtepu32_epi64(_mm256_extracti128_si256(s32, 1));
        __m256i d0 = _mm256_loadu_si256((const __m256i *)(dst + k));
        __m256i d1 = _mm256_loadu_si256((const __m256i *)(dst + k + 4));
        _mm256_storeu_si256((__m256i *)(dst + k),     _mm256_sub_epi64(d0, lo));
        _mm256_storeu_si256((__m256i *)(dst + k + 4), _mm256_sub_epi64(d1, hi));
    }}
    for (; k < AHE_SLAB_LEN; k++) dst[k] -= (winhist_t)src[k];
    INTOP(AHE_SLAB_LEN);
}}
AHE_INLINE void ahe_slab_addsub(winhist_t *{R_}dst,
                                const colhist_t *{R_}add,
                                const colhist_t *{R_}rem) {{
#if AHE_PROFILE_SKIP_SLAB
    (void)dst; (void)add; (void)rem; return;
#endif
    ahe_slab_add(dst, add);
    ahe_slab_sub(dst, rem);
}}
""")
