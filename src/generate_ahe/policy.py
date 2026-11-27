from __future__ import annotations
from typing import Optional
from .config import AHEConfig, VerticalStyle, UINT8_MAX, UINT16_MAX


def choose_auto_config(
    *,
    N: int,
    M: int,
    R: int,
    G: int,
    restrict: bool,
    bucket_log2: Optional[int],
    k_block: Optional[int],
    use_colhist: bool,
    kernel_name: str,
    colhist_stride: Optional[int] = None,
    vertical_unroll: int = 1,
    vertical_prefetch: int = 0,
    vertical_style: VerticalStyle = "combined",
    vertical_skip_equal: bool = False,
    colhist_min_bits: int = 8,
    winhist_min_bits: int = 16,
    col_tile: Optional[int] = None,
) -> AHEConfig:
    """Choose a kernel from the benchmark-backed R/G policy grid.

    The auto selector intentionally stays small. It chooses among dense fused
    masked scan-colhist, dense scan-colhist, k=3 no-colhist bucketed, a narrow
    measured wide-image tiled-colhist branch, and the explicit no-colhist
    memory fallback. Other generated variants remain available as experimental
    knobs, but are not default policy candidates.
    """
    window_area = (2 * R + 1) ** 2
    default_colhist_min_bits = colhist_min_bits

    def auto_u8_colhist_fits() -> bool:
        return colhist_min_bits == 8 and (2 * R + 1) <= UINT8_MAX

    def make_scan_colhist(
        note: str,
        stride: Optional[int] = None,
        colhist_bits: Optional[int] = None,
    ) -> AHEConfig:

        return AHEConfig(
            N=N, M=M, R=R, G=G,
            kernel_kind="row_zigzag",
            cdf_strategy="scan",
            rl_scan=True,
            rank_avx=True,
            use_lut=False,
            fused_rank="none",
            colhist_min_bits=default_colhist_min_bits if colhist_bits is None else colhist_bits,
            colhist_stride=colhist_stride if colhist_stride is not None else stride,
            vertical_unroll=vertical_unroll,
            vertical_prefetch=vertical_prefetch,
            vertical_style=vertical_style,
            vertical_skip_equal=vertical_skip_equal,
            bucket_log2=bucket_log2,
            k_block=k_block,
            use_colhist=True,
            restrict=restrict,
            kernel_name=kernel_name,
            selection_note=note,
        )

    def make_fused(
        note: str,
        stride: Optional[int] = None,
        fused_vertical_unroll: Optional[int] = None,
        colhist_bits: Optional[int] = None,
        winhist_bits: Optional[int] = None,
    ) -> AHEConfig:

        return AHEConfig(
            N=N, M=M, R=R, G=G,
            kernel_kind="row_zigzag",
            cdf_strategy="scan",
            rl_scan=True,
            rank_avx=True,
            use_lut=False,
            fused_rank="symmetric_masked",
            colhist_min_bits=default_colhist_min_bits if colhist_bits is None else colhist_bits,
            winhist_min_bits=winhist_min_bits if winhist_bits is None else winhist_bits,
            colhist_stride=colhist_stride if colhist_stride is not None else stride,
            vertical_unroll=vertical_unroll if fused_vertical_unroll is None else fused_vertical_unroll,
            vertical_prefetch=vertical_prefetch,
            vertical_style=vertical_style,
            vertical_skip_equal=vertical_skip_equal,
            bucket_log2=bucket_log2,
            k_block=k_block,
            use_colhist=True,
            restrict=restrict,
            kernel_name=kernel_name,
            selection_note=note,
        )

    def make_bucket_k3_noc(note: str) -> AHEConfig:
        return AHEConfig(
            N=N, M=M, R=R, G=G,
            kernel_kind="row_zigzag",
            cdf_strategy="bucketed",
            rl_scan=True,
            rank_avx=True,
            use_lut=False,
            fused_rank="none",
            colhist_min_bits=default_colhist_min_bits,
            colhist_stride=None,
            vertical_unroll=vertical_unroll,
            vertical_prefetch=vertical_prefetch,
            vertical_style=vertical_style,
            vertical_skip_equal=vertical_skip_equal,
            bucket_log2=bucket_log2,
            bucket_levels=3,
            k_block=k_block,
            use_colhist=False,
            restrict=restrict,
            kernel_name=kernel_name,
            selection_note=note,
        )

    def make_bucket_tiled_col(
        note: str,
        tile: int,
        colhist_bits: Optional[int] = None,
    ) -> AHEConfig:

        return AHEConfig(
            N=N, M=M, R=R, G=G,
            kernel_kind="row_zigzag",
            cdf_strategy="bucketed",
            rl_scan=True,
            rank_avx=True,
            use_lut=False,
            fused_rank="none",
            colhist_min_bits=default_colhist_min_bits if colhist_bits is None else colhist_bits,
            colhist_stride=None,
            vertical_unroll=vertical_unroll,
            vertical_prefetch=vertical_prefetch,
            vertical_style=vertical_style,
            vertical_skip_equal=vertical_skip_equal,
            bucket_log2=bucket_log2,
            k_block=k_block,
            col_tile=tile,
            use_colhist=True,
            restrict=restrict,
            kernel_name=kernel_name,
            selection_note=note,
        )

    if not use_colhist:
        return make_bucket_k3_noc(
            "auto memory fallback: use_colhist=false -> row bucketed k=3 no-colhist"
        )

    def choose_wide_col_tile() -> Optional[int]:
        if col_tile is not None:
            return col_tile
        if G != 256:
            return None
        # Measured short-wide cell: fixed N=512, R=32, G=256, M sweep.
        # Require a true wide image so square/natural-input cells keep the
        # fused scan-colhist policy until their own tiled thresholds are mapped.
        if R <= 32 and M >= 8192 and M >= 16 * N:
            if M >= 262144:
                return 256
            if M >= 32768:
                return 1024
            return 256
        # Measured larger-window wide cell: N=512,M=32768,R=128,G=256.
        # The smaller 256-column tile lost here; 1024 was the tuned winner.
        if R == 128 and M >= 32768 and M >= 64 * N:
            return 1024
        return None

    wide_col_tile = choose_wide_col_tile()
    if wide_col_tile is not None:
        if col_tile is not None:
            note = (
                f"auto explicit: --col-tile={col_tile} -> row bucketed "
                "tiled-colhist"
            )
        else:
            note = (
                f"auto measured wide-image: G=256,M={M},N={N},R={R} -> "
                f"row bucketed tiled-colhist, col_tile {wide_col_tile}"
            )
        return make_bucket_tiled_col(
            note,
            wide_col_tile,
            colhist_bits=8 if auto_u8_colhist_fits() else None,
        )

    def g_plus_pad(pad: int) -> int:
        return ((G + pad + 15) // 16) * 16

    # Small dense histograms: rank fusion usually pays while the window
    # histogram stays uint16_t. Padding is deliberately narrow: only G=128 has
    # a measured small-G signal, while G=32/64 do not justify a default pad.
    if G <= 128:
        if window_area <= UINT16_MAX:
            stride = 144 if G == 128 else None
            note = (
                "auto measured/provisional: G<=128/u16-window -> "
                "row scan masked fused-symmetric"
            )
            if G == 128 and colhist_stride is None:
                note += ", colhist stride 144"
            return make_fused(note, stride)
        return make_scan_colhist(
            "auto fallback: G<=128/u32-window -> row scan colhist AVX-rank"
        )
    
    # Main measured PNG cell: G=256 with uint16_t winhist. u8 colhist is
    # selected by the global 2R+1 type rule, and vertical_unroll=8 is the
    # measured winner for this cell.
    if G <= 256:
        if window_area <= UINT16_MAX:
            if (
                G == 256
                and colhist_min_bits == 8
                and (2 * R + 1) <= UINT8_MAX
                and colhist_stride is None
            ):
                vunroll = 8 if vertical_unroll == 1 else vertical_unroll
                # u8 winhist: valid when max_intermediate = max_win+max_band <= 255
                max_win_local = (2 * R + 1) ** 2
                max_band_local = 2 * R + 1
                use_u8_win = (winhist_min_bits == 8
                              and max_win_local + max_band_local <= UINT8_MAX)
                win_bits = 8 if use_u8_win else 16
                note = (
                    f"auto measured: G=256/u16-window/u8-colhist -> row scan "
                    f"masked fused-symmetric, natural stride, vertical_unroll {vunroll}"
                    if not use_u8_win else
                    f"auto: G=256/u8-window/u8-colhist -> row scan "
                    f"masked fused-symmetric 32-wide, natural stride, vertical_unroll {vunroll}"
                )
                return make_fused(
                    note,
                    None,
                    fused_vertical_unroll=vunroll,
                    colhist_bits=8,
                    winhist_bits=win_bits,
                )
            return make_fused(
                "auto measured: G=256/u16-window -> row scan masked "
                "fused-symmetric, colhist stride 288",
                288,
            )
        return make_scan_colhist(
            "auto fallback: G=256/u32-window -> row scan colhist AVX-rank",
            288,
        )

    # Moderate G: dense colhist still wins in measured/provisional cells while
    # the window histogram stays uint16_t; use a small measured-candidate pad.
    if G <= 512:
        if window_area <= UINT16_MAX:
            return make_fused(
                "auto provisional: 257<=G<=512/u16-window -> row scan "
                "masked fused-symmetric, colhist stride G+32",
                g_plus_pad(32),
            )
        return make_scan_colhist(
            "auto fallback: 257<=G<=512/u32-window -> row scan colhist AVX-rank"
        )

    if G <= 1024:
        if R < 16:
            return make_bucket_k3_noc(
                "auto measured/provisional: G<=1024,R<16 -> row bucketed k=3 no-colhist"
            )
        if window_area <= UINT16_MAX:
            return make_fused(
                "auto provisional: G<=1024,u16-window,R>=16 -> row scan "
                "masked fused-symmetric, colhist stride G+32",
                g_plus_pad(32),
            )
        return make_scan_colhist(
            "auto fallback: G<=1024,u32-window -> row scan colhist AVX-rank"
        )

    if G <= 2048:
        if R < 32:
            return make_bucket_k3_noc(
                "auto measured/provisional: G<=2048,R<32 -> row bucketed k=3 no-colhist"
            )
        if R < 64 and window_area <= UINT16_MAX:
            return make_fused(
                "auto provisional: G<=2048,32<=R<64,u16-window -> row scan "
                "masked fused-symmetric, colhist stride G+32",
                g_plus_pad(32),
            )
        return make_scan_colhist(
            "auto fallback: G<=2048,large-R -> row scan colhist AVX-rank"
        )

    if G <= 4096:
        if R >= 128:
            return make_scan_colhist(
                "auto profiled: G<=4096,R>=128 -> row scan colhist AVX-rank"
            )
        return make_bucket_k3_noc(
            "auto measured/provisional: G<=4096,R<128 -> row bucketed k=3 no-colhist"
        )

    return make_bucket_k3_noc(
        "auto measured/provisional: G>4096 -> row bucketed k=3 no-colhist"
    )
