"""
ahe_codegen.py — AHE kernel generator targeting Linux x86_64.

Two kernel families:
  * row_zigzag : for each output row, slide window horizontally by AVX2
                 slab-add/sub of whole column-histograms; vertical advance
                 updates colhists by per-pixel scalar add/remove of the new
                 row's pixels (out-going row removed, in-coming row added).
  * col_zigzag : for each K-column block, maintain K row-histograms per
                 row; walk all K windows vertically in lockstep with slab
                 updates; shift to next K-block with per-pixel scalar.

CDF strategies: scan and bucketed. Both always use a 4-accumulator
unrolled reduction for the partial scans. The `rl_scan` flag toggles
symmetric left/right scanning (picks the shorter side from v).

AVX2 slab primitives no longer require G to be a multiple of the vector
width — a scalar tail loop covers any remainder.

Types (pixel_t, colhist_t, winhist_t, accum_t) are picked automatically
from (N, M, R, G). The AVX2 path is specialized for the resolved types;
a scalar fallback is emitted for non-AVX2 builds.

Targets Linux x86_64.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import Literal, Optional


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CDFStrategy = Literal["scan", "bucketed"]
KernelKind  = Literal["row_zigzag", "col_zigzag"]
FusedRank   = Literal["none", "left", "symmetric", "symmetric_masked"]
VerticalStyle = Literal["combined", "separate"]


def _choose_bucket_log2(G: int) -> int:
    """Pick the power-of-two bucket size minimizing the worst-case CDF
    query cost ceil(G/B) + (B-1). Optimum near B=sqrt(G)."""
    if G <= 2:
        return 1
    target = math.log2(G) / 2.0
    candidates = sorted({max(0, int(math.floor(target))),
                         max(0, int(math.ceil(target)))})

    def cost(log2_b: int) -> int:
        B = 1 << log2_b
        return (G + B - 1) // B + (B - 1)
    return min(candidates, key=cost)


def _choose_level_shifts(G: int, levels: int) -> list:
    """Shift steps [s_1, ..., s_{levels-1}] for a k-level bucketed tree.

    Level 0 is the full histogram (no shift). Each coarser level i shrinks the
    level below it by 2^s_i.

    The trick: best fan-out per level is ~G^(1/k), so each shift should be about
    log2(G)/k. That keeps the top level around G^(1/k) entries and makes the
    whole CDF scan ~k * G^(1/k). So we just space the cumulative shifts evenly
    and take differences, clamping so the top level keeps >= 2 entries and every
    shift is >= 1.

    Heads up: if levels == 2, use _choose_bucket_log2 instead -- it matches the
    old sqrt-decomposition kernels exactly."""
    if levels < 2:
        return []
    bits = max(1, int(round(math.log2(G))))
    # Coarsest cumulative shift: ~bits*(k-1)/k, but never reach `bits`
    # (that would collapse the coarsest level to a single entry) and never
    # below (levels-1) so each incremental shift can be >= 1.
    top = min(bits - 1, int(round(bits * (levels - 1) / levels)))
    top = max(levels - 1, top)
    cum = [int(round(top * i / (levels - 1))) for i in range(levels)]  # cum[0]=0..cum[-1]=top
    shifts = []
    for i in range(1, levels):
        shifts.append(max(1, cum[i] - cum[i - 1]))
    return shifts


UINT8_MAX  = (1 << 8)  - 1
UINT16_MAX = (1 << 16) - 1
UINT32_MAX = (1 << 32) - 1
UINT64_MAX = (1 << 64) - 1


def _get_min_uint(max_val: int) -> str:
    if max_val <= UINT8_MAX:  return "uint8_t"
    if max_val <= UINT16_MAX: return "uint16_t"
    if max_val <= UINT32_MAX: return "uint32_t"
    if max_val <= UINT64_MAX: return "uint64_t"
    raise ValueError(f"max_val {max_val} too large for uint64_t")


def _uint_bytes(t: str) -> int:
    return {"uint8_t": 1, "uint16_t": 2, "uint32_t": 4, "uint64_t": 8}[t]


@dataclass
class AHEConfig:
    # Problem
    N: int                  # image height
    M: int                  # image width
    R: int                  # window radius
    G: int                  # number of gray levels

    # Kernel selection
    kernel_kind: KernelKind = "row_zigzag"

    # CDF
    cdf_strategy: CDFStrategy = "bucketed"
    rl_scan: bool = True    # symmetric L/R scan in rank2 query
    rank_avx: bool = False  # AVX2 vectorized rank scan for scan strategy
    use_lut: bool = True    # full-window rank2 -> Y LUT
    fused_rank: FusedRank = "none"  # fuse hot row slab addsub with rank2
    colhist_min_bits: int = 8   # minimum aux-hist width; resolved from 2R+1
    colhist_stride: Optional[int] = None  # aux hist entries per column/row slot
    vertical_unroll: int = 1  # row_zigzag colhist vertical-maintenance unroll
    vertical_prefetch: int = 0  # exact-address vertical prefetch distance; 0 disables
    vertical_style: VerticalStyle = "combined"
    vertical_skip_equal: bool = False

    # Bucket size for bucketed strategy. None -> auto from G (~sqrt(G)).
    bucket_log2: Optional[int] = None

    # Number of bucket levels (k) for bucketed strategy. None/2 -> classic
    # 2-level sqrt decomposition; >=3 -> k-level balanced tree with CDF query
    # ~k*G^(1/k) (good for large G). Only supported for row_zigzag.
    bucket_levels: Optional[int] = None

    # Col_zigzag K-block size (columns processed in lockstep). None -> 1.
    k_block: Optional[int] = None

    # row_zigzag colhist: process the image in vertical strips of this many
    # output columns so the strip's colhists stay L2-resident (wide images
    # otherwise spill the colhist array to L3/DRAM). None -> untiled;
    # 0 -> auto-pick a width that fits L2; >0 -> explicit width.
    col_tile: Optional[int] = None

    # Whether to precompute auxiliary histograms (col_hist for row_zigzag,
    # row_hist for col_zigzag) and slide the window via AVX2 slab updates.
    # True  : fast path, larger memory footprint (~M*G*sizeof(colhist) for
    #         row_zigzag; ~K*N*G*sizeof(colhist) for col_zigzag).
    # False : slower path, sliding the window one pixel-segment at a time;
    #         no aux histograms allocated. Use when the aux would not fit
    #         in cache.
    use_colhist: bool = True

    winhist_min_bits: int = 16

    # Microarch
    restrict: bool = True

    # Names
    kernel_name: str = "ahe_kernel"
    selection_note: str = "manual"

    # Resolved
    pixel_t: str              = field(init=False)
    colhist_t: str            = field(init=False)
    winhist_t: str            = field(init=False)
    accum_t: str              = field(init=False)
    bucket_log2_resolved: int = field(init=False)
    bucket_size: int          = field(init=False)
    num_buckets: int          = field(init=False)
    bucket_levels_resolved: int = field(init=False)
    level_shifts: list        = field(init=False)  # incremental [s_1..s_{k-1}]
    level_cumshift: list      = field(init=False)  # [0, s_1, s_1+s_2, ...] len k
    level_sizes: list         = field(init=False)  # [G, SIZE_1, ...] len k
    level_offsets: list       = field(init=False)  # cumulative offsets, len k
    slab_len: int             = field(init=False)
    colhist_stride_resolved: int = field(init=False)
    k_block_resolved: int     = field(init=False)
    col_tile_resolved: int    = field(init=False)
    tiled: bool               = field(init=False)
    avx2_path: bool           = field(init=False)

    def __post_init__(self):
        if self.N < 1 or self.M < 1 or self.R < 0 or self.G < 2:
            raise ValueError("invalid problem dimensions")
        if self.N < 2*self.R + 1 or self.M < 2*self.R + 1:
            raise ValueError(f"image {self.N}x{self.M} too small for R={self.R}")

        # Types
        self.pixel_t = _get_min_uint(self.G - 1)
        max_band = 2 * self.R + 1
        if self.colhist_min_bits not in (8, 16, 32):
            raise ValueError("colhist_min_bits must be one of 8, 16, 32")
        min_colhist_max = (1 << self.colhist_min_bits) - 1
        self.colhist_t = _get_min_uint(max(max_band, min_colhist_max))
        # u8 ok when max_intermediate (max_win + band) <= 255; allows 32-wide groups
        max_win = (2 * self.R + 1) ** 2
        max_band = 2 * self.R + 1
        max_intermediate = max_win + max_band
        if self.winhist_min_bits == 8 and max_intermediate <= UINT8_MAX:
            self.winhist_t = "uint8_t"
        elif max_win <= UINT16_MAX:
            self.winhist_t = "uint16_t"
        else:
            self.winhist_t = _get_min_uint(max_win)
        self.accum_t = "uint64_t"

        # Bucket size
        if self.bucket_log2 is not None:
            if self.bucket_log2 < 0:
                raise ValueError("bucket_log2 must be >= 0")
            self.bucket_log2_resolved = self.bucket_log2
        else:
            self.bucket_log2_resolved = _choose_bucket_log2(self.G)
        self.bucket_size = 1 << self.bucket_log2_resolved
        self.num_buckets = (self.G + self.bucket_size - 1) >> self.bucket_log2_resolved

        # Bucket levels (k-level tree). k == 2 reuses the sqrt-decomposition
        # sizing above verbatim (byte-for-byte backward compat); k > 2 uses
        # the uniform multi-level chooser.
        self.bucket_levels_resolved = (
            self.bucket_levels if self.bucket_levels is not None else 2)
        if self.bucket_levels_resolved < 2:
            raise ValueError("bucket_levels must be >= 2")
        if self.cdf_strategy == "bucketed":
            if self.bucket_levels_resolved == 2:
                self.level_shifts = [self.bucket_log2_resolved]
            else:
                if self.kernel_kind != "row_zigzag":
                    raise ValueError(
                        "bucket_levels > 2 is only supported for row_zigzag "
                        "(col_zigzag coarse rebuild is single-level)")
                self.level_shifts = _choose_level_shifts(
                    self.G, self.bucket_levels_resolved)
            # Derive cumulative shifts, per-level sizes (ceil), and offsets.
            self.level_cumshift = [0]
            for s in self.level_shifts:
                self.level_cumshift.append(self.level_cumshift[-1] + s)
            self.level_sizes = [
                (self.G + (1 << cs) - 1) >> cs for cs in self.level_cumshift]
            self.level_offsets = [0]
            for sz in self.level_sizes[:-1]:
                self.level_offsets.append(self.level_offsets[-1] + sz)
            self.slab_len = sum(self.level_sizes)
            # Keep the 2-level back-compat scalars consistent with level 1.
            self.num_buckets = self.level_sizes[1]
            self.bucket_log2_resolved = self.level_cumshift[1]
            self.bucket_size = 1 << self.bucket_log2_resolved
        else:
            self.level_shifts = []
            self.level_cumshift = [0]
            self.level_sizes = [self.G]
            self.level_offsets = [0]
            self.slab_len = self.G

        # Auxiliary histogram slot stride. AHE_SLAB_LEN bins are live; padding
        # entries are deliberately unused and only change cache placement.
        base_slot_len = self.slab_len
        if self.colhist_stride is None:
            self.colhist_stride_resolved = base_slot_len
        else:
            if self.colhist_stride < base_slot_len:
                raise ValueError(
                    f"colhist_stride must be >= live slot length {base_slot_len}"
                )
            if self.colhist_stride % 16 != 0:
                raise ValueError("colhist_stride must be a multiple of 16 entries")
            self.colhist_stride_resolved = self.colhist_stride

        if self.vertical_unroll not in (1, 2, 4, 8, 16):
            raise ValueError("vertical_unroll must be one of 1, 2, 4, 8, 16")
        if self.vertical_prefetch < 0:
            raise ValueError("vertical_prefetch must be >= 0")
        if self.vertical_style not in ("combined", "separate"):
            raise ValueError("vertical_style must be one of combined, separate")
        if self.vertical_style == "separate" and self.vertical_prefetch:
            raise ValueError("vertical_prefetch is only supported with combined vertical_style")
        if self.vertical_style == "separate" and self.vertical_skip_equal:
            raise ValueError("vertical_skip_equal is only supported with combined vertical_style")

        # K-block
        if self.k_block is not None:
            if self.k_block < 1:
                raise ValueError("k_block must be >= 1")
            self.k_block_resolved = self.k_block
        else:
            self.k_block_resolved = 1

        # Column tiling (row_zigzag + colhist only).
        if self.col_tile is not None and self.col_tile < 0:
            raise ValueError("col_tile must be >= 0")
        self.tiled = (self.col_tile is not None
                      and self.kernel_kind == "row_zigzag" and self.use_colhist)
        if self.tiled:
            if self.col_tile and self.col_tile > 0:
                t = self.col_tile
            else:
                # auto: fit (T + 2R) colhist columns in ~half of L2 (128 KB),
                # leaving room for win_hist + the rows being read.
                bytes_per_col = self.slab_len * _uint_bytes(self.colhist_t)
                t = max(64, (128 * 1024) // bytes_per_col - 2 * self.R)
            self.col_tile_resolved = min(t, self.M)
        else:
            self.col_tile_resolved = 0

        # AVX2 viability: G doesn't need to be a multiple of anything —
        # we emit a scalar tail. Only the type-pair needs to be supported.
        # Also: AVX2 slab primitives are only useful when use_colhist=True.
        self.avx2_path = (
            self.use_colhist
            and self.colhist_t in ("uint8_t", "uint16_t", "uint32_t")
            and self.winhist_t in ("uint8_t", "uint16_t", "uint32_t", "uint64_t")
        )

        if self.cdf_strategy not in ("scan", "bucketed"):
            raise ValueError(f"unknown cdf_strategy: {self.cdf_strategy}")
        if self.kernel_kind not in ("row_zigzag", "col_zigzag"):
            raise ValueError(f"unknown kernel_kind: {self.kernel_kind}")
        if self.fused_rank not in ("none", "left", "symmetric", "symmetric_masked"):
            raise ValueError(f"unknown fused_rank: {self.fused_rank}")
        if self.fused_rank != "none":
            if not (self.kernel_kind == "row_zigzag" and self.use_colhist):
                raise ValueError("fused_rank currently requires row_zigzag with use_colhist=true")
            if self.cdf_strategy != "scan":
                raise ValueError("fused_rank currently supports scan CDF only")
            if self.fused_rank != "symmetric_masked" and self.G != 256:
                raise ValueError("non-masked fused_rank variants currently specialize G=256 only")
            if self.fused_rank != "symmetric_masked" and self.G % 16 != 0:
                raise ValueError("non-masked fused_rank variants require G to be a multiple of 16")
            if self.fused_rank == "symmetric_masked":
                supported_pairs = {
                    ("uint8_t", "uint8_t"),
                    ("uint8_t", "uint16_t"),
                    ("uint16_t", "uint16_t"),
                    ("uint16_t", "uint32_t"),
                    ("uint32_t", "uint32_t"),
                }
                if (self.colhist_t, self.winhist_t) not in supported_pairs:
                    raise ValueError(
                        "symmetric_masked fused_rank supports u8/u16->u16 "
                        "and u16/u32->u32 dense scan paths"
                    )
            elif self.colhist_t not in ("uint8_t", "uint16_t") or self.winhist_t != "uint16_t":
                raise ValueError("fused_rank currently requires uint8_t/uint16_t colhist and uint16_t winhist")

    def R_(self) -> str:
        return "restrict " if self.restrict else ""
