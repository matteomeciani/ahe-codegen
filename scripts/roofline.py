import subprocess
import argparse
import re
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from plot_common import REPO_ROOT, detect_usable_latex

# Paths below (data/, build/, out/) are relative to the repository root.
os.chdir(REPO_ROOT)

# ============================================================
# Hardware profiles
# ============================================================
HARDWARE_PROFILES = {
    "apple": {
        "label": "Apple M3 Pro",
        "cpu_freq_ghz": 3.919,          # measured sustained single-core (dependent-add chain)
        "peak_intops_per_cycle": 4.0,   # scalar int64 add throughput (4 ALU ports)
        "simd_bits": 128,               # NEON vector width
        "vec_int_add_ports": 4,         # 128-bit integer-add pipes
        "mem_bw_gb_per_s": 74.6,        # measured single-core read bandwidth (8-acc sum)
        "L2_cache_mb": 16.0,            # P-cluster L2 (MB)
    },
    "intel": {
        "label": "Intel Raptor Lake-P P-core",#(i7-1360P)
        "cpu_freq_ghz": 3.790,          # measured base frequency (GHz)
        "peak_intops_per_cycle": 5.0,
        "simd_bits": 256,               # AVX2
        "vec_int_add_ports": 3,         # ports 0/1/5 do vpadd
        "mem_bw_gb_per_s": 34.4,
        "L2_cache_mb": 0.0,             # L2 cache size (MB) per P-core
    },
    "skylake": {
        "label": "Intel i5-6500T (Skylake)",
        "cpu_freq_ghz": 2.5,            # base (runs ~2.3 GHz under sustained load)
        "peak_intops_per_cycle": 4.0,   # scalar int ALU ports
        "simd_bits": 256,               # AVX2 (no AVX-512)
        "vec_int_add_ports": 3,         # vpaddb/w/d/q issue on ports 0,1,5
        "mem_bw_gb_per_s": 34.0,        # dual-channel DDR4-2133
        "L2_cache_mb": 1.0,             # 256 KB/core
    },
}


# ============================================================
# Algorithm Parameters
# ============================================================
parser = argparse.ArgumentParser(description="AHE roofline analysis")
parser.add_argument("R", type=int, help="window radius")
parser.add_argument("G", type=int, help="histogram bins (gray levels)")
parser.add_argument(
    "--machine",
    choices=sorted(HARDWARE_PROFILES),
    default="intel",
    type=str.lower,
    help="hardware profile to use for roofline constants",
)
parser.add_argument(
    "--image-size",
    type=int,
    default=10000,
    dest="image_size",
    help="side length of the square benchmark image (default: 10000)",
)
parser.add_argument(
    "--flag",
    choices=["GRAY", "BLACK", "NOISE", "NATURAL"],
    default="GRAY",
    help="which pattern image to benchmark (default: GRAY)",
)
parser.add_argument(
    "--use-hardcoded",
    action="store_true",
    dest="use_hardcoded",
    help="skip benchmarking and use HARDCODED_CYCLES instead of running make",
)
parser.add_argument(
    "--use-hardcoded-intensity",
    action="store_true",
    dest="use_hardcoded_intensity",
    help="skip benchmarking and plot HARDCODED_INTENSITY (operational intensity "
         "and performance given directly, no intop/cycle counts needed)",
)
parser.add_argument(
    "--report-style",
    action="store_true",
    dest="report_style",
    help="large fonts, no title, in-plot legend (Fig. 4 of the report)",
)
args = parser.parse_args()

R = args.R
G = args.G
HARDWARE = HARDWARE_PROFILES[args.machine]
HARDWARE_LABEL = HARDWARE["label"]
CPU_FREQ_GHZ = HARDWARE["cpu_freq_ghz"]
PEAK_SCALAR_INTOPS_PER_CYCLE = HARDWARE["peak_intops_per_cycle"]
MEM_BW_GB_PER_S = HARDWARE["mem_bw_gb_per_s"]
L2_CACHE_MB = HARDWARE["L2_cache_mb"]
BYTES_PER_CYCLE = MEM_BW_GB_PER_S / CPU_FREQ_GHZ

# vector roof, weighted by op width. the scalar ALU peak is the wrong ceiling
# for vectorized code -- real limit is bits/cycle = add ports * SIMD width, so
# in element-ops/cycle it scales as 1/width (a 16-bit add is half a 32-bit one).
# weight by the winhist width; the O(NMG) merge dominates the op count.
SIMD_BITS = HARDWARE["simd_bits"]
VEC_INT_ADD_PORTS = HARDWARE["vec_int_add_ports"]
PEAK_BITS_PER_CYCLE = VEC_INT_ADD_PORTS * SIMD_BITS

def _winhist_bits(radius):
    max_win = (2 * radius + 1) ** 2
    if max_win <= 0xFFFF:     return 16
    if max_win <= 0xFFFFFFFF: return 32
    return 64

WINHIST_BITS = _winhist_bits(R)
# same intops/cycle unit as the plotted points
# PEAK_INTOPS_PER_CYCLE = PEAK_BITS_PER_CYCLE / WINHIST_BITS
PEAK_INTOPS_PER_CYCLE = 48

USE_HARDCODED = args.use_hardcoded
USE_HARDCODED_INTENSITY = args.use_hardcoded_intensity


# ============================================================
# Input image for benchmarking
# ============================================================
SIZE = args.image_size
FLAG = args.flag

_IMAGE_MAP = {
    "GRAY":    (127,   f"data/patterns/mid_gray_{SIZE}x{SIZE}.png"),
    "BLACK":   (0,     f"data/patterns/black_{SIZE}x{SIZE}.png"),
    "NOISE":   (125.7, f"data/patterns/gaussian_noise_{SIZE}x{SIZE}.png"),
    "NATURAL": (139.5, f"data/bench/natural_{SIZE}x{SIZE}.png"),
}
target_val, BENCHMARK_IMAGE = _IMAGE_MAP[FLAG]


# ============================================================
# Hardcoded intop counts - fill in from: make run-bench INTOP_COUNT=1
# Names must match AHE_IMPLEMENTATIONS in include/ahe.h.
# Refresh with the binary's "Intops" column after any INTOP-counting change.
# ============================================================
HARDCODED_INTOPS = {
    "Baseline Row-by-Row":                 32_453_947_904,
    "Row Zigzag":                          30_438_850_559,
    "Column Zigzag":                       30_426_275_839,
    "Column Zigzag + optCDF":              30_426_275_839,
    "Column Zigzag + optCDF + LUT":        30_397_970_431,
    "Column Zigzag + optCDF + bucket":     56_872_148_990,
    "Column Zigzag + optCDF + bucket+LUT": 56_843_843_582,
    "Column Zigzag + optCDF + multiacc":   30_476_607_487,
    "Column Blocked (4/8 histograms)":     30_438_850_559,
    "Row ColHist":                         10_314_838_016,
    "Row ColHist AVX2":                     9_780_726_014,
    "Gen Row ColHist AVX":                  9_821_620_478,
    "Gen Row ColHist AVX + LUT":            9_793_308_926,
    "Gen Row ColHist AVX + bucket":         8_648_667_404,
    "Gen Row ColHist AVX + bucket+LUT":     8_620_355_852,
}


# ============================================================
# Hardcoded cycle counts - fill in from benchmark runs.
# Set --use-hardcoded to skip `make run-bench` and use these instead.
#
# Each entry maps impl name -> cycle count (cold cache).
# Use PMU cycles where available; otherwise wall-clock x GHz estimates.
# Tag each with the source so the plot legend is accurate:
#   "pmu"  - ARM PMU true CPU cycles
#   "hw"   - wall-clock x assumed GHz (PMU unavailable)
#
# Example:
#   "Baseline Row-by-Row": (12_345_678_000, "pmu"),
# ============================================================
HARDCODED_CYCLES = {
    "Baseline Row-by-Row":                 (382_046_381_028, "hw"),
    "Row Zigzag":                          (373_912_398_486, "hw"),
    "Column Zigzag":                       ( 72_828_023_060, "hw"),
    "Column Zigzag + optCDF":              ( 71_440_034_906, "hw"),
    "Column Zigzag + optCDF + LUT":        ( 71_415_892_294, "hw"),
    "Column Zigzag + optCDF + bucket":     (128_660_599_006, "hw"),
    "Column Zigzag + optCDF + bucket+LUT": (129_135_129_364, "hw"),
    "Column Zigzag + optCDF + multiacc":   ( 71_207_887_244, "hw"),
    "Column Blocked (4/8 histograms)":     ( 79_802_244_658, "hw"),
    "Row ColHist":                         ( 15_143_209_258, "hw"),
    "Row ColHist AVX2":                    (  4_949_088_400, "hw"),
    "Gen Row ColHist AVX":                 (  3_056_694_884, "hw"),
    "Gen Row ColHist AVX + LUT":           (  3_136_252_134, "hw"),
    "Gen Row ColHist AVX + bucket":        (  3_156_894_568, "hw"),
    "Gen Row ColHist AVX + bucket+LUT":    (  3_146_871_044, "hw"),
    # Skylake i5-6500T measurements (linux PMU core cycles)
    "Gen Auto Grid (u16 unroll=1)":        ( 11_897_413_373, "pmu"),
    "Gen Auto Grid (u8 unroll=8)":         (  8_972_813_180, "pmu"),
    "Gen Auto Grid (u8 unroll=8 pf=8)":    (  8_329_557_025, "pmu"),
}


# ============================================================
# Hardcoded operational-intensity points — plotted directly.
# Set --use-hardcoded-intensity to skip benchmarking and plot these.
#
# Each entry maps impl name -> (operational intensity [intops/byte],
#                               performance [intops/cycle]).
# Useful when I and P are already measured/derived elsewhere and you
# just want the roofline scatter without intop/cycle bookkeeping.
# ============================================================
HARDCODED_INTENSITY_ADAM = {
    "Baseline Row-by-Row": (141.0044529140, 0.4746637793),
    "Row ColHist":         (328.7387058437, 0.7877115647),
    "Row ColHist AVX2":    (327.7156993449, 2.5359004555),
    "Gen Auto Grid":       (262.1888606548, 8.1502446797),
}


HARDCODED_INTENSITY = {
    "Baseline Row-by-Row": (141.00445291399956, 0.47466377926688763),
    "Row ColHist Scalar": (328.73870584368706, 0.7877115647368321),
    "Row ColHist AVX2":   (327.7156993448734, 2.5359004555411153),
    "Final Generated Fused":    (262.18886065483093, 8.15024467965499),
    "Branchless Rank Diagnostic": (509.481291085482, 14.370720697855),
}

#HARDCODED_INTENSITY = {
#    "Baseline Row-by-Row": (83.768, 0.7807),
#    "Gen Auto Grid": (262.975, 14.1105),
#}


# Image dimensions when using hardcoded mode (no binary to query).
# Must match the image SIZE and the runs that produced HARDCODED_CYCLES.
HARDCODED_N = SIZE
HARDCODED_M = SIZE


USE_LATEX = detect_usable_latex()

# ============================================================
# Plotting Parameters
# ============================================================
SCALE_Y = 2     # Scale y-axis
SCALE_X = 4     # Scale x-axis


def format_title(N, M, R, G):
    if args.report_style and USE_LATEX:
        return ""
    if USE_LATEX:
        safe_hardware_label = HARDWARE_LABEL.replace('_', r'\_')
        return rf'\textbf{{Roofline Model on {safe_hardware_label} --- AHE ({N}$\times${M}, R={R}, G={G})}}'
    return f"Roofline Model on {HARDWARE_LABEL} - AHE ({N}x{M}, R={R}, G={G})"


# ============================================================
# Terminal Colors 
# ============================================================
C_RED    = "\033[0;31m"
C_GREEN  = "\033[1;32m"
C_BLUE   = "\033[0;34m"
C_CYAN   = "\033[0;36m"
C_YELLOW = "\033[0;33m"
C_BOLD   = "\033[1m"
C_DIM    = "\033[2m"
C_RESET  = "\033[0m"


def work_row_by_row(N, M, R, G, target_val=target_val):
    """
    ahe_baseline_row_by_row flop count.

    Approximated window height h ~ MIN(2R+1, N), error is small for R small compared to N
    Ignored index operations and assumed division to count as one operation.

    Per iteration of the i loop (N times):
      - Compute bounds: 2 additions.
      - Initialize histogram: h * MIN(M-1, R)
      - Area computation: 7M operations
      - Output computation: M * (6 + target_val) operations.
      - Column slide: 2h*(M-R-1) operations.

    target_val:
      - Best case: 0 (all pixels in the window are darker)
      - Worst case: G-1 (all pixels in the window are brighter)
    """
    
    h = min(2 * R + 1, N)
    return (
        N * (2 + h * min(M - 1, R)
        + M * (13 + target_val)
        + 2 * h * max(0, M - R - 1))
    )



def compute_data_movement(N, M):
    """
    Bytes transferred from DRAM for a cold-cache run.
    Both reads and writes are considered. 
    The image is assumed to fit into cache so only compulsory misses are considered.

    - Read input image: N*M bytes (uint8).
    - Write output image: N*M bytes (uint8).
    - hist (G * 8 bytes) fits entirely in L1 cache so not considered.

    This model assumes the active sliding window of (2R+1) rows
    fits in L2 cache, so input rows are not reloaded between
    output rows (at M=10000 and L2=12 MB (Apple M1), this holds
    for R up to ~600).
    """
    window_footprint = (2 * R + 1) * M
    print(f"Estimated window footprint: {window_footprint/1e6:.1f} MB "
          f"(for R={R}, M={M})")
    if window_footprint > L2_CACHE_MB * 1e6:
        print(f"[warn] window footprint {window_footprint/1e6:.1f} MB "
            f"exceeds L2 ({L2_CACHE_MB:.0f} MB); Q=2NM is optimistic")

    return 2 * N * M


def get_hardcoded_results():
    """
    Build a bench-compatible results dict from HARDCODED_CYCLES.
    Returns (results, N, M) matching the shape of run_benchmark().
    """
    results = {}
    for name, (cycles, source) in HARDCODED_CYCLES.items():
        hw_cycles  = cycles if source == "hw"  else None
        pmu_cycles = cycles if source == "pmu" else None
        results[name] = {
            "cold": {
                "hw":  hw_cycles  if hw_cycles  is not None else cycles,
                "pmu": pmu_cycles,
            }
        }
    return results, HARDCODED_N, HARDCODED_M


def run_benchmark(image_path=None):
    cmd = ["make", "run-bench", f"AHE_R={R}", f"AHE_G={G}"]
    if image_path is not None:
        cmd.append(f"BASELINE_FILE={image_path}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    output = result.stdout

    # Extract image dimensions from the benchmark output
    dim_match = re.search(
        r"Dimensions:\s+(\d+)x(\d+)",
        output
    )
    if not dim_match:
        raise RuntimeError("Could not parse image dimensions from benchmark output.")
    cols = int(dim_match.group(1))
    rows = int(dim_match.group(2))

    # Regular expressions to parse benchmark output
    block_re = re.compile(
        r"->\s*Benchmarking\s+(.+?)\s+\((COLD|WARM)\s+CACHE\)(.*?)"
        r"(?=->\s*Benchmarking|\Z)",   # stop at next block or end of output
        re.DOTALL
    )
    hw_re = re.compile(
        r"Hardware Counter \(Estimated CPU Cycles\):\s*Median\s*:\s*([\d.]+)\s*cycles"
    )
    pmu_re = re.compile(
        r"ARM PMU \(True CPU Cycles\):\s*Cycles\s*:\s*([\d.]+)"
    )

    results = {}
    for m in block_re.finditer(output):
        name       = m.group(1).strip()
        cache_type = m.group(2).lower()
        body       = m.group(3)

        hw_match  = hw_re.search(body)
        pmu_match = pmu_re.search(body)

        if not hw_match:
            continue

        hw_cycles  = float(hw_match.group(1))
        pmu_cycles = float(pmu_match.group(1)) if pmu_match else None

        if name not in results:
            results[name] = {}
        results[name][cache_type] = {
            "hw":  hw_cycles,
            "pmu": pmu_cycles,
        }

    return results, rows, cols


def data_line_angle(ax, x1, y1, x2, y2):
    p1 = ax.transData.transform((x1, y1))
    p2 = ax.transData.transform((x2, y2))
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    return np.degrees(np.arctan2(dy, dx))


# Layout presets: "default" for exploration, "report" for the paper figure.
PLOT_STYLES = {
    "default": dict(x_max=None, roof_label_x=2, vec_fs=11, scalar_fs=9,
                    scalar_label="scalar ALU roof", label_fs=14, title_y=0.89,
                    title_fs=14, subtitle_y=0.854, subtitle_fs=12,
                    bw_label_dx=1.0, bw_label_dy=0.72, bw_fs=11, tick_fs=12,
                    marker_s=60, legend=dict(loc='upper left', bbox_to_anchor=(1.02, 1),
                    fontsize=9, framealpha=0.9, borderaxespad=0.5),
                    save=dict(dpi=600, bbox_inches="tight")),
    "report": dict(x_max=5000, roof_label_x=8, vec_fs=15, scalar_fs=15,
                   scalar_label="Scalar compute roof", label_fs=17, title_y=0.91,
                   title_fs=20, subtitle_y=0.867, subtitle_fs=17,
                   bw_label_dx=1.3, bw_label_dy=0.92, bw_fs=15, tick_fs=17,
                   marker_s=130, legend=dict(loc="lower left", fontsize=15,
                   framealpha=0.9, borderaxespad=0.5, labelspacing=0.3,
                   handletextpad=0.1),
                   save=dict(dpi=600, bbox_inches="tight", pad_inches=0.03)),
}


def plot_roofline(points, N, M, R, G):
    """
    points: list of (impl, I, P) where I is operational intensity
    [intops/byte] and P is performance [intops/cycle].
    """
    st = PLOT_STYLES["report" if args.report_style else "default"]
    plt.rcParams.update({"text.usetex": USE_LATEX, "font.family": "serif"})

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.set_facecolor("#d0d0d0")
    ridge_I = PEAK_INTOPS_PER_CYCLE / BYTES_PER_CYCLE

    I_range = np.logspace(-2, 4, 500)
    ax.loglog(I_range, BYTES_PER_CYCLE * I_range, color='black', lw=1.5)

    max_I = max(I for _, I, _ in points)
    ax.set_xlim(ridge_I / SCALE_X, st["x_max"] or max_I * SCALE_X * 10)

    perf_values = [P for _, _, P in points]
    y_min = min(min(perf_values), PEAK_INTOPS_PER_CYCLE / SCALE_Y)
    y_max = max(max(perf_values), PEAK_INTOPS_PER_CYCLE)

    ax.set_ylim(y_min / SCALE_Y, y_max * SCALE_Y)

    ax.axhline(PEAK_INTOPS_PER_CYCLE, color='black', lw=1.5)
    # scalar ALU roof, for reference
    ax.axhline(PEAK_SCALAR_INTOPS_PER_CYCLE, color='black', lw=1.2,
               ls='--', alpha=1)

    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()

    ax.text(
        ridge_I * st["roof_label_x"], PEAK_INTOPS_PER_CYCLE * 1.06,
        f"Vector compute roof ({PEAK_INTOPS_PER_CYCLE:.0f} intops/cycle)",
        va='bottom', ha='left', fontsize=st["vec_fs"], color='black',
        bbox=dict(facecolor='white', edgecolor='none', alpha=0.75, pad=1.5),
    )
    ax.text(
        ridge_I * st["roof_label_x"], PEAK_SCALAR_INTOPS_PER_CYCLE * 1.06,
        f"{st['scalar_label']} ({PEAK_SCALAR_INTOPS_PER_CYCLE:.0f} intops/cycle)",
        va='bottom', ha='left', fontsize=st["scalar_fs"], color='black', alpha=0.75,
        bbox=dict(facecolor='white', edgecolor='none', alpha=0.75, pad=1.0),
    )

    ax.set_xlabel(r'Operational intensity [intops/byte]', fontsize=st["label_fs"])
    plt.subplots_adjust(top=0.82)
    fig.canvas.draw()
    bbox = ax.get_position()
    title_kwargs = {} if USE_LATEX else {"fontweight": "bold"}
    fig.text(bbox.x0, st["title_y"], format_title(N, M, R, G),
             ha='left', va='top', fontsize=st["title_fs"], **title_kwargs)
    fig.text(bbox.x0, st["subtitle_y"], r'Performance [intops/cycle]',
             ha='left', va='top', fontsize=st["subtitle_fs"])

    log_x_min, log_x_max = np.log10(x_min), np.log10(ridge_I)
    frac = 0.6  # 0 = left edge, 1 = ridge point
    x_bw_label = 10 ** (log_x_min + frac * (log_x_max - log_x_min))
    y_bw_label = BYTES_PER_CYCLE * x_bw_label

    if y_bw_label < y_min * 1.2:
        y_bw_label = y_min * 1.2
        x_bw_label = y_bw_label / BYTES_PER_CYCLE

    bw_angle = data_line_angle(ax, x_bw_label, y_bw_label, 
        x_bw_label * 10, BYTES_PER_CYCLE * x_bw_label * 10)

    ax.text(
        x_bw_label * st["bw_label_dx"], y_bw_label * st["bw_label_dy"],
        f"Memory roof ({BYTES_PER_CYCLE:.1f} B/cycle)",
        rotation=bw_angle, rotation_mode='anchor',
        va='center', ha='center', fontsize=st["bw_fs"], color='black',
        bbox=dict(facecolor='white', edgecolor='none', alpha=0.75, pad=1.5),
    )

    ax.grid(True, which='both', ls='-', lw=0.8, color='white', alpha=0.8)
    ax.tick_params(axis='both', which='major', labelsize=st["tick_fs"], length=6, width=1.5)

    cmap = plt.get_cmap("tab10")
    colors = cmap(np.arange(10))
    markers = ["o", "s", "^", "D", "v"]
    impl_colors  = {name: colors[i  % len(colors)]  for i, (name, *_) in enumerate(points)}
    impl_markers = {name: markers[i % len(markers)] for i, (name, *_) in enumerate(points)}

    for impl, I, P in points:
        ax.scatter(I, P, s=st["marker_s"], color=impl_colors[impl], marker=impl_markers[impl],
                   edgecolors='black', linewidths=0.5, zorder=5)

        bound       = "compute-bound" if I > ridge_I else "memory-bound"
        bound_color = C_GREEN if I > ridge_I else C_YELLOW
        print(f"\n{C_CYAN}{C_BOLD}{impl}{C_RESET}")
        print(f"  {C_DIM}Performance      :{C_RESET} {C_BOLD}{P:.4f}{C_RESET} intop/cycle")
        print(f"  {C_DIM}Op. intensity    :{C_RESET} {C_BOLD}{I:.4f}{C_RESET} intop/byte")
        print(f"  {C_DIM}Bound            :{C_RESET} {bound_color}{bound}{C_RESET}")
        print(f"  {C_DIM}Ridge point      :{C_RESET} {ridge_I:.4f} intop/byte")

    handles = [
        Line2D(
            [0], [0],
            marker=impl_markers[name],
            linestyle='',
            color=impl_colors[name],
            markeredgecolor='black',
            markeredgewidth=0.5,
            markersize=7,
            label=name
        )
        for name, *_ in points
    ]
    ax.legend(handles=handles, **st["legend"])

    out = "out/roofline.pdf"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, **st["save"])
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    print(f"Using hardware profile: {HARDWARE_LABEL}")
    print(f"  CPU frequency       : {CPU_FREQ_GHZ:.3f} GHz")
    print(f"  Vector roof         : {PEAK_INTOPS_PER_CYCLE:.1f} intops/cycle "
          f"({WINHIST_BITS}-bit ops; {VEC_INT_ADD_PORTS} x {SIMD_BITS}-bit "
          f"= {PEAK_BITS_PER_CYCLE:.0f} bit/cycle)")
    print(f"  Scalar ALU roof     : {PEAK_SCALAR_INTOPS_PER_CYCLE:.1f} intops/cycle (reference)")
    print(f"  Memory bandwidth    : {MEM_BW_GB_PER_S:.1f} GB/s")
    print(f"  Bytes/cycle         : {BYTES_PER_CYCLE:.4f}")
    if USE_HARDCODED_INTENSITY:
        cycle_source = "HARDCODED_INTENSITY (--use-hardcoded-intensity)"
    elif USE_HARDCODED:
        cycle_source = "HARDCODED_CYCLES (--use-hardcoded)"
    else:
        cycle_source = "make run-bench"
    print(f"  Cycle source        : {cycle_source}")
    print(f"  Input image         : {BENCHMARK_IMAGE}")
    if USE_LATEX:
        print("  Text rendering      : LaTeX")
    else:
        print("  Text rendering      : Matplotlib (latex not found)")
    print()

    if USE_HARDCODED_INTENSITY:
        print(f"\n{C_CYAN}=================================================={C_RESET}")
        print(f"{C_CYAN} -> Using hardcoded operational intensity (skipping benchmark){C_RESET}")
        print(f"{C_CYAN}=================================================={C_RESET}")
        if not HARDCODED_INTENSITY:
            print(f"\n{C_RED}[ERROR]{C_RESET} HARDCODED_INTENSITY is empty.")
            exit(1)
        N, M = HARDCODED_N, HARDCODED_M
        points = [(name, I, P) for name, (I, P) in HARDCODED_INTENSITY.items()]
        print(f"\n{C_BLUE}=== Roofline Results ==={C_RESET}")
        plot_roofline(points, N, M, R, G)
        exit(0)

    if USE_HARDCODED:
        print(f"\n{C_CYAN}=================================================={C_RESET}")
        print(f"{C_CYAN} -> Using hardcoded cycles (skipping benchmark){C_RESET}")
        print(f"{C_CYAN}=================================================={C_RESET}")
        bench, N, M = get_hardcoded_results()
    else:
        print(f"\n{C_CYAN}=================================================={C_RESET}")
        print(f"{C_CYAN} -> Benchmarking: {BENCHMARK_IMAGE}{C_RESET}")
        print(f"{C_CYAN}=================================================={C_RESET}")
        bench, N, M = run_benchmark(BENCHMARK_IMAGE)

    if not bench:
        print(f"\n{C_RED}[ERROR]{C_RESET} No benchmark results parsed - "
              f"check that `make run-bench` output matches expected format.")
        exit(1)

    Q = compute_data_movement(N, M)

    # Sanity-check the baseline analytical model against the empirical intop count.
    W_analytical = work_row_by_row(N, M, R, G, target_val=target_val)
    W_empirical  = HARDCODED_INTOPS.get("Baseline Row-by-Row", 0)
    print(f"\n{C_BLUE}=== Baseline Row-by-Row: Analytical vs Empirical ==={C_RESET}")
    print(f"  {C_DIM}Analytical intops:{C_RESET} {W_analytical:,.0f}")
    if W_empirical:
        ratio = W_empirical / W_analytical
        match = f"{C_GREEN}OK{C_RESET}" if 0.9 <= ratio <= 1.1 else f"{C_YELLOW}MISMATCH{C_RESET}"
        print(f"  {C_DIM}Empirical intops :{C_RESET} {W_empirical:,.0f}  [{match}  ratio={ratio:.3f}]")
    else:
        print(f"  {C_DIM}Empirical intops :{C_RESET} {C_YELLOW}not set{C_RESET} (fill in HARDCODED_INTOPS)")

    print(f"\n{C_BLUE}=== Cycle Sources ==={C_RESET}")
    points = []
    skipped = set()
    for name, cache_results in bench.items():
        if "cold" not in cache_results:
            continue
        if name not in HARDCODED_INTOPS:
            skipped.add(name)
            continue
        W = HARDCODED_INTOPS[name]
        if not W:
            print(f"  [{C_YELLOW}SKIP{C_RESET}] {C_BOLD}{name}{C_RESET}: intop count not set")
            continue
        run = cache_results["cold"]
        if run["pmu"] is not None:
            cycles = run["pmu"]
            tag    = f"{C_GREEN}PMU{C_RESET}"
            detail = "true CPU cycles"
            if USE_HARDCODED:
                detail = "true CPU cycles (hardcoded)"
        else:
            cycles = run["hw"]
            tag    = f"{C_YELLOW}HW{C_RESET}"
            detail = "wall-clock x assumed GHz (PMU unavailable)"
            if USE_HARDCODED:
                detail = "wall-clock estimate (hardcoded)"
        print(f"  [{tag}] {C_BOLD}{name}{C_RESET}: {detail}")
        points.append((name, W / Q, W / cycles))

    if skipped:
        print(f"\n{C_YELLOW}[warn]{C_RESET} Skipped impls not in HARDCODED_INTOPS: "
              f"{', '.join(sorted(skipped))}")

    print(f"\n{C_BLUE}=== Roofline Results ==={C_RESET}")
    plot_roofline(points, N, M, R, G)