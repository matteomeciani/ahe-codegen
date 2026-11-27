import argparse
import os
import re
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.offsetbox import AnnotationBbox, OffsetImage, TextArea
from PIL import Image
from plot_common import REPO_ROOT, detect_usable_latex

# Paths below (data/, build/, out/) are relative to the repository root.
os.chdir(REPO_ROOT)


# ============================================================
# Hardware profiles  (keep in sync with roofline.py)
# ============================================================
HARDWARE_PROFILES = {
    "apple": {
        "label":                 "Apple M1",
        "cpu_freq_ghz":          3.228,
        "peak_intops_per_cycle": 4.0,
        "mem_bw_gb_per_s":       68.0,
    },
    "intel": {
        "label":                 "Intel Raptor Lake-P P-core",
        "cpu_freq_ghz":          3.790,
        "peak_intops_per_cycle": 5.0,
        "mem_bw_gb_per_s":       34.4,
    },
}


# ============================================================
# Input images — edit labels and pattern names here.
# Paths are templated with IMAGE_SIZE (set from --image-size below).
# ============================================================
IMAGE_SIZE = 256   # default for real runs = 10000; use 256 for quick tests

def _make_image_list(size):
    return [
        ("Black",      f"data/patterns/black_{size}x{size}.png"),
        ("Chequered",  f"data/patterns/chessboard_32_{size}x{size}.png"),
        ("Concentric", f"data/patterns/concentric_circles_{size}x{size}.png"),
        ("Noise",      f"data/patterns/gaussian_noise_{size}x{size}.png"),
        ("Mid gray",   f"data/patterns/mid_gray_{size}x{size}.png"),
        ("Gradient",   f"data/patterns/gradient_h_{size}x{size}.png"),
        ("White",      f"data/patterns/white_{size}x{size}.png"),
    ]


# ============================================================
# Implementations to plot
# ============================================================
IMPL_NAMES = [
    "Baseline Row-by-Row",
    "Gen Auto Grid",
    # "Row ColHist",
    # "Row Zigzag",
    # "Column Zigzag",
    # "Column Zigzag w less branching",
    # "Column Zigzag Unroll Twice",
]


# ============================================================
# Hardcoded intop counts — fill in from: make run-perf-vs-input INTOP_COUNT=1
# Each entry maps image label -> impl name -> intop count.
# ============================================================
HARDCODED_INTOPS = {
    "Black": {
        "Baseline Row-by-Row": 2_798_740_180,
        "Gen Auto Grid": 52_468_911_694,
    },
    "Chequered": {
        "Baseline Row-by-Row": 15_548_707_540,
        "Gen Auto Grid": 52_568_911_438,
    },
    "Concentric": {
        "Baseline Row-by-Row": 15_547_935_400,
        "Gen Auto Grid": 52_568_905_382,
    },
    "Noise": {
        "Baseline Row-by-Row": 15_548_658_551,
        "Gen Auto Grid": 52_590_618_220,
    },
    "Mid gray": {
        "Baseline Row-by-Row": 15_498_740_180,
        "Gen Auto Grid": 52_495_567_724,
    },
    "Gradient": {
        "Baseline Row-by-Row": 15_498_760_180,
        "Gen Auto Grid": 52_574_925_914,
    },
    "White": {
        "Baseline Row-by-Row": 28_298_740_180,
        "Gen Auto Grid": 52_668_911_694,
    },
}


# ============================================================
# Algorithm parameters
# ============================================================
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("R", type=int, help="window radius")
parser.add_argument("G", type=int, help="histogram bins (gray levels)")
parser.add_argument(
    "--machine", choices=sorted(HARDWARE_PROFILES), default="apple",
    type=str.lower, help="hardware profile",
)
parser.add_argument("--out-dir", default="out", help="output directory for PDFs")
parser.add_argument(
    "--image-size", type=int, default=IMAGE_SIZE,
    help="image side length to benchmark: 10000 (real run) or 256 (quick test)",
)
parser.add_argument(
    "--intop-count", action="store_true",
    help="parse intop counts from INTOP_COUNTING build output and print copy-pasteable HARDCODED_INTOPS",
)
args = parser.parse_args()

R                     = args.R
G                     = args.G
IMAGE_SIZE            = args.image_size
HARDWARE              = HARDWARE_PROFILES[args.machine]
HARDWARE_LABEL        = HARDWARE["label"]
PEAK_INTOPS_PER_CYCLE = HARDWARE["peak_intops_per_cycle"]
BENCHMARK_IMAGES      = _make_image_list(IMAGE_SIZE)
INTOP_COUNT_MODE      = args.intop_count


USE_LATEX = detect_usable_latex()


# ============================================================
# Terminal colors
# ============================================================
C_RED    = "\033[0;31m"
C_GREEN  = "\033[1;32m"
C_BLUE   = "\033[0;34m"
C_CYAN   = "\033[0;36m"
C_YELLOW = "\033[0;33m"
C_BOLD   = "\033[1m"
C_RESET  = "\033[0m"


# ============================================================
# Work formulas
# ============================================================
def work_row_by_row(N, M, target_val):
    h = min(2 * R + 1, N)
    return N * (2 + h * min(M - 1, R) + M * (13 + target_val) + 2 * h * max(0, M - R - 1))


def work_zigzag(N, M, avg_pixel):
    return (
        min(R + 1, N) * min(R + 1, M)
        + N * (4 + M * (11 + avg_pixel))
        + 2 * max(0, N - R - 1) * min(R + 1, N)
        + 2 * max(0, M - R - 1) * (N * min(2 * R + 1, N) - min(R, N - 1) * (min(R, N - 1) + 1))
    )


WORK_FUNCS = {
    "Baseline Row-by-Row":            lambda N, M, tv: work_row_by_row(N, M, tv),
    "Row Zigzag":                     lambda N, M, tv: work_zigzag(N, M, tv),
    "Column Zigzag":                  lambda N, M, tv: work_zigzag(N, M, tv),
    "Column Zigzag w less branching": lambda N, M, tv: work_zigzag(N, M, tv),
    "Column Zigzag Unroll Twice":     lambda N, M, tv: work_zigzag(N, M, tv),
    # Row ColHist has no analytical formula — uses HARDCODED_INTOPS
}


# ============================================================
# Benchmark runner
# ============================================================
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_BLOCK_RE = re.compile(
    r"->\s*Benchmarking\s+(.+?)\s+\((COLD|WARM)\s+CACHE\)(.*?)"
    r"(?=->\s*Benchmarking|\Z)",
    re.DOTALL,
)
_HW_RE  = re.compile(
    r"Hardware Counter \(Estimated CPU Cycles\):\s*Median\s*:\s*([\d.]+)\s*cycles"
)
_PMU_RE = re.compile(r"ARM PMU \(True CPU Cycles\):\s*Cycles\s*:\s*([\d.]+)")
_DIM_RE = re.compile(r"Dimensions:\s+(\d+)x(\d+)")
# Matches a summary table row that has a numeric Intops column (INTOP_COUNTING build).
# Columns: impl | speedup | cold_cycles | cold_secs | warm_cycles | warm_secs | intops | ...
_TABLE_ROW_RE = re.compile(
    r"^(.+?)\s*\|\s*[\d.]+x\s*\|\s*[\d.]+\s*\|\s*[\d.]+\s*\|\s*[\d.]+\s*\|\s*[\d.]+\s*\|\s*(\d+)\s*\|",
    re.MULTILINE,
)


def run_benchmark(image_path):
    result = subprocess.run(
        ["./build/benchmark", image_path, str(R), str(G)], capture_output=True, text=True
    )
    output = _ANSI_RE.sub("", result.stdout)
    if result.returncode != 0:
        raise RuntimeError(
            f"Benchmark exited with code {result.returncode} for {image_path}.\n"
            f"stderr:\n{result.stderr.strip()}\n"
            f"Hint: if R mismatch, rebuild with AHE_USE_GENERATED_KERNEL=0"
        )
    dim_match = _DIM_RE.search(output)
    if not dim_match:
        raise RuntimeError(
            f"Could not parse dimensions for {image_path}.\n"
            f"stdout:\n{output}\nstderr:\n{result.stderr}"
        )
    # benchmark.c prints "dimensions M×N" (width × height)
    M = int(dim_match.group(1))   # cols / width
    N = int(dim_match.group(2))   # rows / height

    results = {}
    for m in _BLOCK_RE.finditer(output):
        name       = m.group(1).strip()
        cache_type = m.group(2).lower()
        body       = m.group(3)
        hw_match   = _HW_RE.search(body)
        pmu_match  = _PMU_RE.search(body)
        if not hw_match:
            continue
        results.setdefault(name, {})[cache_type] = {
            "hw":  float(hw_match.group(1)),
            "pmu": float(pmu_match.group(1)) if pmu_match else None,
        }

    # Parse intop counts from summary table (only present in INTOP_COUNTING builds).
    intops = {}
    for m in _TABLE_ROW_RE.finditer(output):
        intops[m.group(1).strip()] = int(m.group(2))

    return results, N, M, intops


def best_cycles(run):
    """Return (cycles, tag). Prefers PMU true cycles over HW estimate."""
    if run["pmu"] is not None:
        return run["pmu"], "PMU"
    return run["hw"], "HW"


def empirical_target_val(image_path):
    """Mean pixel value — equals expected CDF loop depth per output pixel."""
    with Image.open(image_path) as img:
        arr = np.asarray(img.convert("L"), dtype=np.uint8)
    return float(arr.mean())


def resolve_work(impl, label, N, M, tv, parsed_intops):
    """Return intop count W for impl, or None if unavailable."""
    if INTOP_COUNT_MODE:
        return parsed_intops.get(impl)
    if label in HARDCODED_INTOPS and impl in HARDCODED_INTOPS[label]:
        return HARDCODED_INTOPS[label][impl]
    if impl in WORK_FUNCS:
        return WORK_FUNCS[impl](N, M, tv)
    return None


# ============================================================
# Plot
# ============================================================
_THUMBNAIL_PX   = 100   # thumbnail is resized to this square before embedding
_THUMBNAIL_ZOOM = 0.65  # display zoom (100 × 0.65 → ~65 display pts, ~0.9 in)
_CROP_PX        = 160   # center-crop this many pixels before resizing;
                        # keeps pattern detail rather than averaging it away

_COLORS  = plt.cm.tab10.colors
_MARKERS = ["o", "s", "^", "D", "v"]


def _load_thumbnail(path):
    with Image.open(path) as img:
        img = img.convert("L")
        w, h = img.size
        c = min(_CROP_PX, w, h)
        left, top = (w - c) // 2, (h - c) // 2
        img = img.crop((left, top, left + c, top + c))
        img = img.resize((_THUMBNAIL_PX, _THUMBNAIL_PX), Image.LANCZOS)
    return np.asarray(img)


def plot_perf_vs_input(data, out_path):
    """
    data: list of dicts with keys: label, path, N, M, perfs
          perfs: {impl_name: intops_per_cycle}
    """
    plt.rcParams.update({"text.usetex": USE_LATEX, "font.family": "serif"})

    n_imgs  = len(data)
    x_ticks = np.arange(n_imgs)

    fig, ax = plt.subplots(figsize=(11, 5.2))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.82, bottom=0.28)

    ax.set_facecolor("#e8e8e8")
    ax.grid(True, axis="y", which="major", ls="-", lw=0.9, color="white", alpha=0.95)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_linewidth(0.7)
        spine.set_color("#aaaaaa")

    ax.axhline(
        PEAK_INTOPS_PER_CYCLE,
        color="#333333", lw=1.3, ls=(0, (5, 3)), zorder=2,
    )
    ax.text(
        n_imgs - 0.52, PEAK_INTOPS_PER_CYCLE,
        (rf"Peak  {PEAK_INTOPS_PER_CYCLE:.1f} intops/cycle"
         if USE_LATEX else
         f"Peak  {PEAK_INTOPS_PER_CYCLE:.1f} intops/cycle"),
        ha="right", va="bottom", fontsize=9.5, color="#333333",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=2),
    )

    for i, impl in enumerate(IMPL_NAMES):
        color  = _COLORS[i % len(_COLORS)]
        marker = _MARKERS[i % len(_MARKERS)]
        ys     = [d["perfs"].get(impl) for d in data]
        xs_ok  = [x for x, y in zip(x_ticks, ys) if y is not None]
        ys_ok  = [y for y in ys if y is not None]

        ax.scatter(
            xs_ok, ys_ok,
            s=85, color=color, marker=marker,
            edgecolors="black", linewidths=0.7, zorder=5,
            label=impl,
        )

    ax.set_xlim(-0.6, n_imgs - 0.4)
    all_perfs = [p for d in data for p in d["perfs"].values()]
    y_top = (max(PEAK_INTOPS_PER_CYCLE * 1.3, max(all_perfs) * 1.3)
             if all_perfs else PEAK_INTOPS_PER_CYCLE * 1.5)
    ax.set_ylim(0, y_top)

    ax.set_xticks(x_ticks)
    ax.set_xticklabels([])            # thumbnails replace tick labels
    ax.tick_params(axis="x", which="both", bottom=False)
    ax.tick_params(axis="y", which="major", labelsize=11, length=4, width=0.8)

    # Title and y-label as horizontal fig.text lines above the axes,
    # matching the style used in roofline.py.
    fig.canvas.draw()
    bbox = ax.get_position()
    if USE_LATEX:
        title = (rf"\textbf{{Performance vs.\ input image}}"
                 rf" --- {HARDWARE_LABEL} "
                 rf"(${IMAGE_SIZE} \times {IMAGE_SIZE}$, $R={R}$, $G={G}$)")
    else:
        title = (f"Performance vs. input image"
                 f"  —  {HARDWARE_LABEL}  "
                 f"({IMAGE_SIZE}×{IMAGE_SIZE}, R={R}, G={G})")
    title_kwargs = {} if USE_LATEX else {"fontweight": "bold"}
    fig.text(bbox.x0, 0.89, title,
             ha="left", va="top", fontsize=13, **title_kwargs)
    fig.text(bbox.x0, 0.854, "Performance [intops/cycle]",
             ha="left", va="top", fontsize=11)

    if len(IMPL_NAMES) > 1:
        ax.legend(
            loc="upper left", fontsize=10,
            framealpha=0.92, edgecolor="#bbbbbb", borderaxespad=0.5,
        )

    for xi, entry in zip(x_ticks, data):
        thumb = _load_thumbnail(entry["path"])

        img_ab = AnnotationBbox(
            OffsetImage(thumb, zoom=_THUMBNAIL_ZOOM, cmap="gray",
                        norm=plt.Normalize(0, 255)),
            xy=(xi, 0),
            xycoords=("data", "axes fraction"),
            xybox=(0, -48),
            boxcoords="offset points",
            frameon=True,
            bboxprops=dict(
                edgecolor="#999999", linewidth=0.7,
                boxstyle="square,pad=0.10", facecolor="white",
            ),
            pad=0.0,
        )
        ax.add_artist(img_ab)

        lbl_ab = AnnotationBbox(
            TextArea(
                entry["label"],
                textprops=dict(ha="center", va="top", fontsize=9.5, color="#111111"),
            ),
            xy=(xi, 0),
            xycoords=("data", "axes fraction"),
            xybox=(0, -94),
            boxcoords="offset points",
            frameon=False,
            pad=0.0,
        )
        ax.add_artist(lbl_ab)

    os.makedirs(args.out_dir, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    print(f"Hardware profile  : {HARDWARE_LABEL}")
    print(f"Peak performance  : {PEAK_INTOPS_PER_CYCLE:.1f} intops/cycle")
    print(f"Implementations   : {', '.join(IMPL_NAMES)}")
    print(f"Images            : {len(BENCHMARK_IMAGES)}")
    if INTOP_COUNT_MODE:
        print(f"{C_YELLOW}[intop-count mode]{C_RESET} intops parsed from benchmark output")
    print()

    data = []
    collected_intops = {}   # label -> {impl: count}  (for intop-count mode printout)

    for label, path in BENCHMARK_IMAGES:
        print(f"{C_CYAN}[{label}]{C_RESET}  {path}")

        if not os.path.exists(path):
            print(f"  {C_RED}[skip]{C_RESET} file not found — run 'make data' first")
            continue

        try:
            tv = empirical_target_val(path)
        except Exception as e:
            print(f"  {C_RED}[skip]{C_RESET} could not read image: {e}")
            continue

        try:
            bench, N, M, parsed_intops = run_benchmark(path)
        except Exception as e:
            print(f"  {C_RED}[skip]{C_RESET} benchmark failed: {e}")
            continue

        perfs = {}
        label_intops = {}
        for impl in IMPL_NAMES:
            if impl not in bench or "cold" not in bench[impl]:
                print(f"  {C_YELLOW}[warn]{C_RESET} {impl!r} not in benchmark output")
                continue

            W = resolve_work(impl, label, N, M, tv, parsed_intops)
            if W is None:
                print(f"  {C_YELLOW}[warn]{C_RESET} no intop count for {impl!r} — "
                      f"add to HARDCODED_INTOPS or run with INTOP_COUNT=1")
                continue

            cycles, src = best_cycles(bench[impl]["cold"])
            perf        = W / cycles
            tag         = f"{C_GREEN}PMU{C_RESET}" if src == "PMU" else f"{C_YELLOW}HW{C_RESET}"
            print(f"  [{tag}] {impl}  "
                  f"tv={tv:.1f}  W={W:,.0f}  cycles={cycles:,.0f}  "
                  f"perf={C_BOLD}{perf:.4f}{C_RESET} intops/cycle")
            perfs[impl] = perf
            label_intops[impl] = int(W)

        if INTOP_COUNT_MODE and label_intops:
            collected_intops[label] = label_intops

        if perfs:
            data.append({"label": label, "path": path, "N": N, "M": M, "perfs": perfs})
        else:
            print(f"  {C_YELLOW}[skip]{C_RESET} no valid measurements")

    if INTOP_COUNT_MODE and collected_intops:
        print(f"\n{C_BLUE}=== Copy-paste into HARDCODED_INTOPS ==={C_RESET}")
        print("HARDCODED_INTOPS = {")
        for lbl, impls in collected_intops.items():
            print(f'    "{lbl}": {{')
            for impl, count in impls.items():
                formatted = f"{count:_}"
                print(f'        "{impl}": {formatted},')
            print("    },")
        print("}")

    if not data:
        print(f"\n{C_RED}[ERROR]{C_RESET} No data collected. "
              f"Ensure images exist ('make data') and binary is built ('make').")
        sys.exit(1)

    print(f"\n{C_BLUE}=== Plotting ==={C_RESET}")
    out_path = os.path.join(args.out_dir, "perf_vs_input.pdf")
    plot_perf_vs_input(data, out_path)
