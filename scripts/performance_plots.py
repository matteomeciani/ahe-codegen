import argparse
import glob
import math
import os
import re
import subprocess
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from plot_common import REPO_ROOT, detect_usable_latex

# Paths below (data/, build/, out/) are relative to the repository root.
os.chdir(REPO_ROOT)


# ============================================================
# Makefile parsing — pull SCALING_MIN / SCALING_MAX so the plot's size
# range follows whatever you set at the top of the Makefile.
#
# Variable lines look like:
#     SCALING_MIN      ?= 256
#     SCALING_MAX      ?= 16384
# (`?=` or `=`, optional spaces, integer RHS).
# ============================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MAKEFILE_PATH = os.path.normpath(os.path.join(SCRIPT_DIR, os.pardir, "Makefile"))

_MAKE_VAR_RE_TMPL = r"^\s*{name}\s*\??=\s*(\d+)\s*(?:#.*)?$"


def parse_makefile_var(name, makefile_path=MAKEFILE_PATH):
    """Return the integer value of `name` in the Makefile, or None if missing."""
    if not os.path.isfile(makefile_path):
        return None
    pat = re.compile(_MAKE_VAR_RE_TMPL.format(name=re.escape(name)), re.MULTILINE)
    with open(makefile_path) as f:
        m = pat.search(f.read())
    return int(m.group(1)) if m else None


# ============================================================
# Hardware profiles
# ============================================================
HARDWARE_PROFILES = {
    "apple": {
        "label": "Apple M1",
        "cpu_freq_ghz": 3.228,
        "peak_intops_per_cycle": 4.0,
        "mem_bw_gb_per_s": 68.0,
    },
    "intel": {
        "label": "Intel Raptor Lake-P P-core",
        "cpu_freq_ghz": 3.790,
        "peak_intops_per_cycle": 5.0,
        "mem_bw_gb_per_s": 34.4,
    },
}


# ============================================================
# Aspect-ratio classification
#
# gen_data.py's gen_scaling sweep produces three aspects at matched area:
#   1:1 (square), 4:1 (wide), 1:4 (tall). We classify by w/h ratio with a
#   small relative tolerance so rounding in hw() doesn't reject anything.
# Other aspect ratios (4:3, 16:9, ...) are intentionally excluded so the
# overlap visualization stays clean.
# ============================================================
ASPECT_TARGETS = {
    "square": 1.0,
    "wide":   4.0,
    "tall":   0.25,
}
ASPECT_REL_TOL = 0.05

ASPECT_DISPLAY = {
    "square": "Square (1:1)",
    "wide":   "Wide (4:1)",
    "tall":   "Tall (1:4)",
}

ASPECT_STYLE = {
    "square": ("o", "#1f77b4"),  # blue
    "wide":   ("s", "#d62728"),  # red
    "tall":   ("^", "#2ca02c"),  # green
}


def classify_aspect(w, h):
    r = w / h
    for name, target in ASPECT_TARGETS.items():
        if abs(r - target) / target <= ASPECT_REL_TOL:
            return name
    return None


# ============================================================
# Algorithm parameters / CLI
# ============================================================
parser = argparse.ArgumentParser(
    description="AHE aspect-ratio independence plot: runtime vs image area, "
                "grouped by aspect (square / wide / tall)."
)
parser.add_argument("R", type=int, help="window radius")
parser.add_argument("G", type=int, help="histogram bins (gray levels)")
parser.add_argument(
    "--machine",
    choices=sorted(HARDWARE_PROFILES),
    default="apple",
    type=str.lower,
    help="hardware profile to use",
)
parser.add_argument(
    "--impl",
    default="Baseline Row-by-Row",
    help="benchmark impl name to plot (must match `make run-bench` output)",
)
parser.add_argument(
    "--data-dirs",
    nargs="+",
    default=["data/crops_doubling"],
    help="directories to scan for the natural images produced by "
         "gen_data.py's gen_scaling sweep (default: data/crops_doubling)",
)
parser.add_argument(
    "--scaling-min",
    type=int,
    default=None,
    help="minimum base side length to include (defaults to SCALING_MIN in the Makefile)",
)
parser.add_argument(
    "--scaling-max",
    type=int,
    default=None,
    help="maximum base side length to include (defaults to SCALING_MAX in the Makefile)",
)
parser.add_argument(
    "--out-dir",
    default="out",
    help="output directory for the PDF figures",
)
args = parser.parse_args()

# Resolve scaling bounds: CLI > Makefile > permissive fallback.
SCALING_MIN = (
    args.scaling_min
    if args.scaling_min is not None
    else parse_makefile_var("SCALING_MIN")
)
SCALING_MAX = (
    args.scaling_max
    if args.scaling_max is not None
    else parse_makefile_var("SCALING_MAX")
)
if SCALING_MIN is None:
    SCALING_MIN = 1
    print(f"[warn] SCALING_MIN not found in {MAKEFILE_PATH}; defaulting to 1",
          file=sys.stderr)
if SCALING_MAX is None:
    SCALING_MAX = 10**9
    print(f"[warn] SCALING_MAX not found in {MAKEFILE_PATH}; defaulting to 1e9",
          file=sys.stderr)

R = args.R
G = args.G
HARDWARE = HARDWARE_PROFILES[args.machine]
HARDWARE_LABEL = HARDWARE["label"]
CPU_FREQ_GHZ = HARDWARE["cpu_freq_ghz"]
PEAK_INTOPS_PER_CYCLE = HARDWARE["peak_intops_per_cycle"]
MEM_BW_GB_PER_S = HARDWARE["mem_bw_gb_per_s"]
BYTES_PER_CYCLE = MEM_BW_GB_PER_S / CPU_FREQ_GHZ
IMPL_NAME = args.impl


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
C_DIM    = "\033[2m"
C_RESET  = "\033[0m"


# ============================================================
# Work formula (matches roofline.py work_row_by_row)
# ============================================================
def work_row_by_row(N, M, R, G, target_val):
    h = min(2 * R + 1, N)
    return (
        N * (2 + h * min(M - 1, R)
        + M * (13 + target_val)
        + 2 * h * max(0, M - R - 1))
    )


def empirical_target_val(image_path):
    with Image.open(image_path) as img:
        arr = np.asarray(img.convert("L"), dtype=np.uint8)
    return float(arr.mean())


# ============================================================
# Benchmark runner (regex identical to roofline.py)
# ============================================================
_BLOCK_RE = re.compile(
    r"->\s*Benchmarking\s+(.+?)\s+\((COLD|WARM)\s+CACHE\)(.*?)"
    r"(?=->\s*Benchmarking|\Z)",
    re.DOTALL,
)
_HW_RE  = re.compile(r"Hardware Counter \(Estimated CPU Cycles\):\s*Median\s*:\s*([\d.]+)\s*cycles")
_PMU_RE = re.compile(r"ARM PMU \(True CPU Cycles\):\s*Cycles\s*:\s*([\d.]+)")
_DIM_RE = re.compile(r"Dimensions:\s+(\d+)x(\d+)")


def run_benchmark(image_path):
    cmd = ["./build/benchmark", image_path, str(R), str(G)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    output = result.stdout

    dim_match = _DIM_RE.search(output)
    if not dim_match:
        raise RuntimeError(
            f"Could not parse image dimensions from benchmark output for "
            f"{image_path}.\n--- stdout ---\n{output}\n--- stderr ---\n"
            f"{result.stderr}"
        )
    rows = int(dim_match.group(1))
    cols = int(dim_match.group(2))

    results = {}
    for m in _BLOCK_RE.finditer(output):
        name = m.group(1).strip()
        cache_type = m.group(2).lower()
        body = m.group(3)

        hw_match = _HW_RE.search(body)
        pmu_match = _PMU_RE.search(body)
        if not hw_match:
            continue

        results.setdefault(name, {})[cache_type] = {
            "hw":  float(hw_match.group(1)),
            "pmu": float(pmu_match.group(1)) if pmu_match else None,
        }
    return results, rows, cols


def cycles_from_run(run):
    if run["pmu"] is not None:
        return run["pmu"], "PMU"
    return run["hw"], "HW"


# ============================================================
# Image discovery
#
# gen_scaling writes `crop_<w>x<h>.png`. Each scaling step has base `n`,
# producing one square (n×n) and two rectangles with the same area (n²).
# We recover the base from sqrt(w*h) and keep images with
# SCALING_MIN <= base <= SCALING_MAX (within ±5% to absorb hw() rounding).
# ============================================================
_DIM_FROM_NAME_RE = re.compile(r"_(\d+)x(\d+)\.png$")
SCALING_REL_TOL = 0.05


def _base_from_dims(w, h):
    """Approximate the gen_scaling base `n` for an image of size (w, h)."""
    return math.sqrt(w * h)


def discover_images(data_dirs, scaling_min, scaling_max):
    """Return list of (path, width, height) for every PNG under `data_dirs`,
    keeping only those that:
      (a) have aspect 1:1 / 4:1 / 1:4, and
      (b) have base side length in [scaling_min, scaling_max] (with ±5% slack)."""
    out = []
    lo = scaling_min * (1 - SCALING_REL_TOL)
    hi = scaling_max * (1 + SCALING_REL_TOL)
    for d in data_dirs:
        if not os.path.isdir(d):
            print(f"  {C_YELLOW}[warn]{C_RESET} skipping missing dir: {d}")
            continue
        for path in sorted(glob.glob(os.path.join(d, "*.png"))):
            m = _DIM_FROM_NAME_RE.search(os.path.basename(path))
            if m:
                w, h = int(m.group(1)), int(m.group(2))
            else:
                with Image.open(path) as img:
                    w, h = img.size
            if classify_aspect(w, h) is None:
                continue
            base = _base_from_dims(w, h)
            if not (lo <= base <= hi):
                continue
            out.append((path, w, h))
    return out


# ============================================================
# Plotting helpers
# ============================================================
def _format_title(text):
    if USE_LATEX:
        safe = text.replace("_", r"\_")
        return rf"\textbf{{{safe}}}"
    return text


def _apply_common_style(ax):
    ax.set_facecolor("#d0d0d0")
    ax.grid(True, which="both", ls="-", lw=0.8, color="white", alpha=0.8)
    ax.tick_params(axis="both", which="major", labelsize=12, length=6, width=1.5)


def _save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=600, bbox_inches="tight")
    print(f"\nSaved: {path}")


# ============================================================
# Aspect-ratio independence plot: runtime vs area
# ============================================================
def plot_runtime_vs_area_aspects(points_by_aspect, out_path):
    """One curve per aspect (square / wide / tall). If the implementation is
    aspect-ratio agnostic the three curves overlap; runtime should grow ~linearly
    with area, so a log–log plot shows a slope-1 trend."""
    plt.rcParams.update({"text.usetex": USE_LATEX, "font.family": "serif"})

    fig, ax = plt.subplots(figsize=(8, 6))
    _apply_common_style(ax)

    all_areas, all_cycles = [], []

    for aspect in ("square", "wide", "tall"):
        pts = points_by_aspect.get(aspect, [])
        if not pts:
            continue
        marker, color = ASPECT_STYLE[aspect]
        label = ASPECT_DISPLAY[aspect]

        areas  = np.array([p["area"]   for p in pts], dtype=float)
        cycles = np.array([p["cycles"] for p in pts], dtype=float)
        all_areas.extend(areas)
        all_cycles.extend(cycles)

        # Median per area bucket → trend line that survives multiple images per area.
        unique_areas = np.unique(areas)
        medians = np.array([np.median(cycles[areas == a]) for a in unique_areas])
        order = np.argsort(unique_areas)
        ax.plot(unique_areas[order], medians[order],
                "-", color=color, lw=1.4, alpha=0.55, zorder=3)

        ax.scatter(areas, cycles, marker=marker, s=60,
                   facecolor=color, edgecolor="black", linewidths=0.5,
                   alpha=0.9, label=label, zorder=5)

    if not all_areas:
        print(f"{C_YELLOW}[warn]{C_RESET} no points to plot")
        return

    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)

    # Ideal slope-1 reference (anchored at the smallest area median for visibility).
    a_min, a_max = min(all_areas), max(all_areas)
    c_anchor = np.median([c for a, c in zip(all_areas, all_cycles) if a == a_min])
    xs_ref = np.array([a_min, a_max], dtype=float)
    ys_ref = c_anchor * (xs_ref / a_min)
    ax.plot(xs_ref, ys_ref, "--", color="black", lw=1.0, alpha=0.5,
            zorder=2, label=r"$\propto N\!\cdot\!M$ (linear)")

    ax.set_xlim(a_min * 0.7, a_max * 1.4)
    ax.set_ylim(min(all_cycles) * 0.6, max(all_cycles) * 1.6)

    ax.set_xlabel(r"Image area $N \cdot M$ [pixels]", fontsize=14)
    ax.legend(loc="lower right", fontsize=11, framealpha=0.9)

    plt.subplots_adjust(top=0.82)
    fig.canvas.draw()
    bbox = ax.get_position()
    title = (f"Runtime vs Area (aspect-ratio independence) --- "
             f"{HARDWARE_LABEL} --- {IMPL_NAME} (R={R}, G={G})")
    title_kwargs = {} if USE_LATEX else {"fontweight": "bold"}
    fig.text(bbox.x0, 0.89, _format_title(title),
             ha="left", va="top", fontsize=14, **title_kwargs)
    fig.text(bbox.x0, 0.854, r"Runtime [cycles]",
             ha="left", va="top", fontsize=12)

    _save(fig, out_path)


# ============================================================
# Main
# ============================================================
def main():
    print(f"Using hardware profile: {HARDWARE_LABEL}")
    print(f"  CPU frequency       : {CPU_FREQ_GHZ:.3f} GHz")
    print(f"  Peak intops/cycle   : {PEAK_INTOPS_PER_CYCLE:.2f}")
    print(f"  Memory bandwidth    : {MEM_BW_GB_PER_S:.1f} GB/s")
    print(f"  Bytes/cycle         : {BYTES_PER_CYCLE:.4f}")
    print(f"  Implementation      : {IMPL_NAME}")
    print(f"  Scaling base range  : [{SCALING_MIN}, {SCALING_MAX}] "
          f"(from {'CLI/Makefile'})")
    print(f"  Text rendering      : {'LaTeX' if USE_LATEX else 'matplotlib (latex not found)'}")
    print()

    images = discover_images(args.data_dirs, SCALING_MIN, SCALING_MAX)
    if not images:
        print(f"{C_RED}[ERROR]{C_RESET} No images with aspect 1:1 / 4:1 / 1:4 "
              f"and base in [{SCALING_MIN}, {SCALING_MAX}] found in: "
              f"{args.data_dirs}")
        print(f"  Run `make data-scaling` (which calls gen_data.py's "
              f"gen_scaling) to generate the natural-image sweep.")
        sys.exit(1)

    print(f"{C_CYAN}Discovered {len(images)} matching images "
          f"across {len(args.data_dirs)} directories.{C_RESET}")

    points_by_aspect = {"square": [], "wide": [], "tall": []}

    for idx, (path, w_name, h_name) in enumerate(images, 1):
        aspect = classify_aspect(w_name, h_name)
        print(f"\n{C_CYAN}[{idx}/{len(images)}]{C_RESET} {path} "
              f"({w_name}x{h_name}) [{aspect}]")

        try:
            tv = empirical_target_val(path)
        except Exception as e:
            print(f"  {C_YELLOW}[skip]{C_RESET} could not read pixels: {e}")
            continue

        try:
            bench, N, M = run_benchmark(path)
        except Exception as e:
            print(f"  {C_YELLOW}[skip]{C_RESET} benchmark failed: {e}")
            continue

        if IMPL_NAME not in bench or "cold" not in bench[IMPL_NAME]:
            print(f"  {C_YELLOW}[skip]{C_RESET} impl '{IMPL_NAME}' "
                  f"(cold) not in benchmark output. "
                  f"Available: {sorted(bench)}")
            continue

        cycles, src = cycles_from_run(bench[IMPL_NAME]["cold"])
        W = work_row_by_row(N, M, R, G, target_val=tv)
        perf = W / cycles
        area = N * M

        tag = f"{C_GREEN}PMU{C_RESET}" if src == "PMU" else f"{C_YELLOW}HW{C_RESET}"
        print(f"  [{tag}] N={N} M={M} area={area:,} target_val={tv:.2f}")
        print(f"        cycles={cycles:,.0f}  W={W:,.0f}  "
              f"perf={C_BOLD}{perf:.4f}{C_RESET} intop/cycle")

        points_by_aspect[aspect].append({
            "path": path, "N": N, "M": M, "area": area,
            "target_val": tv, "cycles": cycles, "W": W, "perf": perf,
            "label": os.path.basename(path),
        })

    print(f"\n{C_BLUE}=== Summary ==={C_RESET}")
    for aspect in ("square", "wide", "tall"):
        print(f"  {aspect:<6}: {len(points_by_aspect[aspect])} points")

    if any(points_by_aspect.values()):
        plot_runtime_vs_area_aspects(
            points_by_aspect,
            os.path.join(args.out_dir, "runtime_vs_area.pdf"),
        )
    else:
        print(f"{C_YELLOW}[warn]{C_RESET} no points collected; nothing to plot")


if __name__ == "__main__":
    main()
