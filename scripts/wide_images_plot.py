#!/usr/bin/env python3
"""
Plot reference_cycles_per_pixel, best_tiled_cycles_per_pixel, and
free_transpose_cycles_per_pixel vs M.
Styled for a two-column conference paper figure:
  - LaTeX rendering when available (auto-detected, falls back gracefully)
  - Y-axis label rendered as a "subtitle" above the plot (roofline-style)
  - X-axis (M) shown in exponential / power-of-two form
  - Largest speedup highlighted with a vertical double-headed arrow between
    the reference and tiled points where it occurs, labeled with the value
Usage:
    python scripts/wide_images_plot.py
    python scripts/wide_images_plot.py -o out/wide_tiling_sweep.pdf
"""
import argparse
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from plot_common import OUT_DIR, detect_usable_latex

# ============================================================
# Hardcoded data points (from wide_shape_policy_three_lines.csv)
# Columns: M, reference_cycles_per_pixel, best_tiled_cycles_per_pixel,
#          free_transpose_cycles_per_pixel
# ============================================================
HARDCODED_POINTS = [
    (4096,    57.851355, 63.306440, 90.242793),
    (8192,    67.878480, 62.451626, 96.075592),
    (16384,   69.649254, 62.744439, 89.293073),
    (32768,   70.358488, 59.376435, 89.362731),
    (65536,   87.760034, 60.215684, 91.701638),
    (131072,  93.111546, 61.428944, 89.554303),
    (262144,  97.935541, 72.594155, 89.516589),
]


USE_LATEX = detect_usable_latex()


def load_data():
    rows = sorted(HARDCODED_POINTS, key=lambda r: r[0])
    M = [float(r[0]) for r in rows]
    ref = [float(r[1]) for r in rows]
    tiled = [float(r[2]) for r in rows]
    transpose = [float(r[3]) for r in rows]
    return M, ref, tiled, transpose


def exp2_label(m):
    """Format M as a power of two in exponential (mathtext/LaTeX) form."""
    exponent = int(round(np.log2(m)))
    return rf"$2^{{{exponent}}}$"


def format_title():
    if USE_LATEX:
        return r"\textbf{Tiled vs.\ Reference Performance}"
    return "Tiled ColHist Performance"


def make_plot(M, ref, tiled, transpose, out_path, title=None):
    plt.rcParams.update({
        "text.usetex": USE_LATEX,
        "font.family": "serif",
        "font.size": 21,
        "axes.labelsize": 21,
        "xtick.labelsize": 21,
        "ytick.labelsize": 21,
        "legend.fontsize": 21,
        "axes.linewidth": 1.0,
        "lines.linewidth": 2.2,
        "lines.markersize": 7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    f = 21
    # Single-column figure width for typical 2-col conference templates
    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)

    ax.plot(
        M, ref,
        marker="o", color="#d62728", linestyle="-",
        markerfacecolor="white", markeredgewidth=1.8,
        label="Reference",
        zorder=3,
    )
    ax.plot(
        M, tiled,
        marker="s", color="#1f77b4", linestyle="-",
        markerfacecolor="white", markeredgewidth=1.8,
        label="Best tiled",
        zorder=3,
    )
    ax.plot(
        M, transpose,
        marker="^", color="#2ca02c", linestyle="-",
        markerfacecolor="white", markeredgewidth=1.8,
        label="Free transpose",
        zorder=3,
    )

    # X axis in exponential (power-of-two) form
    ax.set_xscale("log", base=2)
    ax.set_xticks(M)
    ax.set_xticklabels([exp2_label(m) for m in M], rotation=0)
    ax.set_xlabel(r"$M$")

    ax.grid(True, which="major", linestyle="--", linewidth=0.6, alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", which="major", length=4, width=1.0)

    ax.legend(frameon=False, loc="best")

    # ---- Largest speedup annotation (reference vs. best tiled) ----
    # speedup defined as reference / tiled (how many times faster the tiled
    # version is relative to the reference at that M)
    speedups = [r / t for r, t in zip(ref, tiled)]
    best_idx = int(np.argmax(speedups))
    best_speedup = speedups[best_idx]
    x_best = M[best_idx]
    y_top = max(ref[best_idx], tiled[best_idx])
    y_bot = min(ref[best_idx], tiled[best_idx])

    ax.annotate(
        "",
        xy=(x_best, y_top-0.5), xycoords="data",
        xytext=(x_best, y_bot+0.5), textcoords="data",
        arrowprops=dict(
            arrowstyle="<->", color="black", lw=2.0,
            shrinkA=0, shrinkB=0,
        ),
        zorder=6,
    )

    speedup_label = rf"${best_speedup:.2f}\times$" if USE_LATEX else f"{best_speedup:.2f}\u00d7"
    y_mid = np.sqrt(y_top * y_bot)  # geometric mean looks centered on log scale
    ax.annotate(
        speedup_label,
        xy=(x_best, y_mid+0.5),
        xytext=(10, 0), textcoords="offset points",
        ha="left", va="center", fontsize=f - 2,
        zorder=7,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5),
    )

    arrow_props = dict(
        arrowstyle="-|>", 
        color="black", 
        lw=1.0, 
        mutation_scale=15, # Controls the size of the arrowhead
    )
    
    # Use axes fraction coordinates (0 to 1) so arrows always align perfectly with the spines
    # Passing clip_on=False ensures the arrowhead can extend slightly past the plot edge
    
    # X-axis arrow (from bottom-left to bottom-right)
    ax.annotate("", xy=(1.05, 0), xytext=(0, 0), xycoords='axes fraction', 
                arrowprops=arrow_props, clip_on=False)
    
    # Y-axis arrow (from bottom-left to top-left)
    ax.annotate("", xy=(0, 1.05), xytext=(0, 0), xycoords='axes fraction', 
                arrowprops=arrow_props, clip_on=False)

    # ---- Title + Y-label rendered as "subtitle" above the axes (roofline-style) ----
    fig.tight_layout(pad=0.4, rect=(0, 0, 1, 0.82))
    fig.canvas.draw()
    bbox = ax.get_position()

    title_kwargs = {} if USE_LATEX else {"fontweight": "bold"}
    fig.text(
        bbox.x0, 0.90,
        title if title else format_title(),
        ha="left", va="top", fontsize=25,
        **title_kwargs,
    )
    fig.text(
        bbox.x0, 0.84,
        "Cycles / pixel",
        ha="left", va="top", fontsize=f,
    )

    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.03)
    print(f"Saved figure to {out_path}")
    print(f"Largest speedup: {best_speedup:.4f}x at M={int(x_best)} "
          f"(reference={ref[best_idx]:.4f}, tiled={tiled[best_idx]:.4f})")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-o", "--output", default=str(OUT_DIR / "wide_tiling_sweep.pdf"),
                    help="Output image path (.pdf recommended for LaTeX; .png also works)")
    p.add_argument("-t", "--title", default=None, help="Optional plot title (overrides default)")
    args = p.parse_args()

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    M, ref, tiled, transpose = load_data()
    make_plot(M, ref, tiled, transpose, args.output, title=args.title)


if __name__ == "__main__":
    print(f"LaTeX rendering: {'enabled' if USE_LATEX else 'disabled (mathtext fallback)'}")
    main()

