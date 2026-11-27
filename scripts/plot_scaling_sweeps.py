#!/usr/bin/env python3
"""
Plot the scaling-sweep panels using dynamic data from experiment.csv,
plotting plot_runtime_s with separate ceiling roofs for each side of the break.
"""
import argparse
import math
import os
import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import ConnectionPatch
from plot_common import OUT_DIR, detect_usable_latex

INF = float("inf")

KERNEL_STYLE = {
    "Baseline":        dict(color="#d62728", marker="o"),
    "Fused colhist":   dict(color="#1f77b4", marker="s"),
    "Scan-colhist":    dict(color="#2ca02c", marker="^"),
    "Bucket k=3 no-colhist": dict(color="#9467bd", marker="D"),
    "Sparse value tree":     dict(color="#ff7f0e", marker="v"),
}


USE_LATEX = detect_usable_latex()

BASE_RCPARAMS = {
    "text.usetex": USE_LATEX,
    "font.family": "serif",
    "font.size": 13,
    "axes.labelsize": 22,
    "xtick.labelsize": 20,
    "ytick.labelsize": 22,
    "legend.fontsize": 18,
    "axes.linewidth": 1.0,
    "lines.linewidth": 2.0,
    "lines.markersize": 6.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}

INFINITY_SYMBOL = r"$\infty$"


def exp2_label(exp):
    return rf"$2^{{{exp}}}$"


def build_full_series(xs, values, cap):
    fxs, fys, capped_idx = [], [], []
    for x, v in zip(xs, values):
        if v is None:
            continue
        fxs.append(x)
        if isinstance(v, tuple):
            fys.append(cap)
            capped_idx.append(len(fxs) - 1)
        else:
            fys.append(v)
    return fxs, fys, capped_idx


def plot_series_with_cap(ax, xs, values, color, marker, label, cap):
    fxs, fys, capped_idx = build_full_series(xs, values, cap)
    if not fxs:
        return set()

    ax.plot(fxs, fys, "-", color=color, linewidth=2.0, zorder=3, label=label)

    capped_set = set(capped_idx)
    real_x = [x for i, x in enumerate(fxs) if i not in capped_set]
    real_y = [y for i, y in enumerate(fys) if i not in capped_set]
    cap_x = [fxs[i] for i in capped_idx]
    cap_y = [fys[i] for i in capped_idx]

    if real_x:
        ax.scatter(real_x, real_y, color=color, marker=marker, s=42,
                    zorder=4, edgecolors=color, linewidths=1.0)
    if cap_x:
        ax.scatter(cap_x, cap_y, facecolors="white", edgecolors=color,
                    marker="o", s=110, linewidths=2.2, zorder=5)

    return set(cap_x)


def draw_cap_line_and_infinities(ax, cap, capped_x_union, fontsize=22):
    if cap is None:
        return
    ax.axhline(cap, color="#d62728", linestyle="--", linewidth=1.3,
               alpha=0.85, zorder=1)
    for x in sorted(capped_x_union):
        ax.annotate(
            INFINITY_SYMBOL, xy=(x, cap), xytext=(0, 7),
            textcoords="offset points", ha="center", va="bottom",
            fontsize=fontsize, fontweight="bold", color="black", zorder=7,
        )


def _draw_break_marks_x(ax_left, ax_right, d=0.5):
    kwargs = dict(marker=[(-d, -1), (d, 1)], markersize=14, linestyle="none",
                  color="k", mec="k", mew=1.2, clip_on=False)
    ax_left.plot([1, 1], [0, 1], transform=ax_left.transAxes, **kwargs)
    ax_right.plot([0, 0], [0, 1], transform=ax_right.transAxes, **kwargs)


def add_subtitle(fig, ax, title, ylabel, title_y=1.01, ylabel_y=0.955,
                  title_fs=28, ylabel_fs=25):
    fig.canvas.draw()
    bbox = ax.get_position()
    title_kwargs = {} if USE_LATEX else {"fontweight": "bold"}

    fig.text(bbox.x0, title_y, title, ha="left", va="top",
              fontsize=title_fs, **title_kwargs)
    fig.text(bbox.x0, ylabel_y, ylabel, ha="left", va="top", fontsize=ylabel_fs)


# ============================================================
# CSV Data Parser
# ============================================================
def load_data_from_csv(csv_path):
    """Parses experiment.csv into structured dictionaries for the G sweeps."""
    g_main = {"G_exp": []}
    g_extreme = {"G_exp": []}
    
    with open(csv_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            panel = row["panel"]
            family = row["family"]
            status = row["status"]
            g_exp = int(row["G_exp"])
            
            # Parse runtime value
            try:
                val = float(row["plot_runtime_s"]) if row["plot_runtime_s"] else None
            except ValueError:
                val = None
                
            if status != "ok":
                val = (INF, status)
                
            if panel == "main_G_sweep":
                if g_exp not in g_main["G_exp"]:
                    g_main["G_exp"].append(g_exp)
                if family not in g_main:
                    g_main[family] = {}
                g_main[family][g_exp] = val
                
            elif panel == "extreme_G_4096":
                if g_exp not in g_extreme["G_exp"]:
                    g_extreme["G_exp"].append(g_exp)
                if family not in g_extreme:
                    g_extreme[family] = {}
                g_extreme[family][g_exp] = val

    # Sort exponents and build arrays matching the sequential ordering
    for dataset in (g_main, g_extreme):
        dataset["G_exp"].sort()
        exps = dataset["G_exp"]
        for k in list(dataset.keys()):
            if k == "G_exp":
                continue
            dataset[k] = [dataset[k].get(e, None) for e in exps]
            
    return g_main, g_extreme


# ============================================================
# Main Broken Axis Plotting Function
# ============================================================
def plot_g_sweep_broken(g_main, g_extreme, title, out_path, figsize=(11, 6.7)):
    plt.rcParams.update(BASE_RCPARAMS)
    fig = plt.figure(figsize=figsize, dpi=300)
    
    # Grid allocation: width_ratios=[1, 1] splits space evenly between panels
    gs = fig.add_gridspec(1, 2, width_ratios=[1.2, 0.8], wspace=0.06)
    ax_l = fig.add_subplot(gs[0, 0])
    ax_r = fig.add_subplot(gs[0, 1], sharey=ax_l)

    arrow_props = dict(arrowstyle="-|>", color="black", lw=1.0, mutation_scale=15)
    ax_l.annotate("", xy=(0, 1.05), xytext=(0, 0), xycoords="axes fraction",
                  arrowprops=arrow_props, clip_on=False)
    ax_r.annotate("", xy=(1.05, 0), xytext=(0, 0), xycoords="axes fraction",
                  arrowprops=arrow_props, clip_on=False)

    g_main_exp = g_main["G_exp"]
    g_ext_exp = g_extreme["G_exp"]
    main_xs = [float(2 ** e) for e in g_main_exp]
    
    # Generate linear index positions for the right plot to enforce equal spatial layout
    ext_plot_xs = np.arange(len(g_ext_exp))

    main_series = {k: v for k, v in g_main.items() if k != "G_exp"}
    ext_series = {k: v for k, v in g_extreme.items() if k != "G_exp"}

    # Set distinct independent ceilings (roofs) as requested
    cap_l = 120.0
    cap_r = 1500.0

    # Plot left panel
    capped_union_l = set()
    for name, values in main_series.items():
        style = KERNEL_STYLE[name]
        capped_union_l |= plot_series_with_cap(ax_l, main_xs, values, style["color"],
                                                style["marker"], name, cap_l)
        
    # Plot right panel (using sequential coordinates instead of real values)
    capped_union_r = set()
    for name, values in ext_series.items():
        style = KERNEL_STYLE[name]
        lbl = name if name not in main_series else None
        capped_union_r |= plot_series_with_cap(ax_r, ext_plot_xs, values, style["color"],
                                                style["marker"], lbl, cap_r)

    # Apply scales (Left stays log scale, Right shifts to linear coordinates)
    ax_l.set_xscale("log", base=2)
    ax_r.set_xscale("linear")
    
    for ax in (ax_l, ax_r):
        ax.set_yscale("log")
        
    # Enforce strict identical y-axis boundaries scaling cleanly up to upper roof headroom
    shared_ymin = min(ax_l.get_ylim()[0], ax_r.get_ylim()[0])
    shared_ymax = cap_r * 1.35
    ax_l.set_ylim(bottom=shared_ymin, top=shared_ymax)
    ax_r.set_ylim(bottom=shared_ymin, top=shared_ymax)

    # Draw independent cap roofs per panel side
    draw_cap_line_and_infinities(ax_l, cap_l, capped_union_l & set(main_xs))
    draw_cap_line_and_infinities(ax_r, cap_r, capped_union_r & set(ext_plot_xs))

    # =========================================================================
    # LINK THE TWO HALVES OF "Bucket k=3 no-colhist" WITH A PURPLE DASHED LINE
    # =========================================================================
    left_x = main_xs[-1]
    left_y = main_series["Bucket k=3 no-colhist"][-1]
    right_x = ext_plot_xs[0]  # Connects directly to the first linear index on the right
    right_y = ext_series["Bucket k=3 no-colhist"][0]

    con = ConnectionPatch(
        xyA=(left_x, left_y), coordsA=ax_l.transData,
        xyB=(right_x, right_y), coordsB=ax_r.transData,
        color=KERNEL_STYLE["Bucket k=3 no-colhist"]["color"],
        linestyle="--",
        linewidth=2.0,
        zorder=2
    )
    fig.add_artist(con)

    # Axis ticks and bounds tuning
    ax_l.set_xticks(main_xs)
    ax_l.set_xticklabels([exp2_label(e) for e in g_main_exp], fontsize=22)
    
    # Map the linear plot points back to their mathematical labels
    ax_r.set_xticks(ext_plot_xs)
    ax_r.set_xticklabels([exp2_label(e) for e in g_ext_exp], fontsize=22)

    ax_l.set_xlim(main_xs[0] / 1.3, main_xs[-1] * 1.6)
    # Give clear even breathing room on the outer bounds of the linear index
    ax_r.set_xlim(ext_plot_xs[0] - 0.4, ext_plot_xs[-1] + 0.4)

    fig.supxlabel(r"$G$", fontsize=25, y=0.00)

    ax_l.spines["right"].set_visible(False)
    ax_r.spines["left"].set_visible(False)
    ax_r.tick_params(axis="y", which="both", left=False, labelleft=False)
    _draw_break_marks_x(ax_l, ax_r)

    for ax in (ax_l, ax_r):
        ax.grid(True, which="major", linestyle="--", linewidth=0.6, alpha=0.5)
        ax.grid(True, which="minor", linestyle=":", linewidth=0.3, alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.tick_params(axis="both", which="major", length=4, width=1.0)
    ax_r.spines["right"].set_visible(False)

    # Reconstruct combined legend
    handles, labels = ax_l.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    for h, l in zip(h2, l2):
        if l not in labels:
            handles.append(h)
            labels.append(l)
    ax_r.legend(handles, labels, frameon=True, facecolor="white", edgecolor="none",
                framealpha=0.92, loc="lower right", ncol=1, labelspacing=0.3,
                handletextpad=0.1)

    fig.tight_layout(pad=0.4, rect=(0, 0.02, 1, 0.86))
    add_subtitle(fig, ax_l, title, "Plot Runtime (s)")

    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.05)
    print(f"Saved figure to {out_path}")


def format_title(text):
    if USE_LATEX:
        return rf"\textbf{{{text}}}"
    return text


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-i", "--input", default="experiment.csv", help="Path to input metrics CSV")
    p.add_argument("-o", "--outdir", default=str(OUT_DIR), help="Output directory")
    p.add_argument("--ext", default="pdf", choices=["pdf", "png"], help="Extension")
    args = p.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    
    if not os.path.exists(args.input):
        print(f"Error: {args.input} not found.")
        return

    # Parse dataset dynamically from your uploaded file
    g_main, g_extreme = load_data_from_csv(args.input)

    plot_g_sweep_broken(
        g_main,
        g_extreme,
        format_title("Scaling with Histogram Resolution $G$ ($R{=}32$)") if USE_LATEX
        else "Scaling with Histogram Resolution G",
        os.path.join(args.outdir, f"scaling_G_sweep_broken.{args.ext}"),
    )


if __name__ == "__main__":
    main()