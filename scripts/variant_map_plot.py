COLORS = ["#3b6fb0", "#e08214", "#4daf4a", "#984ea3", "#d7191c"]
"""
2D map of the AHE auto-selector's chosen kernel variant over the (B, G) plane.

  B = 2R + 1   (window side length)        -> x-axis (linear)
  G            (number of gray levels)     -> y-axis (log2, with a TRUE axis break)

The extreme tier G >= 2^24 is drawn in a separate panel above a real axis break
(diagonal cut marks + physical gap) rather than being squeezed onto the same
continuous log axis. This makes the 2^13 -> 2^24 discontinuity explicit instead
of implying the rows in between are contiguous.
"""

import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
import matplotlib.ticker as ticker
from plot_common import OUT_DIR

# Use a real LaTeX engine for all text. Set this BEFORE any figure is created so
# it applies globally. Every string below is therefore LaTeX source.
matplotlib.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "text.latex.preamble": r"\usepackage{amsmath}",
})

UINT16_MAX = 65535

# Gray-level range shown in the extreme (top) panel, above the axis break.
EXTREME_G_MIN = 2 ** 24       # 16777216
EXTREME_G_MAX = 2 ** 42       # extended to show the full stair / all-red feasibility band

# variant -> integer code (used for the colormap)
VARIANTS = {
    "fused_mask_col": 0,    # fused masked scan-colhist
    "scan_colhist": 1,      # scan-colhist
    "bucket_k3_noc": 2,     # bucket k=3 no-colhist
    "bucket_tiled_col": 3,  # bucketed column-tiled colhist (shape dependent)
    "sparse": 4,            # sparse log G variant for extreme G ranges
}

LABELS = {
    "fused_mask_col": r"Fused scan-colhist",
    "scan_colhist": r"Scan-colhist",
    "bucket_k3_noc": r"Bucket $k{=}3$ no-colhist",
    "bucket_tiled_col": r"Bucketed column-tiled colhist",
    "sparse": r"Sparse value-tree",
}


def _sparse_R_threshold(G):
    """Stair-step boundary for the extreme-G regime, derived from the measured
    crossover points (B = 2R+1):
        G ~ 2^24            -> sparse only for B <= 9   (R <= 4)
        G ~ 2^28            -> sparse for B <= 33        (R <= 16)
        G ~ 2^30 .. 2^32    -> sparse for B <= 65         (R <= 32)
        G ~ 2^32 .. 2^40    -> sparse for B <= 129 (measured ceiling) (R <= 64)
        G >= 2^40           -> no feasible dense-state alternative; sparse everywhere
    Returns the maximum R for which the dense-state competitor (bucket) is still
    used; returns None if sparse must win for *all* R (no feasible alternative).
    """
    if G < 2 ** 28:
        return 4
    elif G < 2 ** 30:
        return 16
    elif G < 2 ** 32:
        return 32
    elif G < 2 ** 40:
        return 64
    else:
        return None


def select_variant(R, G, N, M):
    """Return the auto-selected variant name for window radius R, gray-levels G,
    on an N (rows) x M (cols) image. Assumes use_colhist == True (enough memory)."""
    win_area = (2 * R + 1) ** 2
    uint16_ok = win_area <= UINT16_MAX        # window histogram fits in uint16_t
    fused_or_scan = "fused_mask_col" if uint16_ok else "scan_colhist"

    if G <= 128:
        return fused_or_scan

    if 129 <= G <= 256:
        if G == 256:
            if R <= 32 and M >= 8192 and M >= 16 * N:
                return "bucket_tiled_col"
            if R == 128 and M >= 32768 and M >= 64 * N:
                return "bucket_tiled_col"
        return fused_or_scan

    if 257 <= G <= 512:
        return fused_or_scan

    if 513 <= G <= 1024:
        if R < 16:
            return "bucket_k3_noc"
        return fused_or_scan

    if 1025 <= G <= 2048:
        if R < 32:
            return "bucket_k3_noc"
        if 32 <= R < 64 and uint16_ok:
            return "fused_mask_col"
        return "scan_colhist"          # larger R -> scan, even though uint16 may fit

    if 2049 <= G <= 4096:
        return "scan_colhist" if R >= 128 else "bucket_k3_noc"

    # --- Extreme G Regimes ---
    # Sparse wins over a growing range of B as G grows; beyond G = 2^40 there is
    # no feasible dense-state (bucket) alternative at all, so sparse must be
    # selected regardless of R.
    if G >= EXTREME_G_MIN:
        thresh = _sparse_R_threshold(G)
        if thresh is None or R <= thresh:
            return "sparse"
        return "bucket_k3_noc"

    return "bucket_k3_noc"             # Default fallback for large G


def geom_edges(centers):
    """Geometric-midpoint cell edges for a (sorted) log-axis center array."""
    c = np.asarray(centers, dtype=float)
    edges = np.empty(c.size + 1)
    edges[1:-1] = np.sqrt(c[:-1] * c[1:])
    edges[0] = c[0] * c[0] / edges[1]
    edges[-1] = c[-1] * c[-1] / edges[-2]
    return edges


def build_grids(N, M, R_max=256):
    """Build the main grid (real gray levels 2..2^13) and the extreme strip
    (2^24 .. 2^42) as separate arrays so each can be drawn in its own panel of
    the broken axis."""
    R_vals = np.arange(0, R_max + 1)
    B_edges = np.arange(0, 2 * R_max + 4, 2)

    # Main grid: log-sampled real gray levels up to 2^13 (8192).
    G_base = np.round(np.logspace(np.log2(2), 13, 600, base=2)).astype(int)
    G_vals = np.unique(G_base)
    G_edges = geom_edges(G_vals)

    Z_main = np.empty((G_vals.size, R_vals.size), dtype=int)
    for i, G in enumerate(G_vals):
        for j, R in enumerate(R_vals):
            Z_main[i, j] = VARIANTS[select_variant(int(R), int(G), N, M)]

    # Extreme panel: real log2-sampled gray levels across 2^24 .. 2^42.
    G_ext = np.logspace(np.log2(EXTREME_G_MIN), np.log2(EXTREME_G_MAX),
                        320, base=2)
    G_ext_edges = geom_edges(G_ext)
    Z_ext = np.empty((G_ext.size, R_vals.size), dtype=int)
    for i, G in enumerate(G_ext):
        for j, R in enumerate(R_vals):
            Z_ext[i, j] = VARIANTS[select_variant(int(R), float(G), N, M)]

    return R_vals, B_edges, G_vals, G_edges, G_ext, G_ext_edges, Z_main, Z_ext


def _draw_break_marks(ax_top, ax_bot, d=0.5):
    """Diagonal cut marks straddling the break: bottom edge of the top panel and
    top edge of the bottom panel. Drawn in axes coordinates so they stay put."""
    kwargs = dict(marker=[(-1, -d), (1, d)], markersize=11, linestyle="none",
                  color="k", mec="k", mew=1.1, clip_on=False)
    ax_top.plot([0, 1], [0, 0], transform=ax_top.transAxes, **kwargs)
    ax_bot.plot([0, 1], [1, 1], transform=ax_bot.transAxes, **kwargs)


def plot(N, M, fig, title=""):
    """Render the variant map on `fig` using a broken y-axis (extreme tier on top).
    Returns the legend handles."""
    R_vals, B_edges, G_vals, G_edges, G_ext, G_ext_edges, Z_main, Z_ext = build_grids(N, M)

    cmap = ListedColormap(COLORS)
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5], cmap.N)

    # Top panel spans the extreme tier (2^24..2^42); bottom spans ~12 (2^1..2^13).
    gs = fig.add_gridspec(2, 1, height_ratios=[4, 9], hspace=0.13)
    ax_top = fig.add_subplot(gs[0, 0])
    ax_bot = fig.add_subplot(gs[1, 0], sharex=ax_top)

    mesh_kw = dict(cmap=cmap, norm=norm, shading="flat",
                   antialiased=False, rasterized=True)

    # --- bottom panel: real gray levels 2..2^13 ---
    ax_bot.pcolormesh(B_edges, G_edges, Z_main, **mesh_kw)
    ax_bot.set_yscale("log", base=2)
    ax_bot.set_ylim(G_edges[0], G_edges[-1])
    bot_ticks = [2, 4, 16, 64, 256, 1024, 4096, 8192]
    bot_labels = {2: r"$2^{1}$", 4: r"$2^{2}$", 16: r"$2^{4}$", 64: r"$2^{6}$",
                  256: r"$2^{8}$", 1024: r"$2^{10}$", 4096: r"$2^{12}$",
                  8192: r"$2^{13}$"}
    ax_bot.yaxis.set_major_locator(ticker.FixedLocator(bot_ticks))
    ax_bot.yaxis.set_major_formatter(ticker.FixedFormatter([bot_labels[t] for t in bot_ticks]))
    ax_bot.yaxis.set_minor_locator(ticker.NullLocator())

    # --- top panel: the full extreme range 2^24 .. 2^42 ---
    ax_top.pcolormesh(B_edges, G_ext_edges, Z_ext, **mesh_kw)
    ax_top.set_yscale("log", base=2)
    ax_top.set_ylim(EXTREME_G_MIN, EXTREME_G_MAX)
    top_ticks = [2 ** e for e in range(24, 43, 6)]
    top_labels = [r"$2^{%d}$" % e for e in range(24, 43, 6)]
    ax_top.yaxis.set_major_locator(ticker.FixedLocator(top_ticks))
    ax_top.yaxis.set_major_formatter(ticker.FixedFormatter(top_labels))
    ax_top.yaxis.set_minor_locator(ticker.NullLocator())

    # --- stitch the two panels into one broken axis ---
    ax_bot.spines["top"].set_visible(False)
    ax_top.spines["bottom"].set_visible(False)
    # hide the shared x tick marks/labels on the top panel
    ax_top.tick_params(axis="x", which="both", bottom=False, labelbottom=False)

    _draw_break_marks(ax_top, ax_bot)

    # shared x range
    ax_bot.set_xlim(B_edges[0], B_edges[-1])

    # labels & cosmetics
    ax_bot.set_xlabel(r"$B = 2R + 1$  (window side length)", fontsize=24)
    fig.supylabel(r"$G$  (number of gray levels)", fontsize=24, x=0.015)
    if title:
        ax_top.set_title(title, fontsize=18)
    ax_bot.tick_params(axis="both", labelsize=24)
    ax_top.tick_params(axis="y", labelsize=24)

    # legend handles for whatever variants actually appear in either panel
    present = sorted(np.unique(np.concatenate([Z_main.ravel(), Z_ext.ravel()])))
    handles = [Patch(facecolor=COLORS[v], edgecolor="0.3", label=LABELS[name])
               for name, v in VARIANTS.items() if v in present]
    return ax_bot, handles


def main():
    fig = plt.figure(figsize=(9, 7.3))
    ax_bot, handles = plot(N=10000, M=10000, fig=fig, title="")
    ax_bot.legend(handles=handles, loc="lower right", frameon=True, framealpha=0.95,
                  fontsize=19, title="Selected variant", title_fontsize=19, labelspacing=0.25)
    # Explicit margins: tight_layout/constrained_layout mishandle the unclipped
    # diagonal break markers, so place the panels by hand.
    fig.subplots_adjust(left=0.115, right=0.985, top=0.965, bottom=0.105)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "ahe_variant_map.pdf"
    fig.savefig(out_path, dpi=600)
    print("saved", out_path)

    # ---- validation checking against explicit behavior patterns ----
    checks = [
        (32, 256, 10000, 10000, "fused_mask_col"),
        (128, 4096, 1, 1, "scan_colhist"),
        (64, 4096, 1, 1, "bucket_k3_noc"),
        (4, 16777216, 1, 1, "sparse"),                # G ~ 2^24, B=9  -> sparse
        (5, 16777216, 1, 1, "bucket_k3_noc"),          # G ~ 2^24, B=11 -> just past the tiny sparse strip
        (16, 268435456, 1, 1, "sparse"),               # G ~ 2^28, B=33 -> sparse
        (17, 268435456, 1, 1, "bucket_k3_noc"),        # G ~ 2^28, B=35 -> past sparse strip
        (32, 2 ** 31, 1, 1, "sparse"),                 # G ~ 2^30/2^32, B=65 -> sparse
        (64, 2 ** 33, 1, 1, "sparse"),                 # G >= 2^32, B=129 -> sparse
        (65, 2 ** 33, 1, 1, "bucket_k3_noc"),          # just past measured B=129 ceiling
        (200, 2 ** 41, 1, 1, "sparse"),                # G >= 2^40 -> sparse everywhere (infeasible alt.)
        (32, 256, 512, 32768, "bucket_tiled_col"),
    ]
    ok = True
    for R, G, N, M, exp in checks:
        got = select_variant(R, G, N, M)
        flag = "OK " if got == exp else "XX "
        if got != exp:
            ok = False
        print(f"{flag}R={R:<4} G={G:<12} N={N} M={M}: {got}  (expected {exp})")
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")


if __name__ == "__main__":
    main()
