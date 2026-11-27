#!/usr/bin/env python3
"""Plot large-image AHE roofline points from klevel_eval output."""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

INTOPS = {
    "fused_best_g256": 8_790_079_771,
    "fused_mask_col": 8_790_079_771,
    "fused_mask_pad_col": 8_790_079_771,
    "auto_grid": 8_790_079_771,
    "scan_colhist": 9_838_229_155,
    "bucket_k3_noc": 7_128_187_470,
}

LABELS = {
    "fused_best_g256": "current best fused",
    "fused_mask_col": "fused natural",
    "fused_mask_pad_col": "fused padded",
    "auto_grid": "auto",
    "scan_colhist": "scan colhist",
    "bucket_k3_noc": "bucket k3 no-colhist",
}

COLORS = {
    "fused_best_g256": "#009E73",
    "fused_mask_col": "#D55E00",
    "fused_mask_pad_col": "#CC79A7",
    "auto_grid": "#0072B2",
    "scan_colhist": "#E69F00",
    "bucket_k3_noc": "#56B4E9",
}

MARKERS = {
    "fused_best_g256": "*",
    "fused_mask_col": "o",
    "fused_mask_pad_col": "s",
    "auto_grid": "D",
    "scan_colhist": "^",
    "bucket_k3_noc": "v",
}

POINT_RE = re.compile(
    r"RESULT G=(?P<G>\d+) R=(?P<R>\d+) N=(?P<N>\d+) M=(?P<M>\d+) "
    r"kernel=(?P<kernel>\S+) ok=(?P<ok>\d+) cyc=(?P<cycles>\d+) "
    r"ms=(?P<ms>[\d.]+)"
)


def no_turbo_status() -> str:
    path = Path("/sys/devices/system/cpu/intel_pstate/no_turbo")
    try:
        value = path.read_text().strip()
    except OSError:
        return "unknown"
    return {"0": "enabled", "1": "disabled"}.get(value, value)


def read_points(result_path: Path, scalar_roof: float) -> list[dict[str, object]]:
    points: list[dict[str, object]] = []
    for line in result_path.read_text().splitlines():
        match = POINT_RE.search(line)
        if not match:
            continue
        row = match.groupdict()
        if row["ok"] != "1":
            continue
        kernel = row["kernel"]
        if kernel not in INTOPS:
            continue
        n = int(row["N"])
        m = int(row["M"])
        cycles = int(row["cycles"])
        intops = INTOPS[kernel]
        bytes_moved = 2 * n * m
        source_path = result_path.resolve()
        try:
            source = str(source_path.relative_to(ROOT))
        except ValueError:
            source = str(result_path)
        points.append(
            {
                "kernel": kernel,
                "label": LABELS[kernel],
                "N": n,
                "M": m,
                "R": int(row["R"]),
                "G": int(row["G"]),
                "cycles": cycles,
                "ms": float(row["ms"]),
                "cyc_per_pix": cycles / (n * m),
                "intops": intops,
                "bytes": bytes_moved,
                "intensity": intops / bytes_moved,
                "perf": intops / cycles,
                "nominal_scalar_ratio": (intops / cycles) / scalar_roof,
                "nominal_vector_fraction": (intops / cycles) / 48.0,
                "source": source,
            }
        )
    return points


def write_csv(points: list[dict[str, object]], csv_path: Path) -> None:
    fields = [
        "kernel",
        "label",
        "N",
        "M",
        "R",
        "G",
        "cycles",
        "ms",
        "cyc_per_pix",
        "intops",
        "bytes",
        "intensity",
        "perf",
        "nominal_scalar_ratio",
        "nominal_vector_fraction",
        "source",
    ]
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(points)


def plot(
    points: list[dict[str, object]],
    out_prefix: Path,
    scalar_roof: float,
    scalar_ref: float | None,
) -> list[Path]:
    mpl_config = out_prefix.parent / ".mplconfig"
    mpl_config.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_config))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    vector_roof = 48.0
    l1_ref_bytes_per_cycle = 96.0
    x_values = [10 ** (-1 + i * (math.log10(600.0) + 1) / 399) for i in range(400)]
    roof_values = [min(vector_roof, l1_ref_bytes_per_cycle * x) for x in x_values]

    fig, ax = plt.subplots(figsize=(9.4, 5.8))
    ax.set_facecolor("#eeeeee")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.plot(x_values, roof_values, color="black", lw=1.7, label="nominal AVX2 roof")
    ax.axhline(vector_roof, color="black", lw=1.1, ls="--", alpha=0.55)
    ax.axhline(scalar_roof, color="#A60000", lw=1.4, ls="-.", alpha=0.9)
    if scalar_ref is not None:
        ax.axhline(scalar_ref, color="#A60000", lw=1.2, ls=":", alpha=0.85)

    for point in sorted(points, key=lambda p: float(p["perf"])):
        ax.scatter(
            float(point["intensity"]),
            float(point["perf"]),
            s=130 if point["kernel"] == "fused_best_g256" else 82,
            marker=MARKERS[str(point["kernel"])],
            color=COLORS[str(point["kernel"])],
            edgecolors="black",
            linewidths=0.45,
            zorder=3,
        )

    best = max(points, key=lambda p: float(p["perf"]))
    best_scalar_ratio = float(best["perf"]) / scalar_roof

    ax.text(
        115,
        scalar_roof * 1.08,
        f"nominal scalar roof: {scalar_roof:g} intops/TSC-cycle",
        ha="left",
        va="bottom",
        fontsize=9,
        color="#A60000",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.78, pad=2),
    )
    if scalar_ref is not None:
        ax.text(
            115,
            scalar_ref * 1.08,
            f"turbo-scaled scalar ref: {scalar_ref:.2f}",
            ha="left",
            va="bottom",
            fontsize=9,
            color="#A60000",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.78, pad=2),
        )
    ax.text(
        115,
        vector_roof * 1.06,
        "nominal AVX2 u16 vector roof: 48",
        ha="left",
        va="bottom",
        fontsize=9,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.78, pad=2),
    )

    ax.set_title(
        f"Large AHE roofline, N=M=4096 R=32 G=256, CPU 6 "
        f"(turbo {no_turbo_status()}, 21-run medians)",
        loc="left",
        fontweight="bold",
    )
    ax.set_xlabel("Operational intensity [generated intops / input+output byte]")
    ax.set_ylabel("Performance [generated intops / TSC cycle]")
    ax.set_xlim(100, 600)
    ax.set_ylim(0.3, 80)
    ax.grid(True, which="both", color="white", lw=0.8)

    handles = [
        Line2D(
            [0],
            [0],
            marker=MARKERS[k],
            linestyle="",
            color=COLORS[k],
            markeredgecolor="black",
            markeredgewidth=0.45,
            label=LABELS[k],
        )
        for k in LABELS
        if any(p["kernel"] == k for p in points)
    ]
    handles.append(
        Line2D([0], [0], color="#A60000", lw=1.4, ls="-.", label="nominal scalar roof")
    )
    if scalar_ref is not None:
        handles.append(
            Line2D([0], [0], color="#A60000", lw=1.2, ls=":", label="turbo-scaled scalar ref")
        )
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5))

    fig.text(
        0.125,
        0.02,
        f"Best: {LABELS[str(best['kernel'])]} "
        f"{float(best['perf']):.2f} intops/TSC-cycle, "
        f"{best_scalar_ratio:.2f}x nominal scalar roof",
        fontsize=9,
    )

    paths = [out_prefix.with_suffix(ext) for ext in (".png", ".pdf", ".svg")]
    for path in paths:
        fig.savefig(path, dpi=220 if path.suffix == ".png" else None, bbox_inches="tight")
    plt.close(fig)
    return paths


def display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out-prefix", type=Path, required=True)
    parser.add_argument("--scalar-roof", type=float, default=5.0)
    parser.add_argument("--scalar-ref", type=float, default=None)
    args = parser.parse_args()

    points = read_points(args.results, args.scalar_roof)
    if not points:
        raise SystemExit(f"no roofline points parsed from {args.results}")
    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_prefix.with_name(args.out_prefix.name + "_points.csv")
    write_csv(points, csv_path)
    image_paths = plot(points, args.out_prefix, args.scalar_roof, args.scalar_ref)

    print(f"wrote {display_path(csv_path)}")
    for path in image_paths:
        print(f"wrote {display_path(path)}")
    best = max(points, key=lambda p: float(p["perf"]))
    print(
        f"best: {best['kernel']} {float(best['perf']):.2f} intops/TSC-cycle, "
        f"{float(best['nominal_scalar_ratio']):.2f}x nominal scalar roof"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
