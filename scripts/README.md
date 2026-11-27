# scripts

Data generation, benchmark sweeps and plotting. Run them from anywhere; paths resolve relative to the repository root, and output goes to `out/` (gitignored). Install the dependencies with `pip install -r requirements.txt`. Plots use LaTeX text when `latex` and cm-super are installed; set `PLOT_NO_LATEX=1` to turn that off.

## Report figures

| Figure | Command | Data source |
|---|---|---|
| Fig. 1, variant selection map | `python3 scripts/variant_map_plot.py` | Policy thresholds in the script. It also self-checks them against expected selections. |
| Fig. 2, scaling in R | no plotting script kept | Sweep CSV, not kept |
| Fig. 3, scaling in G | `python3 scripts/plot_scaling_sweeps.py -i experiment.csv` | Sweep CSV, not kept |
| Fig. 4, roofline | `python3 scripts/roofline.py 32 256 --image-size 4096 --use-hardcoded-intensity --report-style` | Measured (intensity, performance) points stored in the script |
| Fig. 5, wide-image tiling | `python3 scripts/wide_images_plot.py` | Measured cycles/pixel stored in the script |

Figs. 1, 4 and 5 regenerate exactly as they appear in `plots/`. The sweep data behind Figs. 2 and 3 was not kept, so the PDFs in `plots/` are the originals from the report and cannot be regenerated from this repository.

## All scripts

| Script | Purpose |
|---|---|
| `gen_data.py` | Builds `data/`: synthetic patterns, downloaded photos, natural-image mosaics, crops. See `data/README.md`. |
| `roofline.py` | Roofline plot. Runs `make run-bench` and combines cycles with intop counts, or plots stored values (`--use-hardcoded`, `--use-hardcoded-intensity`). Machine profiles: `intel`, `apple`, `skylake`. |
| `performance_plots.py` | Runs `build/benchmark` on every PNG in some directories and plots performance against image area and side length. |
| `perf_vs_input.py` | Performance across input patterns (black, checkerboard, noise, gradient, and so on) with thumbnails. `--intop-count` prints intop counts to paste into the script. |
| `klevel_eval.sh` | Generates, compiles and runs the large-G kernels for a list of G values with correctness against an exact oracle. Configured through environment variables (`N`, `M`, `R`, `GLIST`, `INCLUDE_*`). |
| `klevel_plot.py` | Summarizes `out/klevel_eval_results.txt` and plots runtime against G. |
| `large_roofline_plot.py` | Roofline points from `klevel_eval.sh` output. |
| `nmg_profile.sh` | Linux only. `perf` profile of the bucketed column-histogram kernel and two ablated copies. |
| `variant_map_plot.py`, `plot_scaling_sweeps.py`, `wide_images_plot.py` | Report figures, see above. |
| `plot_common.py` | Shared helpers: repository paths and LaTeX detection. |

Most measurement scripts call `build/benchmark` or `make`, so build first (`make`). Pass `SUDO=sudo` to the `make run-*` targets on macOS for PMU cycle counts.
