# Fast Exact Adaptive Histogram Equalization

A Python code generator that emits C/SIMD kernels for exact sliding-window adaptive histogram equalization (AHE), specialized to the image size, window radius and gray-level count. The best generated kernel runs 10.8× faster than our exact baseline.

![Exact AHE applied to a foggy landscape](assets/hero.gif)

<sub>Input: photo by Steve Carter on [Unsplash](https://unsplash.com/photos/Ixp4YhCKZkI), converted to grayscale. Output: this repository's column-histogram implementation, R = 24, G = 256.</sub>

This was a four-person team project for the Advanced Systems Lab (How to Write Fast Numerical Code) at ETH Zurich, spring 2026. The full write-up is in [`docs/report.pdf`](docs/report.pdf) and the final presentation is in [`docs/slides.pdf`](docs/slides.pdf).

## Results at a glance

All numbers come from the report. Unless noted otherwise they were measured on one isolated P-core of an Intel Core i7-1360P (Raptor Lake) with turbo off, using GCC 13.3.0, `-O3 -fno-tree-vectorize -ffast-math -march=native`, on a natural 8-bit grayscale image, with warm-cache Linux PMU core cycles.

| Result | Value |
|---|---|
| Best generated dense kernel, 4096 × 4096, R = 32, G = 256 | **55.03 cycles/pixel** |
| Speedup over the exact row-by-row baseline (594.56 cycles/pixel) | **10.8×** |
| Speedup over our hand-written AVX2 column-histogram kernel (194.69 cycles/pixel) | **3.5×** |
| Speedup over the baseline on a 10000 × 10000 image | 7.6× |
| Share of the final kernel's runtime spent in the rank/CDF query | 84.1% |
| Column tiling on very wide images (N = 512, M = 131072) | 1.52× over untiled |
| Apple M3 Pro, NEON, 10000 × 10000, R = 128, G = 256 | 16.8× over baseline |

## The problem

For every pixel of an N × M image, AHE looks at the (2R + 1) × (2R + 1) window around it, clipped at the image border, and replaces the pixel by its rank inside that window. Our kernels compute the exact mid-rank used in the generalized AHE formulation of Stark [6]:

```
y = (G - 1) * (2 * #{v < x} + #{v = x}) / (2 * A)
```

where `x` is the center pixel, `v` runs over the window, `A` is the clipped window area and `G` is the number of gray levels. This is exact AHE, not CLAHE or a tile-interpolated approximation. A naive version rebuilds the window histogram for every pixel and costs Θ(NM · max(B², G)) with B = 2R + 1.

In steady state the per-pixel work splits into three terms, and every optimization below targets one of them:

```
W = W_hist (histogram add/sub) + W_rank (rank/CDF query) + W_vert (vertical update)
```

## What is in this repository

The project has five parts. Each section below has one figure and one table from the report.

### 1. Algorithm families and the variant selector

We implemented several exact algorithms with different cost behavior in B and G:

| Family | Idea | Per-image cost |
|---|---|---|
| Row-by-row baseline | Zig-zag traversal, add the entering pixels, remove the leaving ones | Θ(NM · max(B, G)) |
| Dense column histograms | One G-bin histogram per column, adapted from Huang's median filter [7] | Θ(NMG) |
| Tiled column histograms | Same, processed in vertical strips so the column histograms stay in L2 | Θ(NMG) plus halo work |
| Bucketed k-level, no column histograms | Hierarchical bucket histogram, fan-out S ≈ G^(1/k) | O(NM · (R·k + k·G^(1/k))) |
| Sparse value tree | Radix tree with subtree counts, only stores values present in the window | O(NM · B log G) |

The generator's `--auto-select` policy picks one of these from measured crossover points:

![Variant selection map](assets/fig1_variant_map.png)

Dense fused column histograms win for small and moderate G. The plain column-histogram scan takes over when a 32-bit window histogram makes fusion's extra masks unprofitable. The bucketed k = 3 kernel covers large G, and sparse trees cover the extreme range. A partial column-search variant (segment tree of sparse trees) is implemented but stays opt-in because it was slower in every measured cell.

### 2. Optimizing the dense G = 256 path

Starting from the column-histogram family, the generator bakes N, M, R, G, all strides and all integer widths into the emitted kernel as compile-time constants. For R = 32 the window histogram fits in `uint16_t` (at most 4225 per bin) and the column histogram in `uint8_t` (at most 65 per bin), which halves the hot footprint and doubles AVX2 lane count compared to 32-bit bins. The kernel is split into top/interior/bottom row bands and five column phases, so the hot interior loop has no border checks.

The largest single gain came from fusing the rank query into the histogram update: each 16-bin vector is loaded once, updated, stored and accumulated in the same iteration, scanning only the shorter side of the histogram (below or above the center value).

| Step (4096 × 4096, R = 32, G = 256) | Cycles/pixel | Speedup |
|---|---:|---:|
| Exact row-by-row baseline | 594.56 | 1.00× |
| Generated AVX2 column histogram | 88.64 | 6.71× |
| + fused symmetric rank/CDF | 57.40 | 10.36× |
| + vertical unroll 8 (final selected kernel) | 55.03 | 10.80× |

Compiler auto-vectorization alone does not get close. On the same column-histogram structure:

| Implementation | Seconds | Cycles/pixel |
|---|---:|---:|
| Scalar column histogram, no auto-vectorization | 6.411 | 834.67 |
| Scalar column histogram, GCC auto-vectorization | 3.711 | 482.29 |
| Hand-written AVX2 column histogram | 1.499 | 194.69 |
| Generated fused AVX2 column histogram | 0.469 | 60.99 |

### 3. Where the time goes, and what did not work

We compiled the final kernel with each cost term switched off in turn:

| Run | Cycles/pixel | Cost removed |
|---|---:|---:|
| Full kernel | 55.03 | |
| No rank/CDF | 8.74 | 84.1% |
| No vertical update | 48.12 | 12.6% |
| No histogram add/sub | 50.59 | 8.1% |

Rank/CDF dominates, so we tried to make it branchless. It did not help. The branchless-left kernel executes fewer instructions and branches, but IPC drops and L1D misses rise by more than 1.6×:

| Variant | Instructions | IPC | Branches | Branch misses | L1D misses | Time |
|---|---:|---:|---:|---:|---:|---:|
| Fused symmetric (selected) | 21.36 B | 2.20 | 1.79 B | 45.0 M | 746.9 M | 0.509 s |
| Branchless left rank | 19.97 B | 1.91 | 0.62 B | 13.4 M | 1233.8 M | 0.545 s |

Horizontal unrolling by 4 (73.77 cycles/pixel) and an output-scaling lookup table were also slower. Padding the column-histogram stride to 288 bins to avoid cache-set conflicts helped the 16-bit intermediate version by a few percent but changed the final 8-bit version by less than 1%, so it is off.

### 4. Scaling in R and G

These sweeps at N = M = 4096 (120 s timeout; ∞ marks a timeout) show where the dense Θ(G) model stops winning.

![Scaling with window radius](assets/fig2_scaling_R.png)

At G = 256 the column-histogram kernels are nearly flat in R, while the baseline and the bucketed kernel grow with the radius.

![Scaling with gray levels](assets/fig3_scaling_G.png)

At R = 32 the dense kernels grow with G. The bucketed kernel is the lowest finite curve up to G = 2^28, and the sparse value tree takes over around G = 2^31.

| Regime (from the selector and the sweeps) | Selected family |
|---|---|
| G = 256, square or moderately wide image | Fused dense column histograms |
| Larger G where fusion's masks stop paying off | Plain scan column histograms |
| Large G at moderate R | Bucketed k = 3, no column histograms |
| Extreme G (around 2^31 and up) | Sparse value tree |
| Very wide row-major images | Tiled column histograms |

### 5. Roofline and wide images

![Roofline on Intel Raptor Lake](assets/fig4_roofline.png)

With compulsory DRAM traffic Q = 2NM bytes (read the input once, write the output once), every variant sits far to the right of the 9.1 bytes/cycle memory ridge. The baseline is at 141 intops/byte and the final kernel at 262 intops/byte. The remaining gap to the 48 intops/cycle AVX2 roof comes from local histogram traffic and the instruction mix (loads, stores, widening, masking, horizontal reduction), not from DRAM bandwidth. The branchless-rank point shows that a higher intop rate does not mean a faster kernel: it reaches 14.37 intops/cycle but runs slower (0.545 s versus 0.509 s).

| Variant (4096 × 4096, R = 32, G = 256) | Intops/cycle |
|---|---:|
| Baseline row-by-row | 0.47 |
| Scalar column histogram | 0.79 |
| Hand-written AVX2 column histogram | 2.54 |
| Branchless rank diagnostic | 14.37 |

![Tiled versus untiled column histograms on wide images](assets/fig5_wide_tiling.png)

For short, wide images (N = 512, R = 32, G = 256) the M · G column-histogram state eventually spills L2. Tiling into vertical strips costs extra halo work, so it loses at M = 4096 and wins from M = 8192 on, reaching 1.52× at M = 131072.

| M | Untiled (cycles/pixel) | Best tiled (cycles/pixel) |
|---:|---:|---:|
| 4096 | 57.85 | 63.31 |
| 8192 | 67.88 | 62.45 |
| 32768 | 70.36 | 59.38 |
| 131072 | 93.11 | 61.43 |
| 262144 | 97.94 | 72.59 |

## Who built what

This was a team project by Michael Helcig, Matteo Meciani, Adam Mernissi Arifi and Ahmed Tlili. The per-person split below follows the contributions section of the report and the git history.

**My part (Matteo Meciani):**
- Profiled the baseline and the column-histogram kernel and found the bottlenecks in type conversion and in stalls from the histogram data dependency.
- Rank/CDF computation in scalar code and in the generator: left/right (symmetric) summation and multiple accumulators.
- Helped structure the code generator and refactored it into the current `src/generate_ahe` package; added `restrict` qualifiers and fixed type-casting and lane-crossing bugs in the emitted SIMD code.
- Integer-operation counting (`include/intop_counter.h` and the counters in the generator) used for the roofline work coordinate.
- Plotting and analysis scripts: `roofline.py`, `perf_vs_input.py`, `performance_plots.py` and `variant_map_plot.py`.

**Teammates:**
- Michael Helcig: bucketed k-level CDF tree, sparse value tree and partial column search for large G; row-band and column-phase specialization; the 8-bit 32-wide rank path, the fused symmetric kernel and narrowest-safe integer-type selection; column-histogram tiling; NEON ports.
- Adam Mernissi Arifi: dense column-histogram variants, blocking and LUT experiments, branchless and horizontal-unroll variants, wide-image selector policy, roofline and PMU analysis of the final kernel, most of the benchmark harness.
- Ahmed Tlili: row- and column-based baselines, the three-loop border split, column zig-zag traversal, superpages and alignment, AVX2 vectorization, and the first version of the Python code generator.

**Provided or third-party:**
- `include/kperf.h` (Apple PMU access) came with the course material and is derived from public-domain code by YaoYuan. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- ITK's `AdaptiveHistogramEqualizationImageFilter` [4, 5] is used only as a correctness reference in `src/itk_verify.cpp`. ITK and libpng are linked, not included.
- Benchmark photos are downloaded at run time from picsum.photos (Unsplash photos) and are not part of the repository.
- The project topic and the report template came from the course.

## Repository layout

```
src/                 C kernels, benchmark harness, ITK verifier, and the generator package
  generate_ahe/      Python code generator (stdlib only); see src/README.md
include/             public headers, timing and PMU helpers
scripts/             data generation, sweeps and plotting; see scripts/README.md
data/                benchmark inputs (generated or downloaded, not committed); see data/README.md
plots/               report figures as vector PDFs
assets/              PNG versions of the figures, hero GIF, social preview
docs/                final report and presentation slides
Makefile             build, generated-kernel table, run targets
scenarios.mk         named image lists for batch benchmarks
```

## Setup

Requirements: a C11 compiler (GCC was used for all reported numbers), `make`, `libpng`, and Python 3 (tested with 3.13). ITK and Eigen are needed only for the correctness checker.

```bash
# macOS
brew install libpng            # add: itk eigen   for `make verify`
# Ubuntu
sudo apt install build-essential libpng-dev python3-pip

pip install -r requirements.txt
```

Build and run the reported configuration (4096 × 4096, R = 32, G = 256). The generated kernel is specialized to these values at build time, and the first run downloads the benchmark image:

```bash
make BENCH_IMAGE_SIZE=4096 AHE_R=32
make run-bench BENCH_IMAGE_SIZE=4096 AHE_R=32 BENCH_NUM_RUNS=3 BENCH_NUM_WARMUP_RUNS=1
```

The benchmark prints cold- and warm-cache cycles and seconds for each registered implementation. On Apple Silicon, add `SUDO=sudo` to read true core cycles from the PMU. On Linux x86 the harness reads PMU core cycles directly and pins itself to core 6 by default; change that with `CFLAGS_EXTRA=-DAHE_BENCH_CPU=<core>`.

Check correctness against ITK on random images (no data needed):

```bash
make verify
make run-itk RANDOM_ROWS=256 RANDOM_COLS=256 RANDOM_CASES=10
```

Evaluate the large-G kernels (bucketed, sparse, partial search) against an exact oracle:

```bash
GLIST="256 4096 65536" INCLUDE_PARTIAL=1 bash scripts/klevel_eval.sh
```

Generate a single kernel by hand:

```bash
PYTHONPATH=src python3 -m generate_ahe --n 4096 --m 4096 --r 32 --g 256 \
    --auto-select --kernel-name my_kernel --out my_kernel.c
```

Regenerate the report figures whose data is stored in the scripts (Figs. 1, 4 and 5):

```bash
python3 scripts/variant_map_plot.py
python3 scripts/roofline.py 32 256 --image-size 4096 --use-hardcoded-intensity --report-style
python3 scripts/wide_images_plot.py
```

`make help` lists every target and variable.

## Limitations

- The reported numbers are from one Intel Raptor Lake core. Other CPUs will give different absolute numbers and possibly different crossover points in the selector.
- The selector policy is calibrated from a sampled set of (R, G, shape) cells, not a full search.
- Exact AHE amplifies noise in flat regions (visible in the sky of the hero image). That is a property of the method; CLAHE exists to limit it and is out of scope here.

## References

1. D. J. Ketcham, R. W. Lowe, J. W. Weber. *Image enhancement techniques for cockpit displays.* Tech. Rep., Hughes Aircraft Co., 1975.
2. R. Hummel. *Image enhancement by histogram transformation.* Computer Graphics and Image Processing 6(2), 1977.
3. S. M. Pizer et al. *Adaptive histogram equalization and its variations.* Computer Vision, Graphics, and Image Processing 39(3), 1987.
4. Insight Software Consortium. *The ITK Software Guide.* https://itk.org/ItkSoftwareGuide.pdf
5. Insight Software Consortium. *AdaptiveHistogramEqualizationImageFilter documentation.* https://examples.itk.org/src/filtering/imagestatistics/adaptivehistogramequalizationimagefilter/documentation
6. J. A. Stark. *Adaptive image contrast enhancement using generalizations of histogram equalization.* IEEE Transactions on Image Processing 9(5), 2000.
7. T. S. Huang, G. J. Yang, G. Y. Tang. *A fast two-dimensional median filtering algorithm.* IEEE Transactions on Acoustics, Speech, and Signal Processing 27(1), 1979.
8. Intel Corporation. *Intel Intrinsics Guide.* https://www.intel.com/content/www/us/en/docs/intrinsics-guide/
9. S. Williams, A. Waterman, D. Patterson. *Roofline: an insightful visual performance model for multicore architectures.* Communications of the ACM 52(4), 2009.

## License

Our code is released under the [MIT License](LICENSE). Third-party files are excluded and keep their own terms; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
