# Fast Exact Adaptive Histogram Equalization

We implemented a code generator for exact adaptive histogram equalization (AHE), which adjusts each pixel’s intensity based on its rank within a surrounding window.

![Exact AHE applied to a foggy landscape](assets/hero.gif)

<sub>Input: photo by Steve Carter on [Unsplash](https://unsplash.com/photos/Ixp4YhCKZkI), converted to grayscale. Output: this repository's column-histogram implementation, R = 24, G = 256.</sub>

This was a four-person team project for the Advanced Systems Lab (How to Write Fast Numerical Code) at ETH Zurich, spring 2026. The full write-up is in [`docs/report.pdf`](docs/report.pdf) and the final presentation is in [`docs/slides.pdf`](docs/slides.pdf).

## What is in this repository

The repository includes a Python code generator, C kernels, and benchmarking scripts. Given the image dimensions, window radius, and number of gray levels, the generator emits an optimized kernel for that configuration. It chooses among dense or tiled column histograms, bucketed histograms, and sparse trees.

<img src="assets/fig1_variant_map.png" alt="Kernel selection policy by window radius and gray-level count" width="90%">

## Results

- **Intel Core i7-1360P.** At 4096 × 4096, radius 32, and 256 gray levels, the generated AVX2 kernel took 55.03 cycles per pixel, 10.8× faster than the baseline and 3.5× faster than hand-written AVX2. On a 512 × 131,072 image, tiling cut the cost from 93.11 to 61.43 cycles per pixel (1.52×).
- **Apple M3 Pro.** At 10,000 × 10,000, radius 128, and 256 gray levels, the NEON kernel ran 16.8× faster than the baseline.

## My contribution

I profiled the kernels, optimized the local rank calculation, and refactored the code generator. I also added integer-operation counters and wrote scripts for the performance plots.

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
