# src

C kernels, the benchmark and verification programs, and the Python generator that emits the specialized kernels.

## Files

| File | What it is |
|---|---|
| `ahe.c` | Hand-written implementations: row-by-row baseline, row and column zig-zag, symmetric (left/right) CDF, LUT and bucketed variants, column blocking, scalar and AVX2 column histograms. Registered in `AHE_IMPLEMENTATIONS` in `include/ahe.h`. |
| `ahe_internals.h` | Shared inline helpers: histogram add/sub, rank queries, output scaling. |
| `ahe_sparse_tree.c` | Sparse radix value tree for extreme G, O(B log G) per pixel. |
| `ahe_partial_hist_search.c` | Segment tree of sparse trees over columns. Opt-in; slower in every measured cell. |
| `benchmark.c` | Benchmark harness: loads a PNG, runs every registered and generated kernel cold and warm, reports cycles and seconds (Linux PMU, Apple PMU or timer estimate). |
| `itk_verify.cpp` | Compares each registered kernel against ITK's `AdaptiveHistogramEqualizationImageFilter` on an image or on random inputs. |
| `klevel_bench.c` | Standalone harness for the large-G kernels, with an exact oracle. Driven by `scripts/klevel_eval.sh`. |
| `generate_ahe/` | The code generator (Python, standard library only). |

Generated kernels (`ahe_gen_*.c`) are written here by `make` and are not committed.

## The generator

```bash
PYTHONPATH=src python3 -m generate_ahe --n 4096 --m 4096 --r 32 --g 256 --auto-select \
    --kernel-name ahe_gen_auto_avx --out src/ahe_gen_auto_avx.c
```

It takes the image size, radius and gray-level count and emits one C file in which all of them, plus every stride and integer width, are compile-time constants. That lets it:

- pick the narrowest integer type that cannot overflow (for R = 32: `uint16_t` window histogram, `uint8_t` column histograms);
- split the image into row bands and column phases so the interior loop has no border checks;
- choose the SIMD horizontal reduction from R (the `vpmaddwd` sum is only safe while (2R + 1)² < 2^15);
- emit AVX2 on x86-64 and NEON on Apple Silicon, with a scalar fallback.

| Module | Role |
|---|---|
| `__main__.py` | Command-line interface (`--help` lists every flag) |
| `config.py` | `AHEConfig`: all choices for one kernel, and the type-width derivation |
| `policy.py` | `--auto-select`: picks the algorithm family and micro-optimizations from the measured (R, G, shape) policy |
| `generate.py` | Assembles a kernel from the emitters |
| `kernels/row_zigzag.py`, `kernels/col_zigzag.py` | Traversal skeletons |
| `emit/` | Code emitters for the prelude, histogram slabs, rank queries, fused rank, pixel ops and output scaling |

The Makefile has one table entry per named variant (`GEN_FLAGS_<name>`) and a single pattern rule that turns `src/ahe_gen_<name>.c` into a generator call. To add a variant, add a `GEN_FLAGS_` line.
