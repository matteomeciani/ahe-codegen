from __future__ import annotations
import argparse 
from .config import AHEConfig, _uint_bytes
from .policy import choose_auto_config
from .generate import generate


# ============================================================
# CLI
# ============================================================
def _bool_arg(v: str) -> bool:
    if v.lower() in ("1", "true", "yes", "on"):  return True
    if v.lower() in ("0", "false", "no", "off"): return False
    raise argparse.ArgumentTypeError("expected bool")


def main():
    p = argparse.ArgumentParser(description="Generate AHE kernel C code")
    p.add_argument("--n", type=int, default=1024)
    p.add_argument("--m", type=int, default=1024)
    p.add_argument("--r", type=int, default=5)
    p.add_argument("--g", type=int, default=256)
    p.add_argument("--kernel-kind", choices=("row_zigzag", "col_zigzag"),
                   default="row_zigzag")
    p.add_argument("--cdf-strategy", choices=("scan", "bucketed"),
                   default="bucketed")
    p.add_argument("--rl-scan", type=_bool_arg, default=True,
                   help="symmetric L/R scan in rank2 query")
    p.add_argument("--rank-avx", type=_bool_arg, default=False,
                   help="scan CDF: use AVX2 vector reduction for the rank query")
    p.add_argument("--use-lut",  type=_bool_arg, default=True)
    p.add_argument("--fused-rank", choices=("none", "left", "symmetric", "symmetric_masked"),
                   default="none",
                   help="row_zigzag scan/G=256/u16 experiment: fuse hot slab addsub with rank")
    p.add_argument("--colhist-min-bits", type=int, choices=(8, 16, 32),
                   default=16,
                   help="minimum auxiliary histogram width; default picks the smallest exact type from 2R+1")
    p.add_argument("--winhist-min-bits", type=int, choices=(8, 16),
                   default=16,
                   help="minimum window histogram width; 8 uses u8 when max_intermediate<=255 (R<=7 for G=256)")
    p.add_argument("--colhist-stride", type=int, default=None,
                   help="aux histogram slot stride in entries; default is the live slot length")
    p.add_argument("--vertical-unroll", type=int, default=1,
                   help="row_zigzag colhist steady vertical update unroll (1,2,4,8,16)")
    p.add_argument("--vertical-prefetch", type=int, default=0,
                   help="exact-address vertical prefetch distance in columns; 0 disables")
    p.add_argument("--vertical-style", choices=("combined", "separate"),
                   default="combined",
                   help="row_zigzag steady vertical maintenance loop shape")
    p.add_argument("--vertical-skip-equal", type=_bool_arg, default=False,
                   help="combined vertical maintenance: skip add/sub when entering and leaving pixels match")
    p.add_argument("--auto-select", action="store_true",
                   help="choose kernel family and micro-optimizations from the R/G policy grid")
    p.add_argument("--restrict", type=_bool_arg, default=True)
    p.add_argument("--bucket-log2", type=int, default=None)
    p.add_argument("--bucket-levels", type=int, default=None,
                   help="bucketed CDF tree depth k (>=2). Default 2 (classic "
                        "sqrt decomposition); >=3 -> k-level tree with query "
                        "~k*G^(1/k). row_zigzag only.")
    p.add_argument("--k-block",     type=int, default=None,
                   help="col_zigzag: columns per block (default 1)")
    p.add_argument("--col-tile",    type=int, default=None,
                   help="row_zigzag colhist: process the image in vertical strips "
                        "of this many output columns to keep colhists L2-resident "
                        "on wide images. 0 = auto, >0 = explicit width, absent = off.")
    p.add_argument("--use-colhist", type=_bool_arg, default=True,
                   help="precompute aux histograms + AVX2 slab updates "
                        "(default true); disable to avoid the M*G or "
                        "K*N*G memory footprint when it won't fit cache")
    p.add_argument("--kernel-name", default="ahe_kernel")
    p.add_argument("--out", default="ahe_generated.c")
    args = p.parse_args()
    if args.auto_select:
        cfg = choose_auto_config(
            N=args.n, M=args.m, R=args.r, G=args.g,
            restrict=args.restrict,
            bucket_log2=args.bucket_log2,
            k_block=args.k_block,
            use_colhist=args.use_colhist,
            kernel_name=args.kernel_name,
            colhist_stride=args.colhist_stride,
            vertical_unroll=args.vertical_unroll,
            vertical_prefetch=args.vertical_prefetch,
            vertical_style=args.vertical_style,
            vertical_skip_equal=args.vertical_skip_equal,
            colhist_min_bits=args.colhist_min_bits,
            winhist_min_bits=args.winhist_min_bits,
            col_tile=args.col_tile,
        )
    else:
        cfg = AHEConfig(
            N=args.n, M=args.m, R=args.r, G=args.g,
            kernel_kind=args.kernel_kind, cdf_strategy=args.cdf_strategy,
            rl_scan=args.rl_scan, rank_avx=args.rank_avx,
            use_lut=args.use_lut, fused_rank=args.fused_rank,
            colhist_min_bits=args.colhist_min_bits,
            winhist_min_bits=args.winhist_min_bits,
            colhist_stride=args.colhist_stride,
            vertical_unroll=args.vertical_unroll,
            vertical_prefetch=args.vertical_prefetch,
            vertical_style=args.vertical_style,
            vertical_skip_equal=args.vertical_skip_equal,
            restrict=args.restrict,
            bucket_log2=args.bucket_log2, bucket_levels=args.bucket_levels,
            k_block=args.k_block, col_tile=args.col_tile,
            use_colhist=args.use_colhist,
            kernel_name=args.kernel_name,
        )
    code = generate(cfg)
    with open(args.out, "w") as f:
        f.write(code)
    print(f"wrote {args.out} ({len(code)} chars)")
    print(f"  pixel={cfg.pixel_t}, colhist={cfg.colhist_t}, "
          f"winhist={cfg.winhist_t}, accum={cfg.accum_t}")
    print(f"  kind={cfg.kernel_kind}, CDF={cfg.cdf_strategy}, "
          f"rl_scan={cfg.rl_scan}, rank_avx={cfg.rank_avx}, "
          f"LUT={cfg.use_lut}, fused_rank={cfg.fused_rank}, "
          f"K={cfg.k_block_resolved}")
    print(f"  colhist stride={cfg.colhist_stride_resolved}, "
          f"vertical_unroll={cfg.vertical_unroll}, "
          f"vertical_prefetch={cfg.vertical_prefetch}, "
          f"vertical_style={cfg.vertical_style}, "
          f"vertical_skip_equal={cfg.vertical_skip_equal}")
    print(f"  selected: {cfg.selection_note}")
    if cfg.cdf_strategy == "bucketed":
        print(f"  bucket levels={cfg.bucket_levels_resolved}, "
              f"shifts={cfg.level_shifts}, sizes={cfg.level_sizes}, "
              f"slab_len={cfg.slab_len}")
    if cfg.tiled:
        print(f"  col-tiled: TILE={cfg.col_tile_resolved} cols "
              f"(~{(cfg.col_tile_resolved + 2*cfg.R) * cfg.slab_len * _uint_bytes(cfg.colhist_t) // 1024} KB/strip)")
    print(f"  AVX2 path: {cfg.avx2_path}")


if __name__ == "__main__":
    main()
