#!/usr/bin/env bash
# vary-G eval for the final grid candidates (G>256 needs uint16/32 pixels).
# For each G we generate the auto grid kernel plus the small candidate suite,
# compile + link the standalone harness (klevel_bench.c), and run correctness
# vs oracle plus timing. Experimental kernels are opt-in.
set -u
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
GEN() { PYTHONPATH="$ROOT/src" python3 -m generate_ahe "$@"; }
CFLAGS=(-O3 -fno-tree-vectorize -ffast-math -march=native -std=c11 "-I$ROOT/include" "-I$ROOT/src")
if [ "${INTOP_COUNT:-0}" -ne 0 ]; then
  CFLAGS+=("-DINTOP_COUNTING")
fi

N=${N:-512}; M=${M:-512}; R=${R:-5}; RUNS=${RUNS:-3}
GLIST="${GLIST:-256 1024 4096 16384 65536}"
CHECK=${CHECK:-1}
FUSED_SCAN_MAX_G=${FUSED_SCAN_MAX_G:-4096}
FUSED_PAD=${FUSED_PAD:-auto}
SCAN_MAX_G=${SCAN_MAX_G:-4096}   # un-bucketed scan colhist only run up to here (slow)
COLHIST_MAX_G=${COLHIST_MAX_G:-4096} # skip all dense-colhist variants above this
INCLUDE_SPARSE=${INCLUDE_SPARSE:-1}
INCLUDE_PARTIAL=${INCLUDE_PARTIAL:-0}
INCLUDE_TILED=${INCLUDE_TILED:-0}
COL_TILE=${COL_TILE:-0}
INCLUDE_COL_ZIGZAG=${INCLUDE_COL_ZIGZAG:-0}
COL_ZIGZAG_K=${COL_ZIGZAG_K:-1}
INCLUDE_AUTO=${INCLUDE_AUTO:-1}
INCLUDE_G256_BEST=${INCLUDE_G256_BEST:-0}
EXPERIMENTAL_SUITE=${AHE_EXPERIMENTAL_SUITE:-${EXPERIMENTAL_SUITE:-0}}
RUN_ONLY="${RUN_ONLY:-}"
PERG_TIMEOUT=${PERG_TIMEOUT:-220}
# GNU `timeout` is absent on macOS (available as `gtimeout` via coreutils);
# fall back to running without a timeout when neither is present.
TIMEOUT_BIN=$(command -v timeout || command -v gtimeout || true)

WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
OUT=$ROOT/out; mkdir -p "$OUT"
RESULTS=${RESULTS:-$OUT/klevel_eval_results.txt}; : > "$RESULTS"

pixel_for(){ local g=$1
  if   [ "$g" -le 256 ];   then echo uint8_t
  elif [ "$g" -le 65536 ]; then echo uint16_t
  else echo uint32_t; fi; }

want_kernel(){ local k=$1
  [ -z "$RUN_ONLY" ] || [[ " $RUN_ONLY " == *" $k "* ]]
}
requested_kernel(){ local k=$1
  [ -n "$RUN_ONLY" ] && [[ " $RUN_ONLY " == *" $k "* ]]
}

# Default candidate suite: dense scan-colhist and the k=3 no-colhist escape
# hatch. Fused masked variants and auto_grid are generated separately below.
# Bucket k2/k4 and bucket-colhist hybrids stay behind EXPERIMENTAL_SUITE=1.
# name | generator flags | short-name (harness registry) | harness define
KSPECS=(
 "ahe_gen_row_avx|--cdf-strategy scan --bucket-levels 2|scan_colhist|KB_HAVE_SCAN_COLHIST"
 "ahe_gen_row_nc_bucket_k3|--cdf-strategy bucketed --bucket-levels 3 --use-colhist 0|bucket_k3_noc|KB_HAVE_BUCKET_K3_NOC"
)
if [ "$EXPERIMENTAL_SUITE" -ne 0 ]; then
  KSPECS+=(
   "ahe_gen_row_bucket_avx|--cdf-strategy bucketed --bucket-levels 2|bucket_k2_col|KB_HAVE_BUCKET_K2_COL"
   "ahe_gen_row_bucket_k3|--cdf-strategy bucketed --bucket-levels 3|bucket_k3_col|KB_HAVE_BUCKET_K3_COL"
   "ahe_gen_row_nc_bucket_k2|--cdf-strategy bucketed --bucket-levels 2 --use-colhist 0|bucket_k2_noc|KB_HAVE_BUCKET_K2_NOC"
   "ahe_gen_row_nc_bucket_k4|--cdf-strategy bucketed --bucket-levels 4 --use-colhist 0|bucket_k4_noc|KB_HAVE_BUCKET_K4_NOC"
  )
fi

SCAN_FLAGS="--cdf-strategy scan --rl-scan 1 --rank-avx 1 --use-lut 0"

# gen_obj <kernel-name> <run-name> <harness-define> <generator flags...>
# Generates one kernel for the current (N, M, R, G), compiles it and registers
# it with the harness. Uses and updates objs, run_names and EXTRADEF.
gen_obj(){
  local name=$1 short=$2 def=$3; shift 3
  rm -f "$WORK/$name.c" "$WORK/$name.o"
  GEN --n "$N" --m "$M" --r "$R" --g "$G" "$@" --restrict 1 \
      --kernel-name "$name" --out "$WORK/$name.c" >/dev/null 2>&1 \
    || { echo "  GEN FAIL $name"; return 1; }
  gcc "${CFLAGS[@]}" -c "$WORK/$name.c" -o "$WORK/$name.o" 2>"$WORK/$name.err" \
    || { echo "  CC FAIL $name"; head -5 "$WORK/$name.err"; return 1; }
  objs+=("$WORK/$name.o")
  if want_kernel "$short"; then run_names+=("$short"); fi
  EXTRADEF="$EXTRADEF -D$def"
}

fused_pad_for(){ local g=$1
  if [ "$FUSED_PAD" != "auto" ]; then echo "$FUSED_PAD"; return; fi
  case "$g" in
    128) echo 16 ;;
    32|64) echo 0 ;;
    *) echo 32 ;;
  esac
}

echo "k-level eval: N=$N M=$M R=$R runs=$RUNS check=$CHECK experimental=$EXPERIMENTAL_SUITE  G in [$GLIST]"
for G in $GLIST; do
  PX=$(pixel_for "$G")
  echo "=================  G=$G  (pixel=$PX)  ================="
  objs=(); run_names=()
  if [ "$CHECK" -ne 0 ] && want_kernel "naive_scan"; then
    run_names=("naive_scan")   # naive_scan (the oracle) is compiled into the harness itself
  fi
  EXTRADEF=""
  if [ "$INCLUDE_AUTO" -ne 0 ] || requested_kernel "auto_grid"; then
    gen_obj ahe_gen_auto_avx auto_grid KB_HAVE_AUTO_GRID --auto-select
  fi
  if [ "$G" -eq 256 ] && { [ "$INCLUDE_G256_BEST" -ne 0 ] || requested_kernel "fused_best_g256"; }; then
    gen_obj ahe_gen_row_fused_sym_mask_best_avx fused_best_g256 KB_HAVE_FUSED_BEST \
        $SCAN_FLAGS --fused-rank symmetric_masked --colhist-stride 288
  fi
  if [ "$G" -le "$FUSED_SCAN_MAX_G" ]; then
    gen_obj ahe_gen_row_fused_mask_avx fused_mask_col KB_HAVE_FUSED_MASK \
        $SCAN_FLAGS --fused-rank symmetric_masked
    fused_pad=$(fused_pad_for "$G")
    if [ "$fused_pad" -gt 0 ]; then
      pad_stride=$((G + fused_pad))
      pad_stride=$(( (pad_stride + 15) / 16 * 16 ))
      gen_obj ahe_gen_row_fused_mask_pad_avx fused_mask_pad_col KB_HAVE_FUSED_MASK_PAD \
          $SCAN_FLAGS --fused-rank symmetric_masked --colhist-stride "$pad_stride"
    fi
  fi
  for spec in "${KSPECS[@]}"; do
    name=${spec%%|*}
    rest=${spec#*|}
    flags=${rest%%|*}
    rest=${rest#*|}
    short=${rest%%|*}
    def=${rest##*|}
    if [[ "$short" == *_col && "$G" -gt "$COLHIST_MAX_G" ]]; then
      echo "  (skip run: $short at G=$G > COLHIST_MAX_G=$COLHIST_MAX_G, reporting inf)"
      if want_kernel "$short"; then
        echo "RESULT G=$G R=$R N=$N M=$M kernel=$short ok=1 cyc=inf ms=inf" >> "$RESULTS"
      fi
      continue
    fi
    if [ "$short" = "scan_colhist" ] && [ "$G" -gt "$SCAN_MAX_G" ]; then
      echo "  (skip run: $short at G=$G > $SCAN_MAX_G, reporting inf)"
      if want_kernel "$short"; then
        echo "RESULT G=$G R=$R N=$N M=$M kernel=$short ok=1 cyc=inf ms=inf" >> "$RESULTS"
      fi
      continue
    fi
    # $flags is a word list on purpose
    gen_obj "$name" "$short" "$def" $flags --rl-scan 1 --rank-avx 1 --use-lut 0
  done
  # Column-tiled bucketed colhist kernel. Kept opt-in because it trades lower
  # global colhist footprint for repeated strip rebuild/overlap work.
  if [ "$INCLUDE_TILED" -ne 0 ] || requested_kernel "bucket_tiled_col"; then
    gen_obj ahe_gen_row_bucket_tiled bucket_tiled_col KB_HAVE_BUCKET_TILED_COL \
        --cdf-strategy bucketed --col-tile "$COL_TILE" --rl-scan 1 --rank-avx 1 --use-lut 0
  fi
  # Column-zigzag rowhist kernel. This is the row/column mirror of row-colhist:
  # its aux footprint scales with N*G rather than M*G, so it is useful to
  # benchmark on tall/thin images before adding row tiling.
  if [ "$INCLUDE_COL_ZIGZAG" -ne 0 ] || requested_kernel "col_zigzag"; then
    gen_obj ahe_gen_col_zigzag col_zigzag KB_HAVE_COL_ZIGZAG \
        --kernel-kind col_zigzag --cdf-strategy scan --k-block "$COL_ZIGZAG_K" \
        --rl-scan 1 --rank-avx 1 --use-lut 0
  fi
  # sparse B*logG kernel -- own .o, works at any G
  if [ "$INCLUDE_SPARSE" -ne 0 ] || requested_kernel "sparse_blogg"; then
    if gcc "${CFLAGS[@]}" -DKB_N=$N -DKB_M=$M -DKB_R=$R -DKB_G=$G -DKB_PIXEL=$PX \
          -c "$ROOT/src/ahe_sparse_tree.c" -o "$WORK/sparse.o" 2>"$WORK/sparse.err"; then
      objs+=("$WORK/sparse.o")
      if want_kernel "sparse_blogg"; then run_names+=("sparse_blogg"); fi
      SPDEF="-DKB_HAVE_SPARSE"
    else SPDEF=""; fi
  else
    SPDEF=""
  fi
  # partial-hist logB*logG kernel -- own .o, works at any G
  if [ "$INCLUDE_PARTIAL" -ne 0 ] || requested_kernel "partial_hist" || requested_kernel "partial_hist_opt"; then
    if gcc "${CFLAGS[@]}" -DKB_N=$N -DKB_M=$M -DKB_R=$R -DKB_G=$G -DKB_PIXEL=$PX \
          -c "$ROOT/src/ahe_partial_hist_search.c" -o "$WORK/partial.o" 2>"$WORK/partial.err"; then
      objs+=("$WORK/partial.o")
      if want_kernel "partial_hist";     then run_names+=("partial_hist"); fi
      if want_kernel "partial_hist_opt"; then run_names+=("partial_hist_opt"); fi
      PARTDEF="-DKB_HAVE_PARTIAL -DKB_HAVE_PARTIAL_OPT"
    else PARTDEF=""; fi
  else
    PARTDEF=""
  fi
  gcc "${CFLAGS[@]}" $SPDEF $PARTDEF $EXTRADEF -DKB_N=$N -DKB_M=$M -DKB_R=$R -DKB_G=$G -DKB_PIXEL=$PX -DKB_RUNS=$RUNS -DKB_CHECK=$CHECK \
      "$ROOT/src/klevel_bench.c" "${objs[@]}" -o "$WORK/bench_$G" 2>"$WORK/link_$G.err" \
    || { echo "  LINK FAIL"; head -8 "$WORK/link_$G.err"; continue; }
  if [ "${#run_names[@]}" -gt 0 ]; then
    if [ -n "$TIMEOUT_BIN" ]; then
      "$TIMEOUT_BIN" "$PERG_TIMEOUT" "$WORK/bench_$G" "${run_names[@]}" | tee -a "$RESULTS"
    else
      "$WORK/bench_$G" "${run_names[@]}" | tee -a "$RESULTS"
    fi
  else
    echo "  (no kernels selected to run for G=$G)"
  fi
done
echo "done. results -> $RESULTS"
