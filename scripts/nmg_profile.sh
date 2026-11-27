#!/usr/bin/env bash
# profile the NMG (row colhist bucket) kernel with hardware counters.
# Linux only: needs `perf` with access to hardware counters.
# generates the kernel + two ablated variants, builds a perf runner for each,
# and dumps perf stat / record output to out/nmg_profile.txt
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CF="-O3 -fno-tree-vectorize -ffast-math -march=native -std=c11 -I$ROOT/include -I$ROOT/src"
N=${N:-512}; M=${M:-512}; R=${R:-5}; G=${G:-256}; REPS=${REPS:-40}
PERF=${PERF:-perf}
W=$(mktemp -d); OUT="$ROOT/out"; mkdir -p "$OUT"
LOG="$OUT/nmg_profile.txt"; : > "$LOG"
say(){ echo "$@" | tee -a "$LOG"; }

# pick the highest cpu we're allowed on (core 0 fields IRQs)
CORE=$(( $(nproc) - 1 ))

# --- runner: gens an image once, calls the kernel REPS times ---
cat > "$W/runner.c" <<EOF
#define _GNU_SOURCE
#include <stdint.h>
#include <stdlib.h>
#include <sched.h>
typedef uint8_t pixel_t;
extern void nmg(const pixel_t*, pixel_t*);
#define N $N
volatile uint8_t sink;
int main(void){
  cpu_set_t s; CPU_ZERO(&s); CPU_SET($CORE,&s); sched_setaffinity(0,sizeof(s),&s);
  size_t n=(size_t)N*N; pixel_t*X=malloc(n),*Y=malloc(n);
  uint64_t z=0x1234567ull; for(size_t i=0;i<n;i++){z=z*6364136223846793005ull+1;X[i]=(z>>33)&0xff;}
  for(int r=0;r<$REPS;r++){ nmg(X,Y); sink^=Y[r%n]; }
  return 0;
}
EOF

gen(){ PYTHONPATH="$ROOT/src" python3 -m generate_ahe --n "$N" --m "$M" --r "$R" --g "$G" --cdf-strategy bucketed \
       --rl-scan 1 --rank-avx 1 --use-lut 0 --kernel-name nmg --out "$1" >/dev/null 2>&1; }

gen "$W/full.c"
# merge-only: emit replaced by a passthrough store
sed -E 's/ahe_emit_div\(win_hist, X, Y, i, j[^;]*\);/Y[(size_t)i*AHE_M+j]=X[(size_t)i*AHE_M+j];/g' "$W/full.c" > "$W/mergeonly.c"
# emit-only: drop the slab add/sub (stale window; timing only)
python3 - "$W/full.c" "$W/emitonly.c" <<'PY'
import re,sys
s=open(sys.argv[1]).read()
open(sys.argv[2],'w').write(re.sub(r'ahe_slab_(addsub|add|sub)\([^;]*\);','/*slab*/',s))
PY

for v in full mergeonly emitonly; do
  gcc $CF -c "$W/$v.c" -o "$W/$v.o" 2>>"$LOG"
  gcc $CF "$W/runner.c" "$W/$v.o" -o "$W/run_$v" 2>>"$LOG"
done

# broad event set; perf marks unsupported ones rather than failing
EVCORE="cycles,instructions,branches,branch-misses,cache-references,cache-misses"
EVPORT="cpu/event=0xa1,umask=0x20,name=p5_shuffle/,cpu/event=0xa1,umask=0x04,name=p2_load/,cpu/event=0xa1,umask=0x08,name=p3_load/,cpu/event=0xa1,umask=0x10,name=p4_store/"

say "==== NMG profile  N=M=$N R=$R G=$G  reps=$REPS  core=$CORE ===="
say "(per-pixel = total / ($N*$N*$REPS) = / $(($N*$N*$REPS)))"
for v in full mergeonly emitonly; do
  say ""; say "================= $v ================="
  say "--- perf stat (core arch events) ---"
  "$PERF" stat -e "$EVCORE" "$W/run_$v" 2>&1 | grep -vE "^$" | tee -a "$LOG" >/dev/null
  "$PERF" stat -e "$EVCORE" "$W/run_$v" 2>&1 | grep -vE "^$" >> "$LOG"
  say "--- perf stat -d -d (detailed cache, best effort) ---"
  "$PERF" stat -d -d "$W/run_$v" 2>&1 | grep -iE "cache|dTLB|L1|LLC|insn per|stalled|GHz" >> "$LOG" || true
  say "--- topdown (best effort; often unavailable under vPMU) ---"
  "$PERF" stat --topdown "$W/run_$v" 2>&1 | grep -iE "retiring|bound|spec" >> "$LOG" 2>&1 || true
  say "--- port pressure (best effort; model-specific, often not virtualized) ---"
  "$PERF" stat -e "$EVPORT" "$W/run_$v" 2>&1 | grep -iE "p5_shuffle|p2_load|p3_load|p4_store|not supported|not counted" >> "$LOG" 2>&1 || true
done

say ""; say "==== hot instructions in nmg() (full kernel) ===="
"$PERF" record -o "$W/perf.data" -e cycles -c 200000 "$W/run_full" >/dev/null 2>&1 || true
# top symbols
"$PERF" report -i "$W/perf.data" --stdio 2>/dev/null | grep -vE "^#|^$" | head -12 >> "$LOG" || true
# full per-instruction annotation of nmg saved separately; top lines into the log
"$PERF" annotate -i "$W/perf.data" --stdio nmg 2>/dev/null > "$OUT/nmg_annotate.txt" || true
say "--- hottest lines in nmg (pct : addr : insn) ---"
grep -E "^[[:space:]]*[0-9]+\.[0-9]+[[:space:]]*:" "$OUT/nmg_annotate.txt" 2>/dev/null | sort -rn | head -40 >> "$LOG" || true

say ""; say "full annotation -> $OUT/nmg_annotate.txt"
say "done -> $LOG"
