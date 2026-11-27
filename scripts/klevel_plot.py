#!/usr/bin/env python3
"""summarize / plot the k-level vary-G eval.

reads out/klevel_eval_results.txt (the RESULT lines from klevel_bench.c),
prints a runtime table + the lower-envelope crossover, and -- if matplotlib
is around -- dumps a log-log runtime-vs-G plot to out/klevel_vary_g.png.
"""
import os, re, sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "out", "klevel_eval_results.txt")

# display order + which ones are colhist (the NMG family)
ORDER = ["naive_scan", "fused_best_g256", "fused_mask_col", "fused_mask_pad_col",
         "scan_colhist", "bucket_k2_col", "bucket_k3_col",
         "bucket_k2_noc", "bucket_k3_noc", "bucket_k4_noc", "sparse_blogg"]
LABEL = {
    "naive_scan":    "naive brute-force O(NM*B^2)",
    "fused_best_g256": "fused masked best (G=256)",
    "fused_mask_col": "fused masked scan (colhist)",
    "fused_mask_pad_col": "fused masked scan + pad (colhist)",
    "scan_colhist":  "scan (colhist, O(NMG))",
    "bucket_k2_col": "bucket k=2 (colhist)",
    "bucket_k3_col": "bucket k=3 (colhist)",
    "bucket_k2_noc": "bucket k=2 (no-colhist)",
    "bucket_k3_noc": "bucket k=3 (no-colhist)",
    "bucket_k4_noc": "bucket k=4 (no-colhist)",
    "sparse_blogg":  "sparse B*logG tree",
}
COLHIST = {"fused_best_g256", "fused_mask_col", "fused_mask_pad_col",
           "scan_colhist", "bucket_k2_col", "bucket_k3_col"}
REF = "naive_scan"
COLHIST_BUCKET = "bucket_k2_col"
NOCOLHIST_BUCKET = "bucket_k2_noc"

def parse(path):
    pat = re.compile(r"RESULT G=(\d+) R=(\d+) N=(\d+) M=(\d+) kernel=(\S+) ok=(\d+) cyc=(\S+) ms=(\S+)")
    # data[kernel][G] = ms (float or inf)
    data = defaultdict(dict)
    bad = []
    Gs = set()
    meta = {}
    for line in open(path):
        m = pat.search(line)
        if not m:
            continue
        G = int(m.group(1)); meta["R"] = m.group(2); meta["N"] = m.group(3); meta["M"] = m.group(4)
        kern = m.group(5); ok = m.group(6) == "1"; ms = m.group(8)
        ms = float("inf") if ms == "inf" else float(ms)
        data[kern][G] = ms
        Gs.add(G)
        if not ok:
            bad.append((kern, G))
    return data, sorted(Gs), bad, meta

def fmt(ms):
    if ms == float("inf"):
        return "    inf"
    return f"{ms:8.2f}"

def main():
    if not os.path.exists(RES):
        print(f"no results at {RES}"); return 1
    data, Gs, bad, meta = parse(RES)
    print(f"# k-level vary-G eval   N=M={meta.get('N','?')} R={meta.get('R','?')}  (median ms)")
    hdr = "G".rjust(8) + "".join(f"{LABEL.get(k,k):>26}" for k in ORDER if k in data)
    # compact header: short names
    kerns = [k for k in ORDER if k in data]
    print("ms vs G:")
    print("  " + "G".rjust(8) + "".join(f"{k:>16}" for k in kerns))
    for G in Gs:
        row = "  " + f"{G:8d}"
        for k in kerns:
            row += f"{fmt(data[k].get(G, float('inf'))):>16}"
        print(row)

    if bad:
        print("\n*** CORRECTNESS FAILURES:", bad)
    else:
        print("\nAll kernels matched the oracle (ok=1) at every G run.")

    # lower envelope -- best kernel per G
    print("\nBest (lowest-ms) kernel at each G:")
    for G in Gs:
        best = min(((data[k].get(G, float('inf')), k) for k in kerns), key=lambda t: t[0])
        print(f"  G={G:7d}:  {best[1]:<16} ({fmt(best[0]).strip()} ms)")

    # colhist-best vs nocolhist-best crossover
    print("\ncolhist-best vs no-colhist-best:")
    for G in Gs:
        cb = min((data[k].get(G, float('inf')) for k in kerns if k in COLHIST), default=float('inf'))
        nb = min((data[k].get(G, float('inf')) for k in kerns if k not in COLHIST and k != REF), default=float('inf'))
        winner = "no-colhist" if nb < cb else "colhist"
        print(f"  G={G:7d}:  colhist={fmt(cb).strip():>9}  no-colhist={fmt(nb).strip():>9}  -> {winner}")

    def sp(num, den):
        if den == float('inf') or den == 0: return "    -"
        if num == float('inf'): return "    inf"
        return f"{num/den:7.1f}x"

    # speedup vs the naive baseline
    if REF in data:
        print(f"\nspeedup vs {REF} ({LABEL[REF]}):")
        spk = [k for k in kerns if k != REF]
        print("  " + "G".rjust(8) + "".join(f"{k:>16}" for k in spk))
        for G in Gs:
            base = data[REF].get(G, float('inf'))
            row = "  " + f"{G:8d}"
            for k in spk:
                row += f"{sp(base, data[k].get(G, float('inf'))):>16}"
            print(row)

    # no-colhist bucket vs colhist bucket (both k=2)
    if NOCOLHIST_BUCKET in data and COLHIST_BUCKET in data:
        print(f"\nspeedup {NOCOLHIST_BUCKET} / {COLHIST_BUCKET}:")
        for G in Gs:
            cb = data[COLHIST_BUCKET].get(G, float('inf'))
            nb = data[NOCOLHIST_BUCKET].get(G, float('inf'))
            print(f"  G={G:7d}:  {COLHIST_BUCKET}={fmt(cb).strip():>9} ms   "
                  f"{NOCOLHIST_BUCKET}={fmt(nb).strip():>9} ms   {sp(cb, nb).strip()}")

    # plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 5))
        for k in kerns:
            xs = [G for G in Gs if data[k].get(G, float('inf')) != float('inf')]
            ys = [data[k][G] for G in xs]
            if not xs:
                continue
            style = "--o" if k in COLHIST else "-s"
            ax.plot(xs, ys, style, label=LABEL.get(k, k))
        ax.set_xscale("log", base=2); ax.set_yscale("log")
        ax.set_xlabel("G (gray levels)"); ax.set_ylabel("median runtime (ms)")
        ax.set_title(f"AHE k-level: runtime vs G  (N=M={meta.get('N','?')}, R={meta.get('R','?')})")
        ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=8)
        out = os.path.join(ROOT, "out", "klevel_vary_g.png")
        fig.tight_layout(); fig.savefig(out, dpi=130)
        print(f"\nplot -> {out}")
    except Exception as e:
        print(f"\n(no plot: {e})")
    return 0

if __name__ == "__main__":
    sys.exit(main())
