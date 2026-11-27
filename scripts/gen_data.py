#!/usr/bin/env python3
# Generate test images for the AHE benchmark.
# Outputs go under data/{patterns, photos, bench, crops} (all gitignored).
# Run: make data

import argparse
import io
import ssl
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

# We make 10kx10k mosaics on purpose, so disable PIL's bomb check.
Image.MAX_IMAGE_PIXELS = None

# Size constants
LARGE_SIZE   = 10_000   # side length for the benchmark image and all large patterns
SCALING_MIN  = 256      # smallest square side in the aspect-ratio scaling sweep
SCALING_MAX  = 16_384   # largest square side (256 × 2^6)
_SCALING_ASPECTS = [("1x1", 1, 1), ("4x1", 4, 1), ("1x4", 1, 4)]


# macOS python.org installers ship without a CA bundle, so urllib chokes on
# picsum's HTTPS cert. Use certifi if installed, otherwise skip verification --
# these are public test images, not anything worth MITM-ing.
try:
    import certifi
    SSL_CTX = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    SSL_CTX = ssl._create_unverified_context()

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

# (label, w, h) -- area is roughly base*base regardless of aspect.
ASPECTS = [
    ("1x1",  1,  1),
    ("4x3",  4,  3),
    ("3x4",  3,  4),
    ("16x9", 16, 9),
    ("9x16", 9,  16),
    ("4x1",  4,  1),
    ("1x4",  1,  4),
]

PHOTO_SEEDS = [
    "mountain", "city", "forest", "portrait", "ocean", "street",
    "building", "sunset", "snow", "beach", "desert", "abstract",
]

PICSUM_MAX = 5000  # picsum.photos hard-caps requested side length at 5000


def hw(base, w, h):
    """(h, w) for an aspect, scaled so h*w ~= base*base."""
    s = (h / w) ** 0.5
    return round(base * s), round(base / s)


def save(arr, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)
    print(f"  {path.relative_to(ROOT)}  {arr.shape[1]}x{arr.shape[0]}")


def patterns_for(h, w, rng):
    # All patterns share the same (h, w) and rng so the build loop stays flat.
    a8   = (np.arange(h) //   8) & 1; b8   = (np.arange(w) //   8) & 1
    a32  = (np.arange(h) //  32) & 1; b32  = (np.arange(w) //  32) & 1
    a128 = (np.arange(h) // 128) & 1; b128 = (np.arange(w) // 128) & 1

    h_band = (((np.arange(h) // 16) & 1) * 255).astype(np.uint8)
    v_band = (((np.arange(w) // 16) & 1) * 255).astype(np.uint8)

    i, j = np.indices((h, w))
    yy = np.arange(h, dtype=np.float32) - (h - 1) / 2
    xx = np.arange(w, dtype=np.float32) - (w - 1) / 2
    r = np.sqrt(yy[:, None] ** 2 + xx[None, :] ** 2)

    sp = np.full((h, w), 128, np.uint8)
    m = rng.random((h, w))
    sp[m < 0.025] = 0
    sp[m > 0.975] = 255

    fy = np.linspace(0, 16 * np.pi, h, dtype=np.float32)
    fx = np.linspace(0, 16 * np.pi, w, dtype=np.float32)

    return {
        "white":               np.full((h, w), 255, np.uint8),
        "mid_gray":            np.full((h, w), 127, np.uint8),
        "black":               np.zeros((h, w), np.uint8),
        "chessboard_8":        ((a8[:, None] ^ b8[None, :]) * 255).astype(np.uint8),
        "chessboard_32":       ((a32[:, None] ^ b32[None, :]) * 255).astype(np.uint8),
        "chessboard_128":      ((a128[:, None] ^ b128[None, :]) * 255).astype(np.uint8),
        "stripes_h_16":        np.tile(h_band[:, None], (1, w)),
        "stripes_v_16":        np.tile(v_band[None, :], (h, 1)),
        "diagonal_stripes_16": ((((i + j) // 16) & 1) * 255).astype(np.uint8),
        "gradient_v":          np.tile(np.linspace(0, 255, h, dtype=np.uint8)[:, None], (1, w)),
        "gradient_h":          np.tile(np.linspace(0, 255, w, dtype=np.uint8)[None, :], (h, 1)),
        "radial_gradient":     (255 * (1 - r / r.max())).astype(np.uint8),
        "concentric_circles":  (((r.astype(np.int32) // 16) & 1) * 255).astype(np.uint8),
        "sinusoidal":          ((np.sin(fx[None, :]) * np.cos(fy[:, None]) + 1) * 127.5).astype(np.uint8),
        "random_uniform":      rng.integers(0, 256, (h, w), dtype=np.uint8),
        "gaussian_noise":      np.clip(rng.normal(128, 30, (h, w)), 0, 255).astype(np.uint8),
        "bimodal":             rng.integers(0, 2, (h, w), dtype=np.uint8) * 255,
        "salt_pepper":         sp,
    }


def gen_patterns(base, force, aspects):
    print(f"[patterns] base={base}")
    out = DATA / "patterns"
    rng = np.random.default_rng(42)
    for _, wr, hr in aspects:
        h, w = hw(base, wr, hr)
        for name, arr in patterns_for(h, w, rng).items():
            p = out / f"{name}_{w}x{h}.png"
            if p.exists() and not force:
                continue
            save(arr, p)


def picsum(seed, h, w):
    # Returns grayscale uint8 of shape (h, w), or None if the request failed.
    rh, rw = min(h, PICSUM_MAX), min(w, PICSUM_MAX)
    url = f"https://picsum.photos/seed/{seed}/{rw}/{rh}.jpg"
    try:
        with urllib.request.urlopen(url, timeout=60, context=SSL_CTX) as resp:
            data = resp.read()
    except Exception as e:
        print(f"  ! {seed} {rw}x{rh}: {e}", file=sys.stderr)
        return None
    img = Image.open(io.BytesIO(data)).convert("L")
    if (rh, rw) != (h, w):
        img = img.resize((w, h), Image.LANCZOS)
    return np.asarray(img)


def gen_photos(base, force, aspects):
    print(f"[photos] base={base}")
    out = DATA / "photos"
    out.mkdir(parents=True, exist_ok=True)

    jobs = []
    for _, wr, hr in aspects:
        h, w = hw(base, wr, hr)
        for seed in PHOTO_SEEDS:
            p = out / f"{seed}_{w}x{h}.png"
            if not p.exists() or force:
                jobs.append((seed, h, w, p))
    if not jobs:
        return

    def fetch(job):
        seed, h, w, p = job
        return p, picsum(seed, h, w)

    with ThreadPoolExecutor(max_workers=8) as pool:
        for path, arr in pool.map(fetch, jobs):
            if arr is not None:
                save(arr, path)


def fractal_noise(h, w, seed):
    # Cheap multi-octave noise; used as a fallback when a picsum tile fails.
    rng = np.random.default_rng(seed)
    out = np.zeros((h, w), dtype=np.float32)
    amp, total = 1.0, 0.0
    for o in range(6):
        s = 1 << o
        small = rng.random((max(1, h // s), max(1, w // s)), dtype=np.float32)
        big = np.asarray(Image.fromarray(small).resize((w, h), Image.BILINEAR))
        out += big * amp
        total += amp
        amp *= 0.5
    return ((out / total) * 255).clip(0, 255).astype(np.uint8)


def mosaic(target_h, target_w, label):
    # Pick a grid where each tile is roughly 2500 px, capped by picsum's limit.
    rows = max(1, round(target_h / 2500))
    cols = max(1, round(target_w / 2500))
    th, tw = target_h // rows, target_w // cols
    if th > PICSUM_MAX:
        rows = (target_h + PICSUM_MAX - 1) // PICSUM_MAX
        th = target_h // rows
    if tw > PICSUM_MAX:
        cols = (target_w + PICSUM_MAX - 1) // PICSUM_MAX
        tw = target_w // cols

    canvas = np.empty((rows * th, cols * tw), dtype=np.uint8)
    print(f"  {rows}x{cols} grid, tile={tw}x{th}, canvas={cols*tw}x{rows*th}")

    def fetch(idx):
        seed = f"bench-{label}-{idx:02d}"
        arr = picsum(seed, th, tw)
        if arr is None or arr.shape != (th, tw):
            print(f"  ! tile {idx} fell back to noise", file=sys.stderr)
            arr = fractal_noise(th, tw, idx)
        return idx, arr

    with ThreadPoolExecutor(max_workers=8) as pool:
        for idx, arr in pool.map(fetch, range(rows * cols)):
            r, c = divmod(idx, cols)
            canvas[r*th:(r+1)*th, c*tw:(c+1)*tw] = arr

    if canvas.shape != (target_h, target_w):
        canvas = np.asarray(
            Image.fromarray(canvas).resize((target_w, target_h), Image.LANCZOS)
        )
    return canvas


def gen_bench(base, force, aspects):
    print(f"[bench] base={base}")
    out = DATA / "bench"
    out.mkdir(parents=True, exist_ok=True)
    for label, wr, hr in aspects:
        h, w = hw(base, wr, hr)
        p = out / f"natural_{w}x{h}.png"
        if p.exists() and not force:
            continue
        save(mosaic(h, w, label), p)


def gen_crops(source, sizes, force, aspects):
    if not source.exists():
        print(f"[crops] skipping; {source.name} not found", file=sys.stderr)
        return
    print(f"[crops] source={source.name}")
    src = np.asarray(Image.open(source).convert("L"))
    H, W = src.shape
    out = DATA / "crops"
    out.mkdir(parents=True, exist_ok=True)
    for base in sizes:
        for _, wr, hr in aspects:
            h, w = hw(base, wr, hr)
            if h > H or w > W:
                continue
            p = out / f"crop_{w}x{h}.png"
            if p.exists() and not force:
                continue
            y0, x0 = (H - h) // 2, (W - w) // 2
            save(src[y0:y0 + h, x0:x0 + w], p)



def gen_scaling(bench_size, scaling_min, scaling_max, force):
    """Natural bench images for the aspect-ratio scaling sweep.

    Generates square images at every power-of-two side length from scaling_min
    to scaling_max, plus 4:1-wide and 1:4-tall images at the same pixel area.
    All images go into data/bench/ with the same natural_<w>x<h>.png naming.
    """
    print(f"[scaling] {scaling_min}–{scaling_max} (powers of 2), aspects 1:1 / 4:1 / 1:4")
    out = DATA / "crops_doubling"
    out.mkdir(parents=True, exist_ok=True)

    n = scaling_min
    while n <= scaling_max:
        for label, wr, hr in _SCALING_ASPECTS:
            h, w = hw(n, wr, hr)
            p = out / f"crop_{w}x{h}.png"
            if p.exists() and not force:
                continue
            save(mosaic(h, w, f"scale-{label}-{n}"), p)
        n *= 2


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--pattern-size", type=int, default=1024)
    ap.add_argument("--photo-size",   type=int, default=2048)
    ap.add_argument("--bench-size",   type=int, default=LARGE_SIZE)
    ap.add_argument("--crop-sizes",   default="128,256,512,1024,2048")
    ap.add_argument("--aspects", default="",
                    help="comma-separated subset of aspect labels")
    ap.add_argument("--no-patterns", action="store_true")
    ap.add_argument("--no-photos",   action="store_true")
    ap.add_argument("--no-bench",    action="store_true")
    ap.add_argument("--no-crops",    action="store_true")
    ap.add_argument("--no-scaling",  action="store_true")
    ap.add_argument("--scaling-min", type=int, default=SCALING_MIN)
    ap.add_argument("--scaling-max", type=int, default=SCALING_MAX)
    args = ap.parse_args()

    if args.aspects:
        wanted = {x.strip() for x in args.aspects.split(",") if x.strip()}
        aspects = [a for a in ASPECTS if a[0] in wanted]
        unknown = wanted - {a[0] for a in aspects}
        if unknown:
            sys.exit(f"unknown aspects: {sorted(unknown)}")
    else:
        aspects = ASPECTS

    DATA.mkdir(exist_ok=True)
    if not args.no_patterns:
        gen_patterns(args.pattern_size, args.force, aspects)
        gen_patterns(256,               args.force, [a for a in ASPECTS if a[0] == "1x1"])
        gen_patterns(args.bench_size,   args.force, [a for a in ASPECTS if a[0] == "1x1"])

        gen_patterns(1024, args.force, [a for a in ASPECTS if a[0] == "1x1"])
        gen_patterns(2048, args.force, [a for a in ASPECTS if a[0] == "1x1"])
        gen_patterns(4096, args.force, [a for a in ASPECTS if a[0] == "1x1"])
        gen_patterns(8192, args.force, [a for a in ASPECTS if a[0] == "1x1"])
    if not args.no_photos:
        gen_photos(args.photo_size, args.force, aspects)
    if not args.no_bench:
        gen_bench(args.bench_size, args.force, aspects)
    if not args.no_crops:
        src = DATA / "bench" / f"natural_{args.bench_size}x{args.bench_size}.png"
        sizes = [int(s) for s in args.crop_sizes.split(",") if s.strip()]
        gen_crops(src, sizes, args.force, aspects)
    if not args.no_scaling:
        gen_scaling(args.bench_size, args.scaling_min, args.scaling_max, args.force)


if __name__ == "__main__":
    main()
