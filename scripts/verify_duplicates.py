#!/usr/bin/env python3
"""
Step 4c — Verify pHash candidate pairs with a second, more detailed check.

Why: the Step 4b montages showed that pHash alone fails on PlantVillage. Its
uniform grey background + centred leaf make DIFFERENT leaves share the same
coarse structure (e.g. soybean vs raspberry at d=2). So pHash is only the
cheap FIRST filter; this script adds a stricter SECOND check.

Second check = "edge-map correlation":
  1. image -> grayscale 64x64
  2. gradient magnitude (central differences) -> 62x62 edge map.
     Edge maps keep fine detail (veins, lesion borders, leaf outline) and ignore
     flat areas like a grey background or a brightness change.
  3. subtract the mean and divide by the norm -> unit vector
  4. score(a, b) = max( a . b , a . mirror(b) )   (dot product = Pearson correlation)
     1.0 = identical edge structure, ~0 = unrelated.

Inputs:  results/step4/manifest_meta.csv, results/step4/hashes.npz (from Step 4b)
Outputs (results/step4/):
  pairs_scored.npz          i, j (row indices), phash_dist, via_flip, score  (compact, numeric)
  verify_report.json        score histograms per pair type and per pHash distance
  verify_{pv|field}_s{lo}-{hi}.jpg   montages per score bin, PlantVillage-only pairs
                                     and pairs that involve a field image shown separately

Usage (from the project root):
  python scripts/verify_duplicates.py --workers 6
"""
import argparse
import csv
import json
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

import sys  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, so "scripts." resolves
from scripts.near_duplicates import find_pairs, make_montage  # noqa: E402  same folder -> reuse, don't copy

SIZE = 64
SCORE_BINS = [(-1.0, 0.5), (0.5, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 0.95), (0.95, 1.01)]


def edge_feature(path):
    """Unit-norm, zero-mean gradient-magnitude map (62x62) as float16."""
    with Image.open(path) as im:
        im.draft("RGB", (2 * SIZE, 2 * SIZE))
        im = ImageOps.exif_transpose(im).convert("L").resize((SIZE, SIZE), Image.BILINEAR)
    g = np.asarray(im, dtype=np.float32)
    gx = g[1:-1, 2:] - g[1:-1, :-2]   # central differences: symmetric, so the edge map
    gy = g[2:, 1:-1] - g[:-2, 1:-1]   # of a mirrored image is exactly the mirrored edge map
    m = np.sqrt(gx * gx + gy * gy)
    m -= m.mean()
    n = np.linalg.norm(m)
    return (m / n if n > 0 else m).astype(np.float16)


def score_pairs(F, ii, jj, chunk=10_000):
    """Pearson correlation of edge maps, max over (b, mirror(b))."""
    out = np.empty(len(ii), dtype=np.float32)
    for s in range(0, len(ii), chunk):
        a = F[ii[s:s + chunk]].astype(np.float32)
        b = F[jj[s:s + chunk]].astype(np.float32)
        direct = np.einsum("pyx,pyx->p", a, b)                # einsum: no big temporary array
        mirror = np.einsum("pyx,pyx->p", a, b[:, :, ::-1])    # mirror of an edge map = edge map of the mirror
        out[s:s + chunk] = np.maximum(direct, mirror)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="results/step4/manifest_meta.csv")
    ap.add_argument("--hashes", default="results/step4/hashes.npz")
    ap.add_argument("--out-dir", default="results/step4")
    ap.add_argument("--max-dist", type=int, default=12)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    with open(args.manifest, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["role"] != "excluded"]
    hz = np.load(args.hashes)
    if list(hz["paths"]) != [r["path"] for r in rows]:
        raise SystemExit("hashes.npz does not match manifest_meta.csv row order -> re-run near_duplicates.py")

    # 1) candidates: recompute from the 64-bit hashes (25 s) instead of parsing a 500 MB CSV
    ii, jj, dd, ff = find_pairs(hz["phash"], hz["phash_flip"], args.max_dist)
    print(f"candidate pairs <= {args.max_dist} bits: {len(ii):,}")

    # 2) edge features, computed ONCE per image (75k), not once per pair (1.7M x 2)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        F = np.stack(list(ex.map(edge_feature, [r["path"] for r in rows], chunksize=64)))
    print(f"edge features {F.shape} ({F.nbytes / 1e6:.0f} MB) in {time.perf_counter() - t0:.0f}s")

    t0 = time.perf_counter()
    sc = score_pairs(F, ii, jj)
    print(f"scored {len(sc):,} pairs in {time.perf_counter() - t0:.0f}s")

    out = Path(args.out_dir)
    np.savez(out / "pairs_scored.npz", i=ii.astype(np.int32), j=jj.astype(np.int32),
             phash_dist=dd.astype(np.uint8), via_flip=ff, score=sc)

    # 3) report: is the score bimodal? (true copies near 1, different leaves lower)
    ds = np.array([r["dataset"] for r in rows])
    is_pv_pv = (ds[ii] == "plantvillage") & (ds[jj] == "plantvillage")
    edges = np.round(np.arange(-0.2, 1.0001, 0.05), 2)
    report = {"n_pairs": int(len(sc))}
    for name, mask in (("pv_pv", is_pv_pv), ("field", ~is_pv_pv)):
        h, _ = np.histogram(sc[mask], bins=edges)
        report[f"score_hist_{name}"] = {f"{edges[k]:.2f}": int(h[k]) for k in range(len(h))}
        report[f"n_{name}"] = int(mask.sum())
    by_d = defaultdict(Counter)
    for d, s in zip(dd, sc):
        lo_hi = next(f"{lo}-{hi}" for lo, hi in SCORE_BINS if lo <= s < hi)
        by_d[int(d)][lo_hi] += 1
    report["score_bins_per_phash_dist"] = {str(d): dict(c) for d, c in sorted(by_d.items())}
    (out / "verify_report.json").write_text(json.dumps(report, indent=2))

    # 4) montages per score bin, PV-only and field pairs separately
    for name, mask in (("pv", is_pv_pv), ("field", ~is_pv_pv)):
        for lo, hi in SCORE_BINS:
            sel = np.nonzero(mask & (sc >= lo) & (sc < hi))[0]
            pairs = [(int(ii[k]), int(jj[k]), f"{dd[k]} s={sc[k]:.2f}", bool(ff[k])) for k in sel]
            make_montage(pairs, rows, out / f"verify_{name}_s{lo:.2f}-{hi:.2f}.jpg")

    print(json.dumps({k: v for k, v in report.items() if k.startswith(("n_", "score_hist"))}, indent=1))
    print(f"Saved -> {out.resolve()}")


if __name__ == "__main__":
    main()