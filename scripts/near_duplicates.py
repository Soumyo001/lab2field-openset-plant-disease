#!/usr/bin/env python3
"""
Step 4b — Near-duplicate search with perceptual hashing (pHash).

SHA-1 (Step 2) only finds byte-identical files. A re-saved, resized or
re-compressed copy has a different SHA-1 but almost the same pHash.

pHash in one paragraph: shrink the image to 32x32 grayscale, take the 2-D DCT
(the same frequency transform JPEG uses), keep the 8x8 lowest frequencies,
and set each bit to 1 if that coefficient is above the median. Result: 64 bits
that describe the coarse structure of the image. Two images are compared by the
Hamming distance (number of differing bits, 0..64): 0 = same structure.

We also hash the HORIZONTALLY FLIPPED image, because web images are often mirrored.
distance(a, b) = min( H(a) xor H(b), H(a) xor H(flip(b)) ) counted in bits.

This step does NOT decide the threshold. It writes every pair with distance
<= --max-dist and a picture grid per distance bin, so we choose the threshold
by LOOKING at real pairs (Step 4c), not by copying a number from a blog.

Outputs (results/step4/):
  hashes.npz              phash, phash_flip (uint64) + row index into manifest_meta.csv
  pairs.csv               every candidate pair with distance, datasets, labels, roles
  near_dup_report.json    histogram + breakdowns (dataset pair, role pair, label agreement)
  montage_d{a}-{b}.jpg    random sample of pairs in each distance bin (left | right)

Usage (from the project root):
  python scripts/near_duplicates.py --workers 6
"""
import argparse
import csv
import json
import random
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image, ImageDraw, ImageOps

SHORT = {"plantvillage": "PV", "plantdoc": "PD", "plantwild": "PW"}
BINS = [(0, 0), (1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12)]


def to_uint64(h: imagehash.ImageHash) -> int:
    """64 booleans -> one Python int (MSB first)."""
    return int("".join("1" if b else "0" for b in h.hash.flatten()), 2)


def hash_one(path):
    with Image.open(path) as im:
        im.draft("RGB", (128, 128))      # JPEG: decode at reduced scale (much faster for big photos)
        im = ImageOps.exif_transpose(im).convert("RGB")
        return to_uint64(imagehash.phash(im)), to_uint64(imagehash.phash(ImageOps.mirror(im)))


def popcount64(x: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):           # numpy >= 2.0
        return np.bitwise_count(x)
    lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    return lut[x.view(np.uint8)].reshape(*x.shape, 8).sum(-1)


def find_pairs(h, hf, max_dist, chunk=512):
    """All i<j with min(d(h_i,h_j), d(h_i,hf_j)) <= max_dist. Exact (no approximation)."""
    n = len(h)
    out_i, out_j, out_d, out_flip = [], [], [], []
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        a = h[s:e, None]                            # (c, 1)
        d_direct = popcount64(a ^ h[None, :])       # (c, n)
        d_flip = popcount64(a ^ hf[None, :])
        d = np.minimum(d_direct, d_flip)
        ii, jj = np.nonzero(d <= max_dist)
        ii = ii + s
        keep = jj > ii                              # upper triangle only, no self-pairs
        ii, jj = ii[keep], jj[keep]
        out_i.append(ii)
        out_j.append(jj)
        out_d.append(d[ii - s, jj])
        out_flip.append(d_flip[ii - s, jj] < d_direct[ii - s, jj])
    cat = np.concatenate
    return cat(out_i), cat(out_j), cat(out_d), cat(out_flip)


def make_montage(pairs, rows, path, n=12, tile=192, seed=0):
    random.Random(seed).shuffle(pairs)
    pairs = pairs[:n]
    if not pairs:
        return
    W, H = tile * 2 + 10, tile + 34
    canvas = Image.new("RGB", (W * 2, H * ((len(pairs) + 1) // 2)), "white")
    draw = ImageDraw.Draw(canvas)
    for k, (i, j, d, flip) in enumerate(pairs):
        x0, y0 = (k % 2) * W, (k // 2) * H
        for col, idx in enumerate((i, j)):
            with Image.open(rows[idx]["path"]) as im:
                im.draft("RGB", (tile, tile))
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((tile, tile))
                canvas.paste(im, (x0 + col * (tile + 4), y0))
        a, b = rows[i], rows[j]
        draw.text((x0, y0 + tile + 2), f"d={d}{' flip' if flip else ''} | {SHORT[a['dataset']]}:{a['label']}", fill="black")
        draw.text((x0, y0 + tile + 16), f"{' ' * 9}{SHORT[b['dataset']]}:{b['label']}", fill="black")
    canvas.save(path, quality=90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="results/step4/manifest_meta.csv")
    ap.add_argument("--out-dir", default="results/step4")
    ap.add_argument("--max-dist", type=int, default=12)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    with open(args.manifest, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["role"] != "excluded"]
    print(f"images to hash: {len(rows)}")

    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        hashed = list(ex.map(hash_one, [r["path"] for r in rows], chunksize=64))
    print(f"hashed in {time.perf_counter() - t0:.0f}s")
    h = np.array([a for a, _ in hashed], dtype=np.uint64)
    hf = np.array([b for _, b in hashed], dtype=np.uint64)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "hashes.npz", phash=h, phash_flip=hf, paths=np.array([r["path"] for r in rows]))

    t0 = time.perf_counter()
    ii, jj, dd, ff = find_pairs(h, hf, args.max_dist)
    print(f"pair search over {len(rows):,} images ({len(rows) * (len(rows) - 1) // 2:,} pairs) "
          f"in {time.perf_counter() - t0:.0f}s -> {len(ii):,} candidate pairs <= {args.max_dist} bits")

    with open(out / "pairs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dist", "via_flip", "path_a", "path_b", "dataset_a", "dataset_b",
                    "label_a", "label_b", "role_a", "role_b"])
        for i, j, d, fl in zip(ii, jj, dd, ff):
            a, b = rows[i], rows[j]
            w.writerow([int(d), int(fl), a["path"], b["path"], a["dataset"], b["dataset"],
                        a["label"], b["label"], a["role"], b["role"]])

    # ---- report ----
    hist = Counter(int(d) for d in dd)
    by_ds = defaultdict(Counter)       # distance bin -> dataset pair counts
    by_role = defaultdict(Counter)
    agree = defaultdict(lambda: [0, 0])
    bin_pairs = defaultdict(list)
    for i, j, d, fl in zip(ii, jj, dd, ff):
        d = int(d)
        b = next(f"{lo}-{hi}" for lo, hi in BINS if lo <= d <= hi)
        a_, b_ = rows[i], rows[j]
        by_ds[b]["|".join(sorted((a_["dataset"], b_["dataset"])))] += 1
        by_role[b]["|".join(sorted((a_["role"], b_["role"])))] += 1
        agree[b][0] += a_["label"] == b_["label"]
        agree[b][1] += 1
        bin_pairs[b].append((int(i), int(j), d, bool(fl)))

    report = {
        "n_images": len(rows),
        "max_dist": args.max_dist,
        "pairs_per_distance": {str(k): hist[k] for k in sorted(hist)},
        "pairs_found_only_via_flip": int(ff.sum()),
        "label_agreement_per_bin": {b: round(a / n, 3) for b, (a, n) in agree.items()},
        "dataset_pairs_per_bin": {b: dict(c) for b, c in by_ds.items()},
        "role_pairs_per_bin": {b: dict(c) for b, c in by_role.items()},
    }
    (out / "near_dup_report.json").write_text(json.dumps(report, indent=2))

    for lo, hi in BINS:
        make_montage(bin_pairs[f"{lo}-{hi}"], rows, out / f"montage_d{lo}-{hi}.jpg")

    print(json.dumps({k: report[k] for k in ("pairs_per_distance", "pairs_found_only_via_flip",
                                             "label_agreement_per_bin")}, indent=1))
    print(f"Saved -> {out.resolve()}")


if __name__ == "__main__":
    main()