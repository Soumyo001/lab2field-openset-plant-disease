#!/usr/bin/env python3
"""
Step 9b (check) — Look at composited TRAINING images before training on them.
Writes results/step9/composite_preview.jpg: for 8 random pv_train leaves (seed 0) whose mask is
used, the original and one composite of each background kind (solid / gradient / texture / leaves).
Also counts FRAGMENTED masks (never composited) per class over ALL pv_train masks, and writes
results/step9/fragmented_examples.jpg (8 random fragmented masks; darkened = what the mask calls
background) so the skip rule can be checked by eye.

Usage (from the project root):
  python scripts/preview_composites.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from collections import Counter
from src.composite import KINDS, CompositeRows, MaskBank, composite, is_fragmented  # noqa: E402
from src.data import load_rows  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="results/step5/splits.csv")
    ap.add_argument("--cache-manifest", default="results/step6/cache_manifest.csv")
    ap.add_argument("--masks", default="results/step9/masks_pv_train.npz")
    ap.add_argument("--out", default="results/step9/composite_preview.jpg")
    ap.add_argument("--n", type=int, default=8)
    args = ap.parse_args()

    rows = load_rows(args.splits, args.cache_manifest, {"pv_train"})
    bank = MaskBank(args.masks)
    ds = CompositeRows(rows, {}, lambda x: x, bank, p=1.0)
    with_mask = [i for i, r in enumerate(rows) if r["path"] in bank.index]
    frag = {i for i in with_mask if is_fragmented(bank.get(rows[i]["path"]))}
    usable = [i for i in with_mask if i not in frag]
    print(f"pv_train rows {len(rows)}, with mask {len(with_mask)} ({len(with_mask) / len(rows):.1%}), "
          f"fragmented {len(frag)} ({len(frag) / len(with_mask):.1%}) -> composited {len(usable)} "
          f"({len(usable) / len(rows):.1%} of pv_train)")
    n_cls, f_cls = Counter(rows[i]["label"] for i in with_mask), Counter(rows[i]["label"] for i in frag)
    worst = sorted(n_cls, key=lambda c: -f_cls[c] / n_cls[c])[:8]
    print("most fragmented classes: " + ", ".join(f"{c} {f_cls[c]}/{n_cls[c]}" for c in worst))
    rng = np.random.default_rng(0)
    pick = rng.choice(usable, size=args.n, replace=False)

    t = 160
    cols = ["original", *KINDS]
    canvas = Image.new("RGB", (len(cols) * t, args.n * (t + 14)), "white")
    d = ImageDraw.Draw(canvas)
    for k, i in enumerate(pick):
        img, m = ds._load(i), bank.get(rows[i]["path"])
        pool = [j for j in ds.by_class[rows[i]["label"]] if j not in frag]
        distr = [(ds._load(j), bank.get(rows[j]["path"])) for j in rng.choice(pool, size=3, replace=False) if j != i]
        tiles = [img] + [composite(img, m, kind, rng, distr) for kind in KINDS]
        for c, a in enumerate(tiles):
            canvas.paste(Image.fromarray(a).resize((t - 4, t - 4)), (c * t + 2, k * (t + 14) + 2))
        d.text((4, k * (t + 14) + t - 1), rows[i]["label"], fill=(180, 0, 0))
    for c, name in enumerate(cols):
        d.text((c * t + 6, 4), name, fill=(255, 255, 0))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.out, quality=90)

    fr = rng.choice(sorted(frag), size=min(8, len(frag)), replace=False) if frag else []
    fcan = Image.new("RGB", (4 * t, 2 * (t + 14)), "white")
    fd = ImageDraw.Draw(fcan)
    for k, i in enumerate(fr):
        img, m = ds._load(i).copy(), bank.get(rows[i]["path"])
        img[~m] = (img[~m] * 0.25).astype(np.uint8)
        x, y = (k % 4) * t, (k // 4) * (t + 14)
        fcan.paste(Image.fromarray(img).resize((t - 4, t - 4)), (x + 2, y + 2))
        fd.text((x + 4, y + t - 1), rows[i]["label"], fill=(180, 0, 0))
    fcan.save(Path(args.out).parent / "fragmented_examples.jpg", quality=90)
    print(f"Saved -> {Path(args.out).resolve()} and fragmented_examples.jpg")


if __name__ == "__main__":
    main()