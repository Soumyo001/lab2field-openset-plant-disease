#!/usr/bin/env python3
"""
Step 8c (part 2) — Is each segmented MASK correct? (Pixel correlation is the wrong test: Step 8c
showed 99.7% of pairs line up within 1 px, yet pixel values differ because the segmented images
were re-processed. For background swapping only the mask's geometry matters.)

Per pair:  best_shift (geometry), leaf share, edge_score = share of the mask outline lying on a
strong edge of the colour photo (correct masks follow the leaf border; masks that swallowed lab
background have outline stretches across flat background).

Run on pv_val to CALIBRATE a threshold by eye (montages sorted by edge_score), then apply the
chosen threshold unchanged to pv_test (and later pv_train). Read-only except results/step8/masks/*.

Usage (from the project root):
  python scripts/check_masks.py --split pv_val
"""
import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pv_masks import best_shift, edge_score, leaf_mask, load_rgb  # noqa: E402


def overlay(col, m):
    o = col.copy()
    o[~m] = (o[~m] * 0.25).astype(np.uint8)                 # darken everything the mask calls background
    return o


def montage(rows, path, cols=6, t=170):
    n_rows = (len(rows) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * t, n_rows * (t + 16)), "white")
    d = ImageDraw.Draw(canvas)
    for k, r in enumerate(rows):
        col, seg = load_rgb(r["path"]), load_rgb(r["seg_path"])
        im = Image.fromarray(overlay(col, leaf_mask(seg, erode=0))).resize((t - 6, t - 6))
        x, y = (k % cols) * t, (k // cols) * (t + 16)
        canvas.paste(im, (x + 3, y + 3))
        d.text((x + 3, y + t - 3), f"edge {r['edge_score']:.2f} leaf {r['leaf_frac']:.2f}", fill=(180, 0, 0))
    canvas.save(path, quality=90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="results/step8/segmented_pairs.csv")
    ap.add_argument("--split", default="pv_val")
    ap.add_argument("--n", type=int, default=600, help="0 = all pairs of the split")
    ap.add_argument("--out-dir", default="results/step8/masks")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    with open(args.pairs, newline="") as f:
        pairs = [r for r in csv.DictReader(f) if r["split"] == args.split]
    sample = random.Random(0).sample(pairs, min(args.n, len(pairs))) if args.n else pairs

    rows = []
    for r in sample:
        col, seg = load_rgb(r["path"]), load_rgb(r["seg_path"])
        m0 = leaf_mask(seg, erode=0)
        dy, dx = best_shift(col, seg)
        rows.append({"path": r["path"], "seg_path": r["seg_path"], "label": r["label"],
                     "dy": dy, "dx": dx, "leaf_frac": float(m0.mean()), "edge_score": edge_score(col, m0)})
    with open(out / f"masks_{args.split}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    ok_geom = [r for r in rows if abs(r["dy"]) <= 1 and abs(r["dx"]) <= 1 and 0.05 <= r["leaf_frac"] <= 0.95]
    e = np.array([r["edge_score"] for r in ok_geom])
    per_class = defaultdict(list)
    for r in ok_geom:
        per_class[r["label"]].append(r["edge_score"])
    report = {
        "split": args.split, "n": len(rows),
        "geometry_ok (shift<=1px, leaf 5-95%)": len(ok_geom),
        "edge_score_quantiles_5_10_25_50_75": [round(float(x), 3) for x in np.quantile(e, [.05, .1, .25, .5, .75])],
        "kept_if_edge_score_at_least": {str(t): int((e >= t).sum()) for t in (0.5, 0.6, 0.7, 0.8)},
        "per_class_median_edge_score": {c: [len(v), round(float(np.median(v)), 2)]
                                        for c, v in sorted(per_class.items(), key=lambda kv: np.median(kv[1]))},
    }
    (out / f"masks_report_{args.split}.json").write_text(json.dumps(report, indent=2))
    srt = sorted(ok_geom, key=lambda r: r["edge_score"])
    montage(srt[:24], out / f"lowest_edge_{args.split}.jpg")
    qs = [srt[int(len(srt) * p)] for p in np.linspace(0.05, 0.6, 24)]       # spread over the low-middle range
    montage(qs, out / f"ladder_edge_{args.split}.jpg")
    for k, v in report.items():
        if k != "per_class_median_edge_score":
            print(f"{k}: {v}")
    print("lowest per-class median edge_score [n, median]:")
    for c, v in list(report["per_class_median_edge_score"].items())[:8]:
        print(f"   {c:45s} {v}")
    print(f"Saved -> {out.resolve()}")


if __name__ == "__main__":
    main()