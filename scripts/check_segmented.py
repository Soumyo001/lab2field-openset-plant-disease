#!/usr/bin/env python3
"""
Step 8b (prep) — Pair every PlantVillage image in our splits with its official SEGMENTED version
(raw/segmented: same leaf, background removed / set to black) and check the masks are usable.

Pairing key: (class folder, file stem in lowercase without "_final_masked"), the same suffix the
official loader strips. Reports coverage per split, unmatched examples and how much of each
segmented image is background (near-black), on a random sample.

Read-only except results/step8/segmented_pairs.csv and results/step8/segmented_report.json.

Usage (from the project root):
  python scripts/check_segmented.py
"""
import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image


def key_of(path):
    p = Path(path)
    return p.parent.name, p.stem.lower().replace("_final_masked", "").strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="results/step5/splits.csv")
    ap.add_argument("--seg-root", default="data/raw/PlantVillage-Dataset/raw/segmented")
    ap.add_argument("--out-dir", default="results/step8")
    ap.add_argument("--sample", type=int, default=500)
    ap.add_argument("--black", type=int, default=10, help="pixel counts as background if max(R,G,B) < this")
    args = ap.parse_args()

    seg_files = [p for p in Path(args.seg_root).rglob("*") if p.is_file()]
    if not seg_files:
        raise SystemExit(f"no files under {args.seg_root}")
    seg_by_key = {}
    dup_keys = 0
    for p in seg_files:
        k = key_of(p)
        dup_keys += k in seg_by_key
        seg_by_key[k] = p
    with open(args.splits, newline="") as f:
        pv = [r for r in csv.DictReader(f) if r["dataset"] == "plantvillage"]

    pairs, missing = [], []
    for r in pv:
        s = seg_by_key.get(key_of(r["path"]))
        (pairs if s else missing).append((r, s))
    cover = Counter(r["split"] for r, _ in pairs)
    total = Counter(r["split"] for r in pv)

    rng = random.Random(0)
    bg, sizes = [], Counter()
    for r, s in rng.sample(pairs, min(args.sample, len(pairs))):
        with Image.open(s) as im:
            a = np.asarray(im.convert("RGB"))
        sizes[a.shape[:2]] += 1
        bg.append(float((a.max(axis=2) < args.black).mean()))
    bg = np.array(bg)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "segmented_pairs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "split", "label", "seg_path"])
        for r, s in pairs:
            w.writerow([r["path"], r["split"], r["label"], str(s)])
    report = {
        "segmented_files": len(seg_files),
        "segmented_extensions": dict(Counter(p.suffix for p in seg_files)),
        "duplicate_keys_in_segmented": dup_keys,
        "pv_rows": len(pv),
        "matched_per_split": {s: f"{cover[s]}/{total[s]}" for s in ("pv_train", "pv_val", "pv_test")},
        "unmatched_examples": [r["path"] for r, _ in missing[:5]],
        "sample_sizes": {f"{h}x{w}": n for (h, w), n in sizes.items()},
        "background_share_sample": {
            "n": int(len(bg)), "mean": round(float(bg.mean()), 3),
            "p05": round(float(np.quantile(bg, 0.05)), 3), "median": round(float(np.median(bg)), 3),
            "p95": round(float(np.quantile(bg, 0.95)), 3),
            "share_below_0.05": round(float((bg < 0.05).mean()), 3)},
    }
    (out / "segmented_report.json").write_text(json.dumps(report, indent=2))
    for k, v in report.items():
        print(f"{k}: {v}")
    print(f"Saved -> {out.resolve()}")


if __name__ == "__main__":
    main()