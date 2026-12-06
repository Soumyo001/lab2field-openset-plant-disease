#!/usr/bin/env python3
"""
Step 9a (prep) — Pre-compute the leaf mask of every usable PlantVillage image, once, so training
can paste leaves onto new backgrounds without re-deriving masks every epoch.

Same rule as Step 8b v2 (src/pv_masks.py): a colour image gets a mask only if its official
segmented image lines up within 1 px and the leaf covers 5-95% of the frame. Masks are eroded by
2 px (no fringe of lab background survives) and stored bit-packed (np.packbits).

Output per split: results/step9/masks_<split>.npz with
  path       colour-image path (as in splits.csv)
  packed     (N, H*W/8) uint8, the mask bits; unpack with np.unpackbits(packed[i])[:H*W].reshape(H, W)
  shape      (H, W)
  leaf_frac  leaf share of the frame
and results/step9/masks_report.json (kept / excluded per split and per class).

Usage (from the project root):
  python scripts/build_masks.py
"""
import argparse
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pv_masks import best_shift, leaf_mask, load_rgb  # noqa: E402


def one(job):
    path, seg_path = job
    col, seg = load_rgb(path), load_rgb(seg_path)
    if col.shape != seg.shape:
        return path, "size_mismatch", None, 0.0
    m = leaf_mask(seg)
    frac = float(m.mean())
    if frac < 0.05:
        return path, "leaf_too_small", None, frac
    if frac > 0.95:
        return path, "leaf_too_large", None, frac
    dy, dx = best_shift(col, seg)
    if abs(dy) > 1 or abs(dx) > 1:
        return path, "shifted", None, frac
    return path, "kept", np.packbits(m.ravel()), frac


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="results/step8/segmented_pairs.csv")
    ap.add_argument("--splits", nargs="+", default=["pv_train", "pv_val", "pv_test"])
    ap.add_argument("--out-dir", default="results/step9")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    with open(args.pairs, newline="") as f:
        pairs = list(csv.DictReader(f))
    label_of = {r["path"]: r["label"] for r in pairs}
    report = {}
    for split in args.splits:
        jobs = [(r["path"], r["seg_path"]) for r in pairs if r["split"] == split]
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            res = list(ex.map(one, jobs, chunksize=64))
        kept = [r for r in res if r[1] == "kept"]
        shapes = {tuple(load_rgb(kept[0][0]).shape[:2])}
        np.savez_compressed(out / f"masks_{split}.npz",
                            path=np.array([r[0] for r in kept]),
                            packed=np.stack([r[2] for r in kept]),
                            shape=np.array(next(iter(shapes))),
                            leaf_frac=np.array([r[3] for r in kept], dtype=np.float32))
        per_class = defaultdict(Counter)
        for r in res:
            per_class[label_of[r[0]]][r[1]] += 1
        report[split] = {
            "pairs": len(jobs), "kept": len(kept), "seconds": round(time.time() - t0, 1),
            "excluded": dict(Counter(r[1] for r in res if r[1] != "kept")),
            "classes_kept_below_80pct": {c: f"{v['kept']}/{sum(v.values())}" for c, v in sorted(per_class.items())
                                         if v["kept"] < 0.8 * sum(v.values())},
        }
        print(f"{split}: {report[split]}", flush=True)
    (out / "masks_report.json").write_text(json.dumps(report, indent=2))
    print(f"Saved -> {out.resolve()}")


if __name__ == "__main__":
    main()