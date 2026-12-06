#!/usr/bin/env python3
"""
Step 8c — Why did Step 8b exclude 60% of test pairs as "misaligned"? Two hypotheses:

  H1 truly misaligned: the segmented image is shifted / cropped differently from the colour photo
  H2 aligned but colour-corrected per channel: grey-level Pearson r drops even though every pixel
     is in the same place (the official description says the segmented images are colour-corrected)

Measured on a random sample of pairs:
  best_shift      pixel offset that best aligns the two images (FFT cross-correlation of gradient
                  magnitudes, so colour correction does not affect it). (0,0) = same position.
  r_grey          the v1 rule (Pearson of grey levels on leaf pixels, threshold 0.9)
  r_channel_min   lowest per-channel Spearman rank correlation: unchanged by any per-channel
                  monotonic colour correction, so H2 pairs score high, H1 pairs low

Pre-registered new rule (applied only if this check supports H2): a pair is usable if
  |dy| <= 1 and |dx| <= 1   AND   r_channel_min >= 0.9   AND   0.05 <= leaf share <= 0.95

Also: v1-rule and new-rule keep rates per class (selection bias), and a montage of v1-rejected pairs.
Read-only except results/step8/alignment/*.

Usage (from the project root):
  python scripts/check_alignment.py
"""
import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pv_masks import alignment, best_shift, leaf_mask, load_rgb  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="results/step8/segmented_pairs.csv")
    ap.add_argument("--split", default="pv_test")
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--out-dir", default="results/step8/alignment")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    with open(args.pairs, newline="") as f:
        pairs = [r for r in csv.DictReader(f) if r["split"] == args.split]
    sample = random.Random(0).sample(pairs, min(args.n, len(pairs)))

    rows = []
    for r in sample:
        col, seg = load_rgb(r["path"]), load_rgb(r["seg_path"])
        m = leaf_mask(seg)
        frac = float(m.mean())
        dy, dx = best_shift(col, seg)
        rg, rc = alignment(col, seg, m) if m.sum() > 100 else (0.0, 0.0)
        size_ok = 0.05 <= frac <= 0.95
        rows.append({"path": r["path"], "seg_path": r["seg_path"], "label": r["label"], "leaf_frac": frac,
                     "dy": dy, "dx": dx, "r_grey": rg, "r_channel_min": rc,
                     "keep_v1": size_ok and rg >= 0.9,
                     "keep_new": size_ok and abs(dy) <= 1 and abs(dx) <= 1 and rc >= 0.9})

    with open(out / "alignment_sample.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    shifts = Counter((r["dy"], r["dx"]) for r in rows)
    at0 = [r for r in rows if abs(r["dy"]) <= 1 and abs(r["dx"]) <= 1]
    q = lambda v: [round(float(x), 3) for x in np.quantile(v, [0.05, 0.25, 0.5, 0.75, 0.95])]
    per_class = defaultdict(lambda: [0, 0, 0])
    for r in rows:
        pc = per_class[r["label"]]
        pc[0] += 1
        pc[1] += r["keep_v1"]
        pc[2] += r["keep_new"]
    report = {
        "n_sample": len(rows),
        "shift_within_1px_share": round(len(at0) / len(rows), 3),
        "most_common_shifts": [[list(k), n] for k, n in shifts.most_common(6)],
        "r_grey_quantiles_5_25_50_75_95": q([r["r_grey"] for r in rows]),
        "r_channel_min_quantiles_5_25_50_75_95": q([r["r_channel_min"] for r in rows]),
        "among_aligned_r_grey_below_0.9": sum(r["r_grey"] < 0.9 for r in at0),
        "among_aligned_r_channel_min_below_0.9": sum(r["r_channel_min"] < 0.9 for r in at0),
        "keep_rate_v1": round(np.mean([r["keep_v1"] for r in rows]), 3),
        "keep_rate_new": round(np.mean([r["keep_new"] for r in rows]), 3),
        "keep_rate_per_class_v1_vs_new": {
            c: [n, round(k1 / n, 2), round(k2 / n, 2)] for c, (n, k1, k2) in sorted(per_class.items())},
    }
    (out / "alignment_report.json").write_text(json.dumps(report, indent=2))

    # montage: 8 pairs rejected by v1 -> colour | segmented | mask overlay
    rej = [r for r in rows if not r["keep_v1"]][:8]
    t = 192
    canvas = Image.new("RGB", (3 * t, len(rej) * (t + 18)), "white")
    d = ImageDraw.Draw(canvas)
    for k, r in enumerate(rej):
        col, seg = load_rgb(r["path"]), load_rgb(r["seg_path"])
        m = leaf_mask(seg)
        over = col.copy()
        over[~m] = (over[~m] * 0.3).astype(np.uint8)                     # darken everything not "leaf"
        for j, a in enumerate((col, seg, over)):
            canvas.paste(Image.fromarray(a).resize((t - 4, t - 4)), (j * t + 2, k * (t + 18) + 2))
        d.text((4, k * (t + 18) + t - 2),
               f"shift ({r['dy']},{r['dx']})  r_grey {r['r_grey']:.2f}  r_ch_min {r['r_channel_min']:.2f}  "
               f"leaf {r['leaf_frac']:.2f}", fill=(180, 0, 0))
    canvas.save(out / "v1_rejected_examples.jpg", quality=90)

    for k, v in report.items():
        if k != "keep_rate_per_class_v1_vs_new":
            print(f"{k}: {v}")
    print("keep rate per class [n, v1, new] (lowest v1 first):")
    for c, v in sorted(report["keep_rate_per_class_v1_vs_new"].items(), key=lambda kv: kv[1][1])[:10]:
        print(f"   {c:45s} {v}")
    print(f"Saved -> {out.resolve()}")


if __name__ == "__main__":
    main()