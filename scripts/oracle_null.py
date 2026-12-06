#!/usr/bin/env python3
"""
Step 10b — Is the multi-view "oracle" real signal or just "27 tries"? (no GPU; uses Step-10a logits)

oracle_any counts an image as solved if ANY of its 27 views predicts the true class. With 27 tries
the model can hit the right class by luck, especially among the few diseases of the right crop
(field crop accuracy is 0.71, so most views already land in the right crop). So we compare the
real hit rate with a NULL hit rate: how often the views hit a RANDOM WRONG disease of the SAME crop.

Per known image with >= 1 other class in its crop (m = number of other same-crop classes):
  P        = set of classes predicted (top-1) by the views
  hit      = [true class in P]
  null     = |P ∩ other same-crop classes| / m      (expected hit for a random same-crop wrong label)
  excess   = hit − null                              (information about the TRUE disease beyond luck)
Same for the standard single view (P = {its prediction}).
FRAMING SIGNAL = excess(views) − excess(standard), with a 95% group-bootstrap CI.
Also reported: the same with a global null (random wrong label among all 37 others), number of
distinct predicted classes per image, and per scale.

Usage (from the project root):
  python scripts/oracle_null.py --run vit_base_patch14_dinov2_frozen_s0
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="field_dev")
    ap.add_argument("--splits", default="results/step5/splits.csv")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    classes = json.loads((Path("results/step6/runs") / args.run / "config.json").read_text())["classes"]
    crop_of = np.array([c.split("__")[0] for c in classes])
    z = np.load(Path("results/step10") / f"views_{args.run}_{args.split}.npz")
    paths, y = z["path"].astype(str), z["y"].astype(int)
    vpred = z["view_logits"].astype(np.float32).argmax(2)           # (N, 27)
    spred = z["std_logits"].argmax(1)                               # (N,)
    scale = z["view_meta"][:, 0].astype(float)
    group = {}
    with open(args.splits, newline="") as f:
        for r in csv.DictReader(f):
            group[r["path"]] = r["split_group"]

    k = y >= 0
    paths, y, vpred, spred = paths[k], y[k], vpred[k], spred[k]
    C = len(classes)
    same_crop = crop_of[None, :] == crop_of[y][:, None]             # (N, C)
    others = same_crop.copy()
    others[np.arange(len(y)), y] = False
    m = others.sum(1)
    multi = m > 0
    print(f"{args.run} / {args.split}: known {len(y)}, in crops with >= 2 classes {multi.sum()} "
          f"(single-class crops excluded from the same-crop null: "
          f"{sorted(set(crop_of[y[~multi]].tolist()))})")

    def onehot_sets(pred2d):
        P = np.zeros((len(y), C), bool)
        rows = np.repeat(np.arange(len(y)), pred2d.shape[1])
        P[rows, pred2d.ravel()] = True
        return P

    def per_image(P):
        hit = P[np.arange(len(y)), y].astype(float)
        null_crop = np.where(multi, (P & others).sum(1) / np.maximum(m, 1), np.nan)
        null_glob = (P.sum(1) - hit) / (C - 1)
        return hit, hit - null_crop, hit - null_glob, P.sum(1)

    S = per_image(onehot_sets(spred[:, None]))
    sets = {"all 27 views": vpred}
    for sc in (1.0, 0.7, 0.5):
        sets[f"9 views, scale {sc}"] = vpred[:, scale == sc]

    _, g = np.unique([group[p] for p in paths], return_inverse=True)
    G = g.max() + 1
    rng = np.random.default_rng(args.seed)
    boots = [np.repeat(np.arange(len(y)), np.bincount(rng.integers(0, G, G), minlength=G)[g])
             for _ in range(args.n_boot)]

    def ci(v):
        vals = [np.nanmean(v[idx]) for idx in boots]
        return np.percentile(vals, [2.5, 97.5])

    hs, ecs, egs, _ = S
    print(f"\nstandard view : hit {hs.mean():.4f} | excess vs same-crop null {np.nanmean(ecs):.4f} "
          f"| excess vs global null {egs.mean():.4f}")
    report = {"standard": {"hit": hs.mean(), "excess_crop": np.nanmean(ecs), "excess_global": egs.mean()}}
    print(f"\n{'views':20s} {'hit':>6s} {'#cls':>5s} {'null_crop':>9s} {'excess':>7s} | "
          f"FRAMING SIGNAL (same-crop) [95% CI]   | signal (global null)")
    for name, vp in sets.items():
        h, ec, eg, n = per_image(onehot_sets(vp))
        sig_c, sig_g = ec - ecs, eg - egs
        lo, hi = ci(sig_c)
        glo, ghi = ci(sig_g)
        print(f"{name:20s} {h.mean():6.4f} {n.mean():5.2f} {np.nanmean(h - ec):9.4f} {np.nanmean(ec):7.4f} | "
              f"{np.nanmean(sig_c):+.4f} [{lo:+.4f}, {hi:+.4f}]      | {np.nanmean(sig_g):+.4f} [{glo:+.4f}, {ghi:+.4f}]")
        report[name] = {"hit": h.mean(), "n_classes": n.mean(), "null_crop": np.nanmean(h - ec),
                        "signal_crop": np.nanmean(sig_c), "signal_crop_ci": [lo, hi],
                        "signal_global": np.nanmean(sig_g), "signal_global_ci": [glo, ghi]}

    out = Path("results/step10") / f"oracle_null_{args.run}_{args.split}.json"
    out.write_text(json.dumps(report, indent=2, default=float))
    print(f"\nSaved -> {out.resolve()}")


if __name__ == "__main__":
    main()