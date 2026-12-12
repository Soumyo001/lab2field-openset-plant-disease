#!/usr/bin/env python3
"""
Step 15a — Descriptive breakdown of the frozen method vs the baseline (EXPLORATORY, no decisions).

Run after the final evaluation. Nothing here may change the method; every number is a
description of results already fixed, to explain WHERE the gains and failures are.

Per unknown label (near and far):  n images, AUROC field knowns vs that label for METHOD and
                                   baseline (mean over seeds), difference.
Per known class:                   n field images, accuracy METHOD and baseline (mean over seeds),
                                   difference, and the class METHOD predicts most often when wrong.

Usage (from the project root):
  python scripts/breakdown.py --split field_dev
  python scripts/breakdown.py --split field_test --final
Writes results/step15/{unknown_labels,known_classes}_<split>.csv
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.special import softmax

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from final_eval import align, run_logits, zero_shot  # noqa: E402
from open_score import auroc  # noqa: E402
from src.data import known_classes  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="field_dev", choices=["field_dev", "field_test"])
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--splits", default="results/step5/splits.csv")
    ap.add_argument("--min-n", type=int, default=30, help="print only rows with at least this many images")
    args = ap.parse_args()
    if args.split == "field_test" and not args.final:
        raise SystemExit("field_test needs --final")

    classes = known_classes(args.splits)
    meta = {}
    with open(args.splits, newline="") as f:
        for r in csv.DictReader(f):
            meta[r["path"]] = r

    P, Y, BIO = zero_shot("bioclip2", args.split, classes)
    Pv, Yv, BIOv = zero_shot("bioclip2", "pv_val", classes)
    zb = lambda v: (v - BIOv.max(1).mean()) / BIOv.max(1).std()  # noqa: E731
    labels = np.array([meta[p]["label"] for p in P])
    roles = np.array([meta[p]["role"] for p in P])
    k = Y >= 0

    pred = {"baseline": [], "METHOD": []}
    score = {"baseline": [], "METHOD": []}
    for s in args.seeds:
        r = f"vit_base_patch14_dinov2_frozen_s{s}"
        D = align(P, Y, *run_logits(r, args.split, classes), f"{r} {args.split}")
        Dv = align(Pv, Yv, *run_logits(r, "pv_val", classes), f"{r} pv_val")
        dm, ds = Dv.max(1).mean(), Dv.max(1).std()
        pred["baseline"].append(D.argmax(1))
        score["baseline"].append(D.max(1))
        pred["METHOD"].append((0.5 * softmax(BIO, 1) + 0.5 * softmax(D, 1)).argmax(1))
        score["METHOD"].append(0.5 * (zb(BIO.max(1)) + (D.max(1) - dm) / ds))

    out_dir = Path("results/step15")
    out_dir.mkdir(parents=True, exist_ok=True)

    # unknown labels
    rows = []
    for lab in sorted(set(labels[~k])):
        m = labels == lab
        a = {n: np.mean([auroc(score[n][i][k], score[n][i][m]) for i in range(len(args.seeds))])
             for n in pred}
        rows.append({"role": roles[m][0], "label": lab, "n": int(m.sum()),
                     "auroc_baseline": a["baseline"], "auroc_method": a["METHOD"],
                     "diff": a["METHOD"] - a["baseline"]})
    rows.sort(key=lambda r: (r["role"], r["diff"]))
    f1 = out_dir / f"unknown_labels_{args.split}.csv"
    with open(f1, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{args.split}: unknown labels (AUROC field knowns vs label, mean over seeds{', n >= %d' % args.min_n})")
    print(f"{'role':20s} {'label':40s} {'n':>5s} {'base':>6s} {'method':>6s} {'diff':>7s}")
    for r in rows:
        if r["n"] >= args.min_n:
            print(f"{r['role']:20s} {r['label'][:40]:40s} {r['n']:5d} {r['auroc_baseline']:6.3f} "
                  f"{r['auroc_method']:6.3f} {100 * r['diff']:+7.1f}")

    # known classes
    rows = []
    for c in sorted(set(Y[k])):
        m = Y == c
        acc = {n: np.mean([(pred[n][i][m] == c).mean() for i in range(len(args.seeds))]) for n in pred}
        wrong = pred["METHOD"][0][m & (pred["METHOD"][0] != c)]
        top = classes[np.bincount(wrong, minlength=len(classes)).argmax()] if len(wrong) else ""
        rows.append({"class": classes[c], "n": int(m.sum()), "acc_baseline": acc["baseline"],
                     "acc_method": acc["METHOD"], "diff": acc["METHOD"] - acc["baseline"],
                     "method_top_confusion_seed0": top})
    rows.sort(key=lambda r: r["diff"])
    f2 = out_dir / f"known_classes_{args.split}.csv"
    with open(f2, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n{args.split}: known classes (accuracy, mean over seeds)")
    print(f"{'class':45s} {'n':>5s} {'base':>6s} {'method':>6s} {'diff':>7s}  top confusion (method, seed 0)")
    for r in rows:
        if r["n"] >= args.min_n:
            print(f"{r['class'][:45]:45s} {r['n']:5d} {r['acc_baseline']:6.3f} {r['acc_method']:6.3f} "
                  f"{100 * r['diff']:+7.1f}  {r['method_top_confusion_seed0']}")
    print(f"\nSaved -> {f1.resolve()}\n         {f2.resolve()}")


if __name__ == "__main__":
    main()