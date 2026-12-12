#!/usr/bin/env python3
"""
Step 14 — Final evaluation of the frozen method and the baselines (no choice is made here).

Everything is fixed before this script runs (Steps 12b, 13a): nothing is tuned, selected or
re-weighted on the evaluated split.

Systems (per DINOv2-B seed where a DINOv2 head is involved):
  baseline   prediction = DINOv2-B frozen LP argmax        score = its MaxLogit
  bio_zs     prediction = BioCLIP 2 zero-shot argmax       score = its max cosine logit
  clip_zs    prediction = CLIP-L/14 zero-shot argmax       score = its max cosine logit   (reference)
  METHOD     prediction = argmax[0.5·softmax(BioCLIP 2 zero-shot) + 0.5·softmax(DINOv2-B LP)]
             score      = mean of z(BioCLIP 2 max cosine logit), z(DINOv2-B MaxLogit),
                          z = standardised with pv_val mean / std (label-free, lab data only)
Metrics (field knowns vs near / far / all unknowns): known-class accuracy, macro-F1 over the known
classes present, OSCR all / near / far, AUROC near / far; PV test accuracy for reference.
Paired group bootstrap (split groups) of METHOD − baseline, per seed.

Built-in check: run with --split field_dev first; it must reproduce the Step-13b numbers
(seed 0: method acc 0.5305 OSCR 0.4378; baseline acc 0.3850 OSCR 0.3226).
field_test requires --final.

Usage (from the project root):
  python scripts/final_eval.py --split field_dev                 # reproduction check
  python scripts/final_eval.py --split field_test --final        # THE final evaluation
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import softmax

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from open_score import auroc, oscr  # noqa: E402
from src.data import known_classes  # noqa: E402

RUNS = Path("results/step6/runs")
EMB = Path("results/step12/emb")


def zero_shot(tag, split, classes):
    t = np.load(EMB / tag / "text.npz")
    if list(t["classes"].astype(str)) != classes:
        raise SystemExit(f"{tag}: text class order differs")
    z = np.load(EMB / tag / f"emb_{split}.npz")
    X = z["emb"].astype(np.float64)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return z["path"].astype(str), z["y"].astype(int), float(t["logit_scale"]) * X @ t["text"].T


def run_logits(run, split, classes):
    if json.loads((RUNS / run / "config.json").read_text())["classes"] != classes:
        raise SystemExit(f"{run}: class order differs")
    z = np.load(RUNS / run / f"outputs_{split}.npz")
    return z["path"].astype(str), z["y"].astype(int), z["logits"].astype(np.float64)


def align(ref_paths, ref_y, paths, y, L, what):
    if len(paths) != len(ref_paths) or set(paths) != set(ref_paths):
        raise SystemExit(f"{what}: different image set")
    pos = {p: i for i, p in enumerate(paths)}
    o = np.array([pos[p] for p in ref_paths])
    if not np.array_equal(y[o], ref_y):
        raise SystemExit(f"{what}: labels differ")
    return L[o]


def macro_f1(pred, y):
    f = []
    for c in np.unique(y):
        tp = np.sum((pred == c) & (y == c))
        fp, fn = np.sum((pred == c) & (y != c)), np.sum((pred != c) & (y == c))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="field_test", choices=["field_dev", "field_test"])
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--exact-only", action="store_true", help="drop approx-match knowns (sensitivity)")
    ap.add_argument("--splits", default="results/step5/splits.csv")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    if args.split == "field_test" and not args.final:
        raise SystemExit("field_test is touched once, at the end: add --final")

    classes = known_classes(args.splits)
    meta = {}
    with open(args.splits, newline="") as f:
        for r in csv.DictReader(f):
            meta[r["path"]] = r

    P, Y, BIO = zero_shot("bioclip2", args.split, classes)
    CLIP = align(P, Y, *zero_shot("clip_l14", args.split, classes), "clip_l14")
    Pv, Yv, BIOv = zero_shot("bioclip2", "pv_val", classes)
    DINO, DINOv, PVT = {}, {}, {}
    for s in args.seeds:
        r = f"vit_base_patch14_dinov2_frozen_s{s}"
        DINO[s] = align(P, Y, *run_logits(r, args.split, classes), f"{r} {args.split}")
        DINOv[s] = align(Pv, Yv, *run_logits(r, "pv_val", classes), f"{r} pv_val")
        PVT[s] = run_logits(r, "pv_test", classes)
    Pt, Yt, BIOt = zero_shot("bioclip2", "pv_test", classes)

    keep = np.ones(len(Y), bool)
    if args.exact_only:
        match = np.array([meta[p].get("match", "") for p in P])
        keep = ~((Y >= 0) & (match == "approx"))
        print(f"--exact-only: dropping {(~keep).sum()} approx-match knowns of {(Y >= 0).sum()}")
    P, Y, BIO, CLIP = P[keep], Y[keep], BIO[keep], CLIP[keep]
    DINO = {s: v[keep] for s, v in DINO.items()}

    roles = np.array([meta[p]["role"] for p in P])
    k = Y >= 0
    near = ~k & (np.char.find(roles.astype(str), "near") >= 0)
    far = ~k & (np.char.find(roles.astype(str), "far") >= 0)
    if (k | near | far).sum() != len(Y):
        raise SystemExit("some rows are neither known, near nor far")
    _, g = np.unique([meta[p]["split_group"] for p in P], return_inverse=True)
    print(f"{args.split}: known {k.sum()}, near {near.sum()}, far {far.sum()}, groups {g.max() + 1}")

    def z(v, ref):
        if ref.std() == 0:
            raise SystemExit("a pv_val score has zero spread: cannot standardise")
        return (v - ref.mean()) / ref.std()

    def systems(s):
        pb = softmax(BIO, 1)
        out = {"baseline": (DINO[s].argmax(1), DINO[s].max(1)),
               "bio_zs": (BIO.argmax(1), BIO.max(1)),
               "clip_zs": (CLIP.argmax(1), CLIP.max(1)),
               "METHOD": ((0.5 * pb + 0.5 * softmax(DINO[s], 1)).argmax(1),
                          0.5 * (z(BIO.max(1), BIOv.max(1)) + z(DINO[s].max(1), DINOv[s].max(1))))}
        return out

    def metrics(pred, score, idx):
        kk, nn, ff = idx[k[idx]], idx[near[idx]], idx[far[idx]]
        corr = pred[kk] == Y[kk]
        return {"acc": corr.mean(), "macro_f1": macro_f1(pred[kk], Y[kk]),
                "oscr_all": oscr(score[kk], corr, score[np.r_[nn, ff]]),
                "oscr_near": oscr(score[kk], corr, score[nn]), "oscr_far": oscr(score[kk], corr, score[ff]),
                "auroc_near": auroc(score[kk], score[nn]), "auroc_far": auroc(score[kk], score[ff])}

    full = np.arange(len(Y))
    cols = ["acc", "macro_f1", "oscr_all", "oscr_near", "oscr_far", "auroc_near", "auroc_far"]
    report = {"split": args.split, "exact_only": args.exact_only, "seeds": {}}
    print(f"\n{'seed':>4s} {'system':10s} " + " ".join(f"{c:>10s}" for c in cols))
    for s in args.seeds:
        sysm = systems(s)
        vals = {n: metrics(*sysm[n], full) for n in sysm}
        for n in sysm:
            print(f"{s:4d} {n:10s} " + " ".join(f"{vals[n][c]:10.4f}" for c in cols))
        rng = np.random.default_rng(s)
        G = g.max() + 1
        diffs = {c: [] for c in cols}
        for _ in range(args.n_boot):
            idx = np.repeat(full, np.bincount(rng.integers(0, G, G), minlength=G)[g])
            a, b = metrics(*sysm["baseline"], idx), metrics(*sysm["METHOD"], idx)
            for c in cols:
                diffs[c].append(b[c] - a[c])
        ci = {c: [float(np.percentile(diffs[c], 2.5)), float(np.percentile(diffs[c], 97.5))] for c in cols}
        print("     METHOD − baseline: " + "  ".join(
            f"{c} {vals['METHOD'][c] - vals['baseline'][c]:+.4f} [{ci[c][0]:+.4f}, {ci[c][1]:+.4f}]"
            for c in ("acc", "oscr_all", "auroc_near", "auroc_far")))
        pt_p, pt_y, pt_l = PVT[s]
        bio_t = align(pt_p, pt_y, Pt, Yt, BIOt, "pv_test bio")
        pv_acc = ((0.5 * softmax(bio_t, 1) + 0.5 * softmax(pt_l, 1)).argmax(1) == pt_y).mean()
        print(f"     PV test accuracy: METHOD {pv_acc:.4f}   baseline {(pt_l.argmax(1) == pt_y).mean():.4f}\n")
        report["seeds"][s] = {"values": vals, "method_minus_baseline_ci": ci, "pv_test_acc_method": pv_acc}

    print("mean ± sd over seeds:")
    for n in ("baseline", "bio_zs", "clip_zs", "METHOD"):
        arr = {c: np.array([report["seeds"][s]["values"][n][c] for s in args.seeds]) for c in cols}
        print(f"  {n:10s} " + "  ".join(f"{c} {arr[c].mean():.4f}±{arr[c].std(ddof=1) if len(args.seeds) > 1 else 0:.4f}"
                                       for c in ("acc", "macro_f1", "oscr_all", "auroc_near", "auroc_far")))
    out = Path("results/step14") / f"final_{args.split}{'_exact' if args.exact_only else ''}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=float))
    print(f"\nSaved -> {out.resolve()}")


if __name__ == "__main__":
    main()