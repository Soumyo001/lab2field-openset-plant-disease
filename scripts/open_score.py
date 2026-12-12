#!/usr/bin/env python3
"""
Step 13a — Which UNKNOWN score to pair with the chosen classifier (predictions fixed, no training).

Open-set recognition needs two things per image: a predicted class and a score saying how likely the
image belongs to ANY known class. They do not have to come from the same head. The predictions here
come from --pred (the Step-12b method); each candidate score may come from any head.

Score kinds (computed from a head's saved logits L):
  maxlogit  max_c L        msp  max_c softmax(L)        energy  logsumexp_c L
  zmean     mean of several scores, each z-standardised with its pv_val mean / std (label-free,
            in-distribution statistics only)
Higher score = more likely known (project convention).

Metrics on field_dev (knowns vs near / far / all unknowns):
  AUROC                  known vs unknown, ignores whether the class prediction is right
  OSCR (Dhamija 2018)    area under CCR(threshold) vs FPR(threshold): a known only counts when it is
                         ACCEPTED and CORRECTLY classified -> combines accuracy and detection (primary)
Paired group bootstrap (Step-4/5 split groups) of every candidate minus the first one (the baseline).

Usage (from the project root):
  python scripts/open_score.py --pred results/step12/ens/bio_zs+dino_lp \
      --score ens_msp=results/step12/ens/bio_zs+dino_lp:maxlogit \
      --score bio_maxlogit=results/step12/heads/bioclip2__zeroshot:maxlogit ...
  (--score NAME=HEAD:KIND, or NAME=zmean:OTHER1,OTHER2 to average already-defined scores)
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp, softmax
from scipy.stats import rankdata

RUNS = Path("results/step6/runs")


def head_dir(h):
    return Path(h) if "/" in h else RUNS / h


def load(h, split):
    z = np.load(head_dir(h) / f"outputs_{split}.npz")
    return z["path"].astype(str), z["y"].astype(int), z["logits"].astype(np.float64)


def score_of(L, kind):
    if kind == "maxlogit":
        return L.max(1)
    if kind == "msp":
        return softmax(L, 1).max(1)
    if kind == "energy":
        return logsumexp(L, 1)
    raise SystemExit(f"unknown score kind {kind}")


def auroc(known, unknown):
    r = rankdata(np.concatenate([known, unknown]))
    nk, nu = len(known), len(unknown)
    return (r[:nk].sum() - nk * (nk + 1) / 2) / (nk * nu)


def oscr(s_known, correct, s_unknown):
    """Area under CCR vs FPR, thresholds swept over all score values (ties handled together)."""
    s = np.concatenate([s_known, s_unknown])
    is_k = np.r_[np.ones(len(s_known), bool), np.zeros(len(s_unknown), bool)]
    c = np.r_[correct.astype(float), np.zeros(len(s_unknown))]
    order = np.argsort(-s, kind="mergesort")
    s, is_k, c = s[order], is_k[order], c[order]
    last = np.r_[s[1:] != s[:-1], True]                      # end of each tie group
    ccr = np.cumsum(c)[last] / len(s_known)
    fpr = np.cumsum(~is_k)[last] / len(s_unknown)
    ccr, fpr = np.r_[0.0, ccr], np.r_[0.0, fpr]
    return float(np.sum((fpr[1:] - fpr[:-1]) * (ccr[1:] + ccr[:-1]) / 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="head whose argmax gives the class predictions")
    ap.add_argument("--score", action="append", required=True, help="NAME=HEAD:KIND or NAME=zmean:A,B")
    ap.add_argument("--splits", default="results/step5/splits.csv")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/step13/open_score.json")
    ap.add_argument("--exact-only", action="store_true",
                    help="sensitivity check: drop known field images whose label is only an approximate "
                         "name match (Step 3, splits.csv column 'match' == 'approx')")
    args = ap.parse_args()

    meta = {}
    with open(args.splits, newline="") as f:
        for r in csv.DictReader(f):
            meta[r["path"]] = r
    P, Y, LP = load(args.pred, "field_dev")
    pred = LP.argmax(1)

    def aligned(h, split, ref_paths):
        p, y, L = load(h, split)
        pos = {q: i for i, q in enumerate(p)}
        if set(p) != set(ref_paths):
            raise SystemExit(f"{h}: different image set on {split}")
        return L[np.array([pos[q] for q in ref_paths])]

    Pv = load(args.pred, "pv_val")[0]
    scores, val_scores = {}, {}
    for spec in args.score:
        name, rhs = spec.split("=", 1)
        if rhs.startswith("zmean:"):
            parts = rhs[len("zmean:"):].split(",")
            zs = [(scores[q] - val_scores[q].mean()) / val_scores[q].std() for q in parts]
            zv = [(val_scores[q] - val_scores[q].mean()) / val_scores[q].std() for q in parts]
            scores[name], val_scores[name] = np.mean(zs, 0), np.mean(zv, 0)
        else:
            h, kind = rhs.rsplit(":", 1)
            scores[name] = score_of(aligned(h, "field_dev", P), kind)
            val_scores[name] = score_of(aligned(h, "pv_val", Pv), kind)
    names = list(scores)

    if args.exact_only:
        match = np.array([meta[p].get("match", "") for p in P])
        drop = (Y >= 0) & (match == "approx")
        print(f"--exact-only: dropping {drop.sum()} approx-match knowns of {(Y >= 0).sum()} "
              f"(match values among knowns: {sorted(set(match[Y >= 0].tolist()))})")
        keep = ~drop
        P, Y, pred = P[keep], Y[keep], pred[keep]
        scores = {n: v[keep] for n, v in scores.items()}
    roles = np.array([meta[p]["role"] for p in P])
    k = Y >= 0
    near = ~k & (np.char.find(roles.astype(str), "near") >= 0)
    far = ~k & (np.char.find(roles.astype(str), "far") >= 0)
    if (k | near | far).sum() != len(Y):
        raise SystemExit("some rows are neither known, near nor far")
    correct = pred == Y
    _, g = np.unique([meta[p]["split_group"] for p in P], return_inverse=True)
    print(f"predictions from {args.pred}: field-known accuracy {correct[k].mean():.4f}  "
          f"(known {k.sum()}, near {near.sum()}, far {far.sum()})")

    def metrics(s, idx):
        kk, nn, ff = idx[k[idx]], idx[near[idx]], idx[far[idx]]
        uu = np.r_[nn, ff]
        return {"oscr_all": oscr(s[kk], correct[kk], s[uu]), "oscr_near": oscr(s[kk], correct[kk], s[nn]),
                "oscr_far": oscr(s[kk], correct[kk], s[ff]),
                "auroc_near": auroc(s[kk], s[nn]), "auroc_far": auroc(s[kk], s[ff])}

    full = np.arange(len(Y))
    base = {n: metrics(scores[n], full) for n in names}
    rng = np.random.default_rng(args.seed)
    G = g.max() + 1
    diffs = {n: {m: [] for m in base[names[0]]} for n in names[1:]}
    for _ in range(args.n_boot):
        idx = np.repeat(full, np.bincount(rng.integers(0, G, G), minlength=G)[g])
        m0 = metrics(scores[names[0]], idx)
        for n in names[1:]:
            m = metrics(scores[n], idx)
            for key in m:
                diffs[n][key].append(m[key] - m0[key])

    cols = list(base[names[0]])
    print(f"\n{'score':16s} " + " ".join(f"{c:>10s}" for c in cols))
    for n in names:
        print(f"{n:16s} " + " ".join(f"{base[n][c]:10.4f}" for c in cols))
    print(f"\npaired difference vs '{names[0]}' [95% CI]  (* = CI excludes 0)")
    report = {"pred": args.pred, "field_acc": float(correct[k].mean()), "scores": args.score,
              "values": base, "diff_vs_first": {}}
    for n in names[1:]:
        cells, rep = [], {}
        for c in cols:
            lo, hi = np.percentile(diffs[n][c], [2.5, 97.5])
            d = base[n][c] - base[names[0]][c]
            cells.append(f"{c} {d:+.4f} [{lo:+.4f}, {hi:+.4f}]{'*' if lo > 0 or hi < 0 else ''}")
            rep[c] = {"diff": d, "ci": [lo, hi]}
        report["diff_vs_first"][n] = rep
        print(f"  {n}:\n    " + "\n    ".join(cells))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2, default=float))
    print(f"\nSaved -> {Path(args.out).resolve()}")


if __name__ == "__main__":
    main()