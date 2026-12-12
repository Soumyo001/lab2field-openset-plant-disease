#!/usr/bin/env python3
"""
Step 12b — Combine two heads by averaging their class PROBABILITIES (no training, nothing tuned).

  p(class | image) = w · softmax(logits_A) + (1 − w) · softmax(logits_B)        w = 0.5 (fixed)
  saved "logits"   = log p   (so argmax is the ensemble prediction; MaxLogit on it = log of the
                              ensemble's max probability, i.e. MSP of the ensemble)

Why probabilities: zero-shot logits (100 · cosine) and linear-probe logits live on different
scales; softmax puts both on the same [0, 1] scale before mixing. w is fixed at 0.5 because pv_val
cannot choose it (zero-shot is poor on lab images, so pv_val would always pick the lab head: the
same blindness seen in Steps 11a/11b).

A head is a run name (results/step6/runs/<run>) or a directory with config.json + outputs_<split>.npz
(e.g. results/step12/heads/clip_l14__zeroshot). Rows are matched by image path.
Writes results/step12/ens/<name>/ in the format scripts/compare_pair.py reads.

Usage (from the project root):
  python scripts/ensemble_heads.py --a results/step12/heads/clip_l14__zeroshot \
      --b results/step12/heads/clip_l14__lp --name clip_zs+clip_lp
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import log_softmax, logsumexp

RUNS = Path("results/step6/runs")
SPLITS = ("pv_val", "pv_test", "field_dev")


def head_dir(h):
    return Path(h) if "/" in h else RUNS / h


def load(h, split):
    z = np.load(head_dir(h) / f"outputs_{split}.npz")
    return z["path"].astype(str), z["y"].astype(int), z["logits"].astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--w", type=float, default=0.5, help="weight of head A (fixed a priori: 0.5)")
    ap.add_argument("--name", required=True)
    args = ap.parse_args()

    ca = json.loads((head_dir(args.a) / "config.json").read_text())["classes"]
    cb = json.loads((head_dir(args.b) / "config.json").read_text())["classes"]
    if ca != cb:
        raise SystemExit("the two heads use different class orders")
    out = Path("results/step12/ens") / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({"classes": ca, "a": args.a, "b": args.b, "w": args.w,
                                                 "combine": "probability average"}, indent=2))
    print(f"{'split':10s} {'acc A':>7s} {'acc B':>7s} {'acc ens':>8s}   agree(A,B)")
    for split in SPLITS:
        pa, ya, la = load(args.a, split)
        pb, yb, lb = load(args.b, split)
        if set(pa) != set(pb) or len(pa) != len(pb):
            raise SystemExit(f"{split}: the two heads did not score the same images")
        pos = {p: i for i, p in enumerate(pb)}
        o = np.array([pos[p] for p in pa])
        yb, lb = yb[o], lb[o]
        if not np.array_equal(ya, yb):
            raise SystemExit(f"{split}: labels differ between heads")
        log_p = logsumexp(np.stack([np.log(args.w) + log_softmax(la, 1),
                                    np.log(1 - args.w) + log_softmax(lb, 1)]), axis=0)
        np.savez_compressed(out / f"outputs_{split}.npz", path=pa, y=ya, logits=log_p.astype(np.float32))
        k = ya >= 0
        acc = lambda L: (L[k].argmax(1) == ya[k]).mean()  # noqa: E731
        agree = (la.argmax(1) == lb.argmax(1)).mean()
        print(f"{split:10s} {acc(la):7.4f} {acc(lb):7.4f} {acc(log_p):8.4f}   agree(A,B) {agree:.3f}")
    print(f"Saved -> {out.resolve()}")


if __name__ == "__main__":
    main()