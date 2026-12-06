#!/usr/bin/env python3
"""
Step 9c — Paired comparison of two runs on the SAME images (baseline A vs new run B).

Why paired: both runs predict the same field_dev images, so most image-level noise cancels when we
look at the DIFFERENCE per resample. The 95% CI comes from a group bootstrap (resample Step-4/5
split groups, never single images, so near-copies move together), applied identically to A and B.
This CI covers image sampling only, NOT seed-to-seed training noise (that needs several seeds).

Reports
  field_dev knowns : class accuracy, crop accuracy (predicted crop = true crop), B − A [95% CI]
  field_dev AUROC  : known vs near / far unknowns, MaxLogit and Energy, B − A [95% CI]
  pv_val per class : accuracy change (pv_val is never composited: a drop = compositing taught
                     something wrong, e.g. dark lesions cut by the mask)
  field per class  : classes with >= 30 field_dev images, largest gains / losses
Writes results/step9/pair_<A>__vs__<B>.json

Usage (from the project root):
  python scripts/compare_pair.py --a vit_base_patch14_dinov2_frozen_s0 --b vit_base_patch14_dinov2_frozen_comp0.5_s0
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from scipy.stats import rankdata

RUNS = Path("results/step6/runs")


def load(run, split):
    z = np.load(RUNS / run / f"outputs_{split}.npz")
    return {"path": z["path"].astype(str), "logits": z["logits"].astype(np.float64), "y": z["y"].astype(int)}


def align(a, b):
    """Reorder b so that b's rows follow a's paths; refuse if the image sets differ."""
    if len(a["path"]) != len(b["path"]) or set(a["path"]) != set(b["path"]):
        raise SystemExit("the two runs did not predict the same images")
    pos = {p: i for i, p in enumerate(b["path"])}
    order = np.array([pos[p] for p in a["path"]])
    b = {k: v[order] for k, v in b.items()}
    if not np.array_equal(a["y"], b["y"]):
        raise SystemExit("labels differ between runs (different class order?)")
    return b


def auroc(known, unknown):
    """Mann-Whitney AUROC; higher score = more likely known."""
    r = rankdata(np.concatenate([known, unknown]))
    nk, nu = len(known), len(unknown)
    return (r[:nk].sum() - nk * (nk + 1) / 2) / (nk * nu)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="baseline run")
    ap.add_argument("--b", required=True, help="new run")
    ap.add_argument("--splits", default="results/step5/splits.csv")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-n", type=int, default=30)
    args = ap.parse_args()

    classes = json.loads((RUNS / args.a / "config.json").read_text())["classes"]
    if classes != json.loads((RUNS / args.b / "config.json").read_text())["classes"]:
        raise SystemExit("class lists differ between runs")
    crop_of = np.array([c.split("__")[0] for c in classes])

    meta = {}
    with open(args.splits, newline="") as f:
        for r in csv.DictReader(f):
            meta[r["path"]] = r

    # ---------------- field_dev: paired group bootstrap ----------------
    A = load(args.a, "field_dev")
    B = align(A, load(args.b, "field_dev"))
    y = A["y"]
    roles = np.array([meta[p]["role"] for p in A["path"]])
    kind = np.where(y >= 0, "known",
                    np.where(np.char.find(roles.astype(str), "near") >= 0, "near",
                             np.where(np.char.find(roles.astype(str), "far") >= 0, "far", "?")))
    if (kind == "?").any():
        raise SystemExit(f"unrecognised role values: {sorted(set(roles[kind == '?']))}")
    print(f"field_dev: known {np.sum(kind == 'known')}, near {np.sum(kind == 'near')}, far {np.sum(kind == 'far')}"
          f"  (role values: {sorted(set(roles.tolist()))})")
    _, grp = np.unique([meta[p]["split_group"] for p in A["path"]], return_inverse=True)

    def per_run(R):
        pred = R["logits"].argmax(1)
        yk = np.where(y >= 0, y, 0)
        return {"correct": (pred == y) & (y >= 0),
                "crop_correct": (crop_of[pred] == crop_of[yk]) & (y >= 0),
                "MaxLogit": R["logits"].max(1),
                "Energy": logsumexp(R["logits"], axis=1)}

    ra, rb = per_run(A), per_run(B)

    def metrics(r, idx):
        k = idx[kind[idx] == "known"]
        out = {"field_acc": r["correct"][k].mean(), "crop_acc": r["crop_correct"][k].mean()}
        for s in ("MaxLogit", "Energy"):
            for u in ("near", "far"):
                out[f"auroc_{u}_{s}"] = auroc(r[s][k], r[s][idx[kind[idx] == u]])
        return out

    full = np.arange(len(y))
    ma, mb = metrics(ra, full), metrics(rb, full)
    rng = np.random.default_rng(args.seed)
    G = grp.max() + 1
    diffs = {m: [] for m in ma}
    for _ in range(args.n_boot):
        counts = np.bincount(rng.integers(0, G, G), minlength=G)
        idx = np.repeat(full, counts[grp])
        a_, b_ = metrics(ra, idx), metrics(rb, idx)
        for m in diffs:
            diffs[m].append(b_[m] - a_[m])

    print(f"\nA = {args.a}\nB = {args.b}\n")
    print(f"{'field_dev metric':22s} {'A':>7s} {'B':>7s}   B − A  [95% CI, paired group bootstrap]")
    result = {"a": args.a, "b": args.b, "n_boot": args.n_boot, "field_dev": {}}
    for m in ma:
        lo, hi = np.percentile(diffs[m], [2.5, 97.5])
        d = mb[m] - ma[m]
        flag = "  *" if lo > 0 or hi < 0 else ""
        print(f"{m:22s} {ma[m]:7.4f} {mb[m]:7.4f}   {d:+.4f} [{lo:+.4f}, {hi:+.4f}]{flag}")
        result["field_dev"][m] = {"a": ma[m], "b": mb[m], "diff": d, "ci": [lo, hi]}
    print("(* = CI excludes 0)")

    # ---------------- per-class: pv_val (never composited) and field_dev ----------------
    def per_class(split_a, split_b, min_n):
        rows = []
        for c in range(len(classes)):
            m = split_a["y"] == c
            if m.sum() >= min_n:
                acc_a = (split_a["logits"][m].argmax(1) == c).mean()
                acc_b = (split_b["logits"][m].argmax(1) == c).mean()
                rows.append({"class": classes[c], "n": int(m.sum()), "a": acc_a, "b": acc_b, "diff": acc_b - acc_a})
        return sorted(rows, key=lambda r: r["diff"])

    Va = load(args.a, "pv_val")
    Vb = align(Va, load(args.b, "pv_val"))
    pv = per_class(Va, Vb, 1)
    print("\npv_val per-class accuracy, classes that changed by >= 1 pt (sorted):")
    for r in pv:
        if abs(r["diff"]) >= 0.01:
            print(f"  {r['class']:40s} n={r['n']:4d}  {r['a']:.3f} -> {r['b']:.3f}  ({r['diff']:+.3f})")
    for c in ("tomato__late_blight", "tomato__early_blight", "strawberry__leaf_scorch"):
        r = next((r for r in pv if r["class"] == c), None)
        if r:
            print(f"  watch: {c:33s} n={r['n']:4d}  {r['a']:.3f} -> {r['b']:.3f}  ({r['diff']:+.3f})")

    fd = per_class(A, B, args.min_n)
    print(f"\nfield_dev per-class accuracy (classes with >= {args.min_n} images), sorted by change:")
    for r in fd:
        print(f"  {r['class']:40s} n={r['n']:4d}  {r['a']:.3f} -> {r['b']:.3f}  ({r['diff']:+.3f})")
    pa, pb = A["logits"].argmax(1), B["logits"].argmax(1)
    k = y >= 0
    top_a, top_b = np.bincount(pa[k], minlength=len(classes)), np.bincount(pb[k], minlength=len(classes))
    print("\nmost-predicted classes on field knowns (share of predictions, A -> B):")
    for c in np.argsort(-top_b)[:5]:
        print(f"  {classes[c]:40s} {top_a[c] / k.sum():.3f} -> {top_b[c] / k.sum():.3f}")

    result["pv_val_per_class"], result["field_per_class"] = pv, fd
    out = Path("results/step9") / f"pair_{args.a}__vs__{args.b}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, default=float))
    print(f"\nSaved -> {out.resolve()}")


if __name__ == "__main__":
    main()