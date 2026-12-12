#!/usr/bin/env python3
"""
Step 12a (2/2) — Heads on FROZEN embeddings, no image is re-processed:
  zero-shot   logits = logit_scale · cos(image embedding, class text embedding)   (no PlantVillage at all)
  feature LP  multinomial logistic regression on pv_train embeddings (full-batch L-BFGS),
              L2 strength chosen on pv_val NLL from a fixed grid (protocol: selection on pv_val only)

Same LP recipe for every backbone, so backbones are compared fairly. A DINOv2 run's saved penultimate
features (results/step6/runs/<run>/outputs_<split>.npz, from train.py / extract.py) can be used too:
that is the CONTROL (same backbone as our best model, but trained by this recipe).
Features: L2-normalised, then standardised with pv_train mean / std.

Writes results/step12/heads/<name>/ (config.json + outputs_{pv_val,pv_test,field_dev}.npz) in the
format scripts/compare_pair.py reads.

Usage (from the project root):
  python scripts/feature_probe.py --emb bioclip2                         # zero-shot + LP
  python scripts/feature_probe.py --run vit_base_patch14_dinov2_frozen_s0  # LP control
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import known_classes  # noqa: E402

SPLITS = ("pv_train", "pv_val", "pv_test", "field_dev")
GRID = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)


def load(args, split):
    if args.emb:
        z = np.load(Path("results/step12/emb") / args.emb / f"emb_{split}.npz")
        X = z["emb"]
    else:
        z = np.load(Path("results/step6/runs") / args.run / f"outputs_{split}.npz")
        X = z["feats"]
    return z["path"].astype(str), z["y"].astype(int), X.astype(np.float32)


def write(name, classes, data, logits, meta):
    d = Path("results/step12/heads") / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps({"classes": classes, **meta}, indent=2))
    for split in ("pv_val", "pv_test", "field_dev"):
        p, y, _ = data[split]
        np.savez_compressed(d / f"outputs_{split}.npz", path=p, y=y, logits=logits[split].astype(np.float32))


def acc(logits, y):
    k = y >= 0
    return (logits[k].argmax(1) == y[k]).mean()


def fit(Xtr, ytr, lam, device, iters):
    W = torch.zeros(Xtr.shape[1], int(ytr.max()) + 1, device=device, requires_grad=True)
    b = torch.zeros(W.shape[1], device=device, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=iters, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(Xtr @ W + b, ytr) + lam * (W ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return W.detach(), b.detach()


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--emb", help="tag under results/step12/emb (from embed.py)")
    g.add_argument("--run", help="train.py run whose saved feats to use (control)")
    ap.add_argument("--splits", default="results/step5/splits.csv")
    ap.add_argument("--iters", type=int, default=500)
    args = ap.parse_args()

    classes = known_classes(args.splits)
    tag = args.emb or args.run
    if args.run:
        cfg = json.loads((Path("results/step6/runs") / args.run / "config.json").read_text())
        if cfg["classes"] != classes:
            raise SystemExit("run's class order differs from known_classes()")
    data = {s: load(args, s) for s in SPLITS}
    if (data["pv_train"][1] < 0).any():
        raise SystemExit("pv_train contains rows without a known label")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---------------- zero-shot (vision-language models only) ----------------
    tfile = Path("results/step12/emb") / tag / "text.npz" if args.emb else None
    if tfile is not None and tfile.is_file():
        t = np.load(tfile)
        if list(t["classes"].astype(str)) != classes:
            raise SystemExit("text.npz class order differs from known_classes()")
        zl = {}
        for s, (_, y, X) in data.items():
            Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
            zl[s] = float(t["logit_scale"]) * Xn @ t["text"].T
        write(f"{tag}__zeroshot", classes, data, zl, {"head": "zero-shot", "source": tag})
        print("zero-shot  : " + "  ".join(f"{s} {acc(zl[s], data[s][1]):.4f}" for s in SPLITS), flush=True)

    # ---------------- feature linear probe ----------------
    def prep(X):
        return X / np.linalg.norm(X, axis=1, keepdims=True)
    mu, sd = prep(data["pv_train"][2]).mean(0), prep(data["pv_train"][2]).std(0) + 1e-6
    T = {s: torch.tensor((prep(X) - mu) / sd, device=device) for s, (_, _, X) in data.items()}
    ytr = torch.tensor(data["pv_train"][1], device=device)
    yva = torch.tensor(data["pv_val"][1], device=device)
    best = None
    for lam in GRID:
        W, b = fit(T["pv_train"], ytr, lam, device, args.iters)
        nll = F.cross_entropy(T["pv_val"] @ W + b, yva).item()
        va = ((T["pv_val"] @ W + b).argmax(1) == yva).float().mean().item()
        print(f"  L2 {lam:g}: pv_val acc {va:.4f} nll {nll:.4f}", flush=True)
        if best is None or nll < best[0]:
            best = (nll, lam, W, b)
    nll, lam, W, b = best
    if lam in (GRID[0], GRID[-1]):
        print(f"  WARNING: chosen L2 {lam:g} is at the edge of the grid", flush=True)
    ll = {s: (T[s] @ W + b).cpu().numpy() for s in SPLITS}
    write(f"{tag}__lp", classes, data, ll, {"head": "feature-LP", "source": tag, "l2": lam,
                                            "selected_on": "pv_val NLL", "grid": GRID})
    print(f"feature LP (L2 {lam:g}): " + "  ".join(f"{s} {acc(ll[s], data[s][1]):.4f}" for s in SPLITS))
    print(f"Saved -> {Path('results/step12/heads').resolve()}")


if __name__ == "__main__":
    main()