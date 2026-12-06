#!/usr/bin/env python3
"""
Step 8b — Background-swap diagnostic: does the model rely on PlantVillage's lab background?

A controlled experiment on pv_test (lab images the model never trained on). For every test leaf we
keep the LEAF PIXELS of the original colour photo exactly as they are and change ONLY the background:

  original   the unmodified photo                                   (baseline)
  black      leaf on pure black
  color      leaf on one random solid colour (fixed per image)
  clutter    leaf on a random crop of a field photo (field_dev far-unknown images: foliage, soil,
             hands, sky). Diagnostic only: these images are never used for training.

Leaf mask (src/pv_masks.py): from the official raw/segmented image (background = near-black
pixels connected to the image border, so dark lesions inside the leaf stay leaf), eroded by 2 px.
The segmented images are re-processed, so they give only the MASK; the leaf pixels always come from
the original colour photo.
v2 pair rule (Step 8c): keep a pair if the segmented image lines up within 1 px (best_shift) and the
leaf covers 5-95% of the image. The v1 rule (grey-level correlation >= 0.9) rejected 62% of pairs,
mostly correct masks of smooth healthy leaves, and biased the class mix; v1 results stay in
results/step8/background_swap/.

Reported per run and condition (same images in every condition, so differences are paired):
  accuracy and its change vs original, with 95% bootstrap CIs over physical leaves (leaf_id)
  AUROC of (pv_test leaves in this condition) vs (field_dev unknowns) for MSP / MaxLogit / Energy:
    near 1.0 = lab images still look "more known" than field unknowns. If swapping the background
    drops it toward the field-known level, the background is what made lab images look known.

Pre-registered reading: background reliance counts as SHOWN for a run if the clutter-vs-original
accuracy change is <= -5 points and its 95% CI excludes 0.

Usage (from the project root):
  python scripts/background_swap.py --runs vit_base_patch14_dinov2_frozen_s0 vit_small_patch14_dinov2_s0
"""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import eval_transform  # noqa: E402
from src.engine import build_model  # noqa: E402
from src.metrics import auroc, group_bootstrap  # noqa: E402
from src.pv_masks import best_shift, leaf_mask, load_rgb  # noqa: E402
from src.scores import energy, max_logit, msp  # noqa: E402

CONDITIONS = ["original", "black", "color", "clutter"]
SCORES = {"MSP": msp, "MaxLogit": max_logit, "Energy": energy}


def prepare(pairs, max_n):
    """v2 rule (Step 8c): keep a pair if the segmented image lines up with the colour photo
    (best shift within 1 px) and the leaf covers 5-95% of the image. Pixel-value correlation is NOT
    used: the segmented images were re-processed, so it rejected correct masks, mostly of smooth
    healthy leaves (class bias)."""
    kept, excl = [], {"shifted": 0, "leaf_too_small": 0, "leaf_too_large": 0, "size_mismatch": 0}
    for r in pairs[:max_n] if max_n else pairs:
        col, seg = load_rgb(r["path"]), load_rgb(r["seg_path"])
        if col.shape != seg.shape:
            excl["size_mismatch"] += 1
            continue
        frac = float(leaf_mask(seg).mean())
        if frac < 0.05:
            excl["leaf_too_small"] += 1
            continue
        if frac > 0.95:
            excl["leaf_too_large"] += 1
            continue
        dy, dx = best_shift(col, seg)
        if abs(dy) > 1 or abs(dx) > 1:
            excl["shifted"] += 1
            continue
        kept.append({**r, "leaf_frac": frac})
    return kept, excl


class Swapped(Dataset):
    def __init__(self, items, condition, backgrounds, transform, seed=0):
        self.items, self.cond, self.bgs, self.tf, self.seed = items, condition, backgrounds, transform, seed

    def __len__(self):
        return len(self.items)

    def compose(self, i):
        r = self.items[i]
        col = load_rgb(r["path"])
        if self.cond == "original":
            return col
        m = leaf_mask(load_rgb(r["seg_path"]))[..., None]
        rng = np.random.default_rng(self.seed * 1_000_003 + i)     # same background every run
        h, w = col.shape[:2]
        if self.cond == "black":
            bg = np.zeros_like(col)
        elif self.cond == "color":
            bg = np.broadcast_to(rng.integers(0, 256, 3, dtype=np.uint8), col.shape).copy()
        else:
            src = load_rgb(self.bgs[rng.integers(len(self.bgs))])
            sh, sw = src.shape[:2]
            if sh < h or sw < w:
                src = np.asarray(Image.fromarray(src).resize((max(w, sw), max(h, sh)), Image.BICUBIC))
                sh, sw = src.shape[:2]
            y, x = rng.integers(0, sh - h + 1), rng.integers(0, sw - w + 1)
            bg = src[y:y + h, x:x + w]
        return np.where(m, col, bg).astype(np.uint8)

    def __getitem__(self, i):
        return self.tf(Image.fromarray(self.compose(i))), i


@torch.no_grad()
def logits_for(model, loader, device, amp):
    out = []
    for x, _ in loader:
        x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            out.append(model(x).float().cpu())
    return torch.cat(out).numpy()


def montage(items, backgrounds, path, n=12, tile=160):
    """Random sample (seed 0) of n leaves under every condition: an unbiased visual audit."""
    pick = sorted(np.random.default_rng(0).choice(len(items), size=min(n, len(items)), replace=False))
    items = [items[i] for i in pick]
    canvas = Image.new("RGB", (len(CONDITIONS) * tile, n * (tile + 16)), "white")
    d = ImageDraw.Draw(canvas)
    ident = lambda im: im
    for c, cond in enumerate(CONDITIONS):
        ds = Swapped(items, cond, backgrounds, ident)
        for k in range(min(n, len(items))):
            im = Image.fromarray(ds.compose(k)).resize((tile - 4, tile - 4))
            canvas.paste(im, (c * tile + 2, k * (tile + 16) + 2))
            if k == 0:
                d.text((c * tile + 4, tile - 14), cond, fill=(255, 255, 0))
    canvas.save(path, quality=90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--pairs", default="results/step8/segmented_pairs.csv")
    ap.add_argument("--splits", default="results/step5/splits.csv")
    ap.add_argument("--cache-manifest", default="results/step6/cache_manifest.csv")
    ap.add_argument("--out-dir", default="results/step8/background_swap_v2")
    ap.add_argument("--max-n", type=int, default=0, help="0 = all matched pv_test images")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    with open(args.splits, newline="") as f:
        meta = {r["path"]: r for r in csv.DictReader(f)}
    with open(args.cache_manifest, newline="") as f:
        cache = {r["path"]: r["cache_path"] for r in csv.DictReader(f)}
    with open(args.pairs, newline="") as f:
        pairs = [r for r in csv.DictReader(f) if r["split"] == "pv_test"]
    for r in pairs:
        if meta[r["path"]]["split"] != "pv_test":
            raise SystemExit("segmented_pairs.csv is out of date with splits.csv -> re-run check_segmented.py")
    backgrounds = [cache[p] for p, r in meta.items() if r["split"] == "field_dev" and r["role"] == "field_unknown_far"]

    items, excl = prepare(pairs, args.max_n)
    groups = np.array([meta[r["path"]].get("leaf_id") or r["path"] for r in items])
    kept_n = Counter(r["label"] for r in items)
    all_n = Counter(r["label"] for r in pairs)
    lowest = sorted(all_n, key=lambda c: kept_n[c] / all_n[c])[:5]
    print(f"pv_test pairs {len(pairs)} -> kept {len(items)}; excluded {excl}; "
          f"leaf share median {np.median([r['leaf_frac'] for r in items]):.2f}; backgrounds {len(backgrounds)}")
    print("lowest per-class keep rates: " + ", ".join(f"{c} {kept_n[c]}/{all_n[c]}" for c in lowest))
    montage(items, backgrounds, out / "conditions_examples.jpg")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    report = {"rule": "v2: shift<=1px, leaf 5-95%", "n_kept": len(items), "excluded": excl,
              "kept_per_class": {c: [kept_n[c], all_n[c]] for c in sorted(all_n)},
              "n_backgrounds": len(backgrounds), "runs": {}}
    for run in args.runs:
        run_dir = Path("results/step6/runs") / run
        cfg = json.loads((run_dir / "config.json").read_text())
        model = build_model(cfg["model"], len(cfg["classes"]), pretrained=False)
        model.load_state_dict(torch.load(Path("checkpoints") / run / "best.pt", map_location=device))
        model = model.to(device).to(memory_format=torch.channels_last).eval()
        tf = eval_transform(cfg["mean"], cfg["std"])
        cls = {c: i for i, c in enumerate(cfg["classes"])}
        y = np.array([cls[r["label"]] for r in items])

        fd = np.load(run_dir / "outputs_field_dev.npz")
        unk = np.array([meta[p]["role"].startswith("field_unknown") for p in fd["path"]])
        s_unk = {k: f(fd["logits"])[unk] for k, f in SCORES.items()}

        correct = {}
        res = {}
        for cond in CONDITIONS:
            loader = DataLoader(Swapped(items, cond, backgrounds, tf), batch_size=args.batch,
                                num_workers=args.workers, pin_memory=amp)
            lg = logits_for(model, loader, device, amp)
            correct[cond] = (lg.argmax(1) == y).astype(float)
            p, lo, hi = group_bootstrap(lambda i: correct[cond][i].mean(), groups, n_boot=args.n_boot)
            res[cond] = {"acc": [round(p, 4), round(lo, 4), round(hi, 4)],
                         "auroc_vs_field_unknown": {k: round(auroc(f(lg), s_unk[k]), 4) for k, f in SCORES.items()}}
            if cond != "original":
                p, lo, hi = group_bootstrap(lambda i: (correct[cond][i] - correct["original"][i]).mean(),
                                            groups, n_boot=args.n_boot)
                res[cond]["acc_change_vs_original"] = [round(p, 4), round(lo, 4), round(hi, 4)]
        ch = res["clutter"]["acc_change_vs_original"]
        res["background_reliance_shown"] = bool(ch[0] <= -0.05 and ch[2] < 0)
        report["runs"][run] = res

        print(f"\n{run}")
        print(f"  {'condition':9s} {'accuracy [95% CI]':>24s} {'change vs original [95% CI]':>32s}   "
              f"AUROC vs field unknowns (MSP / MaxLogit / Energy)")
        for cond in CONDITIONS:
            a = res[cond]["acc"]
            c = res[cond].get("acc_change_vs_original")
            cs = f"{c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}]" if c else ""
            au = res[cond]["auroc_vs_field_unknown"]
            print(f"  {cond:9s} {a[0]:.3f} [{a[1]:.3f}, {a[2]:.3f}] {cs:>32s}   "
                  f"{au['MSP']:.3f} / {au['MaxLogit']:.3f} / {au['Energy']:.3f}")
        print(f"  background reliance shown (pre-registered rule): {res['background_reliance_shown']}")

    (out / "background_swap_report.json").write_text(json.dumps(report, indent=2))
    print(f"\nSaved -> {out.resolve()}")


if __name__ == "__main__":
    main()