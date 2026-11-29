#!/usr/bin/env python3
"""
Step 7 — Failure analysis of one run on field_dev (field_test is never read).

Questions it answers, each with numbers (95% group-bootstrap CIs) instead of impressions:
  1) closed-set: how wrong is the model on field images of KNOWN classes?
       - is the CROP right even when the disease is wrong?  (crop accuracy, same-crop error share)
       - does it collapse onto a few classes?               (predicted-class distribution, entropy)
       - which confusions dominate?                         (top true -> predicted pairs)
  2) which kinds of field images fail?  accuracy + "looks known" AUROC per subgroup:
       dataset (PlantDoc / PlantWild), stock-photo site or not, low resolution (shorter side < 256),
       name match (exact / approx), healthy vs diseased
  3) unknowns: which unknowns look most "known"? where do near-unknowns get classified?
  4) does the score detect UNKNOWN or merely "the model is WRONG"?  (AUROC correct vs wrong knowns)
  5) montages: the most confident WRONG field-known predictions, and the most "known-looking" unknowns

Only logit scores (MSP / MaxLogit / Energy) are available here; they were the best scores for the
frozen foundation backbones in Step 6d.

Usage (from the project root):
  python scripts/analyze_failures.py --run vit_base_patch14_dinov2_frozen_s0 --score Energy
"""
import argparse
import csv
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.metrics import auroc, group_bootstrap  # noqa: E402
from src.scores import energy, max_logit, msp  # noqa: E402

LOGIT_SCORES = {"MSP": msp, "MaxLogit": max_logit, "Energy": energy}
# commercial / free stock-photo sites; every matched domain is printed so the list can be checked
STOCK = re.compile(r"shutterstock|alamy|dreamstime|istockphoto|gettyimages|depositphotos|123rf|"
                   r"stock\.adobe|canstockphoto|bigstock|pond5|vecteezy|freepik|pixabay|unsplash|"
                   r"pexels|agefotostock|sciencephoto|stocksy|megapixl", re.I)


def crop_of(label):
    return label.split("__")[0]


def ci(fn, groups, n_boot):
    p, lo, hi = group_bootstrap(fn, groups, n_boot=n_boot)
    return {"value": round(p, 4), "ci": [round(lo, 4), round(hi, 4)]}


def montage(items, path, tile=192, cols=6):
    """items: (image file, caption line 1, caption line 2)."""
    n_rows = math.ceil(len(items) / cols)
    canvas = Image.new("RGB", (cols * tile, n_rows * (tile + 34)), "white")
    draw = ImageDraw.Draw(canvas)
    for k, (file, l1, l2) in enumerate(items):
        with Image.open(file) as im:
            im = im.convert("RGB")
            im.thumbnail((tile - 8, tile - 8))          # 8-px gap between tiles
        x, y = (k % cols) * tile, (k // cols) * (tile + 34)
        canvas.paste(im, (x + (tile - im.width) // 2, y + (tile - im.height) // 2))
        draw.text((x + 3, y + tile + 2), l1[:34], fill=(0, 110, 0))
        draw.text((x + 3, y + tile + 17), l2[:34], fill=(180, 0, 0))
    canvas.save(path, quality=90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--score", default="Energy", choices=list(LOGIT_SCORES))
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--min-n", type=int, default=30, help="per-class accuracy only for classes with >= min-n")
    args = ap.parse_args()

    run_dir = Path("results/step6/runs") / args.run
    out_dir = Path("results/step7") / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((run_dir / "config.json").read_text())
    classes = np.array(cfg["classes"])
    with open(cfg["splits"], newline="") as f:
        meta = {r["path"]: r for r in csv.DictReader(f)}
    with open(cfg["cache_manifest"], newline="") as f:
        cache = {r["path"]: r for r in csv.DictReader(f)}

    fd = np.load(run_dir / "outputs_field_dev.npz")
    rows = [meta[p] for p in fd["path"]]
    if any(r["split"] != "field_dev" for r in rows):
        raise SystemExit("outputs_field_dev.npz contains rows outside field_dev")
    logits, y = fd["logits"], fd["y"]
    s = LOGIT_SCORES[args.score](logits)
    pred = logits.argmax(1)

    role = np.array([r["role"] for r in rows])
    label = np.array([r["label"] for r in rows])
    group = np.array([r["split_group"] for r in rows])
    dataset = np.array([r["dataset"] for r in rows])
    domain = np.array([r.get("source_domain", "") or "" for r in rows])
    match = np.array([r.get("match", "") for r in rows])
    healthy = np.array([lbl.endswith("__healthy") for lbl in label])
    short = np.array([min(int(cache[p]["orig_w"]), int(cache[p]["orig_h"])) for p in fd["path"]])
    stock = np.array([bool(STOCK.search(d)) for d in domain])
    files = [cache[p]["cache_path"] for p in fd["path"]]

    fk = role == "field_known"
    near, far = role == "field_unknown_near", role == "field_unknown_far"
    unk = near | far
    correct = fk & (pred == y)
    pred_label = classes[pred]
    crop_ok = fk & (np.array([crop_of(a) for a in pred_label]) == np.array([crop_of(b) for b in label]))
    known_crops = {crop_of(c) for c in classes}

    rep = {"run": args.run, "score": args.score,
           "n": {"field_known": int(fk.sum()), "near": int(near.sum()), "far": int(far.sum())},
           "stock_domains_matched": {str(d): n for d, n in Counter(domain[stock]).most_common()}}

    # ---- 1) closed-set ----
    ik = np.flatnonzero(fk)
    wrong = fk & ~correct
    pc = Counter(pred_label[fk])
    p = np.array(list(pc.values())) / fk.sum()
    rep["closed_set"] = {
        "accuracy": ci(lambda i: correct[ik][i].mean(), group[ik], args.n_boot),
        "crop_accuracy": ci(lambda i: crop_ok[ik][i].mean(), group[ik], args.n_boot),
        "errors_with_right_crop_share": round(float((crop_ok & wrong).sum() / max(1, wrong.sum())), 4),
        "pred_entropy_normalised": round(float(-(p * np.log(p)).sum() / np.log(len(classes))), 4),
        "true_entropy_normalised": round(float(
            -sum(v / fk.sum() * np.log(v / fk.sum()) for v in Counter(label[fk]).values())
            / np.log(len(classes))), 4),
        "top_predicted_classes": [(c, n, round(n / fk.sum(), 3)) for c, n in pc.most_common(8)],
        "top_confusions": [(f"{a} -> {b}", n) for (a, b), n in
                           Counter(zip(label[wrong], pred_label[wrong])).most_common(15)],
        "per_class_accuracy": sorted(
            [(c, round(float(correct[fk & (label == c)].mean()), 3), int((fk & (label == c)).sum()))
             for c in set(label[fk]) if (fk & (label == c)).sum() >= args.min_n], key=lambda t: t[1]),
    }

    # ---- 2) known subgroups: accuracy and how "known" they look vs ALL unknowns ----
    def known_subgroup(mask):
        i = np.flatnonzero(mask)
        sel = mask | unk
        s_sel, k_sel = s[sel], mask[sel]
        return {"n": int(mask.sum()),
                "accuracy": ci(lambda j: correct[i][j].mean(), group[i], args.n_boot),
                "auroc_vs_all_unknown": ci(lambda j: auroc(s_sel[j][k_sel[j]], s_sel[j][~k_sel[j]]),
                                           group[sel], args.n_boot)}

    subgroups = {
        "dataset=plantdoc": fk & (dataset == "plantdoc"),
        "dataset=plantwild": fk & (dataset == "plantwild"),
        "plantwild stock-photo site": fk & (dataset == "plantwild") & stock,
        "plantwild other site": fk & (dataset == "plantwild") & ~stock,
        "shorter side < 256": fk & (short < 256),
        "shorter side >= 256": fk & (short >= 256),
        "match=exact": fk & (match == "exact"),
        "match=approx": fk & (match == "approx"),
        "healthy": fk & healthy,
        "diseased": fk & ~healthy,
    }
    rep["known_subgroups"] = {k: known_subgroup(m) for k, m in subgroups.items() if m.sum() >= args.min_n}

    # ---- 3) unknowns ----
    def unknown_subgroup(mask):
        sel = fk | mask
        s_sel, k_sel = s[sel], fk[sel]
        return {"n": int(mask.sum()),
                "auroc_all_known_vs_this": ci(lambda j: auroc(s_sel[j][k_sel[j]], s_sel[j][~k_sel[j]]),
                                              group[sel], args.n_boot)}

    usub = {"near": near, "far": far,
            "far healthy": far & healthy, "far diseased": far & ~healthy,
            "stock-photo site": unk & stock, "other site": unk & ~stock & (dataset == "plantwild")}
    rep["unknown_subgroups"] = {k: unknown_subgroup(m) for k, m in usub.items() if m.sum() >= args.min_n}
    near_same_crop = near & np.array([crop_of(a) == crop_of(b) for a, b in zip(pred_label, label)])
    rep["near_unknown_predicted_into_own_crop_share"] = round(float(near_same_crop.sum() / max(1, near.sum())), 4)
    rep["per_unknown_label_auroc"] = sorted(
        [(lbl, round(auroc(s[fk], s[unk & (label == lbl)]), 3), int((unk & (label == lbl)).sum()),
          "near" if (near & (label == lbl)).any() else "far")
         for lbl in set(label[unk])], key=lambda t: t[1])
    rep["unknown_crops_not_in_K"] = sorted({crop_of(lbl) for lbl in label[far]} - known_crops)

    # ---- 4) unknown detection vs error detection ----
    rep["auroc_correct_vs_wrong_known"] = round(auroc(s[correct], s[wrong]), 4)
    rep["auroc_wrong_known_vs_unknown"] = round(auroc(s[wrong], s[unk]), 4)
    rep["auroc_correct_known_vs_unknown"] = round(auroc(s[correct], s[unk]), 4)

    # ---- 5) montages ----
    cw = np.flatnonzero(wrong)[np.argsort(-s[wrong])][:24]
    montage([(files[i], f"true {label[i]}", f"pred {pred_label[i]} s={s[i]:.1f}") for i in cw],
            out_dir / "confident_wrong_known.jpg")
    ku = np.flatnonzero(unk)[np.argsort(-s[unk])][:24]
    montage([(files[i], f"unknown {label[i]}", f"pred {pred_label[i]} s={s[i]:.1f}") for i in ku],
            out_dir / "most_known_looking_unknowns.jpg")
    rng = np.random.default_rng(0)
    rc = rng.choice(np.flatnonzero(correct), size=min(24, int(correct.sum())), replace=False)
    montage([(files[i], f"true {label[i]}", f"pred OK s={s[i]:.1f}") for i in rc],
            out_dir / "random_correct_known.jpg")

    (out_dir / "failure_report.json").write_text(json.dumps(rep, indent=2))

    # ---- console summary ----
    cs = rep["closed_set"]
    print(f"run {args.run} | score {args.score} | n {rep['n']}")
    print(f"\n[1] field-known accuracy {cs['accuracy']['value']:.3f} {cs['accuracy']['ci']}   "
          f"crop accuracy {cs['crop_accuracy']['value']:.3f} {cs['crop_accuracy']['ci']}   "
          f"errors with the right crop: {cs['errors_with_right_crop_share']:.3f}")
    print(f"    predicted-class entropy {cs['pred_entropy_normalised']:.3f} (true {cs['true_entropy_normalised']:.3f})"
          f"   top predicted: " + ", ".join(f"{c} {sh:.2f}" for c, _, sh in cs["top_predicted_classes"][:5]))
    print("    top confusions: " + "; ".join(f"{k} ({n})" for k, n in cs["top_confusions"][:6]))
    print(f"    worst classes: " + ", ".join(f"{c} {a:.2f} (n={n})" for c, a, n in cs["per_class_accuracy"][:5]))
    print(f"    best classes:  " + ", ".join(f"{c} {a:.2f} (n={n})" for c, a, n in cs["per_class_accuracy"][-5:]))
    print(f"\n[2] known subgroups: {'n':>5s}  {'accuracy [95% CI]':>22s}  {'AUROC vs all unknown':>24s}")
    for k, v in rep["known_subgroups"].items():
        print(f"    {k:28s} {v['n']:5d}  {v['accuracy']['value']:.3f} {v['accuracy']['ci']}  "
              f"{v['auroc_vs_all_unknown']['value']:.3f} {v['auroc_vs_all_unknown']['ci']}")
    print(f"\n[3] unknown subgroups (AUROC all field knowns vs this subgroup):")
    for k, v in rep["unknown_subgroups"].items():
        print(f"    {k:28s} {v['n']:5d}  {v['auroc_all_known_vs_this']['value']:.3f} "
              f"{v['auroc_all_known_vs_this']['ci']}")
    print(f"    near-unknowns predicted into their own crop: {rep['near_unknown_predicted_into_own_crop_share']:.3f}")
    print("    hardest unknown labels: " + ", ".join(f"{l} {a:.2f}" for l, a, _, _ in rep["per_unknown_label_auroc"][:6]))
    print(f"\n[4] AUROC correct-known vs wrong-known {rep['auroc_correct_vs_wrong_known']:.3f} | "
          f"wrong-known vs unknown {rep['auroc_wrong_known_vs_unknown']:.3f} | "
          f"correct-known vs unknown {rep['auroc_correct_known_vs_unknown']:.3f}")
    print(f"\n    stock domains matched: {rep['stock_domains_matched']}")
    print(f"\nSaved -> {out_dir.resolve()}")


if __name__ == "__main__":
    main()