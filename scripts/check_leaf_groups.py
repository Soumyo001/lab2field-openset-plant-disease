#!/usr/bin/env python3
"""
Step 8a — Audit our PlantVillage splits against the dataset's OFFICIAL physical-leaf grouping.

PlantVillage photographed many leaves several times. The repo ships leaf-map.json, and its
Hugging Face loader (plant_village.py) derives a `leaf_id` per image from it. If two photos of
the same physical leaf sit in pv_train and pv_test, lab accuracy is inflated.
Our Step 4/5 groups only merged photos with edge-map similarity >= 0.70, so this checks
whether same-leaf photos below that similarity straddle our splits.

leaf_id is derived EXACTLY as in the official plant_village.py:
  file name -> drop "_final_masked" -> keep text after the last "___" -> cut at "copy"
  -> drop .jpg/.JPG/.png/.PNG -> strip -> lowercase lookup in leaf-map.json
  one candidate: take it | several: the one containing the class folder name | else fallback_<id>

Read-only: changes no file except writing results/step8/leaf_audit.json.

Usage (from the project root):
  python scripts/check_leaf_groups.py
"""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pv_leaves import official_leaf_id  # noqa: E402

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="results/step5/splits.csv")
    ap.add_argument("--leaf-map", default="data/raw/PlantVillage-Dataset/leaf-map.json")
    ap.add_argument("--out", default="results/step8/leaf_audit.json")
    args = ap.parse_args()

    leaf_map = json.loads(Path(args.leaf_map).read_text())
    print(f"leaf-map.json: {len(leaf_map)} keys; examples:")
    for k in list(leaf_map)[:3]:
        print(f"   {k!r} -> {leaf_map[k]}")

    with open(args.splits, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["dataset"] == "plantvillage"]
    status = Counter()
    for r in rows:
        parts = Path(r["path"]).parts
        r["leaf_id"], st = official_leaf_id(parts[-1], parts[-2], leaf_map)
        status[st] += 1

    by_leaf = defaultdict(list)
    for r in rows:
        by_leaf[r["leaf_id"]].append(r)
    sizes = Counter(len(m) for m in by_leaf.values())
    multi_class = [lid for lid, m in by_leaf.items() if len({r["label"] for r in m}) > 1]
    spanning = {lid: m for lid, m in by_leaf.items() if len({r["split"] for r in m}) > 1}
    train_leaves = {r["leaf_id"] for r in rows if r["split"] == "pv_train"}
    leaked = Counter(r["split"] for r in rows if r["split"] != "pv_train" and r["leaf_id"] in train_leaves)
    n_split = Counter(r["split"] for r in rows)
    already_grouped = sum(len({r["split_group"] for r in m}) == 1 for m in by_leaf.values() if len(m) > 1)

    report = {
        "n_plantvillage_rows": len(rows),
        "leaf_id_status": dict(status),
        "n_leaf_groups": len(by_leaf),
        "images_per_leaf": dict(sorted(sizes.items())),
        "leaf_groups_with_more_than_one_class": len(multi_class),
        "leaf_groups_spanning_splits": len(spanning),
        "eval_images_whose_leaf_is_in_pv_train": {
            s: {"n": leaked[s], "of": n_split[s], "share": round(leaked[s] / n_split[s], 4)}
            for s in ("pv_val", "pv_test")},
        "multi_image_leaves_already_inside_one_split_group": [already_grouped,
                                                              sum(len(m) > 1 for m in by_leaf.values())],
        "examples_spanning": [
            [(r["path"].split("/")[-1], r["split"]) for r in m][:4] for m in list(spanning.values())[:3]],
        "examples_multi_class": [
            [(r["label"], r["path"].split("/")[-1]) for r in by_leaf[lid]][:3] for lid in multi_class[:3]],
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    for k, v in report.items():
        print(f"{k}: {v}")
    print(f"Saved -> {Path(args.out).resolve()}")


if __name__ == "__main__":
    main()