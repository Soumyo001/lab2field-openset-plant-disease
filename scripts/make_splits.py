#!/usr/bin/env python3
"""
Step 5a (v2, Step 8a fix) — Leak-free, group-aware splits.

PlantVillage (source_known): 80/10/10 -> pv_train / pv_val / pv_test
  * v2: grouped by PHYSICAL LEAF (official leaf-map.json, see src/pv_leaves.py) merged with the
    Step-4 split groups. v1 grouped only by image similarity, and 77.6% of pv_val / pv_test
    images shared a leaf with pv_train (Step 8a audit).
Field images (PlantDoc + PlantWild): 30/70 -> field_dev / field_test
  * known labels: stratified by label (each label ~30% dev)
  * unknown labels: CLASS-DISJOINT (a whole label is either dev or test), so test
    unknowns are diseases never seen during method development
  * unchanged from v1: field assignment uses only field rows and their Step-4 groups
Leakage rules:
  * a split group (Step 4d) never spans two splits
  * a PlantVillage physical leaf never spans two splits                       (v2)
  * a field image sharing a split group with a PlantVillage image is dropped
    (possible lab copy; the lab copy may be in training)
  * a group holding unknown labels assigned to both sides is dropped

Input:  results/step4/manifest_dedup.csv, data/raw/PlantVillage-Dataset/leaf-map.json
Output: results/step5/splits.csv (+ leaf_id column), results/step5/split_report.json

Usage (from the project root):
  python scripts/make_splits.py
"""
import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pv_leaves import leaf_id_of_path, load_leaf_map  # noqa: E402

N_FOLDS = 10


def fold_of(labels, groups, seed):
    """Fold id (0..N_FOLDS-1) per sample. A group never spans two folds;
    each fold gets roughly the same label proportions."""
    fold = np.full(len(labels), -1)
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    for f, (_, idx) in enumerate(sgkf.split(np.zeros(len(labels)), labels, groups)):
        fold[idx] = f
    assert (fold >= 0).all()
    return fold


def assign_labels(counts, frac, rng):
    """Put whole labels on 'field_dev' or 'field_test' so dev gets ~frac of the images.
    Labels are visited in RANDOM order: visiting largest-first filled the dev target with
    the 2-3 biggest labels, which in PlantWild are mostly 'healthy' classes (dev far-unknown
    was 97.8% healthy vs 41.6% in test). Each label goes to the side that brings the dev
    total closer to the target."""
    labels = sorted(counts)                        # sorted first so the shuffle is reproducible
    rng.shuffle(labels)
    target, dev, side = frac * sum(counts.values()), 0, {}
    for l in labels:
        if abs(dev + counts[l] - target) < abs(dev - target):
            side[l], dev = "field_dev", dev + counts[l]
        else:
            side[l] = "field_test"
    return side


def merged_pv_groups(pv):
    """Union of two kinds of links: same Step-4 split group, same physical leaf.
    Returns one group key per PlantVillage row."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in pv:
        a, b = find("g" + r["split_group"]), find("l" + r["leaf_id"])
        if a != b:
            parent[a] = b
    return [find("g" + r["split_group"]) for r in pv]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="results/step4/manifest_dedup.csv")
    ap.add_argument("--leaf-map", default="data/raw/PlantVillage-Dataset/leaf-map.json")
    ap.add_argument("--out-dir", default="results/step5")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dev-frac", type=float, default=0.3)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    with open(args.manifest, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["status"] == "keep"]
    for r in rows:
        r["split"], r["drop_reason"], r["leaf_id"] = "", "", ""
        if (r["dataset"] == "plantvillage") != (r["role"] == "source_known"):
            raise SystemExit(f"unexpected role/dataset combination: {r['path']}")
    pv = [r for r in rows if r["role"] == "source_known"]
    field = [r for r in rows if r["role"] != "source_known"]

    # 1) PlantVillage: groups = physical leaf + Step-4 group; fold 0 -> test, 1 -> val, 2-9 -> train
    leaf_map = load_leaf_map(args.leaf_map)
    how = Counter()
    for r in pv:
        r["leaf_id"], h = leaf_id_of_path(r["path"], leaf_map)
        how[h] += 1
    pv_groups = merged_pv_groups(pv)
    fold = fold_of([r["label"] for r in pv], pv_groups, args.seed)
    for r, f in zip(pv, fold):
        r["split"] = "pv_test" if f == 0 else "pv_val" if f == 1 else "pv_train"

    # 2) field image in the same Step-4 split group as a PlantVillage image -> drop
    pv_step4_groups = {r["split_group"] for r in pv}
    for r in field:
        if r["split_group"] in pv_step4_groups:
            r["drop_reason"] = "group_with_plantvillage"

    # 3) unknown labels: whole labels go to dev OR test,
    #    assigned separately for healthy-leaf labels and disease labels (stratified)
    label_side = {}
    for role in ("field_unknown_near", "field_unknown_far"):
        side = {}
        for healthy in (True, False):
            counts = Counter(r["label"] for r in field
                             if r["role"] == role and not r["drop_reason"]
                             and r["label"].endswith("__healthy") == healthy)
            side.update(assign_labels(counts, args.dev_frac, rng))
        if set(side.values()) != {"field_dev", "field_test"}:
            raise SystemExit(f"{role}: one side got no labels")
        label_side.update(side)

    # 4) a split group containing unknown images follows their side
    by_group = defaultdict(list)
    for r in field:
        if not r["drop_reason"]:
            by_group[r["split_group"]].append(r)
    forced = {}
    for g, members in by_group.items():
        sides = {label_side[r["label"]] for r in members if r["role"] != "field_known"}
        if len(sides) > 1:
            for r in members:
                r["drop_reason"] = "unknown_labels_on_both_sides"
        elif sides:
            forced[g] = sides.pop()
    for g, s in forced.items():
        for r in by_group[g]:
            r["split"] = s

    # 5) remaining groups hold only known images -> stratified by label, grouped
    free = [r for r in field if not r["drop_reason"] and not r["split"]]
    n_dev = round(args.dev_frac * N_FOLDS)
    fold = fold_of([r["label"] for r in free], [r["split_group"] for r in free], args.seed)
    for r, f in zip(free, fold):
        r["split"] = "field_dev" if f < n_dev else "field_test"

    # --- verification: fail loudly on any leak ---
    if not all(r["split"] or r["drop_reason"] for r in rows):
        raise SystemExit("some rows got neither a split nor a drop reason")
    kept = [r for r in rows if r["split"]]
    for key in ("split_group", "dup_cluster", "leaf_id"):
        sides = defaultdict(set)
        for r in kept:
            if r[key] not in ("-1", ""):
                sides[r[key]].add(r["split"])
        bad = sum(len(s) > 1 for s in sides.values())
        if bad:
            raise SystemExit(f"LEAK: {bad} {key} values span more than one split")
    unk = defaultdict(set)
    for r in kept:
        if r["role"] != "field_known" and r["role"] != "source_known":
            unk[r["label"]].add(r["split"])
    if any(len(s) > 1 for s in unk.values()):
        raise SystemExit("LEAK: an unknown label appears in both field_dev and field_test")

    # --- outputs ---
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cols = ["path", "dataset", "split", "role", "label", "crop", "condition", "match",
            "split_group", "source_domain", "split_orig", "leaf_id"]
    with open(out / "splits.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(kept)

    def table(a, b):
        t = defaultdict(Counter)
        for r in kept:
            t[r[a]][r[b]] += 1
        return {k: dict(v) for k, v in sorted(t.items())}

    fk = defaultdict(Counter)
    for r in kept:
        if r["role"] == "field_known":
            fk[r["label"]][r["split"]] += 1
    unk_count = Counter(r["label"] for r in kept if r["role"].startswith("field_unknown"))
    role_of = {r["label"]: r["role"] for r in field}
    pv_group_sizes = Counter(Counter(pv_groups).values())
    report = {
        "version": 2,
        "seed": args.seed,
        "dev_frac": args.dev_frac,
        "split_x_role": table("split", "role"),
        "split_x_dataset": table("split", "dataset"),
        "pv_leaf_id_how": dict(how),
        "pv_groups": {"n": len(set(pv_groups)), "largest": max(Counter(pv_groups).values()),
                      "size_hist": dict(sorted(pv_group_sizes.items()))},
        "dropped": dict(Counter(f'{r["drop_reason"]} | {r["role"]}' for r in rows if r["drop_reason"])),
        "groups_forced_by_unknown_label": len(forced),
        "unknown_balance": {
            f"{role} | {s}": {
                "labels": len({r["label"] for r in kept if r["role"] == role and r["split"] == s}),
                "images": (n := sum(r["role"] == role and r["split"] == s for r in kept)),
                "healthy_image_share": round(sum(r["role"] == role and r["split"] == s
                                                 and r["label"].endswith("__healthy")
                                                 for r in kept) / max(1, n), 3)}
            for role in ("field_unknown_near", "field_unknown_far")
            for s in ("field_dev", "field_test")},
        "unknown_labels": {
            s: {l: {"role": role_of[l], "n": unk_count[l]}
                for l in sorted(label_side) if label_side[l] == s}
            for s in ("field_dev", "field_test")},
        "field_known_per_label": {
            l: {"dev": c["field_dev"], "test": c["field_test"],
                "dev_frac": round(c["field_dev"] / sum(c.values()), 3)}
            for l, c in sorted(fk.items())},
        "pv_labels_per_split": {s: len({r["label"] for r in kept if r["split"] == s})
                                for s in ("pv_train", "pv_val", "pv_test")},
        "pv_min_images_per_label": {s: min(Counter(r["label"] for r in kept if r["split"] == s).values())
                                    for s in ("pv_train", "pv_val", "pv_test")},
    }
    (out / "split_report.json").write_text(json.dumps(report, indent=2))
    for key in ("split_x_role", "pv_leaf_id_how", "pv_groups", "dropped", "groups_forced_by_unknown_label",
                "unknown_balance", "pv_labels_per_split", "pv_min_images_per_label"):
        print(f"{key}: {report[key]}")
    print("leak checks: passed (split_group, dup_cluster, leaf_id, unknown-label disjointness)")
    print(f"Saved -> {out.resolve()}")


if __name__ == "__main__":
    main()