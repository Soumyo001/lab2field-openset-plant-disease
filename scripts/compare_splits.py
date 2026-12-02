#!/usr/bin/env python3
"""
Step 8a — Compare two splits.csv versions: field assignment must be IDENTICAL,
PlantVillage rows may move (that is the fix). Read-only.

Usage (from the project root):
  python scripts/compare_splits.py results/step5/splits_v1_leaky.csv results/step5/splits.csv
"""
import csv
import sys
from collections import Counter


def load(path):
    with open(path, newline="") as f:
        return {r["path"]: r for r in csv.DictReader(f)}


def main():
    old, new = load(sys.argv[1]), load(sys.argv[2])
    if set(old) != set(new):
        raise SystemExit(f"different image sets: {len(set(old) ^ set(new))} paths differ")
    field_moved = [p for p in old if old[p]["dataset"] != "plantvillage" and old[p]["split"] != new[p]["split"]]
    pv_moves = Counter((old[p]["split"], new[p]["split"]) for p in old if old[p]["dataset"] == "plantvillage")
    print(f"images: {len(old)}")
    print(f"field images whose split changed: {len(field_moved)}  (must be 0)")
    print("PlantVillage old -> new split:")
    for (a, b), n in sorted(pv_moves.items()):
        print(f"   {a:9s} -> {b:9s} {n:6d}")
    if field_moved:
        raise SystemExit("FIELD SPLITS CHANGED -> stop")
    print("OK: field splits identical")


if __name__ == "__main__":
    main()