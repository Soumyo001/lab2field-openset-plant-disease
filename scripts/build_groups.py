#!/usr/bin/env python3
"""
Step 4d — Turn verified duplicate pairs into groups and decide what to keep.

Two kinds of groups (built with union-find, see `UnionFind` below):

1) DUPLICATE CLUSTERS  = the same photo (or the same physical leaf re-shot).
   Edges: edge-map score >= --dup-threshold (any datasets), or identical SHA-1.
   Used to REMOVE things:
     * a field image that is a copy of a PlantVillage image -> not a field image  -> excluded
     * a cluster whose copies carry different labels        -> truth unknown      -> excluded
     * otherwise keep ONE representative (largest image), the other copies        -> excluded

2) SPLIT GROUPS        = images that must stay on the SAME side of any train/val/test split.
   Edges: all duplicate-cluster edges
        + "possible duplicate" pairs: --possible-threshold <= score < --dup-threshold,
          only if a field image is involved (on PlantVillage this band is mostly
          different leaves, so chaining them would glue thousands of images together)
        + same PlantWild source web page
   Used ONLY to keep related images together. Never used to delete anything.
   Why two thresholds: wrongly grouping two different images costs almost nothing
   (they just land on the same side), but wrongly DELETING an image loses data.

Inputs:  results/step4/manifest_meta.csv, hashes.npz, pairs_scored.npz
Outputs (results/step4/):
  manifest_dedup.csv   every image + split_group, dup_cluster, status, exclude_reason
  dedup_report.json    what was removed and why, group sizes, leakage in the ORIGINAL splits

Usage (from the project root):
  python scripts/build_groups.py
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


class UnionFind:
    """Disjoint sets: union(a, b) puts a and b in the same set; find(a) returns the set's id.
    Transitive by design: if a~b and b~c then a, b, c end up in one set."""

    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, a):
        root = a
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[a] != root:            # path compression: next find() is O(1)
            self.parent[a], a = root, self.parent[a]
        return root

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)

    def groups(self):
        g = defaultdict(list)
        for i in range(len(self.parent)):
            g[self.find(i)].append(i)
        return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="results/step4/manifest_meta.csv")
    ap.add_argument("--hashes", default="results/step4/hashes.npz")
    ap.add_argument("--pairs", default="results/step4/pairs_scored.npz")
    ap.add_argument("--out-dir", default="results/step4")
    ap.add_argument("--dup-threshold", type=float, default=0.70)
    ap.add_argument("--possible-threshold", type=float, default=0.50)
    args = ap.parse_args()

    with open(args.manifest, newline="") as f:
        all_rows = list(csv.DictReader(f))
    rows = [r for r in all_rows if r["role"] != "excluded"]          # same order as hashes.npz
    if list(np.load(args.hashes)["paths"]) != [r["path"] for r in rows]:
        raise SystemExit("row order mismatch with hashes.npz -> re-run Step 4b/4c")
    n = len(rows)
    z = np.load(args.pairs)
    ii, jj, sc = z["i"], z["j"], z["score"]
    ds = np.array([r["dataset"] for r in rows])
    pv = ds == "plantvillage"

    dup_uf, split_uf = UnionFind(n), UnionFind(n)

    # --- edges ---
    is_dup = sc >= args.dup_threshold
    field_involved = ~(pv[ii] & pv[jj])
    is_possible = (sc >= args.possible_threshold) & ~is_dup & field_involved
    for a, b in zip(ii[is_dup], jj[is_dup]):
        dup_uf.union(a, b)
        split_uf.union(a, b)
    for a, b in zip(ii[is_possible], jj[is_possible]):
        split_uf.union(a, b)

    by_sha, by_page = defaultdict(list), defaultdict(list)
    for k, r in enumerate(rows):
        by_sha[r["sha1"]].append(k)
        if r.get("source_url"):
            by_page[r["source_url"]].append(k)
    for members in by_sha.values():                   # byte-identical files
        for k in members[1:]:
            dup_uf.union(members[0], k)
            split_uf.union(members[0], k)
    for members in by_page.values():                  # same web page
        for k in members[1:]:
            split_uf.union(members[0], k)

    # --- leakage in the ORIGINAL splits (before we fix anything) ---
    clusters = {root: m for root, m in dup_uf.groups().items() if len(m) > 1}
    leak = Counter()
    for m in clusters.values():
        for d in ("plantwild", "plantdoc"):
            splits = {rows[k]["split_orig"] for k in m if rows[k]["dataset"] == d}
            if "test" in splits and splits & {"train", "val"}:
                leak[d] += 1
    test_imgs_with_copy_in_train = Counter()
    for m in clusters.values():
        for d in ("plantwild", "plantdoc"):
            tr = any(rows[k]["dataset"] == d and rows[k]["split_orig"] in ("train", "val") for k in m)
            if tr:
                test_imgs_with_copy_in_train[d] += sum(rows[k]["dataset"] == d and rows[k]["split_orig"] == "test"
                                                       for k in m)

    # --- decide what to keep inside each duplicate cluster ---
    status = ["keep"] * n
    reason = [""] * n
    cluster_kind = Counter()
    for m in clusters.values():
        pv_m = [k for k in m if pv[k]]
        field_m = [k for k in m if not pv[k]]
        if pv_m and field_m:
            for k in field_m:
                status[k], reason[k] = "excluded", "copy_of_plantvillage"
            pool = pv_m
            cluster_kind["contains_plantvillage_and_field"] += 1
        else:
            pool = m
        if len({rows[k]["label"] for k in pool}) > 1:
            for k in pool:
                status[k], reason[k] = "excluded", "conflicting_labels"
            cluster_kind["conflicting_labels"] += 1
            continue
        rep = max(pool, key=lambda k: (int(rows[k]["width"]) * int(rows[k]["height"]), -k))
        for k in pool:
            if k != rep:
                status[k], reason[k] = "excluded", "duplicate"
        cluster_kind["same_label"] += 1

    # --- write manifest (all rows, incl. Step-3 exclusions) ---
    idx_of = {r["path"]: k for k, r in enumerate(rows)}
    out_rows = []
    for r in all_rows:
        r = dict(r)
        k = idx_of.get(r["path"])
        if k is None:
            r.update(split_group=-1, dup_cluster=-1, status="excluded", exclude_reason="taxonomy")
        else:
            root = dup_uf.find(k)
            r.update(split_group=split_uf.find(k),
                     dup_cluster=root if root in clusters else -1,
                     status=status[k], exclude_reason=reason[k])
        out_rows.append(r)
    out = Path(args.out_dir)
    with open(out / "manifest_dedup.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)

    # --- report ---
    split_sizes = Counter(len(m) for m in split_uf.groups().values())
    largest = sorted(split_uf.groups().values(), key=len, reverse=True)[:5]
    kept = [r for r in out_rows if r["status"] == "keep"]
    report = {
        "thresholds": {"dup": args.dup_threshold, "possible": args.possible_threshold},
        "edges": {"dup_pairs": int(is_dup.sum()), "possible_pairs": int(is_possible.sum()),
                  "same_page_images": sum(len(m) for m in by_page.values() if len(m) > 1)},
        "n_duplicate_clusters": len(clusters),
        "duplicate_cluster_sizes": dict(sorted(Counter(len(m) for m in clusters.values()).items())),
        "duplicate_cluster_kinds": dict(cluster_kind),
        "original_split_leakage": {
            "clusters_spanning_test_and_train_or_val": dict(leak),
            "test_images_with_a_copy_in_train_or_val": dict(test_imgs_with_copy_in_train),
        },
        "excluded_by_reason_and_dataset": {
            rs: dict(Counter(r["dataset"] for r in out_rows if r["exclude_reason"] == rs))
            for rs in ("taxonomy", "copy_of_plantvillage", "conflicting_labels", "duplicate")
        },
        "kept_per_role": dict(Counter(r["role"] for r in kept)),
        "kept_per_dataset": dict(Counter(r["dataset"] for r in kept)),
        "field_known_kept_per_label": dict(sorted(Counter(r["label"] for r in kept
                                                          if r["role"] == "field_known").items())),
        "largest_duplicate_clusters": [
            {"size": len(m), "labels": dict(Counter(rows[k]["label"] for k in m).most_common(4))}
            for m in sorted(clusters.values(), key=len, reverse=True)[:5]],
        "split_group_sizes": dict(sorted(split_sizes.items())),
        "largest_split_groups": [
            {"size": len(m), "datasets": dict(Counter(rows[k]["dataset"] for k in m)),
             "labels": dict(Counter(rows[k]["label"] for k in m).most_common(4))}
            for m in largest],
    }
    (out / "dedup_report.json").write_text(json.dumps(report, indent=2))
    for key in ("edges", "n_duplicate_clusters", "duplicate_cluster_kinds", "original_split_leakage",
                "excluded_by_reason_and_dataset", "kept_per_role"):
        print(f"{key}: {report[key]}")
    print("largest duplicate clusters:", [g["size"] for g in report["largest_duplicate_clusters"]])
    print("largest split groups:", [g["size"] for g in report["largest_split_groups"]])
    if report["largest_split_groups"] and report["largest_split_groups"][0]["size"] > 100:
        print("WARNING: a split group has >100 images -> check for transitive chaining (threshold too low?)")
    print(f"Saved -> {out.resolve()}")


if __name__ == "__main__":
    main()