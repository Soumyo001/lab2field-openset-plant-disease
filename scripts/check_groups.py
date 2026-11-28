#!/usr/bin/env python3
"""Sanity check for Step 4d: reconcile the dup-pair count and audit conflicting-label pairs."""
import csv
import numpy as np

z = np.load("results/step4/pairs_scored.npz")
s = z["score"].astype(np.float32)
i, j = z["i"], z["j"]
with open("results/step4/manifest_meta.csv", newline="") as f:
    rows = [r for r in csv.DictReader(f) if r["role"] != "excluded"]
pv = np.array([r["dataset"] == "plantvillage" for r in rows])
lab = np.array([r["label"] for r in rows])

dup = s >= 0.70
print("score dtype in file:", z["score"].dtype, "| max score:", float(s.max()))
print("dup pairs:", int(dup.sum()),
      "| pv-pv:", int((dup & pv[i] & pv[j]).sum()),
      "| field-involved:", int((dup & ~(pv[i] & pv[j])).sum()))
print("pairs with score > 1.0:", int((s > 1.0).sum()))

bins = [0.70, 0.80, 0.90, 0.95, 1.00, 2.00]
conf = dup & (lab[i] != lab[j])
print("dup pairs with different labels:", int(conf.sum()))
print("  per score bin", bins, "->", np.histogram(s[conf], bins=bins)[0].tolist())
print("dup pairs with same label per score bin ->", np.histogram(s[dup & ~conf], bins=bins)[0].tolist())