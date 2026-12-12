#!/usr/bin/env python3
"""
Compare a re-run's final results (results/step14/) with the published ones (reports/final/).

For every file (field_dev, field_test, field_test exact-only), system and metric, the mean over the
3 seeds is compared. Tolerance per number = max(0.01, 2 * sd * sqrt(2/3)), where sd = the published
seed-to-seed standard deviation: retraining a linear probe on a different GPU / driver is not
bit-identical, so a re-run behaves like 3 new seeds, and the difference of two 3-seed means then has
standard deviation sd * sqrt(2/3); 2 of those is a ~95% band. Zero-shot rows (no training, sd = 0)
must match within 0.01.

Also re-checks the pre-registered claim on the re-run itself: METHOD − baseline 95% CI > 0 for
accuracy and OSCR in every seed of field_test.

Usage (from the project root):  python scripts/check_reproduction.py
Exit code 0 = PASS, 1 = FAIL.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

FILES = ["final_field_dev.json", "final_field_test.json", "final_field_test_exact.json"]
METRICS = ["acc", "macro_f1", "oscr_all", "auroc_near", "auroc_far"]


def seeds_of(rep, system, metric):
    return np.array([rep["seeds"][s]["values"][system][metric] for s in rep["seeds"]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--published", default="reports/final")
    ap.add_argument("--new", default="results/step14")
    args = ap.parse_args()

    ok = True
    for name in FILES:
        pub_p, new_p = Path(args.published) / name, Path(args.new) / name
        if not new_p.is_file():
            print(f"{name}: MISSING in {args.new} (run the pipeline first)")
            ok = False
            continue
        pub, new = json.loads(pub_p.read_text()), json.loads(new_p.read_text())
        print(f"\n{name}   (mean over seeds: published | re-run | difference | tolerance)")
        for system in pub["seeds"]["0"]["values"]:
            for m in METRICS:
                p, n = seeds_of(pub, system, m), seeds_of(new, system, m)
                tol = max(0.01, 2 * p.std(ddof=1) * math.sqrt(2 / 3))
                d = n.mean() - p.mean()
                flag = "ok" if abs(d) <= tol else "OUT"
                ok &= flag == "ok"
                print(f"  {system:9s} {m:10s} {p.mean():.4f} | {n.mean():.4f} | {d:+.4f} | {tol:.4f}  {flag}")
        if name == "final_field_test.json":
            claim = all(new["seeds"][s]["method_minus_baseline_ci"][m][0] > 0
                        for s in new["seeds"] for m in ("acc", "oscr_all"))
            print(f"  pre-registered claim on the re-run (CI > 0 for accuracy and OSCR, all seeds): "
                  f"{'CONFIRMED' if claim else 'NOT confirmed'}")
            ok &= claim
    print("\nREPRODUCTION:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()