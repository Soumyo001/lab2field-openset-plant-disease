#!/usr/bin/env python3
"""
Step 6d — One table comparing every evaluated run (reads results/step6/runs/*/eval_dev.json).

Per run: training regime, closed-set accuracy (pv_test, field known), and for every score the
FIELD AUROCs (field-known vs near / far unknowns, with 95% group-bootstrap CI) — the numbers
that matter once the shortcut "lab image = known" is removed.

Usage (from the project root):
  python scripts/compare_runs.py
"""
import csv
import json
from pathlib import Path

RUNS = Path("results/step6/runs")


def main():
    rows = []
    for f in sorted(RUNS.glob("*/eval_dev.json")):
        if "smoke" in f.parent.name:
            continue
        ev = json.loads(f.read_text())
        cfg = json.loads((f.parent / "config.json").read_text())
        for score, r in ev["scores"].items():
            rows.append({
                "run": f.parent.name, "regime": "frozen" if cfg.get("freeze") else "fine-tuned",
                "score": score,
                "pv_test_acc": ev["closed_set"]["pv_test"]["acc"],
                "field_acc": ev["closed_set"]["field_known"]["acc"],
                "auroc_lab_vs_far": r["auroc_lab_vs_far"],
                "auroc_field_vs_near": r["auroc_field_vs_near"],
                "ci_near_lo": r["ci_auroc_field_vs_near"][0], "ci_near_hi": r["ci_auroc_field_vs_near"][1],
                "auroc_field_vs_far": r["auroc_field_vs_far"],
                "ci_far_lo": r["ci_auroc_field_vs_far"][0], "ci_far_hi": r["ci_auroc_field_vs_far"][1],
                "oscr_field": r["oscr_field"],
                "tpr_field_at_lab_threshold": r["transfer"]["tpr_field_known"],
            })
    if not rows:
        raise SystemExit("no eval_dev.json found")
    out = Path("results/step6/compare_dev.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"{'run':34s} {'regime':10s} {'pv acc':>6s} {'field acc':>9s} | {'score':12s} "
          f"{'field→near [95% CI]':>22s} {'field→far [95% CI]':>22s} {'OSCR f':>7s} {'TPR f':>6s}")
    last = None
    for r in rows:
        head = (f"{r['run']:34s} {r['regime']:10s} {r['pv_test_acc']:6.3f} {r['field_acc']:9.3f}"
                if r["run"] != last else " " * 63)
        last = r["run"]
        print(f"{head} | {r['score']:12s} "
              f"{r['auroc_field_vs_near']:.3f} [{r['ci_near_lo']:.3f},{r['ci_near_hi']:.3f}]  "
              f"{r['auroc_field_vs_far']:.3f} [{r['ci_far_lo']:.3f},{r['ci_far_hi']:.3f}]  "
              f"{r['oscr_field']:7.3f} {r['tpr_field_at_lab_threshold']:6.3f}")
    print(f"\nSaved -> {out.resolve()}")


if __name__ == "__main__":
    main()