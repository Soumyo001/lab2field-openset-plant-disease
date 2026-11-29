#!/usr/bin/env python3
"""
Step 6c (part 2) — Score every image with 5 post-hoc unknown detectors and evaluate one run
on pv_test and field_dev (field_test is never read here).

Scores (higher = more known): MSP, MaxLogit, Energy (from logits);
Mahalanobis, KNN (from features, fitted on pv_train features only).

Reported per score:
  closed-set   accuracy / macro-F1 on pv_test and on field_dev known images (same for all scores)
  lab  -> unk  AUROC, FPR@95  knowns = pv_test,              unknowns = field_dev near / far
  field-> unk  AUROC, FPR@95  knowns = field_dev known,      unknowns = field_dev near / far
               (+ 95% group-bootstrap CI for the field AUROCs)
  OSCR         lab and field knowns vs all field_dev unknowns
  transfer     threshold = 95%-TPR point on pv_val (the only data a deployer has);
               resulting TPR on pv_test and field known, FPR on near / far

The gap "lab -> unk" vs "field -> unk" isolates how much of the difficulty comes from the
lab-to-field shift of the KNOWN images, not from the unknowns themselves.

Usage (from the project root):
  python scripts/evaluate.py --run resnet50_s0
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.metrics import (accuracy, auroc, fpr_at_tpr, group_bootstrap, macro_f1, oscr,  # noqa: E402
                         rates_at, threshold_at_tpr)
from src.scores import KNN, Mahalanobis, energy, max_logit, msp  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--knn-k", type=int, default=50)
    ap.add_argument("--tpr", type=float, default=0.95)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    run_dir = Path("results/step6/runs") / args.run
    cfg = json.loads((run_dir / "config.json").read_text())
    with open(cfg["splits"], newline="") as f:
        meta = {r["path"]: r for r in csv.DictReader(f)}
    out = {s: dict(np.load(run_dir / f"outputs_{s}.npz"))
           for s in ("pv_train", "pv_val", "pv_test", "field_dev")}
    for s, o in out.items():                       # outputs must match the frozen split exactly
        n_expected = sum(r["split"] == s for r in meta.values())
        if len(o["path"]) != n_expected or any(meta[p]["split"] != s for p in o["path"]):
            raise SystemExit(f"outputs_{s}.npz does not match splits.csv")

    # --- fit feature-based scores on pv_train only ---
    t0 = time.time()
    tr = out["pv_train"]
    maha = Mahalanobis(tr["feats"], tr["y"], len(cfg["classes"]))
    knn = KNN(tr["feats"], k=args.knn_k)
    scorers = {"MSP": lambda o: msp(o["logits"]),
               "MaxLogit": lambda o: max_logit(o["logits"]),
               "Energy": lambda o: energy(o["logits"]),
               "Mahalanobis": lambda o: maha.score(o["feats"]),
               f"KNN(k={args.knn_k})": lambda o: knn.score(o["feats"])}
    S = {name: {s: fn(out[s]) for s in ("pv_val", "pv_test", "field_dev")} for name, fn in scorers.items()}
    print(f"scores computed in {time.time() - t0:.0f} s")

    # --- masks ---
    pt, fd = out["pv_test"], out["field_dev"]
    role = np.array([meta[p]["role"] for p in fd["path"]])
    group = np.array([meta[p]["split_group"] for p in fd["path"]])
    fk, near, far = role == "field_known", role == "field_unknown_near", role == "field_unknown_far"
    unk = near | far
    pred_pt, pred_fd = pt["logits"].argmax(1), fd["logits"].argmax(1)
    corr_pt, corr_fk = pred_pt == pt["y"], pred_fd[fk] == fd["y"][fk]

    report = {
        "run": args.run,
        "n": {"pv_test": int(len(pt["y"])), "field_known": int(fk.sum()),
              "field_near": int(near.sum()), "field_far": int(far.sum())},
        "closed_set": {
            "pv_test": {"acc": accuracy(pt["y"], pred_pt), "macro_f1": macro_f1(pt["y"], pred_pt)},
            "field_known": {"acc": accuracy(fd["y"][fk], pred_fd[fk]),
                            "macro_f1": macro_f1(fd["y"][fk], pred_fd[fk])}},
        "scores": {},
    }

    def boot_auroc(s, unk_mask):
        sel = fk | unk_mask
        s_sel, k_sel = s[sel], fk[sel]
        return group_bootstrap(lambda i: auroc(s_sel[i][k_sel[i]], s_sel[i][~k_sel[i]]),
                               group[sel], n_boot=args.n_boot)

    for name in scorers:
        s_val, s_pt, s_fd = S[name]["pv_val"], S[name]["pv_test"], S[name]["field_dev"]
        t = threshold_at_tpr(s_val, args.tpr)
        r = {}
        for kn_name, s_kn in (("lab", s_pt), ("field", s_fd[fk])):
            for u_name, u in (("near", near), ("far", far)):
                r[f"auroc_{kn_name}_vs_{u_name}"] = auroc(s_kn, s_fd[u])
                r[f"fpr95_{kn_name}_vs_{u_name}"] = fpr_at_tpr(s_kn, s_fd[u], args.tpr)
        for u_name, u in (("near", near), ("far", far)):
            _, lo, hi = boot_auroc(s_fd, u)
            r[f"ci_auroc_field_vs_{u_name}"] = [lo, hi]
        r["oscr_lab"] = oscr(s_pt, corr_pt, s_fd[unk])
        r["oscr_field"] = oscr(s_fd[fk], corr_fk, s_fd[unk])
        r["transfer"] = {"threshold_from_pv_val": t,
                         "tpr_pv_test": rates_at(t, s_pt, s_fd[unk])[0],
                         "tpr_field_known": rates_at(t, s_fd[fk], s_fd[unk])[0],
                         "fpr_near": rates_at(t, s_fd[fk], s_fd[near])[1],
                         "fpr_far": rates_at(t, s_fd[fk], s_fd[far])[1]}
        report["scores"][name] = r

    (run_dir / "eval_dev.json").write_text(json.dumps(report, indent=2))

    # --- console table ---
    cs = report["closed_set"]
    print(f"\nrun {args.run}   n = {report['n']}")
    print(f"closed-set accuracy: pv_test {cs['pv_test']['acc']:.4f}   field known {cs['field_known']['acc']:.4f}"
          f"   (macro-F1 {cs['pv_test']['macro_f1']:.4f} / {cs['field_known']['macro_f1']:.4f})\n")
    hdr = (f"{'score':12s} | {'AUROC lab→near':>14s} {'lab→far':>8s} | {'field→near':>10s} "
           f"{'field→far':>9s} | {'FPR95 f→near':>12s} {'f→far':>6s} | {'OSCR lab':>8s} {'field':>6s} | "
           f"{'TPR@t pv_test':>13s} {'field':>6s}")
    print(hdr)
    print("-" * len(hdr))
    for name, r in report["scores"].items():
        tr_ = r["transfer"]
        print(f"{name:12s} | {r['auroc_lab_vs_near']:14.3f} {r['auroc_lab_vs_far']:8.3f} | "
              f"{r['auroc_field_vs_near']:10.3f} {r['auroc_field_vs_far']:9.3f} | "
              f"{r['fpr95_field_vs_near']:12.3f} {r['fpr95_field_vs_far']:6.3f} | "
              f"{r['oscr_lab']:8.3f} {r['oscr_field']:6.3f} | "
              f"{tr_['tpr_pv_test']:13.3f} {tr_['tpr_field_known']:6.3f}")
    print("\n95% group-bootstrap CI of field AUROC:")
    for name, r in report["scores"].items():
        print(f"  {name:12s} near [{r['ci_auroc_field_vs_near'][0]:.3f}, {r['ci_auroc_field_vs_near'][1]:.3f}]"
              f"   far [{r['ci_auroc_field_vs_far'][0]:.3f}, {r['ci_auroc_field_vs_far'][1]:.3f}]")
    print(f"\nSaved -> {(run_dir / 'eval_dev.json').resolve()}")


if __name__ == "__main__":
    main()