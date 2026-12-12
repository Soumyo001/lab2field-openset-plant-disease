#!/usr/bin/env python3
"""
Step 15b — Tables and figures for the write-up, generated ONLY from saved result files
(no model, no GPU, no new numbers): results/step14/final_*.json and results/step15/*.csv.

Outputs (results/step15/report/):
  tables.md                 markdown tables used in the README
  fig1_main_results.png     field_test: 4 systems × 4 metrics (mean ± sd over 3 seeds)
  fig2_per_class.png        field_test per-class accuracy, baseline vs method
  fig3_unknown_labels.png   field_test per-unknown-label AUROC change, healthy vs diseased
  fig4_gap.png              DINOv2-B accuracy from lab to field, and the method

Usage (from the project root):  python scripts/make_report.py
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

S14, S15 = Path("results/step14"), Path("results/step15")
OUT = S15 / "report"
SYSTEMS = ["baseline", "bio_zs", "clip_zs", "METHOD"]
NAMES = {"baseline": "DINOv2-B linear probe (baseline)", "bio_zs": "BioCLIP 2 zero-shot",
         "clip_zs": "CLIP-L/14 zero-shot", "METHOD": "Method (ours)"}
COLORS = {"baseline": "#8c8c8c", "bio_zs": "#00b894", "clip_zs": "#f47230", "METHOD": "#257de0"}
METRICS = ["acc", "macro_f1", "oscr_all", "oscr_near", "oscr_far", "auroc_near", "auroc_far"]
MNAMES = {"acc": "Accuracy", "macro_f1": "Macro-F1", "oscr_all": "OSCR", "oscr_near": "OSCR near",
          "oscr_far": "OSCR far", "auroc_near": "AUROC near", "auroc_far": "AUROC far"}
TEXT, GRID = "#191919", "#e6e6e6"

# Step-8 background-swap result (results/step8, frozen DINOv2-B seed 0, pv_test leaves on field clutter)
LAB_ACC, SWAP_ACC = 0.988, 0.750


def load(name):
    return json.loads((S14 / f"final_{name}.json").read_text())


def stat(rep, system, metric):
    v = np.array([rep["seeds"][s]["values"][system][metric] for s in rep["seeds"]])
    return v.mean(), v.std(ddof=1)


def rows_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT, labelsize=9)
    ax.set_axisbelow(True)


def tables(dev, test, exact):
    L = ["## Field_test results (mean ± sd over 3 seeds of the DINOv2-B probe)\n",
         "| System | " + " | ".join(MNAMES[m] for m in METRICS) + " |",
         "|---|" + "---|" * len(METRICS)]
    for s in SYSTEMS:
        L.append(f"| {NAMES[s]} | " + " | ".join(
            "{:.3f} ± {:.3f}".format(*stat(test, s, m)) for m in METRICS) + " |")
    L += ["\n## Method − baseline on field_test, per seed (points; paired group-bootstrap 95% CI)\n",
          "| Seed | Accuracy | OSCR | AUROC near | AUROC far |", "|---|---|---|---|---|"]
    for name, rep in (("", test), (" (exact labels only)", exact)):
        for sd, r in rep["seeds"].items():
            v, ci = r["values"], r["method_minus_baseline_ci"]
            cells = [f"{100 * (v['METHOD'][m] - v['baseline'][m]):+.1f} "
                     f"[{100 * ci[m][0]:+.1f}, {100 * ci[m][1]:+.1f}]"
                     for m in ("acc", "oscr_all", "auroc_near", "auroc_far")]
            L.append(f"| {sd}{name} | " + " | ".join(cells) + " |")
    L += ["\n## field_dev (method design) vs field_test (held out): mean over seeds\n",
          "| Metric | Baseline dev | Method dev | Gain dev | Baseline test | Method test | Gain test |",
          "|---|---|---|---|---|---|---|"]
    for m in METRICS:
        bd, md, bt, mt = (stat(r, s, m)[0] for r, s in ((dev, "baseline"), (dev, "METHOD"),
                                                         (test, "baseline"), (test, "METHOD")))
        L.append(f"| {MNAMES[m]} | {bd:.3f} | {md:.3f} | {100 * (md - bd):+.1f} | "
                 f"{bt:.3f} | {mt:.3f} | {100 * (mt - bt):+.1f} |")
    L += ["\n## Unknown detection by kind of unknown (AUROC field knowns vs group; pooled = n-weighted)\n",
          "| Split | Group | Labels | Images | Baseline | Method | Change |", "|---|---|---|---|---|---|---|"]
    for split in ("field_dev", "field_test"):
        U = rows_csv(S15 / f"unknown_labels_{split}.csv")
        groups = [("near", lambda r: "near" in r["role"]), ("far", lambda r: "far" in r["role"]),
                  ("healthy", lambda r: "healthy" in r["label"]),
                  ("diseased", lambda r: "healthy" not in r["label"])]
        for g, f in groups:
            rr = [r for r in U if f(r)]
            n = np.array([int(r["n"]) for r in rr])
            b = np.array([float(r["auroc_baseline"]) for r in rr]) @ n / n.sum()
            mth = np.array([float(r["auroc_method"]) for r in rr]) @ n / n.sum()
            L.append(f"| {split} | {g} | {len(rr)} | {n.sum()} | {b:.3f} | {mth:.3f} | {100 * (mth - b):+.1f} |")
    pv = [test["seeds"][s]["pv_test_acc_method"] for s in test["seeds"]]
    L.append(f"\nPlantVillage test accuracy of the method: {np.mean(pv):.3f} ± {np.std(pv, ddof=1):.3f}")
    (OUT / "tables.md").write_text("\n".join(L) + "\n")


def fig1(test):
    fig, ax = plt.subplots(figsize=(8, 4))
    ms = ["acc", "oscr_all", "auroc_near", "auroc_far"]
    x, w = np.arange(len(ms)), 0.2
    for i, s in enumerate(SYSTEMS):
        mean = [stat(test, s, m)[0] for m in ms]
        sd = [stat(test, s, m)[1] for m in ms]
        ax.bar(x + (i - 1.5) * w, mean, w - 0.02, yerr=sd, color=COLORS[s], label=NAMES[s],
               error_kw={"elinewidth": 1, "ecolor": "#555555", "capsize": 2})
        if s == "METHOD":
            for xi, v in zip(x + (i - 1.5) * w, mean):
                ax.text(xi, v + 0.015, f"{v:.3f}", ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(x, [MNAMES[m] for m in ms])
    ax.set_ylim(0, 1)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_title("Held-out field_test (PlantDoc + PlantWild); train on PlantVillage only",
                 fontsize=10, color=TEXT, loc="left")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_main_results.png", dpi=200)
    plt.close(fig)


def fig2(min_n=30):
    R = [r for r in rows_csv(S15 / "known_classes_field_test.csv") if int(r["n"]) >= min_n]
    b = np.array([float(r["acc_baseline"]) for r in R])
    m = np.array([float(r["acc_method"]) for r in R])
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.plot([0, 1], [0, 1], color="#bdbdbd", linewidth=1, zorder=1)
    ax.scatter(b, m, s=np.array([int(r["n"]) for r in R]) / 4, color=COLORS["METHOD"],
               edgecolor="white", linewidth=1, zorder=2)
    order = np.argsort(m - b)
    for i in list(order[:3]) + list(order[-5:]):
        ax.annotate(R[i]["class"].replace("__", ": ").replace("_", " "), (b[i], m[i]),
                    xytext=(4, -3), textcoords="offset points", fontsize=7, color=TEXT)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Baseline accuracy", color=TEXT)
    ax.set_ylabel("Method accuracy", color=TEXT)
    ax.set_title(f"Per known class, field_test ({len(R)} classes, n ≥ {min_n}; size = n)\n"
                 f"{(m > b).sum()} above the diagonal, {(m < b).sum()} below",
                 fontsize=9, color=TEXT, loc="left")
    ax.grid(True, color=GRID, linewidth=0.8)
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_per_class.png", dpi=200)
    plt.close(fig)


def fig3(min_n=30):
    R = [r for r in rows_csv(S15 / "unknown_labels_field_test.csv") if int(r["n"]) >= min_n]
    R.sort(key=lambda r: float(r["diff"]))
    d = np.array([100 * float(r["diff"]) for r in R])
    healthy = np.array(["healthy" in r["label"] for r in R])
    fig, ax = plt.subplots(figsize=(7, 0.22 * len(R) + 1.2))
    y = np.arange(len(R))
    ax.barh(y, d, height=0.75, color=np.where(healthy, COLORS["METHOD"], COLORS["clip_zs"]))
    ax.set_yticks(y, [("[near] " if "near" in r["role"] else "") +
                      r["label"].replace("__", ": ").replace("_", " ") for r in R], fontsize=7)
    ax.axvline(0, color="#555555", linewidth=1)
    ax.set_xlabel("AUROC change, method − baseline (points)", color=TEXT)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.bar(0, 0, color=COLORS["METHOD"], label="healthy unknown")
    ax.bar(0, 0, color=COLORS["clip_zs"], label="diseased unknown")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("Unknown detection per unseen label, field_test (n ≥ 30)", fontsize=9,
                 color=TEXT, loc="left")
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_unknown_labels.png", dpi=200)
    plt.close(fig)


def fig4(test):
    vals = [LAB_ACC, SWAP_ACC, test["seeds"]["0"]["values"]["baseline"]["acc"],
            test["seeds"]["0"]["values"]["METHOD"]["acc"]]
    labs = ["Lab images\n(PV test)", "Lab leaves on\nfield background", "Real field photos\n(field_test)",
            "Real field photos\nMethod (ours)"]
    cols = [COLORS["baseline"]] * 3 + [COLORS["METHOD"]]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.bar(range(4), vals, 0.6, color=cols)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{100 * v:.1f}%", ha="center", fontsize=9, color=TEXT)
    ax.set_xticks(range(4), labs, fontsize=8)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Known-class accuracy", color=TEXT)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_title("Lab → field gap (seed 0): DINOv2-B linear probe (grey) vs method (blue)",
                 fontsize=9, color=TEXT, loc="left")
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "fig4_gap.png", dpi=200)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev, test, exact = load("field_dev"), load("field_test"), load("field_test_exact")
    tables(dev, test, exact)
    fig1(test)
    fig2()
    fig3()
    fig4(test)
    print((OUT / "tables.md").read_text())
    print("Saved ->", *sorted(str(p.resolve()) for p in OUT.iterdir()), sep="\n  ")


if __name__ == "__main__":
    main()