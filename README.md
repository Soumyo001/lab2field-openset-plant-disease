# lab2field — open-set plant-disease recognition from lab images to field photos

**Problem.** Plant-disease models are trained on clean lab photos (PlantVillage: one leaf, plain
background, 99% test accuracy) but used on field photos that are cluttered and may show diseases or
plants the model has never seen. We measure this *lab → field, open-set* gap honestly and reduce it.

**Setup.** Train only on PlantVillage (38 classes, 14 crops). Test on real field photos from
PlantDoc and PlantWild that contain both the 38 known classes and **unknown** labels:
*near* unknowns (a new disease of a known crop) and *far* unknowns (other plants). A good system
must classify known field images correctly **and** flag unknown ones (measured by OSCR and AUROC).

**Result (held-out field_test, 3 seeds, 95% paired group-bootstrap CIs).**

| System | Accuracy | OSCR | AUROC near | AUROC far |
|---|---|---|---|---|
| DINOv2-B linear probe (best PlantVillage-trained baseline) | 0.386 | 0.305 | 0.603 | 0.692 |
| BioCLIP 2 zero-shot | 0.445 | 0.313 | 0.568 | 0.772 |
| CLIP-L/14 zero-shot | 0.486 | 0.304 | 0.522 | 0.731 |
| **Method (ours)** | **0.530** | **0.405** | 0.602 | **0.795** |

The method beats the baseline by **+14.4 accuracy points and +10.0 OSCR points**, with the 95% CI
above zero in every seed — the success criterion registered before field_test was opened. It needs
no field labels and trains only one linear layer:

```
class          = argmax[ 0.5·softmax(BioCLIP 2 zero-shot) + 0.5·softmax(DINOv2-B frozen linear probe) ]
unknown score  = mean of z(BioCLIP 2 max cosine logit) and z(DINOv2-B max logit)     (z: PlantVillage-val statistics)
```

![main results](reports/final/report/fig1_main_results.png)

---

## Contents
1. [Quick start](#1-quick-start)
2. [Requirements](#2-requirements)
3. [Get the data](#3-get-the-data)
4. [What `run.sh` does, and how long it takes](#4-what-runsh-does-and-how-long-it-takes)
5. [Where the results are](#5-where-the-results-are)
6. [Findings](#6-findings)
7. [Protocol](#7-protocol)
8. [Re-running individual experiments](#8-re-running-individual-experiments)
9. [Limitations](#9-limitations)
10. [Repository layout](#10-repository-layout)
11. [Credits and licences](#11-credits-and-licences)

---

## 1. Quick start

```bash
git clone https://github.com/Soumyo001/lab2field-openset-plant-disease
cd lab2field-openset-plant-disease
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash run.sh --dry-run     # optional: shows the plan, every command and the time estimate
bash run.sh               # downloads the data, runs everything, checks your numbers against ours
```

That is all. `run.sh` downloads the three datasets at the exact versions used, verifies every file
by checksum, trains, evaluates, draws the figures and ends with **`REPRODUCTION: PASS`** if your
numbers match the published ones. It is **resumable**: if it stops (crash, Ctrl-C, power cut), run
the same command again and finished stages are skipped.

## 2. Requirements

| | Tested with | Minimum |
|---|---|---|
| OS | Linux (EndeavourOS / Arch) | any Linux with bash, git, unzip |
| Python | 3.12.9 | 3.12 |
| GPU | NVIDIA RTX 3060, 12 GB, driver 620.73 | NVIDIA GPU with ≥ 8 GB VRAM (peak use 7.8 GB) |
| RAM | 16 GB | 16 GB |
| Disk | — | ~20 GB free (data 7, image cache 2, models 4, results and checkpoints 3) |

`requirements.txt` pins the exact package versions used. **PyTorch note:** `pip` installs the
default CUDA build of `torch==2.15.0`. If that build does not match your NVIDIA driver, first install
torch 2.15.0 / torchvision 0.29.2 for your CUDA version from <https://pytorch.org>, then run
`pip install -r requirements.txt`.

## 3. Get the data

`run.sh` downloads everything automatically. To do it by hand, run from the project root:

```bash
# PlantVillage — only the colour images (sparse, partial clone), pinned commit
git clone --filter=blob:none --no-checkout https://github.com/spMohanty/PlantVillage-Dataset data/raw/PlantVillage-Dataset
git -C data/raw/PlantVillage-Dataset sparse-checkout set raw/color
git -C data/raw/PlantVillage-Dataset checkout 7f7ecc7e1eaca78107e3affe7cb5abd9427e139a

# PlantDoc — pinned commit
git clone https://github.com/pratikkayal/PlantDoc-Dataset data/raw/PlantDoc-Dataset
git -C data/raw/PlantDoc-Dataset checkout 5467f6012d78d1c446145d5f582da6096f852ae8

# PlantWild v1 — official zip from Hugging Face, pinned revision (licence: CC BY-NC-ND 4.0)
hf download uqtwei2/PlantWild plantwild.zip --repo-type dataset \
   --revision 527a72eb8f00c95e41698bb09d982c7d4625dce3 --local-dir data/raw/PlantWild
unzip -q data/raw/PlantWild/plantwild.zip -d data/raw/PlantWild && rm data/raw/PlantWild/plantwild.zip
```

Expected layout:
```
data/raw/PlantVillage-Dataset/raw/color/<38 class folders>      54,305 images  (+ leaf-map.json at the repo root)
data/raw/PlantDoc-Dataset/{train,test}/<class folders>            2,579 images
data/raw/PlantWild/plantwild/images/<89 class folders>           18,542 images  (+ trainval.txt, url_record.json, ...)
```

**Check your copy:** `python scripts/verify_data.py` compares the SHA-1 of all 75,426 files with
`reports/data/checksums.csv.gz` (the files every result was computed on) and names any dataset
that differs. `--quick` compares file sizes only.

## 4. What `run.sh` does, and how long it takes

| Command | What runs | Compute time (RTX 3060) |
|---|---|---|
| `bash run.sh` | main result with the **published splits** (`reports/splits/splits.csv.gz`) | **~2 h** |
| `bash run.sh --rebuild-splits` | also rebuilds Steps 2–5 from the raw images (inventory, taxonomy, de-duplication, splits) and checks the result is byte-identical to the published splits | ~2 h 10 min |
| `bash run.sh --dry-run` | prints the plan, every command and the estimate; runs nothing | seconds |

Options: `--skip-download`, `--skip-verify`, `--seeds "0 1 2"`. Downloads (~7 GB data, ~4 GB
models from Hugging Face) come on top and depend on your connection.

Stages and **measured** times (`results/logs/timings.txt` records yours):

| # | Stage | Script | Time |
|---|---|---|---|
| 0 | preflight: packages, GPU, disk | — | seconds |
| 1 | download + checksum verification of all 75,426 images | `scripts/verify_data.py` | ≤ 3 min |
| 1b | unit tests | `pytest tests` | seconds |
| 2 | splits: published (or rebuilt from raw: 11 min) | `inventory` → `make_splits` | 1 s / 11 min |
| 3 | 256-px image cache of 73,296 images | `scripts/build_cache.py` | 4 min |
| 4 | DINOv2-B frozen linear probe × 3 seeds (10 epochs each) + field_test logits | `scripts/train.py`, `scripts/extract.py` | ~30 min per seed |
| 5 | BioCLIP 2 and CLIP-L/14 embeddings (30,022 images each) | `scripts/embed.py` | ~6 min per model |
| 6 | final evaluation (field_dev, field_test, field_test exact labels) | `scripts/final_eval.py` | ~4 min |
| 7 | per-class / per-label breakdown, tables, figures | `scripts/breakdown.py`, `scripts/make_report.py` | < 1 min |
| 8 | reproduction check vs `reports/final/` | `scripts/check_reproduction.py` | seconds |

**Reproduction check.** Retraining a linear layer on another GPU / driver is not bit-identical, so
a re-run behaves like three new seeds. Each mean must lie within `max(0.01, 2·sd·√(2/3))` of ours
(sd = our seed-to-seed standard deviation, i.e. a ~95% band for the difference of two 3-seed
means), and the pre-registered claim (CI > 0 for accuracy and OSCR in every seed) must hold on your
own run.

## 5. Where the results are

After `run.sh` (all git-ignored, under `results/`):

| Path | Content |
|---|---|
| `results/step15/report/tables.md` | every result table |
| `results/step15/report/fig1…fig4.png` | the four figures |
| `results/step14/final_field_test.json` | all numbers of the final evaluation, per seed, with CIs |
| `results/step15/known_classes_*.csv`, `unknown_labels_*.csv` | per-class accuracy, per-unknown-label AUROC |
| `results/logs/check_reproduction.txt` | your numbers vs ours, PASS / FAIL per number |
| `results/logs/<stage>.txt`, `timings.txt` | console log and duration of every stage |

Without running anything (committed, under `reports/` — see `reports/INDEX.md`):

| Path | Content |
|---|---|
| `reports/final/` | published final results, breakdowns, tables and figures |
| `reports/experiments/step4 … step13/` | the evidence of every intermediate and negative result (JSON) |
| `reports/logs/` | console logs of every step of the research |
| `reports/splits/splits.csv.gz` | the exact split of all 73,296 images (path, label, role, split, group) |
| `reports/data/` | dataset inventory, taxonomy mapping, checksums |
| `reports/env/` | hardware benchmark, stage timings, rebuild check |

## 6. Findings

All numbers are from `reports/`; "*" = 95% CI excludes 0.

**F1 — PlantVillage accuracy says nothing about the field.** The same DINOv2-B probe scores 98.8%
on PlantVillage test, 75.0% when only the lab background of those leaves is replaced by field
clutter, and 38.0% on real field photos (seed 0).

![lab to field](reports/final/report/fig4_gap.png)

**F2 — Fine-tuning on PlantVillage hurts the field.** Full fine-tuning of DINOv2-S: 11.7% field
accuracy vs 35.5% for a frozen linear probe; it destroys crop identity. LP-FT (gentle fine-tuning
from the probe) still loses 5.4 points*; WiSE-FT weight averaging gives no significant accuracy gain.

**F3 — Neither background nor framing is the bottleneck.** Training with leaves pasted on random
backgrounds removes the background reliance (−55.8 → −14.2 points in the controlled test) but
raises field accuracy by only ~2 points and costs 1.9 far-AUROC points*. Multi-view / zoom
inference: a perfect view selector could add at most ~4 points beyond chance.

**F4 — The missing knowledge must come from pretraining, not PlantVillage.** Vision-language
models that never saw PlantVillage beat every PlantVillage-trained model on field photos (CLIP-L/14
zero-shot +10.7 points on field_dev), while scoring only 29–36% on PlantVillage itself.

**F5 — The method** (BioCLIP 2 zero-shot + DINOv2-B probe, combined score) generalised from the
design split to the held-out split: accuracy gain +14.2 → +14.4, OSCR +11.2 → +10.0, far AUROC
+7.6 → +10.3. 24 of 33 known classes improve; the worst loss is −4.9 points (corn gray leaf spot).
It does not rest on uncertain labels: with approximate label matches removed the gains are
+11.6 to +12.7 accuracy and +7.8 to +8.0 OSCR, all CIs > 0.

![per class](reports/final/report/fig2_per_class.png)

**F6 — Unseen plants are flagged better; unseen diseases are not (honest negative).** The near-unknown
AUROC gain seen on field_dev (+5.5) did **not** replicate on field_test (−0.2, n.s.). Split by kind
of unknown: AUROC against healthy unknown plants rises 0.716 → 0.877, against diseased unknowns it
stays 0.624 → 0.618. A better disease recogniser is also more confident on look-alike unseen
diseases (cucumber powdery mildew −30 AUROC points: squash powdery mildew is a known class).

![unknown labels](reports/final/report/fig3_unknown_labels.png)

## 7. Protocol

- **Train:** PlantVillage only (`pv_train`). **All** model selection — epochs, hyper-parameters,
  the unknown-score standardisation — uses `pv_val` only.
- **field_dev** (PlantDoc + PlantWild; 2,701 known, 774 near, 2,263 far): failure analysis and
  method design. **field_test** (6,328 known, 1,886 near / 7 labels, 5,248 far / 30 labels): touched
  **once**, at the end; every script refuses it without `--final`. Unknown labels never appear in both.
- **Leakage control:** near-duplicates found by pHash + edge-map verification across all 75k images
  (copies removed or kept on one side), PlantWild source-page groups and PlantVillage physical-leaf
  groups (official `leaf-map.json`) never cross a split.
- **Pre-registered decision rules:** before each experiment's results were seen, a rule stated
  what would count as success; every rule and outcome is in `reports/` and the console logs.
- **Statistics:** 95% CIs from a paired group bootstrap (2,000 resamples over split groups, so
  near-copies move together); 3 training seeds.
- **Metrics:** known-class accuracy and macro-F1; AUROC known vs near / far unknowns; OSCR
  (Dhamija et al., 2018), which rewards correctly classified knowns ranked above unknowns.

## 8. Re-running individual experiments

Each research step has its own script; all need the splits and cache from `run.sh` stages 2–3.
Their saved outputs are in `reports/experiments/`; console logs in `reports/logs/`.

| Step | What | Command |
|---|---|---|
| 6d | backbone grid (8 models, fine-tuned and frozen) | `bash scripts/run_grid.sh` |
| 7 | failure analysis of one run | `python scripts/analyze_failures.py --run <run> --score Energy` |
| 8 | background-swap diagnostic (needs `git -C data/raw/PlantVillage-Dataset sparse-checkout add raw/segmented`, then `scripts/check_segmented.py`) | `python scripts/background_swap.py --runs <run> ...` |
| 9 | training with composited backgrounds | `python scripts/build_masks.py && bash scripts/run_step9b.sh` |
| 10 | multi-view / framing | `bash scripts/run_step10a.sh` then `python scripts/oracle_null.py --run vit_base_patch14_dinov2_frozen_s0` |
| 11 | LP-FT, WiSE-FT | `bash scripts/run_step11a.sh && bash scripts/run_step11b.sh` |
| 12 | vision-language heads and ensembles | `bash scripts/run_step12a.sh && bash scripts/run_step12b.sh` |
| 13 | open-set scores, seeds, exact labels | `bash scripts/run_step13a.sh && bash scripts/run_step13b.sh` |

`bash scripts/timing_check.sh` re-times every stage and rebuilds Steps 2–5 in
`results/_rebuild_check/` without touching your results (our run: splits **IDENTICAL**).

## 9. Limitations

- **Possible pre-training contamination.** CLIP-L/14 was trained on LAION-2B, web images with
  alt-text; PlantDoc and PlantWild are web images, so zero-shot accuracy may be partly memorised.
  This cannot be checked from the outside. BioCLIP 2's extra training data (TreeOfLife-200M) is
  less likely to hold disease-labelled web photos.
- **Unseen diseases of known crops are not detected better than by the baseline** (F6).
- **Tomato remains broken:** tomato healthy 1%, bacterial spot 1%, mosaic virus 8%, leaf mold 15%
  field accuracy; most errors go to tomato late blight.
- **Label mapping:** 1,206 field images match a PlantVillage class only approximately; results are
  reported with and without them.
- **In-distribution validation is blind to field performance:** PlantVillage validation keeps
  improving while field accuracy falls (Step 11), so nothing here can be tuned on pv_val alone to
  fix the field gap.
- One field source pair (PlantDoc + PlantWild), one lab source (PlantVillage), one GPU type.

## 10. Repository layout

```
run.sh                  one-command pipeline (section 4)
requirements.txt        exact package versions
scripts/                one script per research step (docstring at the top of each explains it)
src/                    shared code: data loading, models, metrics, scores, masks
tests/                  unit tests for metrics and scores (pytest)
reports/                committed evidence: splits, checksums, final results, every experiment's JSON, logs
data/  results/  checkpoints/   created locally, git-ignored
```

## 11. Credits and licences

Code: MIT (see `LICENSE`). Datasets are **not** redistributed; each keeps its own licence and must
be downloaded from its source. `reports/` contains only file paths, labels, checksums and derived
metrics.

- **PlantVillage** — Hughes & Salathé, *An open access repository of images on plant health…*, arXiv:1511.08060, 2015. <https://github.com/spMohanty/PlantVillage-Dataset>
- **PlantDoc** — Singh et al., *PlantDoc: A Dataset for Visual Plant Disease Detection*, CoDS-COMAD 2020. <https://github.com/pratikkayal/PlantDoc-Dataset>
- **PlantWild** — Wei, Chen, Huang & Yu, *Benchmarking In-the-Wild Multimodal Plant Disease Recognition and A Versatile Baseline*, ACM Multimedia 2024. <https://huggingface.co/datasets/uqtwei2/PlantWild> (CC BY-NC-ND 4.0)
- **Models:** DINOv2 (Oquab et al., 2023) via `timm`; BioCLIP 2 (`imageomics/bioclip-2`) and CLIP ViT-L/14 `laion2b_s32b_b82k` via OpenCLIP.
- **Methods referenced:** OSCR (Dhamija et al., 2018); open-set ≈ closed-set accuracy (Vaze et al., 2022); LP-FT (Kumar et al., 2022); WiSE-FT (Wortsman et al., 2022).