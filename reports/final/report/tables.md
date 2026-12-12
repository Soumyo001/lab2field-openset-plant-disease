## Field_test results (mean ± sd over 3 seeds of the DINOv2-B probe)

| System | Accuracy | Macro-F1 | OSCR | OSCR near | OSCR far | AUROC near | AUROC far |
|---|---|---|---|---|---|---|---|
| DINOv2-B linear probe (baseline) | 0.386 ± 0.008 | 0.366 ± 0.004 | 0.305 ± 0.003 | 0.282 ± 0.007 | 0.313 ± 0.001 | 0.603 ± 0.004 | 0.692 ± 0.011 |
| BioCLIP 2 zero-shot | 0.445 ± 0.000 | 0.410 ± 0.000 | 0.313 ± 0.000 | 0.240 ± 0.000 | 0.339 ± 0.000 | 0.568 ± 0.000 | 0.772 ± 0.000 |
| CLIP-L/14 zero-shot | 0.486 ± 0.000 | 0.486 ± 0.000 | 0.304 ± 0.000 | 0.214 ± 0.000 | 0.336 ± 0.000 | 0.522 ± 0.000 | 0.731 ± 0.000 |
| Method (ours) | 0.530 ± 0.003 | 0.499 ± 0.000 | 0.405 ± 0.003 | 0.332 ± 0.005 | 0.432 ± 0.002 | 0.602 ± 0.003 | 0.795 ± 0.003 |

## Method − baseline on field_test, per seed (points; paired group-bootstrap 95% CI)

| Seed | Accuracy | OSCR | AUROC near | AUROC far |
|---|---|---|---|---|
| 0 | +14.8 [+13.7, +15.9] | +10.0 [+9.1, +10.8] | -0.0 [-1.1, +1.1] | +9.8 [+8.9, +10.7] |
| 1 | +13.9 [+12.9, +14.9] | +10.0 [+9.2, +10.8] | -0.4 [-1.5, +0.8] | +11.2 [+10.3, +12.1] |
| 2 | +14.5 [+13.5, +15.5] | +10.1 [+9.3, +11.0] | -0.1 [-1.1, +1.0] | +9.8 [+8.9, +10.7] |
| 0 (exact labels only) | +12.7 [+11.7, +13.7] | +7.8 [+7.1, +8.6] | -0.8 [-1.9, +0.4] | +9.6 [+8.7, +10.6] |
| 1 (exact labels only) | +11.6 [+10.6, +12.6] | +7.8 [+7.0, +8.6] | -1.3 [-2.4, -0.1] | +11.0 [+10.0, +12.0] |
| 2 (exact labels only) | +12.5 [+11.5, +13.4] | +8.0 [+7.2, +8.8] | -1.0 [-2.2, +0.2] | +9.5 [+8.6, +10.5] |

## field_dev (method design) vs field_test (held out): mean over seeds

| Metric | Baseline dev | Method dev | Gain dev | Baseline test | Method test | Gain test |
|---|---|---|---|---|---|---|
| Accuracy | 0.391 | 0.534 | +14.2 | 0.386 | 0.530 | +14.4 |
| Macro-F1 | 0.379 | 0.510 | +13.1 | 0.366 | 0.499 | +13.2 |
| OSCR | 0.327 | 0.439 | +11.2 | 0.305 | 0.405 | +10.0 |
| OSCR near | 0.299 | 0.382 | +8.4 | 0.282 | 0.332 | +5.0 |
| OSCR far | 0.337 | 0.459 | +12.2 | 0.313 | 0.432 | +11.8 |
| AUROC near | 0.634 | 0.688 | +5.5 | 0.603 | 0.602 | -0.2 |
| AUROC far | 0.762 | 0.838 | +7.6 | 0.692 | 0.795 | +10.3 |

## Unknown detection by kind of unknown (AUROC field knowns vs group; pooled = n-weighted)

| Split | Group | Labels | Images | Baseline | Method | Change |
|---|---|---|---|---|---|---|
| field_dev | near | 4 | 774 | 0.634 | 0.688 | +5.5 |
| field_dev | far | 14 | 2263 | 0.762 | 0.838 | +7.6 |
| field_dev | healthy | 6 | 1372 | 0.783 | 0.903 | +12.0 |
| field_dev | diseased | 12 | 1665 | 0.685 | 0.715 | +3.0 |
| field_test | near | 7 | 1886 | 0.603 | 0.602 | -0.2 |
| field_test | far | 30 | 5248 | 0.692 | 0.795 | +10.3 |
| field_test | healthy | 12 | 3457 | 0.716 | 0.877 | +16.1 |
| field_test | diseased | 25 | 3677 | 0.624 | 0.618 | -0.6 |

PlantVillage test accuracy of the method: 0.984 ± 0.001
