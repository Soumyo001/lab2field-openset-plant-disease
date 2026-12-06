#!/usr/bin/env bash
set -euo pipefail
R=vit_base_patch14_dinov2_frozen_s0
python scripts/multiview_eval.py --run $R --split field_dev 2>&1 | tee results/step10a_multiview_field.txt
python scripts/multiview_eval.py --run $R --split pv_val 2>&1 | tee results/step10a_multiview_pvval.txt
python scripts/compare_pair.py --a $R --b results/step10/agg/${R}__mean_all --out-dir results/step10 \
    2>&1 | tee results/step10a_pair_mean_all.txt
