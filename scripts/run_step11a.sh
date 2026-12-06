#!/usr/bin/env bash
set -euo pipefail
LP=vit_small_patch14_dinov2_frozen_s0
FT=vit_small_patch14_dinov2_s0
R=vit_small_patch14_dinov2_lpft_s0
python scripts/train.py --model vit_small_patch14_dinov2 --init-from $LP --lr 1e-5 2>&1 | tee results/step11a_train.txt
python scripts/extract.py --run $R
python scripts/evaluate.py --run $R 2>&1 | tee results/step11a_eval.txt
python scripts/compare_pair.py --a $LP --b $R --out-dir results/step11 2>&1 | tee results/step11a_pair_vs_lp.txt
python scripts/compare_pair.py --a $FT --b $R --out-dir results/step11 2>&1 | tee results/step11a_pair_vs_ft.txt
