#!/usr/bin/env bash
set -euo pipefail
python scripts/train.py --model vit_base_patch14_dinov2 --freeze --lr 1e-3 --composite-p 0.5 2>&1 | tee results/step9b_dinov2b_frozen_comp.txt
python scripts/train.py --model vit_small_patch14_dinov2 --composite-p 0.5 2>&1 | tee results/step9b_dinov2s_ft_comp.txt
for r in vit_base_patch14_dinov2_frozen_comp0.5_s0 vit_small_patch14_dinov2_comp0.5_s0; do
  python scripts/extract.py --run "$r"
  python scripts/evaluate.py --run "$r" 2>&1 | tee "results/step9b_eval_$r.txt"
done
python scripts/compare_runs.py 2>&1 | tee results/step9b_compare.txt
python scripts/background_swap.py --out-dir results/step9/background_swap_comp \
    --runs vit_base_patch14_dinov2_frozen_comp0.5_s0 vit_small_patch14_dinov2_comp0.5_s0 2>&1 | tee results/step9b_background_swap.txt
