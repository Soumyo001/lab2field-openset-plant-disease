#!/usr/bin/env bash
set -euo pipefail
LP=vit_small_patch14_dinov2_frozen_s0
FT=vit_small_patch14_dinov2_lpft_s0
python scripts/wise_ft.py --lp $LP --ft $FT 2>&1 | tee results/step11b_wise.txt
python scripts/compare_pair.py --a $LP --b results/step11/wise/${LP}__${FT}__a0.5 --out-dir results/step11 \
    2>&1 | tee results/step11b_pair_a0.5.txt
