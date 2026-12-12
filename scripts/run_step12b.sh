#!/usr/bin/env bash
set -euo pipefail
REF=vit_base_patch14_dinov2_frozen_s0
H=results/step12/heads
BEST=$H/clip_l14__zeroshot
python scripts/ensemble_heads.py --a $H/clip_l14__zeroshot --b $H/clip_l14__lp --name clip_zs+clip_lp 2>&1 | tee results/step12b_ens_clip_zs+clip_lp.txt
python scripts/ensemble_heads.py --a $H/bioclip2__zeroshot --b $H/bioclip2__lp --name bio_zs+bio_lp 2>&1 | tee results/step12b_ens_bio_zs+bio_lp.txt
python scripts/ensemble_heads.py --a $H/clip_l14__zeroshot --b $REF --name clip_zs+dino_lp 2>&1 | tee results/step12b_ens_clip_zs+dino_lp.txt
python scripts/ensemble_heads.py --a $H/bioclip2__zeroshot --b $REF --name bio_zs+dino_lp 2>&1 | tee results/step12b_ens_bio_zs+dino_lp.txt
for e in clip_zs+clip_lp bio_zs+bio_lp clip_zs+dino_lp bio_zs+dino_lp; do
  python scripts/compare_pair.py --a $BEST --b results/step12/ens/$e --out-dir results/step12 2>&1 | tee results/step12b_pair_$e.txt
done
