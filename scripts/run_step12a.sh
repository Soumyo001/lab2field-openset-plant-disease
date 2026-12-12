#!/usr/bin/env bash
set -euo pipefail
REF=vit_base_patch14_dinov2_frozen_s0
H=results/step12/heads
python scripts/embed.py --tag bioclip2 --model-name hf-hub:imageomics/bioclip-2 2>&1 | tee results/step12a_embed_bioclip2.txt
python scripts/embed.py --tag clip_l14 --model-name ViT-L-14 --pretrained laion2b_s32b_b82k 2>&1 | tee results/step12a_embed_clip_l14.txt
for t in bioclip2 clip_l14; do
  python scripts/feature_probe.py --emb $t 2>&1 | tee results/step12a_probe_$t.txt
done
python scripts/feature_probe.py --run $REF 2>&1 | tee results/step12a_probe_control.txt
for b in ${REF}__lp bioclip2__zeroshot bioclip2__lp clip_l14__zeroshot clip_l14__lp; do
  python scripts/compare_pair.py --a $REF --b $H/$b --out-dir results/step12 2>&1 | tee results/step12a_pair_$b.txt
done
