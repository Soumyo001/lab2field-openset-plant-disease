#!/usr/bin/env bash
set -euo pipefail
python scripts/embed.py --tag bioclip2 --model-name hf-hub:imageomics/bioclip-2 \
    --splits-to-embed field_test --final 2>&1 | tee results/step14_embed_bioclip2.txt
python scripts/embed.py --tag clip_l14 --model-name ViT-L-14 --pretrained laion2b_s32b_b82k \
    --splits-to-embed field_test --final 2>&1 | tee results/step14_embed_clip_l14.txt
for s in 0 1 2; do
  python scripts/extract.py --run vit_base_patch14_dinov2_frozen_s$s --split field_test --final \
      2>&1 | tee results/step14_extract_s$s.txt
done
python scripts/final_eval.py --split field_dev 2>&1 | tee results/step14_check_field_dev.txt
