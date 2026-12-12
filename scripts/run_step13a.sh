#!/usr/bin/env bash
set -euo pipefail
REF=vit_base_patch14_dinov2_frozen_s0
H=results/step12/heads
M=results/step12/ens/bio_zs+dino_lp
python scripts/open_score.py --pred $M --out results/step13/open_score_method.json \
    --score ens_msp=$M:maxlogit \
    --score bio_cos=$H/bioclip2__zeroshot:maxlogit \
    --score dino_maxlogit=$REF:maxlogit \
    --score z_bio_dino=zmean:bio_cos,dino_maxlogit 2>&1 | tee results/step13a_open_score.txt
python scripts/open_score.py --pred $REF --n-boot 1 --out results/step13/open_score_baseline.json \
    --score dino_maxlogit=$REF:maxlogit 2>&1 | tee results/step13a_baseline.txt
