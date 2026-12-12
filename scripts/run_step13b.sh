#!/usr/bin/env bash
set -euo pipefail
H=results/step12/heads
for s in 1 2; do
  python scripts/train.py --model vit_base_patch14_dinov2 --freeze --lr 1e-3 --seed $s 2>&1 | tee results/step13b_train_s$s.txt
  python scripts/ensemble_heads.py --a $H/bioclip2__zeroshot --b vit_base_patch14_dinov2_frozen_s$s \
      --name bio_zs+dino_lp_s$s 2>&1 | tee results/step13b_ens_s$s.txt
done
for s in 0 1 2; do
  R=vit_base_patch14_dinov2_frozen_s$s
  if [ $s -eq 0 ]; then E=results/step12/ens/bio_zs+dino_lp; else E=results/step12/ens/bio_zs+dino_lp_s$s; fi
  python scripts/open_score.py --pred $E --n-boot 1 --out results/step13/seed${s}_method.json \
      --score bio_cos=$H/bioclip2__zeroshot:maxlogit --score dino=$R:maxlogit \
      --score method=zmean:bio_cos,dino 2>&1 | tee results/step13b_seed${s}_method.txt
  python scripts/open_score.py --pred $R --n-boot 1 --out results/step13/seed${s}_baseline.json \
      --score dino=$R:maxlogit 2>&1 | tee results/step13b_seed${s}_baseline.txt
done
R=vit_base_patch14_dinov2_frozen_s0
E=results/step12/ens/bio_zs+dino_lp
python scripts/open_score.py --pred $E --exact-only --out results/step13/exact_method.json \
    --score bio_cos=$H/bioclip2__zeroshot:maxlogit --score dino=$R:maxlogit \
    --score method=zmean:bio_cos,dino 2>&1 | tee results/step13b_exact_method.txt
python scripts/open_score.py --pred $R --exact-only --n-boot 1 --out results/step13/exact_baseline.json \
    --score dino=$R:maxlogit 2>&1 | tee results/step13b_exact_baseline.txt
