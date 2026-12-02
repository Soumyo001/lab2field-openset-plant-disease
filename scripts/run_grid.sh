#!/usr/bin/env bash
# Step 6d — train, extract and evaluate the backbone grid, then compare all runs.
#
# Run from the project root, as its OWN process (never `source` it):
#   bash scripts/run_grid.sh 2>&1 | tee results/step6d_grid_console.txt
#
# set -e           stop at the first failing command (only this script stops, not your terminal)
# set -u           an undefined variable is an error (catches typos)
# set -o pipefail  `python ... | tee log` fails if python fails (without it, only tee's status counts)
# Resumable: a run whose eval_dev.json already exists is skipped, so after a crash just re-run.
set -euo pipefail
mkdir -p results/step6d_logs

RUNS=(
  "resnet50|"
  "convnext_tiny|"
  "vit_small_patch16_224|"
  "vit_small_patch14_dinov2|"
  "resnet50|--freeze --lr 1e-3"
  "vit_small_patch14_dinov2|--freeze --lr 1e-3"
  "vit_base_patch16_224|--freeze --lr 1e-3"
  "vit_base_patch14_dinov2|--freeze --lr 1e-3"
)

for spec in "${RUNS[@]}"; do
  model="${spec%%|*}"          # text before the |
  flags="${spec#*|}"           # text after the |
  if [[ "$flags" == *--freeze* ]]; then
    run="${model}_frozen_s0"
  else
    run="${model}_s0"
  fi
  if [[ -f "results/step6/runs/${run}/eval_dev.json" ]]; then
    echo "=== ${run}: already evaluated, skipping ==="
    continue
  fi
  echo "=== ${run}  ($(date '+%H:%M:%S')) ==="
  # $flags is deliberately unquoted: "--freeze --lr 1e-3" must split into 3 arguments
  python scripts/train.py --model "$model" $flags 2>&1 | tee "results/step6d_logs/${run}_train.txt"
  python scripts/extract.py --run "$run" 2>&1 | tee "results/step6d_logs/${run}_extract.txt"
  python scripts/evaluate.py --run "$run" 2>&1 | tee "results/step6d_logs/${run}_eval.txt"
done

python scripts/compare_runs.py 2>&1 | tee results/step6d_compare.txt
echo "=== grid finished ($(date '+%H:%M:%S')) ==="