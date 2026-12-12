#!/usr/bin/env bash
# =====================================================================================================
#  lab2field-openset-plant-disease — one command from raw datasets to the final tables and figures.
#
#  bash run.sh                   reproduce the main result with the published splits   (~2 h, RTX 3060)
#  bash run.sh --rebuild-splits  ALSO rebuild Steps 2-5 (inventory, taxonomy, de-duplication, splits)
#                                from the raw images (+11 min) and check they equal the published splits
#  bash run.sh --dry-run         show the plan, the time estimate and every command; run nothing
#  extra options: --skip-download  --skip-verify  --seeds "0 1 2"
#
#  Resumable: every stage is skipped when its outputs already exist, so after a crash or Ctrl-C just
#  run the same command again. Logs: results/logs/<stage>.txt   Timings: results/logs/timings.txt
#  Times below are MEASURED on the reference PC (RTX 3060 12 GB, 6 CPU workers); downloads
#  (~7 GB data + ~4 GB models) depend on your connection and are not included.
# =====================================================================================================
set -euo pipefail
cd "$(dirname "$0")"

REBUILD=0; DRY=0; SKIP_DL=0; SKIP_VERIFY=0; SEEDS="0 1 2"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --rebuild-splits) REBUILD=1 ;;
    --dry-run)        DRY=1 ;;
    --skip-download)  SKIP_DL=1 ;;
    --skip-verify)    SKIP_VERIFY=1 ;;
    --seeds)          SEEDS="$2"; shift ;;
    -h|--help)        sed -n '2,15p' "$0"; exit 0 ;;
    *) echo "unknown option: $1 (see bash run.sh --help)"; exit 2 ;;
  esac
  shift
done

# ---- pinned dataset sources (the exact versions all results were computed on) ----------------------
PV_URL=https://github.com/spMohanty/PlantVillage-Dataset   PV_COMMIT=7f7ecc7e1eaca78107e3affe7cb5abd9427e139a
PD_URL=https://github.com/pratikkayal/PlantDoc-Dataset     PD_COMMIT=5467f6012d78d1c446145d5f582da6096f852ae8
PW_REPO=uqtwei2/PlantWild                                  PW_REV=527a72eb8f00c95e41698bb09d982c7d4625dce3

# ---- measured stage times in seconds (source in brackets) ------------------------------------------
T_VERIFY=190      # upper bound: Step 2 hashed AND decoded all 75,426 files in 187 s
T_REBUILD=673     # Steps 2-5 rebuilt end to end: 187+2+1+199+268+2+14 s (timing check, 2026-12-12)
T_CACHE=256       # Step 6a build_cache.py: 73,296 images in 256 s
T_TRAIN=1800      # per seed: 10 epochs 24.3-26.9 min (train logs) + validation and final evaluation
T_EXTRACT=60      # per seed: 288 img/s measured (43,274 images in 150 s) -> 13,462 images + model load
T_EMBED=380       # per model: 5,410 images in 68 s incl. model load -> 30,022 images
T_EVAL=230        # final_eval: field_dev 35 s measured; field_test x2 scaled by image count (13,462 / 5,738)
T_SMALL=40        # tests, breakdown, report, reproduction check

LOG=results/logs; mkdir -p "$LOG"; touch "$LOG/timings.txt"
EMB_SPLITS=(pv_val pv_test field_dev field_test)

say()  { printf '\n\033[1m%s\033[0m\n' "$*"; }
have() { for f in "$@"; do [[ -e "$f" ]] || return 1; done; }
fmt()  { if (( $1 < 60 )); then printf '%ds' "$1"; else printf '%dh %02dmin' $(( $1 / 3600 )) $(( ($1 % 3600 + 59) / 60 )); fi; }
skip() { echo "  [skip] $1 (outputs already exist)"; }
stage() {   # stage <name> <estimate_s> <command...>
  local name=$1 est=$2; shift 2
  if (( DRY )); then echo "  [plan] $name (~$(fmt "$est")):  $*"; return; fi
  local e="estimate $(fmt "$est")"; (( est > 0 )) || e="time depends on your connection"
  say "=== $name   ($e, started $(date '+%H:%M:%S'))"
  local s=$SECONDS
  if ! "$@" 2>&1 | tee "$LOG/$name.txt"; then
    echo "FAILED: $name — full log: $LOG/$name.txt"; exit 1
  fi
  echo "$name $((SECONDS - s)) s" >> "$LOG/timings.txt"
  echo "--- $name done in $(fmt $((SECONDS - s)))"
}

# ---- 0. preflight ---------------------------------------------------------------------------------
say "=== preflight"
python - <<'PY'
import importlib.util, sys
v = sys.version_info
print(f"python {v.major}.{v.minor}.{v.micro}" + ("" if (v.major, v.minor) == (3, 12) else "   (tested with 3.12)"))
missing = [m for m in ("torch", "torchvision", "timm", "open_clip", "numpy", "scipy", "sklearn", "PIL",
                       "imagehash", "matplotlib", "pytest", "huggingface_hub") if importlib.util.find_spec(m) is None]
if missing:
    sys.exit(f"missing packages: {missing}\n-> pip install -r requirements.txt")
import torch
if not torch.cuda.is_available():
    sys.exit("no CUDA GPU visible to PyTorch: training / embedding need an NVIDIA GPU (>= 8 GB VRAM)")
p = torch.cuda.get_device_properties(0)
print(f"GPU {p.name}, {p.total_memory / 2**30:.1f} GB" + ("   WARNING: < 8 GB VRAM" if p.total_memory < 8 * 2**30 else ""))
PY
free_gb=$(df -Pk . | awk 'NR==2 {printf "%d", $4 / 1048576}')
echo "free disk here: ${free_gb} GB (a run from nothing needs ~20 GB: data 7, cache 2, models 4, results + checkpoints 3)"

# ---- plan + estimate (only stages whose outputs are missing) --------------------------------------
TOTAL=0
add() { TOTAL=$(( TOTAL + $1 )); }
(( SKIP_VERIFY )) || add $T_VERIFY
if (( REBUILD )) && ! have results/step5/splits.csv; then add $T_REBUILD; fi
have results/step6/cache_manifest.csv || add $T_CACHE
for s in $SEEDS; do
  r=vit_base_patch14_dinov2_frozen_s$s
  have "checkpoints/$r/best.pt" "results/step6/runs/$r/outputs_pv_test.npz" || add $T_TRAIN
  have "results/step6/runs/$r/outputs_field_test.npz" || add $T_EXTRACT
done
for t in bioclip2 clip_l14; do have "results/step12/emb/$t/emb_field_test.npz" || add $T_EMBED; done
add $T_EVAL; add $T_SMALL
say "=== plan: $( (( REBUILD )) && echo 'rebuild splits from raw data' || echo 'published splits' ), seeds [$SEEDS]; remaining compute ~$(fmt $TOTAL) (+ downloads)"

# ---- 1. datasets ----------------------------------------------------------------------------------
if (( ! SKIP_DL )); then
  if [[ -d data/raw/PlantVillage-Dataset/raw/color ]]; then skip download_plantvillage; else
    stage download_plantvillage 0 bash -c "git clone --filter=blob:none --no-checkout $PV_URL data/raw/PlantVillage-Dataset &&
      git -C data/raw/PlantVillage-Dataset sparse-checkout set raw/color &&
      git -C data/raw/PlantVillage-Dataset checkout -q $PV_COMMIT"
  fi
  if [[ -d data/raw/PlantDoc-Dataset/train ]]; then skip download_plantdoc; else
    stage download_plantdoc 0 bash -c "git clone $PD_URL data/raw/PlantDoc-Dataset &&
      git -C data/raw/PlantDoc-Dataset checkout -q $PD_COMMIT"
  fi
  if [[ -d data/raw/PlantWild/plantwild/images ]]; then skip download_plantwild; else
    echo "  PlantWild licence: CC BY-NC-ND 4.0 (non-commercial, no derivatives); downloading it means you accept it."
    stage download_plantwild 0 bash -c "hf download $PW_REPO plantwild.zip --repo-type dataset --revision $PW_REV \
      --local-dir data/raw/PlantWild && unzip -q data/raw/PlantWild/plantwild.zip -d data/raw/PlantWild &&
      rm -f data/raw/PlantWild/plantwild.zip && rm -rf data/raw/PlantWild/__MACOSX"
  fi
fi
(( SKIP_VERIFY )) || stage verify_data $T_VERIFY python scripts/verify_data.py
stage unit_tests 10 python -m pytest -q tests

# ---- 2. splits (Steps 2-5) ------------------------------------------------------------------------
if (( REBUILD )); then
  have results/step2/manifest_raw.csv     || stage step2_inventory 187 python scripts/inventory.py \
      --dataset plantvillage=data/raw/PlantVillage-Dataset/raw/color \
      --dataset plantdoc=data/raw/PlantDoc-Dataset --dataset plantwild=data/raw/PlantWild
  have results/step3/manifest_labeled.csv || stage step3_taxonomy 2 python scripts/taxonomy.py
  have results/step4/manifest_meta.csv    || stage step4a_plantwild_meta 1 python scripts/plantwild_meta.py
  have results/step4/hashes.npz           || stage step4b_near_duplicates 199 python scripts/near_duplicates.py
  have results/step4/pairs_scored.npz     || stage step4c_verify_duplicates 268 python scripts/verify_duplicates.py
  have results/step4/manifest_dedup.csv   || stage step4d_build_groups 2 python scripts/build_groups.py
  have results/step5/splits.csv           || stage step5_make_splits 14 python scripts/make_splits.py
elif ! have results/step5/splits.csv; then
  stage published_splits 1 bash -c "mkdir -p results/step5 && gunzip -c reports/splits/splits.csv.gz > results/step5/splits.csv"
fi
if (( ! DRY )); then
  python - <<'PY'
import gzip, sys
if gzip.open("reports/splits/splits.csv.gz", "rb").read() != open("results/step5/splits.csv", "rb").read():
    sys.exit("results/step5/splits.csv differs from reports/splits/splits.csv.gz -> results would not be comparable.\n"
             "Delete results/step5/splits.csv to use the published splits (or inspect the rebuild logs).")
print("splits.csv: byte-identical to the published splits")
PY
fi

# ---- 3. image cache (Step 6a) ---------------------------------------------------------------------
if have results/step6/cache_manifest.csv; then skip build_cache; else stage build_cache $T_CACHE python scripts/build_cache.py; fi

# ---- 4. DINOv2-B frozen linear probe, one per seed (Steps 6 and 13b) ------------------------------
for s in $SEEDS; do
  r=vit_base_patch14_dinov2_frozen_s$s
  if have "checkpoints/$r/best.pt" "results/step6/runs/$r/outputs_pv_val.npz" \
          "results/step6/runs/$r/outputs_pv_test.npz" "results/step6/runs/$r/outputs_field_dev.npz"; then skip "train_$r"
  else stage "train_$r" $T_TRAIN python scripts/train.py --model vit_base_patch14_dinov2 --freeze --lr 1e-3 --seed "$s"; fi
  if have "results/step6/runs/$r/outputs_field_test.npz"; then skip "extract_field_test_$r"
  else stage "extract_field_test_$r" $T_EXTRACT python scripts/extract.py --run "$r" --splits field_test --final; fi
done

# ---- 5. BioCLIP 2 and CLIP-L/14 embeddings (Step 12) ----------------------------------------------
emb_done() { local sp; for sp in "${EMB_SPLITS[@]}"; do have "results/step12/emb/$1/emb_$sp.npz" || return 1; done
             have "results/step12/emb/$1/text.npz"; }
if emb_done bioclip2; then skip embed_bioclip2; else stage embed_bioclip2 $T_EMBED python scripts/embed.py \
    --tag bioclip2 --model-name hf-hub:imageomics/bioclip-2 --splits-to-embed "${EMB_SPLITS[@]}" --final; fi
if emb_done clip_l14; then skip embed_clip_l14; else stage embed_clip_l14 $T_EMBED python scripts/embed.py \
    --tag clip_l14 --model-name ViT-L-14 --pretrained laion2b_s32b_b82k --splits-to-embed "${EMB_SPLITS[@]}" --final; fi

# ---- 6. final evaluation, breakdown, report, reproduction check (Steps 14-15) ---------------------
# shellcheck disable=SC2086   # $SEEDS must split into one argument per seed
{
stage final_eval_field_dev        35 python scripts/final_eval.py --split field_dev --seeds $SEEDS
stage final_eval_field_test       97 python scripts/final_eval.py --split field_test --final --seeds $SEEDS
stage final_eval_field_test_exact 97 python scripts/final_eval.py --split field_test --final --exact-only --seeds $SEEDS
stage breakdown_field_dev          5 python scripts/breakdown.py --split field_dev --seeds $SEEDS
stage breakdown_field_test         5 python scripts/breakdown.py --split field_test --final --seeds $SEEDS
}
stage make_report                  2 python scripts/make_report.py
stage check_reproduction           2 python scripts/check_reproduction.py

(( DRY )) && exit 0
say "=== finished. Where to look:"
cat <<'TXT'
  results/step15/report/tables.md        all result tables (markdown)
  results/step15/report/fig*.png         the 4 figures
  results/step14/final_field_test.json   every number of the final evaluation (per seed, with 95% CIs)
  results/step15/*.csv                   per-class and per-unknown-label breakdowns
  results/logs/check_reproduction.txt    your numbers vs the published ones (PASS / FAIL per number)
  results/logs/                          the console log and duration of every stage
TXT