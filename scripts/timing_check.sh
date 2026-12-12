#!/usr/bin/env bash
# Step 15c (prep) — measure how long each pipeline stage takes on this PC, and check that Steps 2-5
# rebuild the SAME splits.csv from the raw data. Writes only to results/_rebuild_check/ and
# results/step12/emb/_timing_*; never touches results/step2..step5 or any result used in the paper.
set -euo pipefail
R=results/_rebuild_check
mkdir -p "$R"/step4 "$R"/step5
touch "$R"/timings.txt
stage() {   # stage <name> <command...> : run, log to $R/<name>.txt, record seconds; resumable via $R/<name>.done
  local name=$1; shift; local s=$SECONDS
  if [[ -f "$R/$name.done" ]]; then echo "=== $name: already done, skipping"; return; fi
  echo "=== $name  ($(date '+%H:%M:%S'))"
  "$@" > "$R/$name.txt" 2>&1
  echo "$name $((SECONDS - s)) s" | tee -a "$R"/timings.txt
  touch "$R/$name.done"
}
stage step2_inventory   python scripts/inventory.py \
    --dataset plantvillage=data/raw/PlantVillage-Dataset/raw/color \
    --dataset plantdoc=data/raw/PlantDoc-Dataset \
    --dataset plantwild=data/raw/PlantWild --out-dir "$R"/step2
stage step3_taxonomy    python scripts/taxonomy.py --manifest "$R"/step2/manifest_raw.csv --out-dir "$R"/step3
stage step4a_meta       python scripts/plantwild_meta.py --manifest "$R"/step3/manifest_labeled.csv --out "$R"/step4/manifest_meta.csv
stage step4b_neardup    python scripts/near_duplicates.py --manifest "$R"/step4/manifest_meta.csv --out-dir "$R"/step4
stage step4c_verify     python scripts/verify_duplicates.py --manifest "$R"/step4/manifest_meta.csv \
    --hashes "$R"/step4/hashes.npz --out-dir "$R"/step4
stage step4d_groups     python scripts/build_groups.py --manifest "$R"/step4/manifest_meta.csv \
    --hashes "$R"/step4/hashes.npz --pairs "$R"/step4/pairs_scored.npz --out-dir "$R"/step4
stage step5_splits      python scripts/make_splits.py --manifest "$R"/step4/manifest_dedup.csv --out-dir "$R"/step5
stage embed_bioclip2_pv_val python scripts/embed.py --tag _timing_bioclip2 --model-name hf-hub:imageomics/bioclip-2 \
    --splits-to-embed pv_val
stage embed_clip_l14_pv_val python scripts/embed.py --tag _timing_clip_l14 --model-name ViT-L-14 \
    --pretrained laion2b_s32b_b82k --splits-to-embed pv_val
stage extract_s1_pv_train python scripts/extract.py --run vit_base_patch14_dinov2_frozen_s1 --splits pv_train
stage final_eval_dev    python scripts/final_eval.py --split field_dev
stage make_report       python scripts/make_report.py
rm -rf results/step12/emb/_timing_bioclip2 results/step12/emb/_timing_clip_l14

echo "=== does the rebuilt splits.csv equal the published one?"
python - "$R"/step5/splits.csv results/step5/splits.csv <<'PY' | tee "$R"/splits_compare.txt
import csv, sys
a, b = ({r["path"]: r for r in csv.DictReader(open(p, newline=""))} for p in sys.argv[1:3])
print(f"rows rebuilt {len(a)}  published {len(b)}  only-rebuilt {len(a.keys() - b.keys())}  only-published {len(b.keys() - a.keys())}")
cols = sorted(set(next(iter(a.values()))) & set(next(iter(b.values()))))
for c in cols:
    n = sum(a[p][c] != b[p][c] for p in a.keys() & b.keys())
    print(f"  column {c:15s} differing rows: {n}")
print("IDENTICAL" if a == b else "DIFFERENT")
PY
echo "=== timings"; cat "$R"/timings.txt