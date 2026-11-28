#!/usr/bin/env python3
"""
Step 3 — Unified taxonomy + open-set roles.

Reads  results/step2/manifest_raw.csv  (from inventory.py) and writes:
  results/step3/manifest_labeled.csv   one row per usable image, with
                                       crop, condition, label (= "crop__condition"),
                                       match quality, role, and a PROJECT-RELATIVE path
  results/step3/taxonomy_table.csv     the mapping itself (raw class -> label), for the README
  results/step3/taxonomy_report.json   counts per dataset / role / label

Roles (the core of our open-set protocol):
  source_known        PlantVillage (lab) image. Its 38 labels define the KNOWN set K.
  field_known         field image whose label is in K            -> must be ACCEPTED + classified
  field_unknown_near  field image, crop in K but label not in K  -> must be REJECTED (hard case)
  field_unknown_far   field image, crop not in K at all          -> must be REJECTED (easier case)
  excluded            ambiguous label or not a dataset image     -> never used

Every raw class must appear in MAPPING. If a new/unknown folder name shows up,
the script stops and lists it instead of silently guessing.

Usage (from the project root):
  python scripts/taxonomy.py
"""
import argparse
import csv
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

# Match quality of a raw class name to our canonical (crop, condition):
#   exact     same disease, unambiguous name
#   approx    very likely the same disease, but the name is less specific
#             (reported separately so we can run a sensitivity analysis)
#   ambiguous could be a known class OR a different disease -> excluded
#   exclude   not a dataset image at all
E, A, AMB, X = "exact", "approx", "ambiguous", "exclude"

# (dataset, raw folder name) -> (crop, condition, match quality, note)
MAPPING = {
    # ---------------- PlantVillage (lab) : defines K ----------------
    ("plantvillage", "Apple___Apple_scab"): ("apple", "scab", E, ""),
    ("plantvillage", "Apple___Black_rot"): ("apple", "black_rot", E, ""),
    ("plantvillage", "Apple___Cedar_apple_rust"): ("apple", "cedar_apple_rust", E, ""),
    ("plantvillage", "Apple___healthy"): ("apple", "healthy", E, ""),
    ("plantvillage", "Blueberry___healthy"): ("blueberry", "healthy", E, ""),
    ("plantvillage", "Cherry_(including_sour)___Powdery_mildew"): ("cherry", "powdery_mildew", E, ""),
    ("plantvillage", "Cherry_(including_sour)___healthy"): ("cherry", "healthy", E, ""),
    ("plantvillage", "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot"): ("corn", "gray_leaf_spot", E, ""),
    ("plantvillage", "Corn_(maize)___Common_rust_"): ("corn", "common_rust", E, ""),
    ("plantvillage", "Corn_(maize)___Northern_Leaf_Blight"): ("corn", "northern_leaf_blight", E, ""),
    ("plantvillage", "Corn_(maize)___healthy"): ("corn", "healthy", E, ""),
    ("plantvillage", "Grape___Black_rot"): ("grape", "black_rot", E, ""),
    ("plantvillage", "Grape___Esca_(Black_Measles)"): ("grape", "esca", E, ""),
    ("plantvillage", "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)"): ("grape", "isariopsis_leaf_spot", E, ""),
    ("plantvillage", "Grape___healthy"): ("grape", "healthy", E, ""),
    ("plantvillage", "Orange___Haunglongbing_(Citrus_greening)"): ("citrus", "huanglongbing", E, "orange is a citrus"),
    ("plantvillage", "Peach___Bacterial_spot"): ("peach", "bacterial_spot", E, ""),
    ("plantvillage", "Peach___healthy"): ("peach", "healthy", E, ""),
    ("plantvillage", "Pepper,_bell___Bacterial_spot"): ("bell_pepper", "bacterial_spot", E, ""),
    ("plantvillage", "Pepper,_bell___healthy"): ("bell_pepper", "healthy", E, ""),
    ("plantvillage", "Potato___Early_blight"): ("potato", "early_blight", E, ""),
    ("plantvillage", "Potato___Late_blight"): ("potato", "late_blight", E, ""),
    ("plantvillage", "Potato___healthy"): ("potato", "healthy", E, ""),
    ("plantvillage", "Raspberry___healthy"): ("raspberry", "healthy", E, ""),
    ("plantvillage", "Soybean___healthy"): ("soybean", "healthy", E, ""),
    ("plantvillage", "Squash___Powdery_mildew"): ("squash", "powdery_mildew", E, ""),
    ("plantvillage", "Strawberry___Leaf_scorch"): ("strawberry", "leaf_scorch", E, ""),
    ("plantvillage", "Strawberry___healthy"): ("strawberry", "healthy", E, ""),
    ("plantvillage", "Tomato___Bacterial_spot"): ("tomato", "bacterial_spot", E, ""),
    ("plantvillage", "Tomato___Early_blight"): ("tomato", "early_blight", E, ""),
    ("plantvillage", "Tomato___Late_blight"): ("tomato", "late_blight", E, ""),
    ("plantvillage", "Tomato___Leaf_Mold"): ("tomato", "leaf_mold", E, ""),
    ("plantvillage", "Tomato___Septoria_leaf_spot"): ("tomato", "septoria_leaf_spot", E, ""),
    ("plantvillage", "Tomato___Spider_mites Two-spotted_spider_mite"): ("tomato", "spider_mites", E, ""),
    ("plantvillage", "Tomato___Target_Spot"): ("tomato", "target_spot", E, ""),
    ("plantvillage", "Tomato___Tomato_Yellow_Leaf_Curl_Virus"): ("tomato", "yellow_leaf_curl_virus", E, ""),
    ("plantvillage", "Tomato___Tomato_mosaic_virus"): ("tomato", "mosaic_virus", E, ""),
    ("plantvillage", "Tomato___healthy"): ("tomato", "healthy", E, ""),

    # ---------------- PlantDoc (web/field) ----------------
    ("plantdoc", "PlantDoc-Dataset"): ("-", "-", X, "repo example image (PlantDoc_Examples.png), not data"),
    ("plantdoc", "Apple Scab Leaf"): ("apple", "scab", E, ""),
    ("plantdoc", "Apple leaf"): ("apple", "healthy", E, ""),
    ("plantdoc", "Apple rust leaf"): ("apple", "cedar_apple_rust", A, "generic 'rust'"),
    ("plantdoc", "Bell_pepper leaf"): ("bell_pepper", "healthy", E, ""),
    ("plantdoc", "Bell_pepper leaf spot"): ("bell_pepper", "bacterial_spot", A, "generic 'leaf spot'"),
    ("plantdoc", "Blueberry leaf"): ("blueberry", "healthy", E, ""),
    ("plantdoc", "Cherry leaf"): ("cherry", "healthy", E, ""),
    ("plantdoc", "Corn Gray leaf spot"): ("corn", "gray_leaf_spot", E, ""),
    ("plantdoc", "Corn leaf blight"): ("corn", "northern_leaf_blight", A, "generic 'leaf blight'"),
    ("plantdoc", "Corn rust leaf"): ("corn", "common_rust", A, "generic 'rust'"),
    ("plantdoc", "Peach leaf"): ("peach", "healthy", E, ""),
    ("plantdoc", "Potato leaf early blight"): ("potato", "early_blight", E, ""),
    ("plantdoc", "Potato leaf late blight"): ("potato", "late_blight", E, ""),
    ("plantdoc", "Raspberry leaf"): ("raspberry", "healthy", E, ""),
    ("plantdoc", "Soyabean leaf"): ("soybean", "healthy", E, "spelling 'Soyabean'"),
    ("plantdoc", "Squash Powdery mildew leaf"): ("squash", "powdery_mildew", E, ""),
    ("plantdoc", "Strawberry leaf"): ("strawberry", "healthy", E, ""),
    ("plantdoc", "Tomato Early blight leaf"): ("tomato", "early_blight", E, ""),
    ("plantdoc", "Tomato Septoria leaf spot"): ("tomato", "septoria_leaf_spot", E, ""),
    ("plantdoc", "Tomato leaf"): ("tomato", "healthy", E, ""),
    ("plantdoc", "Tomato leaf bacterial spot"): ("tomato", "bacterial_spot", E, ""),
    ("plantdoc", "Tomato leaf late blight"): ("tomato", "late_blight", E, ""),
    ("plantdoc", "Tomato leaf mosaic virus"): ("tomato", "mosaic_virus", E, ""),
    ("plantdoc", "Tomato leaf yellow virus"): ("tomato", "yellow_leaf_curl_virus", A, "'yellow virus'"),
    ("plantdoc", "Tomato mold leaf"): ("tomato", "leaf_mold", E, ""),
    ("plantdoc", "Tomato two spotted spider mites leaf"): ("tomato", "spider_mites", E, "only 2 images"),
    ("plantdoc", "grape leaf"): ("grape", "healthy", E, ""),
    ("plantdoc", "grape leaf black rot"): ("grape", "black_rot", E, ""),

    # ---------------- PlantWild v1 (in-the-wild) ----------------
    ("plantwild", "apple black rot"): ("apple", "black_rot", E, ""),
    ("plantwild", "apple leaf"): ("apple", "healthy", E, ""),
    ("plantwild", "apple mosaic virus"): ("apple", "mosaic_virus", E, ""),
    ("plantwild", "apple rust"): ("apple", "cedar_apple_rust", A, "generic 'rust'"),
    ("plantwild", "apple scab"): ("apple", "scab", E, ""),
    ("plantwild", "banana leaf"): ("banana", "healthy", E, ""),
    ("plantwild", "banana panama disease"): ("banana", "panama_disease", E, ""),
    ("plantwild", "basil downy mildew"): ("basil", "downy_mildew", E, ""),
    ("plantwild", "basil leaf"): ("basil", "healthy", E, ""),
    ("plantwild", "bean halo blight"): ("bean", "halo_blight", E, ""),
    ("plantwild", "bean leaf"): ("bean", "healthy", E, ""),
    ("plantwild", "bean mosaic virus"): ("bean", "mosaic_virus", E, ""),
    ("plantwild", "bean rust"): ("bean", "rust", E, ""),
    ("plantwild", "bell pepper leaf"): ("bell_pepper", "healthy", E, ""),
    ("plantwild", "bell pepper leaf spot"): ("bell_pepper", "bacterial_spot", A, "generic 'leaf spot'"),
    ("plantwild", "blueberry leaf"): ("blueberry", "healthy", E, ""),
    ("plantwild", "blueberry rust"): ("blueberry", "rust", E, ""),
    ("plantwild", "broccoli downy mildew"): ("broccoli", "downy_mildew", E, ""),
    ("plantwild", "broccoli leaf"): ("broccoli", "healthy", E, ""),
    ("plantwild", "cabbage alternaria leaf spot"): ("cabbage", "alternaria_leaf_spot", E, ""),
    ("plantwild", "cabbage leaf"): ("cabbage", "healthy", E, ""),
    ("plantwild", "carrot cavity spot"): ("carrot", "cavity_spot", E, "root disease: likely non-leaf images"),
    ("plantwild", "cauliflower alternaria leaf spot"): ("cauliflower", "alternaria_leaf_spot", E, ""),
    ("plantwild", "cauliflower leaf"): ("cauliflower", "healthy", E, ""),
    ("plantwild", "celery anthracnose"): ("celery", "anthracnose", E, ""),
    ("plantwild", "celery early blight"): ("celery", "early_blight", E, ""),
    ("plantwild", "celery leaf"): ("celery", "healthy", E, ""),
    ("plantwild", "cherry leaf"): ("cherry", "healthy", E, ""),
    ("plantwild", "cherry leaf spot"): ("cherry", "leaf_spot", E, "different disease from PV cherry powdery mildew"),
    ("plantwild", "cherry powdery mildew"): ("cherry", "powdery_mildew", E, ""),
    ("plantwild", "citrus canker"): ("citrus", "canker", E, "may include fruit images"),
    ("plantwild", "citrus greening disease"): ("citrus", "huanglongbing", E, "greening = huanglongbing"),
    ("plantwild", "coffee leaf"): ("coffee", "healthy", E, ""),
    ("plantwild", "coffee leaf rust"): ("coffee", "leaf_rust", E, ""),
    ("plantwild", "corn gray leaf spot"): ("corn", "gray_leaf_spot", E, ""),
    ("plantwild", "corn leaf"): ("corn", "healthy", E, ""),
    ("plantwild", "corn northern leaf blight"): ("corn", "northern_leaf_blight", E, ""),
    ("plantwild", "corn rust"): ("corn", "common_rust", A, "generic 'rust'"),
    ("plantwild", "corn smut"): ("corn", "smut", E, "ear/gall disease: likely non-leaf images"),
    ("plantwild", "cucumber angular leaf spot"): ("cucumber", "angular_leaf_spot", E, ""),
    ("plantwild", "cucumber bacterial wilt"): ("cucumber", "bacterial_wilt", E, ""),
    ("plantwild", "cucumber leaf"): ("cucumber", "healthy", E, ""),
    ("plantwild", "cucumber powdery mildew"): ("cucumber", "powdery_mildew", E, ""),
    ("plantwild", "eggplant cercospora leaf spot"): ("eggplant", "cercospora_leaf_spot", E, ""),
    ("plantwild", "eggplant leaf"): ("eggplant", "healthy", E, ""),
    ("plantwild", "garlic leaf"): ("garlic", "healthy", E, ""),
    ("plantwild", "garlic leaf blight"): ("garlic", "leaf_blight", E, ""),
    ("plantwild", "garlic rust"): ("garlic", "rust", E, ""),
    ("plantwild", "ginger leaf"): ("ginger", "healthy", E, ""),
    ("plantwild", "ginger leaf spot"): ("ginger", "leaf_spot", E, ""),
    ("plantwild", "ginger sheath blight"): ("ginger", "sheath_blight", E, ""),
    ("plantwild", "grape black rot"): ("grape", "black_rot", E, ""),
    ("plantwild", "grape downy mildew"): ("grape", "downy_mildew", E, ""),
    ("plantwild", "grape leaf"): ("grape", "healthy", E, ""),
    ("plantwild", "grape leaf spot"): ("grape", "leaf_spot", AMB,
                                       "could be PV Isariopsis leaf spot (known) or another leaf spot"),
    ("plantwild", "grapevine leafroll disease"): ("grape", "leafroll_disease", E, ""),
    ("plantwild", "lettuce downy mildew"): ("lettuce", "downy_mildew", E, ""),
    ("plantwild", "lettuce leaf"): ("lettuce", "healthy", E, ""),
    ("plantwild", "lettuce mosaic virus"): ("lettuce", "mosaic_virus", E, ""),
    ("plantwild", "maple leaf"): ("maple", "healthy", E, ""),
    ("plantwild", "maple tar spot"): ("maple", "tar_spot", E, ""),
    ("plantwild", "peach leaf"): ("peach", "healthy", E, ""),
    ("plantwild", "peach leaf curl"): ("peach", "leaf_curl", E, ""),
    ("plantwild", "plum leaf"): ("plum", "healthy", E, ""),
    ("plantwild", "plum pocket disease"): ("plum", "pocket_disease", E, "fruit disease: likely non-leaf images"),
    ("plantwild", "potato early blight"): ("potato", "early_blight", E, ""),
    ("plantwild", "potato late blight"): ("potato", "late_blight", E, ""),
    ("plantwild", "potato leaf"): ("potato", "healthy", E, ""),
    ("plantwild", "raspberry leaf"): ("raspberry", "healthy", E, ""),
    ("plantwild", "rice blast"): ("rice", "blast", E, ""),
    ("plantwild", "rice leaf"): ("rice", "healthy", E, ""),
    ("plantwild", "rice sheath blight"): ("rice", "sheath_blight", E, ""),
    ("plantwild", "soybean leaf"): ("soybean", "healthy", E, ""),
    ("plantwild", "squash leaf"): ("squash", "healthy", E, "PV has NO healthy squash class -> unknown"),
    ("plantwild", "squash powdery mildew"): ("squash", "powdery_mildew", E, ""),
    ("plantwild", "strawberry anthracnose"): ("strawberry", "anthracnose", E, ""),
    ("plantwild", "strawberry leaf"): ("strawberry", "healthy", E, ""),
    ("plantwild", "strawberry leaf scorch"): ("strawberry", "leaf_scorch", E, ""),
    ("plantwild", "tobacco leaf"): ("tobacco", "healthy", E, ""),
    ("plantwild", "tobacco mosaic virus"): ("tobacco", "mosaic_virus", E, ""),
    ("plantwild", "tomato bacterial leaf spot"): ("tomato", "bacterial_spot", E, ""),
    ("plantwild", "tomato early blight"): ("tomato", "early_blight", E, ""),
    ("plantwild", "tomato late blight"): ("tomato", "late_blight", E, ""),
    ("plantwild", "tomato leaf"): ("tomato", "healthy", E, ""),
    ("plantwild", "tomato leaf mold"): ("tomato", "leaf_mold", E, ""),
    ("plantwild", "tomato mosaic virus"): ("tomato", "mosaic_virus", E, ""),
    ("plantwild", "tomato septoria leaf spot"): ("tomato", "septoria_leaf_spot", E, ""),
    ("plantwild", "tomato yellow leaf curl virus"): ("tomato", "yellow_leaf_curl_virus", E, ""),
    ("plantwild", "zucchini yellow mosaic virus"): ("squash", "yellow_mosaic_virus", E,
                                                    "zucchini is a summer squash (Cucurbita pepo)"),
}

SOURCE_DATASET = "plantvillage"


def assign_role(dataset, crop, label, match, known_labels, known_crops):
    if match in (AMB, X):
        return "excluded"
    if dataset == SOURCE_DATASET:
        return "source_known"
    if label in known_labels:
        return "field_known"
    if crop in known_crops:
        return "field_unknown_near"
    return "field_unknown_far"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="results/step2/manifest_raw.csv")
    ap.add_argument("--out-dir", default="results/step3")
    args = ap.parse_args()

    project_root = Path.cwd().resolve()
    with open(args.manifest, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["ok"] == "1"]

    # 1) fail loudly on any class we have not mapped explicitly
    seen = {(r["dataset"], r["class_raw"]) for r in rows}
    missing = sorted(seen - MAPPING.keys())
    if missing:
        raise SystemExit("Unmapped raw classes (add them to MAPPING):\n  " + "\n  ".join(map(str, missing)))
    unused = sorted(k for k in MAPPING.keys() - seen if k[0] in {d for d, _ in seen})
    if unused:
        print("WARNING: mapping entries with no images:", unused)

    # 2) the known set K is defined ONLY by the lab source dataset
    known_labels = {f"{c}__{d}" for (ds, _), (c, d, m, _) in MAPPING.items()
                    if ds == SOURCE_DATASET and m not in (AMB, X)}
    known_crops = {lab.split("__")[0] for lab in known_labels}

    out_rows = []
    for r in rows:
        crop, cond, match, note = MAPPING[(r["dataset"], r["class_raw"])]
        label = f"{crop}__{cond}"
        out_rows.append({
            "path": os.path.relpath(r["path"], project_root),   # portable: no /home/... in the file
            "dataset": r["dataset"],
            "split_orig": r["split"],
            "class_raw": r["class_raw"],
            "crop": crop,
            "condition": cond,
            "label": label,
            "match": match,
            "role": assign_role(r["dataset"], crop, label, match, known_labels, known_crops),
            "width": r["width"],
            "height": r["height"],
            "sha1": r["sha1"],
        })

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "manifest_labeled.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)

    with open(out / "taxonomy_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "class_raw", "crop", "condition", "label", "match", "note"])
        for (ds, raw), (c, d, m, note) in sorted(MAPPING.items()):
            w.writerow([ds, raw, c, d, f"{c}__{d}", m, note])

    # 3) report
    role_by_ds = defaultdict(Counter)
    label_by_role = defaultdict(Counter)
    for r in out_rows:
        role_by_ds[r["dataset"]][r["role"]] += 1
        label_by_role[r["role"]][r["label"]] += 1
    field_support = {lab: label_by_role["field_known"].get(lab, 0) for lab in sorted(known_labels)}
    approx_field_known = sum(1 for r in out_rows if r["role"] == "field_known" and r["match"] == A)
    report = {
        "n_images_usable": len(out_rows),
        "known_set_K": {"n_labels": len(known_labels), "n_crops": len(known_crops),
                        "crops": sorted(known_crops)},
        "images_per_dataset_and_role": {d: dict(c) for d, c in role_by_ds.items()},
        "images_per_role": dict(Counter(r["role"] for r in out_rows)),
        "labels_per_role": {role: len(c) for role, c in label_by_role.items()},
        "field_known_images_with_approx_match": approx_field_known,
        "field_support_per_known_label": field_support,
        "known_labels_without_field_images": [lab for lab, n in field_support.items() if n == 0],
        "unknown_near_labels": dict(label_by_role["field_unknown_near"]),
        "unknown_far_labels": dict(label_by_role["field_unknown_far"]),
    }
    (out / "taxonomy_report.json").write_text(json.dumps(report, indent=2))

    print(f"usable images: {len(out_rows)} | K = {len(known_labels)} labels over {len(known_crops)} crops")
    for d, c in role_by_ds.items():
        print(f"{d:>13}: {dict(c)}")
    print("images per role:", report["images_per_role"])
    print("distinct labels per role:", report["labels_per_role"])
    print("field_known images whose match is only 'approx':", approx_field_known)
    print("known labels with NO field test images:", report["known_labels_without_field_images"])
    print(f"Saved -> {out.resolve()}")


if __name__ == "__main__":
    main()