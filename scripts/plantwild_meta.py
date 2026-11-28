#!/usr/bin/env python3
"""
Step 4a — Attach PlantWild's own metadata to our manifest.

Adds three columns to every row of results/step3/manifest_labeled.csv:
  split_orig     PlantWild rows: train / val / test from trainval.txt
                 (format "<class>/<file>=<class_id>=<mode>", mode 0=test, 1=train, 2=val)
                 other datasets keep their value from Step 2
  source_url     PlantWild rows: the web PAGE the image was downloaded from (url_record.json)
  source_domain  host part of source_url, e.g. www.reddit.com

Why: images taken from the same web page are not independent samples
(same photographer, same plant, same watermark). Step 4c will keep them
on the same side of a split.

Output: results/step4/manifest_meta.csv

Usage (from the project root):
  python scripts/plantwild_meta.py
"""
import argparse
import csv
import json
from pathlib import Path
from urllib.parse import urlparse

MODE = {"0": "test", "1": "train", "2": "val"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="results/step3/manifest_labeled.csv")
    ap.add_argument("--plantwild-dir", default="data/raw/PlantWild/plantwild")
    ap.add_argument("--out", default="results/step4/manifest_meta.csv")
    args = ap.parse_args()

    pw = Path(args.plantwild_dir)

    # "<class>/<file>" -> split
    split_of = {}
    for line in (pw / "trainval.txt").read_text().splitlines():
        if not line.strip():
            continue
        rel, _cls_id, mode = line.rsplit("=", 2)   # rsplit: file names could contain '='
        split_of[rel] = MODE[mode]

    # url_record keys look like "plantwild/images/<class>/<file>"
    urls = json.loads((pw / "url_record.json").read_text())
    url_of = {k.split("plantwild/images/", 1)[1]: v for k, v in urls.items()}

    with open(args.manifest, newline="") as f:
        rows = list(csv.DictReader(f))

    missing_split = missing_url = 0
    for r in rows:
        r["source_url"] = r["source_domain"] = ""
        if r["dataset"] != "plantwild":
            continue
        rel = "/".join(Path(r["path"]).parts[-2:])     # "<class>/<file>"
        if rel in split_of:
            r["split_orig"] = split_of[rel]
        else:
            missing_split += 1
        if rel in url_of:
            r["source_url"] = url_of[rel]
            r["source_domain"] = urlparse(url_of[rel]).netloc.lower()
        else:
            missing_url += 1

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    n_pw = sum(r["dataset"] == "plantwild" for r in rows)
    print(f"plantwild rows: {n_pw} | without split: {missing_split} | without url: {missing_url}")
    print(f"Saved -> {out.resolve()}")


if __name__ == "__main__":
    main()