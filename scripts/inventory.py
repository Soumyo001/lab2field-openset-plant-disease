#!/usr/bin/env python3
"""
Step 2 — Dataset inventory (no modification of the raw data).

For every dataset root we:
  * print the folder tree (depth-limited) so we SEE the real structure
  * open + fully decode every image (catches truncated / corrupt files)
  * record width, height, mode, format, file size and SHA-1 of the bytes
  * infer `split` (train/test/val if such a folder is on the path) and
    `class_raw` (the image's parent folder name)

Outputs (in --out-dir):
  manifest_raw.csv     one row per file  -> input to Step 3 (taxonomy) and Step 4 (leakage audit)
  inventory_summary.json  per-dataset / per-split / per-class counts + size stats
  corrupt_files.txt    files that failed to decode

Usage:
  python scripts/inventory.py \
      --dataset plantvillage=data/raw/PlantVillage-Dataset/raw/color \
      --dataset plantdoc=data/raw/PlantDoc-Dataset \
      --dataset plantwild=data/raw/PlantWild \
      --workers 6
"""
import argparse
import csv
import hashlib
import json
import statistics
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".jfif"}
SPLIT_NAMES = {"train": "train", "training": "train", "test": "test", "testing": "test",
               "val": "val", "valid": "val", "validation": "val"}


def print_tree(root: Path, max_depth: int = 3, max_children: int = 8):
    """Print directories up to max_depth with the number of image files directly inside."""
    def walk(d: Path, depth: int):
        subdirs = sorted(p for p in d.iterdir() if p.is_dir())
        n_img = sum(1 for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXT)
        print(f"{'    ' * depth}{d.name}/  ({len(subdirs)} dirs, {n_img} images)")
        if depth + 1 > max_depth:
            return
        for s in subdirs[:max_children]:
            walk(s, depth + 1)
        if len(subdirs) > max_children:
            print(f"{'    ' * (depth + 1)}... {len(subdirs) - max_children} more dirs")
    walk(root, 0)


def infer_split(rel_parts):
    for part in rel_parts[:-1]:          # directories only, not the filename
        s = SPLIT_NAMES.get(part.lower())
        if s:
            return s
    return "none"


def inspect(args):
    """Worker: fully decode one image and return its metadata (runs in a separate process)."""
    dataset, root, path = args
    p = Path(path)
    rel = p.relative_to(root)
    row = {"dataset": dataset, "path": str(p), "rel_path": str(rel),
           "split": infer_split(rel.parts), "class_raw": p.parent.name,
           "ext": p.suffix.lower(), "bytes": p.stat().st_size}
    try:
        data = p.read_bytes()
        row["sha1"] = hashlib.sha1(data).hexdigest()
        with Image.open(p) as im:
            row["format"], row["mode"] = im.format, im.mode
            row["width"], row["height"] = im.size
            im.load()                     # full decode: verify() alone misses truncated JPEGs
        row["ok"] = 1
        row["error"] = ""
    except Exception as e:               # noqa: BLE001 -- we want to log ANY failure
        row.update({"ok": 0, "error": f"{type(e).__name__}: {e}"})
        row.setdefault("sha1", "")
        for k in ("format", "mode", "width", "height"):
            row.setdefault(k, "")
    return row


def summarize(rows):
    summary = {}
    by_ds = defaultdict(list)
    for r in rows:
        by_ds[r["dataset"]].append(r)
    for ds, rs in by_ds.items():
        ok = [r for r in rs if r["ok"] == 1]
        widths = [r["width"] for r in ok]
        heights = [r["height"] for r in ok]
        per_split_class = defaultdict(Counter)
        for r in ok:
            per_split_class[r["split"]][r["class_raw"]] += 1
        sha_counts = Counter(r["sha1"] for r in ok)
        summary[ds] = {
            "files": len(rs),
            "decoded_ok": len(ok),
            "corrupt": len(rs) - len(ok),
            "n_classes": len({r["class_raw"] for r in ok}),
            "splits": {s: sum(c.values()) for s, c in per_split_class.items()},
            "width": {"min": min(widths), "median": statistics.median(widths), "max": max(widths)} if ok else {},
            "height": {"min": min(heights), "median": statistics.median(heights), "max": max(heights)} if ok else {},
            "modes": dict(Counter(r["mode"] for r in ok)),
            "formats": dict(Counter(r["format"] for r in ok)),
            "exact_duplicate_files": sum(c - 1 for c in sha_counts.values() if c > 1),
            "per_split_class_counts": {s: dict(sorted(c.items())) for s, c in per_split_class.items()},
        }
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", action="append", required=True,
                    help="name=path, repeat for each dataset")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out-dir", default="results/step2")
    ap.add_argument("--tree-depth", type=int, default=3)
    args = ap.parse_args()

    jobs = []
    for spec in args.dataset:
        name, path = spec.split("=", 1)
        root = Path(path).expanduser().resolve()
        if not root.is_dir():
            raise SystemExit(f"[{name}] not a directory: {root}")
        print(f"\n===== {name}: {root}")
        print_tree(root, args.tree_depth)
        files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXT]
        print(f"[{name}] image files found: {len(files)}")
        jobs += [(name, str(root), str(f)) for f in files]

    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows = list(ex.map(inspect, jobs, chunksize=64))
    dt = time.perf_counter() - t0
    print(f"\nDecoded {len(rows)} files in {dt:.1f}s -> {len(rows) / dt:.0f} img/s "
          f"with {args.workers} workers (raw files, full-size decode)")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fields = ["dataset", "split", "class_raw", "rel_path", "path", "ext", "format", "mode",
              "width", "height", "bytes", "sha1", "ok", "error"]
    with open(out / "manifest_raw.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    bad = [r for r in rows if r["ok"] == 0]
    (out / "corrupt_files.txt").write_text("\n".join(f"{r['path']}\t{r['error']}" for r in bad))

    summary = summarize(rows)
    summary["_decode_throughput_img_per_s"] = round(len(rows) / dt, 1)
    (out / "inventory_summary.json").write_text(json.dumps(summary, indent=2))

    print("\n===== SUMMARY (per dataset)")
    for ds, s in summary.items():
        if ds.startswith("_"):
            continue
        print(f"{ds:>14}: files={s['files']} ok={s['decoded_ok']} corrupt={s['corrupt']} "
              f"classes={s['n_classes']} splits={s['splits']} "
              f"exact_dups={s['exact_duplicate_files']} "
              f"median WxH={s['width'].get('median')}x{s['height'].get('median')} modes={s['modes']}")
    print(f"\nSaved -> {out.resolve()}")


if __name__ == "__main__":
    main()