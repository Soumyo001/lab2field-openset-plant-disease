#!/usr/bin/env python3
"""
Step 6a — Build a resized image cache: every image in splits.csv, shorter side <= 256 px.

Why: the evaluation transform is Resize(shorter side -> 256) + CenterCrop(224) for EVERY
dataset (PlantVillage is already 256x256). Field images are large (PlantDoc median 800x667,
max 6000 px), so decoding them in full every epoch wastes CPU. Doing the resize ONCE gives
the same pixels the runtime Resize(256) would produce, at a fraction of the decode cost.

Rules (applied identically to every dataset):
  * EXIF orientation is applied (photos taken in portrait are rotated upright)
  * transparent images (RGBA / LA / P with transparency) are put on a WHITE background;
    CMYK / grayscale are converted to RGB
  * shorter side > 256 -> resized to exactly 256 (bicubic, anti-aliased), aspect kept
  * shorter side <= 256 -> never upscaled (the runtime Resize(256) does that, as before)
  * already RGB JPEG, upright, shorter side <= 256 (all of PlantVillage) -> file COPIED
    byte-for-byte, so no extra JPEG compression
  * everything else saved as JPEG quality 95 with 4:4:4 chroma (no colour subsampling:
    small coloured lesions must not be blurred)

Input:  results/step5/splits.csv
Output: data/cache256/...            (mirrors data/..., all files .jpg)
        results/step6/cache_manifest.csv, results/step6/cache_report.json

Usage (from the project root):
  python scripts/build_cache.py
"""
import argparse
import csv
import json
import shutil
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image, ImageOps

SHORT = 256
QUALITY = 95


def cache_path_for(path, cache_root):
    p = Path(path)
    if p.parts[0] == "data":
        p = Path(*p.parts[1:])
    return Path(cache_root) / p.with_suffix(".jpg")


def to_rgb(im):
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.getchannel("A"))
        return bg
    return im.convert("RGB")


def process(job):
    src, dst, force = job
    with Image.open(src) as im:
        fmt, mode, (w0, h0) = im.format, im.mode, im.size
        orientation = im.getexif().get(0x0112, 1)           # 0x0112 = EXIF Orientation tag
        if fmt == "JPEG" and mode == "RGB" and orientation == 1 and min(w0, h0) <= SHORT:
            action = "copied"
            if force or not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
        else:
            action = "resized" if min(w0, h0) > SHORT else "re-encoded"
            if force or not dst.exists():
                im.draft("RGB", (2 * SHORT, 2 * SHORT))     # JPEG only: decode at >= 512 px, cheap
                im = to_rgb(ImageOps.exif_transpose(im))
                w, h = im.size
                s = SHORT / min(w, h)
                if s < 1:
                    im = im.resize((round(w * s), round(h * s)), Image.BICUBIC)
                dst.parent.mkdir(parents=True, exist_ok=True)
                im.save(dst, "JPEG", quality=QUALITY, subsampling=0)
    with Image.open(dst) as c:                              # read back what was written
        w, h, cmode = *c.size, c.mode
    return {"path": src, "cache_path": str(dst), "format": fmt, "mode": mode,
            "orientation": orientation, "orig_w": w0, "orig_h": h0, "w": w, "h": h,
            "cache_mode": cmode, "bytes": dst.stat().st_size, "action": action}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="results/step5/splits.csv")
    ap.add_argument("--cache-root", default="data/cache256")
    ap.add_argument("--out-dir", default="results/step6")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--force", action="store_true", help="rebuild files that already exist")
    args = ap.parse_args()

    with open(args.splits, newline="") as f:
        rows = list(csv.DictReader(f))
    dataset_of = {r["path"]: r["dataset"] for r in rows}
    jobs = [(r["path"], cache_path_for(r["path"], args.cache_root), args.force) for r in rows]
    if len({str(d) for _, d, _ in jobs}) != len(jobs):
        raise SystemExit("two source files map to the same cache file (e.g. x.png and x.jpg)")

    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for k, res in enumerate(ex.map(process, jobs, chunksize=64), 1):
            results.append(res)
            if k % 5000 == 0:
                print(f"{k}/{len(jobs)}  {k / (time.time() - t0):.0f} img/s", flush=True)
    elapsed = time.time() - t0

    # --- verification: fail loudly ---
    bad = [r for r in results
           if r["cache_mode"] != "RGB" or min(r["w"], r["h"]) != min(SHORT, r["orig_w"], r["orig_h"])]
    if bad:
        raise SystemExit(f"{len(bad)} cached files have the wrong size or mode, e.g. {bad[0]}")
    swapped = sum((r["w"] > r["h"]) != (r["orig_w"] > r["orig_h"]) for r in results)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "cache_manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)

    by = lambda key: {d: dict(Counter(r[key] for r in results if dataset_of[r["path"]] == d))
                      for d in sorted(set(dataset_of.values()))}
    mb = defaultdict(float)
    for r in results:
        mb[dataset_of[r["path"]]] += r["bytes"] / 2**20
    report = {
        "n_images": len(results),
        "elapsed_s": round(elapsed, 1),
        "img_per_s": round(len(results) / elapsed, 1),
        "action_per_dataset": by("action"),
        "orig_mode_per_dataset": by("mode"),
        "exif_orientation_per_dataset": by("orientation"),
        "orientation_swapped_by_exif": swapped,
        "short_side_below_256_per_dataset": {
            d: sum(min(r["orig_w"], r["orig_h"]) < SHORT for r in results if dataset_of[r["path"]] == d)
            for d in sorted(set(dataset_of.values()))},
        "cache_mb_per_dataset": {d: round(v, 1) for d, v in sorted(mb.items())},
    }
    (out / "cache_report.json").write_text(json.dumps(report, indent=2))
    for k, v in report.items():
        print(f"{k}: {v}")
    print("verification: all cached files RGB, shorter side = min(256, original)")
    print(f"Saved -> {out.resolve()}")


if __name__ == "__main__":
    main()