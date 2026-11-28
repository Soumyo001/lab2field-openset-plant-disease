#!/usr/bin/env python3
"""
Step 6a (part 2) — Measure data-loading speed: original files vs the 256-px cache.

The GPU can only train as fast as the CPU delivers images. Step 1 measured what the GPU
needs (train / infer img/s per backbone); this measures what the CPU can supply.
Only decoding + augmentation is timed (no GPU), with the same DataLoader settings training
will use.

Each configuration is run twice; the SECOND pass is reported, because from epoch 2 onward
the files are in the operating system's file cache (steady state of training).

Usage (from the project root):
  python scripts/bench_loader.py
"""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
TRANSFORMS = {
    "train": T.Compose([T.RandomResizedCrop(224), T.RandomHorizontalFlip(),
                        T.ToTensor(), T.Normalize(MEAN, STD)]),
    "eval": T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), T.Normalize(MEAN, STD)]),
}


class Files(Dataset):
    def __init__(self, paths, tf):
        self.paths, self.tf = paths, tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            im.draft("RGB", (512, 512))          # same cheap JPEG trick for raw files (fair comparison)
            im = ImageOps.exif_transpose(im).convert("RGB")
        return self.tf(im)


def measure(paths, tf, workers, batch):
    loader = DataLoader(Files(paths, tf), batch_size=batch, num_workers=workers, shuffle=False)
    it = iter(loader)
    next(it)                                     # exclude worker start-up
    t0, n = time.time(), 0
    for x in it:
        n += len(x)
    return n / (time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="results/step5/splits.csv")
    ap.add_argument("--cache-manifest", default="results/step6/cache_manifest.csv")
    ap.add_argument("--out", default="results/step6/loader_bench.json")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()
    torch.set_num_threads(1)

    with open(args.cache_manifest, newline="") as f:
        cache_of = {r["path"]: r["cache_path"] for r in csv.DictReader(f)}
    with open(args.splits, newline="") as f:
        rows = list(csv.DictReader(f))
    rng = random.Random(0)
    pv = rng.sample([r["path"] for r in rows if r["dataset"] == "plantvillage"], args.n)
    field = rng.sample([r["path"] for r in rows if r["dataset"] != "plantvillage"], args.n)

    configs = [("plantvillage", "train", pv), ("plantvillage", "eval", pv), ("field", "eval", field)]
    results = []
    for subset, tf_name, paths in configs:
        for source in ("original", "cache"):
            p = paths if source == "original" else [cache_of[x] for x in paths]
            measure(p, TRANSFORMS[tf_name], args.workers, args.batch)        # pass 1: warm file cache
            rate = measure(p, TRANSFORMS[tf_name], args.workers, args.batch)  # pass 2: reported
            results.append({"subset": subset, "transform": tf_name, "source": source,
                            "img_per_s": round(rate, 1)})
            print(f"{subset:13s} {tf_name:5s} {source:8s} {rate:8.1f} img/s", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"workers": args.workers, "batch": args.batch,
                                          "n_per_config": args.n, "results": results}, indent=2))
    print(f"Saved -> {Path(args.out).resolve()}")


if __name__ == "__main__":
    main()