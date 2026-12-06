#!/usr/bin/env python3
"""
Step 10a — Scale / framing diagnostic: does the model see the field image at the wrong scale?

PlantVillage leaves fill the frame; field photos often show a small leaf among many. Here we test
the SAME trained model (no training) on 27 views of every image, cut from the ORIGINAL file
(not the 256-px cache, so zoomed views are not upsampled garbage):
  3 scales: crop side = 1.0 / 0.7 / 0.5 x the image's shorter side
  3 x 3 positions per scale (evenly spaced; identical views on small ranges are harmless)
each resized to 224 x 224 (bicubic).

Sanity check first: the standard eval view (cache -> Resize 256 -> CenterCrop 224) must reproduce
the run's saved logits (argmax agreement ~100%, accuracy equal).

Reported per aggregation (label-free unless marked):
  standard         the normal pipeline (baseline)
  center_s1.0      single view: centred square of the full shorter side
  mean_s{1.0,0.7,0.5} mean logits over the 9 views of one scale
  mean_all         mean logits over all 27 views   <- PRE-REGISTERED primary candidate
  maxconf          prediction of the single most confident view (highest MaxLogit)
  oracle_any       share of knowns where AT LEAST ONE view is correct (uses labels: an
                   upper bound for "a good framing exists", never a method)
Writes results/step10/views_<run>_<split>.npz (all 27 view logits, float16) and, per aggregation,
results/step10/agg/<run>__<agg>/ (config.json + outputs_<split>.npz) so scripts/compare_pair.py can
compare it with the baseline.

Usage (from the project root):
  python scripts/multiview_eval.py --run vit_base_patch14_dinov2_frozen_s0
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from scipy.special import logsumexp
from scipy.stats import rankdata
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import eval_transform, load_rows  # noqa: E402
from src.engine import build_model  # noqa: E402

SCALES = (1.0, 0.7, 0.5)
GRID = 3
SIZE = 224


def load_original(path, min_short):
    """Original file -> RGB, same rules as the cache (EXIF orientation, alpha -> white).
    JPEG draft mode decodes big files at a reduced size, but never below min_short px."""
    im = Image.open(path)
    w, h = im.size
    s = min(w, h)
    if im.format == "JPEG" and s > min_short:
        im.draft("RGB", (math.ceil(w * min_short / s), math.ceil(h * min_short / s)))
    im = ImageOps.exif_transpose(im)
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    return im.convert("RGB")


def view_boxes(w, h):
    """27 (left, top, right, bottom) boxes: scale-major, then row, then column."""
    s = min(w, h)
    boxes, meta = [], []
    for sc in SCALES:
        c = max(1, round(sc * s))
        for r in range(GRID):
            for q in range(GRID):
                x = round((w - c) * q / (GRID - 1))
                y = round((h - c) * r / (GRID - 1))
                boxes.append((x, y, x + c, y + c))
                meta.append((sc, r, q))
    return boxes, meta


class Views(Dataset):
    def __init__(self, rows, mean, std):
        self.rows = rows
        self.norm = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
        self.std_tf = eval_transform(mean, std)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        im = load_original(r["path"], min_short=math.ceil(SIZE / min(SCALES)))
        boxes, _ = view_boxes(*im.size)
        views = torch.stack([self.norm(im.crop(b).resize((SIZE, SIZE), Image.BICUBIC)) for b in boxes])
        with Image.open(r["file"]) as c:
            std = self.std_tf(c.convert("RGB"))
        return views, std, i


def auroc(known, unknown):
    rk = rankdata(np.concatenate([known, unknown]))
    nk, nu = len(known), len(unknown)
    return (rk[:nk].sum() - nk * (nk + 1) / 2) / (nk * nu)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="field_dev", choices=["field_dev", "pv_val"])
    ap.add_argument("--splits", default="results/step5/splits.csv")
    ap.add_argument("--cache-manifest", default="results/step6/cache_manifest.csv")
    ap.add_argument("--batch", type=int, default=4, help="images per batch (x 27 views)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="only for testing")
    args = ap.parse_args()

    run_dir = Path("results/step6/runs") / args.run
    cfg = json.loads((run_dir / "config.json").read_text())
    classes = cfg["classes"]
    class_to_idx = {c: i for i, c in enumerate(classes)}
    rows = load_rows(args.splits, args.cache_manifest, {args.split})
    if args.limit:
        rows = rows[: args.limit]
    missing = [r["path"] for r in rows if not Path(r["path"]).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} original files not found (run from the project root?), e.g. {missing[:3]}")
    y = np.array([class_to_idx.get(r["label"], -1) for r in rows])
    role = np.array([r["role"] for r in rows])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    model = build_model(cfg["model"], len(classes), pretrained=False)
    model.load_state_dict(torch.load(Path("checkpoints") / args.run / "best.pt", map_location="cpu"))
    model = model.to(device).to(memory_format=torch.channels_last).eval()

    loader = DataLoader(Views(rows, cfg["mean"], cfg["std"]), batch_size=args.batch,
                        num_workers=args.workers, pin_memory=amp)
    nv = len(SCALES) * GRID * GRID
    V = np.zeros((len(rows), nv, len(classes)), np.float32)
    S = np.zeros((len(rows), len(classes)), np.float32)
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
        for b, (views, std, idx) in enumerate(loader):
            x = torch.cat([views.flatten(0, 1), std]).to(device, non_blocking=True)
            out = model(x.to(memory_format=torch.channels_last)).float().cpu().numpy()
            n = len(idx)
            V[idx.numpy()] = out[: n * nv].reshape(n, nv, -1)
            S[idx.numpy()] = out[n * nv:]
            if b % 100 == 0:
                print(f"  {min((b + 1) * args.batch, len(rows))}/{len(rows)} images", flush=True)

    # ---- sanity: standard view must reproduce the run's saved outputs ----
    saved = np.load(run_dir / f"outputs_{args.split}.npz")
    pos = {p: i for i, p in enumerate(saved["path"].astype(str))}
    order = np.array([pos[r["path"]] for r in rows])
    ref = saved["logits"][order].astype(np.float32)
    agree = (ref.argmax(1) == S.argmax(1)).mean()
    print(f"\nsanity: standard view vs saved logits: argmax agreement {agree:.4f}, "
          f"max |diff| {np.abs(ref - S).max():.3f}")
    if agree < 0.99:
        raise SystemExit("standard view does not reproduce the saved outputs: stop and check")

    _, meta = view_boxes(1000, 1000)
    sc_of = np.array([m[0] for m in meta])
    aggs = {"standard": S, "center_s1.0": V[:, [i for i, m in enumerate(meta) if m == (1.0, 1, 1)][0]]}
    for sc in SCALES:
        aggs[f"mean_s{sc}"] = V[:, sc_of == sc].mean(1)
    aggs["mean_all"] = V.mean(1)
    best_view = V.max(2).argmax(1)
    aggs["maxconf"] = V[np.arange(len(rows)), best_view]

    k = y >= 0
    kind = np.where(k, "known", np.where(np.char.find(role.astype(str), "near") >= 0, "near", "far"))
    print(f"\n{args.run} on {args.split}: known {k.sum()}, near {(kind == 'near').sum()}, far {(kind == 'far').sum()}")
    print(f"{'aggregation':14s} {'acc':>7s} {'crop':>7s} | AUROC MaxLogit near   far")
    crop_of = np.array([c.split("__")[0] for c in classes])
    report = {}
    for name, L in aggs.items():
        pred = L.argmax(1)
        acc = (pred[k] == y[k]).mean()
        crop = (crop_of[pred[k]] == crop_of[y[k]]).mean()
        score = V.max(2).max(1) if name == "maxconf" else L.max(1)
        line = {"acc": acc, "crop_acc": crop}
        txt = f"{name:14s} {acc:7.4f} {crop:7.4f} |"
        for u in ("near", "far"):
            if (kind == u).any():
                line[f"auroc_{u}"] = auroc(score[k], score[kind == u])
                txt += f"            {line[f'auroc_{u}']:.3f}"
        print(txt)
        report[name] = line
    hit = (V.argmax(2) == y[:, None])[k]
    print(f"{'oracle_any':14s} {hit.any(1).mean():7.4f}            (labels used: upper bound only)")
    for sc in SCALES:
        print(f"  oracle within scale {sc}: {hit[:, sc_of == sc].any(1).mean():.4f}")
    report["oracle_any"] = float(hit.any(1).mean())
    print("\nshare of knowns whose most confident view is at scale 1.0 / 0.7 / 0.5: "
          + " / ".join(f"{(sc_of[best_view[k]] == sc).mean():.3f}" for sc in SCALES))

    out = Path("results/step10")
    out.mkdir(parents=True, exist_ok=True)
    paths = np.array([r["path"] for r in rows])
    np.savez_compressed(out / f"views_{args.run}_{args.split}.npz", path=paths, y=y,
                        view_logits=V.astype(np.float16), std_logits=S, view_meta=np.array(meta))
    for name, L in aggs.items():
        d = out / "agg" / f"{args.run}__{name}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_text(json.dumps({"classes": classes, "source_run": args.run, "aggregation": name}))
        np.savez_compressed(d / f"outputs_{args.split}.npz", path=paths, logits=L, y=y)
    (out / f"multiview_{args.run}_{args.split}.json").write_text(json.dumps(report, indent=2, default=float))
    print(f"\nSaved -> {out.resolve()}")


if __name__ == "__main__":
    main()