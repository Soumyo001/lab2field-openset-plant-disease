#!/usr/bin/env python3
"""
Step 12a (1/2) — Image + text embeddings from a frozen vision-language model (OpenCLIP), no training.

Why: Steps 9-11 showed that PlantVillage supervision cannot make the features better for the field
(background, framing and feature adaptation all failed). A different SOURCE of knowledge is needed:
models trained on web-scale image-text pairs (CLIP) or on the tree of life (BioCLIP 2) have seen
plants photographed in the wild and know disease NAMES through text, so they can classify without
ever seeing PlantVillage (zero-shot) or serve as frozen backbones for a PlantVillage linear probe.

What it writes (results/step12/emb/<tag>/):
  emb_<split>.npz  path, y (class index or −1), emb (float16, the model's image embedding, NOT normalised)
  text.npz         classes, prompts per class, text (38 x d, L2-normalised mean of the prompt embeddings),
                   logit_scale
  meta.json        model name, pretrained tag, preprocessing, prompt templates
Images: the 256-px cache, the model's OWN eval preprocessing (resize + centre crop to its input size).
field_test is refused unless --final (protocol: touched once, at the very end).

Class names come only from the class slugs (tomato__late_blight -> crop "tomato", disease
"late blight"); no wording is tuned on any field data.

Usage (from the project root):
  python scripts/embed.py --tag bioclip2 --model-name hf-hub:imageomics/bioclip-2
  python scripts/embed.py --tag clip_l14_laion2b --model-name ViT-L-14 --pretrained laion2b_s32b_b82k
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import open_clip
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import known_classes, load_rows  # noqa: E402

DISEASE_TEMPLATES = ("a photo of a {crop} leaf with {disease}.",
                     "a close-up photo of a {crop} leaf affected by {disease}.",
                     "a photo of {disease} on a {crop} plant.")
HEALTHY_TEMPLATES = ("a photo of a healthy {crop} leaf.",
                     "a close-up photo of a healthy {crop} leaf.",
                     "a photo of a healthy {crop} plant.")


def prompts_for(cls):
    crop, disease = (s.replace("_", " ") for s in cls.split("__"))
    if disease == "healthy":
        return [t.format(crop=crop) for t in HEALTHY_TEMPLATES]
    return [t.format(crop=crop, disease=disease) for t in DISEASE_TEMPLATES]


class Files(Dataset):
    def __init__(self, rows, preprocess):
        self.rows, self.pre = rows, preprocess

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        with Image.open(self.rows[i]["file"]) as im:
            return self.pre(im.convert("RGB")), i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="output folder name, e.g. bioclip2")
    ap.add_argument("--model-name", required=True, help="OpenCLIP model name or hf-hub:<repo>")
    ap.add_argument("--pretrained", default="", help="OpenCLIP pretrained tag (empty for hf-hub models)")
    ap.add_argument("--splits-to-embed", nargs="+", default=["pv_train", "pv_val", "pv_test", "field_dev"])
    ap.add_argument("--final", action="store_true", help="allow field_test (final evaluation only)")
    ap.add_argument("--splits", default="results/step5/splits.csv")
    ap.add_argument("--cache-manifest", default="results/step6/cache_manifest.csv")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="only for testing")
    args = ap.parse_args()
    if "field_test" in args.splits_to_embed and not args.final:
        raise SystemExit("field_test is only touched at the final evaluation (use --final)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    model, _, preprocess = open_clip.create_model_and_transforms(args.model_name, pretrained=args.pretrained or None)
    tokenizer = open_clip.get_tokenizer(args.model_name)
    model = model.to(device).eval()

    classes = known_classes(args.splits)
    if len(classes) != 38:
        raise SystemExit(f"expected 38 known classes, found {len(classes)}")
    class_to_idx = {c: i for i, c in enumerate(classes)}
    out = Path("results/step12/emb") / args.tag
    out.mkdir(parents=True, exist_ok=True)

    # ---- text: one embedding per class = normalised mean of its prompt embeddings ----
    prompts = {c: prompts_for(c) for c in classes}
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
        T = []
        for c in classes:
            t = model.encode_text(tokenizer(prompts[c]).to(device)).float()
            t = t / t.norm(dim=-1, keepdim=True)
            t = t.mean(0)
            T.append(t / t.norm())
        T = torch.stack(T).cpu().numpy()
    scale = float(model.logit_scale.detach().exp()) if hasattr(model, "logit_scale") else 100.0
    np.savez(out / "text.npz", classes=np.array(classes), text=T, logit_scale=scale,
             prompts=np.array([" | ".join(prompts[c]) for c in classes]))
    print(f"text: {T.shape[0]} classes x {T.shape[1]} dims, logit scale {scale:.1f}; "
          f"e.g. {prompts[classes[0]][0]!r}", flush=True)

    # ---- images ----
    for split in args.splits_to_embed:
        rows = load_rows(args.splits, args.cache_manifest, {split})
        if args.limit:
            rows = rows[: args.limit]
        loader = DataLoader(Files(rows, preprocess), batch_size=args.batch, num_workers=args.workers,
                            pin_memory=amp)
        E = None
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            for x, idx in loader:
                e = model.encode_image(x.to(device, non_blocking=True)).float().cpu().numpy()
                if E is None:
                    E = np.zeros((len(rows), e.shape[1]), np.float32)
                E[idx.numpy()] = e
        y = np.array([class_to_idx.get(r["label"], -1) for r in rows])
        np.savez_compressed(out / f"emb_{split}.npz", path=np.array([r["path"] for r in rows]),
                            y=y, emb=E.astype(np.float16))
        En = E / np.linalg.norm(E, axis=1, keepdims=True)
        k = y >= 0
        zs = (En[k] @ T.T).argmax(1) == y[k]
        print(f"{split:10s} n={len(rows):6d}  dim {E.shape[1]}  zero-shot acc (knowns) {zs.mean():.4f}", flush=True)

    (out / "meta.json").write_text(json.dumps({
        "model_name": args.model_name, "pretrained": args.pretrained, "preprocess": str(preprocess),
        "disease_templates": DISEASE_TEMPLATES, "healthy_templates": HEALTHY_TEMPLATES}, indent=2))
    print(f"Saved -> {out.resolve()}")


if __name__ == "__main__":
    main()