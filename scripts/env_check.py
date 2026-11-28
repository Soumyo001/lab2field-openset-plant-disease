#!/usr/bin/env python3
"""
Step 1 — Environment check + hardware benchmark.

Goal: replace guesses with measurements. For each candidate backbone we
measure, on YOUR GPU:
  * training throughput (images/sec) with mixed precision
  * peak VRAM during training
  * inference throughput (for frozen-feature experiments later)
  * estimated minutes per epoch on PlantVillage (54,303 images)

Results are printed and saved to results/step1_env.json so later steps
can pick batch sizes / backbones from data, not from assumptions.

Usage:
  python scripts/env_check.py                      # full GPU benchmark
  python scripts/env_check.py --device cpu --smoke # quick CPU sanity run
"""
import argparse
import json
import platform
import time
from pathlib import Path

import psutil
import timm
import torch
import torch.nn.functional as F

PLANTVILLAGE_IMAGES = 54_303   # used only to convert img/s -> min/epoch
NUM_CLASSES = 38               # PlantVillage class count (cost is ~independent of this)

# (timm model name, extra kwargs). pretrained=False: compute cost is identical
# to the pretrained version, and we avoid downloading weights in this step.
CANDIDATES = [
    ("resnet50", {}),
    ("convnext_tiny", {}),
    ("vit_small_patch16_224", {}),
    ("vit_base_patch16_224", {}),
    ("vit_small_patch14_dinov2", {"img_size": 224}),
    ("vit_base_patch14_dinov2", {"img_size": 224}),
]


def system_info(device):
    vm = psutil.virtual_memory()
    info = {
        "python": platform.python_version(),
        "os": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "ram_total_gb": round(vm.total / 1e9, 2),
        "ram_available_gb": round(vm.available / 1e9, 2),
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "timm": timm.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if device == "cuda" and torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update({
            "gpu": p.name,
            "gpu_vram_gb": round(p.total_memory / 1e9, 2),
            "compute_capability": f"{p.major}.{p.minor}",
            "compiled_arch_list": torch.cuda.get_arch_list(),
            "bf16_supported": torch.cuda.is_bf16_supported(),
            "cudnn": torch.backends.cudnn.version(),
        })
    return info


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def bench_one(name, kwargs, bs, steps, warmup, device, amp_dtype, img_size):
    """Return dict with train/infer throughput and peak VRAM for one (model, batch)."""
    if "vit" in name:  # ViTs have a fixed patch grid -> must be told the input size
        kwargs = {**kwargs, "img_size": img_size}
    model = timm.create_model(name, pretrained=False, num_classes=NUM_CLASSES, **kwargs)
    model = model.to(device).to(memory_format=torch.channels_last)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

    x = torch.randn(bs, 3, img_size, img_size, device=device).to(memory_format=torch.channels_last)
    y = torch.randint(0, NUM_CLASSES, (bs,), device=device)

    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    # ---- training: forward + backward + optimizer step ----
    model.train()
    for i in range(warmup + steps):
        if i == warmup:
            sync(device)
            t0 = time.perf_counter()
        with torch.autocast(device_type=device, dtype=amp_dtype):
            loss = F.cross_entropy(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    sync(device)
    train_ips = bs * steps / (time.perf_counter() - t0)
    peak_train_gb = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else None

    # ---- inference only (frozen feature extraction later) ----
    model.eval()
    with torch.inference_mode():
        for i in range(warmup + steps):
            if i == warmup:
                sync(device)
                t0 = time.perf_counter()
            with torch.autocast(device_type=device, dtype=amp_dtype):
                model(x)
        sync(device)
    infer_ips = bs * steps / (time.perf_counter() - t0)

    del model, opt, x, y
    if device == "cuda":
        torch.cuda.empty_cache()

    return {
        "model": name,
        "params_M": round(n_params, 1),
        "batch": bs,
        "train_img_per_s": round(train_ips, 1),
        "infer_img_per_s": round(infer_ips, 1),
        "peak_train_vram_gb": None if peak_train_gb is None else round(peak_train_gb, 2),
        "est_train_min_per_PV_epoch": round(PLANTVILLAGE_IMAGES / train_ips / 60, 1),
        "status": "ok",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--batches", default="32,64", help="comma-separated batch sizes")
    ap.add_argument("--steps", type=int, default=20, help="timed steps per config")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--smoke", action="store_true", help="tiny CPU run to test the script")
    ap.add_argument("--out", default="results/step1_env.json")
    args = ap.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA not available to PyTorch. Fix driver/wheel first (see the notes in chat).")

    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = True  # pick fastest conv kernels for fixed input size

    candidates, batches = CANDIDATES, [int(b) for b in args.batches.split(",")]
    if args.smoke:
        candidates, batches = [("resnet18", {}), ("vit_tiny_patch16_224", {})], [2]
        args.steps, args.warmup, args.img_size = 2, 1, 64

    # Ampere (RTX 30xx) supports bf16: same exponent range as fp32 -> no GradScaler needed.
    if args.device == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        amp_dtype = torch.bfloat16

    info = system_info(args.device)
    print("=" * 70)
    for k, v in info.items():
        print(f"{k:>24}: {v}")
    print("=" * 70)
    print(f"AMP dtype: {amp_dtype}, image size: {args.img_size}")

    results = []
    for name, kw in candidates:
        for bs in batches:
            try:
                r = bench_one(name, kw, bs, args.steps, args.warmup, args.device, amp_dtype, args.img_size)
            except torch.OutOfMemoryError:
                r = {"model": name, "batch": bs, "status": "OOM"}
                torch.cuda.empty_cache()
            results.append(r)
            print(r)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"system": info, "amp_dtype": str(amp_dtype),
                               "img_size": args.img_size, "results": results}, indent=2))
    print(f"\nSaved -> {out.resolve()}")


if __name__ == "__main__":
    main()