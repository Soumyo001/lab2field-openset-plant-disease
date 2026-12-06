#!/usr/bin/env python3
"""
Step 6b — Train a closed-set classifier on PlantVillage only (pv_train), select the epoch
on pv_val only, then save the outputs every later step needs.

What it does
  1) fine-tunes an ImageNet-pretrained timm backbone on the 38 PlantVillage classes
     (AdamW, linear warm-up + cosine decay, bf16 autocast, plain cross-entropy:
      no label smoothing / mixup, because those change the confidence scores that
      post-hoc unknown detection relies on, and baselines must be plain)
  2) after every epoch: accuracy and NLL (cross-entropy) on pv_val
     -> keeps the epoch with the LOWEST pv_val NLL (PlantVillage accuracy saturates near
        100%, so it cannot rank epochs; NLL still can)
  3) with the best weights: saves logits + penultimate features for pv_val, pv_test,
     field_dev. field_test is NOT touched (protocol: only at the final evaluation).

Outputs
  results/step6/runs/<run>/config.json, history.json, outputs_<split>.npz
  checkpoints/<run>/best.pt

Usage (from the project root):
  python scripts/train.py --model resnet50 --smoke        # 1-minute pipeline check
  python scripts/train.py --model resnet50                # full run
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # project root -> `import src`
from src.data import ImageRows, eval_transform, known_classes, load_rows, train_transform  # noqa: E402
from src.engine import build_model, run_eval  # noqa: E402
from src.composite import CompositeRows, MaskBank  # noqa: E402

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def param_groups(model, wd):
    """No weight decay on biases and normalisation weights (1-D tensors): standard practice."""
    decay, no_decay = [], []
    for p in model.parameters():
        if p.requires_grad:
            (no_decay if p.ndim <= 1 else decay).append(p)
    return [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]


def lr_lambda(total_steps, warmup_steps):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * t))
    return f

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="timm model name, e.g. resnet50")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--splits", default="results/step5/splits.csv")
    ap.add_argument("--cache-manifest", default="results/step6/cache_manifest.csv")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--no-pretrained", action="store_true", help="only for offline testing")
    ap.add_argument("--smoke", action="store_true", help="tiny subset, 1 epoch: checks the pipeline")
    ap.add_argument("--freeze", action="store_true",
    help="linear probe: backbone frozen (weights AND batch-norm statistics), only the head trains")
    ap.add_argument("--composite-p", type=float, default=0.0,
        help="Step 9b: probability of pasting a training leaf onto a new background (0 = off)")
    ap.add_argument("--masks", default="results/step9/masks_pv_train.npz")
    ap.add_argument("--init-from", default=None,
        help="LP-FT: start from this run's best.pt (e.g. the frozen linear-probe run); full fine-tuning")
    args = ap.parse_args()
    if args.smoke:
        args.epochs = 1
    run = args.run_name or (f"{args.model}{'_frozen' if args.freeze else ''}"
                            + ("_lpft" if args.init_from else "")
                            + (f"_comp{args.composite_p:g}" if args.composite_p > 0 else "")
                            + f"_s{args.seed}" + ("_smoke" if args.smoke else ""))
    out_dir, ckpt_dir = Path("results/step6/runs") / run, Path("checkpoints") / run
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    torch.backends.cudnn.benchmark = True

    # --- model ---
    classes = known_classes(args.splits)
    if len(classes) != 38:
        raise SystemExit(f"expected 38 known classes, found {len(classes)}")
    class_to_idx = {c: i for i, c in enumerate(classes)}
    model = build_model(args.model, len(classes), pretrained=not args.no_pretrained)
    if args.init_from:
        src = Path("results/step6/runs") / args.init_from
        src_cfg = json.loads((src / "config.json").read_text())
        if src_cfg["model"] != args.model or src_cfg["classes"] != classes:
            raise SystemExit("--init-from run has a different model or class list")
        if args.freeze:
            raise SystemExit("--init-from is for full fine-tuning (LP-FT); do not combine with --freeze")
        model.load_state_dict(torch.load(Path("checkpoints") / args.init_from / "best.pt", map_location="cpu"))
    cfg = timm.data.resolve_data_config({}, model=model)        # the backbone's own mean/std
    mean, std = cfg["mean"], cfg["std"]
    model = model.to(device).to(memory_format=torch.channels_last)
    if args.freeze:
        for p in model.parameters():
            p.requires_grad = False
        for p in model.get_classifier().parameters():
            p.requires_grad = True

    # --- data ---
    def rows(split):
        r = load_rows(args.splits, args.cache_manifest, {split})
        if args.smoke:
            r = random.Random(0).sample(r, min(len(r), 512 if split == "pv_train" else 256))
        return r

    def loader(rws, tf, shuffle):
        return DataLoader(ImageRows(rws, class_to_idx, tf), batch_size=args.batch, shuffle=shuffle,
                          drop_last=shuffle, num_workers=args.workers, pin_memory=amp,
                          persistent_workers=args.workers > 0)

    train_rows, val_rows = rows("pv_train"), rows("pv_val")
    if args.composite_p > 0:
        bank = MaskBank(args.masks)
        train_ds = CompositeRows(train_rows, class_to_idx, train_transform(mean, std), bank, args.composite_p)
        n_with_mask = sum(r["path"] in bank.index for r in train_rows)
    else:
        train_ds, n_with_mask = ImageRows(train_rows, class_to_idx, train_transform(mean, std)), 0
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, drop_last=True,
                              num_workers=args.workers, pin_memory=amp, persistent_workers=args.workers > 0)
    val_loader = loader(val_rows, eval_transform(mean, std), False)

    # --- sanity check: forward_head + classifier must equal the normal forward ---
    model.eval()
    with torch.no_grad():
        x0 = next(iter(val_loader))[0][:8].to(device).to(memory_format=torch.channels_last)
        f0 = model.forward_head(model.forward_features(x0), pre_logits=True)
        if not torch.allclose(model.get_classifier()(f0), model(x0), atol=1e-4):
            raise SystemExit("feature/logit split does not reproduce model(x)")
        # --- LP-FT sanity: the loaded weights must reproduce the linear probe's pv_val accuracy ---
        init_val_acc = None
        if args.init_from:
            init_val_acc, init_val_nll, _ = run_eval(model, val_loader, device, amp)
            lp_best = json.loads((Path("results/step6/runs") / args.init_from / "history.json").read_text())["best"]
            print(f"init from {args.init_from}: pv_val acc {init_val_acc:.4f} nll {init_val_nll:.4f} "
                  f"(linear probe's best: acc {lp_best['val_acc']:.4f} nll {lp_best['val_nll']:.4f})", flush=True)
            if abs(init_val_acc - lp_best["val_acc"]) > 0.002:
                raise SystemExit("loaded weights do not reproduce the linear probe: stop and check")

    # --- optimisation ---
    opt = torch.optim.AdamW(param_groups(model, args.wd), lr=args.lr)
    steps = args.epochs * len(train_loader)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lr_lambda(steps, max(1, int(args.warmup_epochs * len(train_loader)))))

    config = {**vars(args), "run": run, "device": str(device), "classes": classes,
              "mean": list(mean), "std": list(std),
              "pretrained_tag": getattr(model, "pretrained_cfg", {}).get("tag"),
              "n_train": len(train_rows), "n_val": len(val_rows),
              "n_trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
              "n_train_with_mask": n_with_mask,
              "init_val_acc": init_val_acc}
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))

    history, best = [], None
    for epoch in range(1, args.epochs + 1):
        model.train(not args.freeze)        # frozen: eval mode, so batch-norm statistics never change
        t0, seen, loss_sum, correct = time.time(), 0, 0.0, 0
        for x, y, _ in train_loader:
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                if args.freeze:
                    with torch.no_grad():       # no gradients through the backbone: faster, less memory
                        f = model.forward_head(model.forward_features(x), pre_logits=True)
                    logits = model.get_classifier()(f)
                else:
                    logits = model(x)
                loss = F.cross_entropy(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            seen += len(y)
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
        train_time = time.time() - t0
        val_acc, val_nll, _ = run_eval(model, val_loader, device, amp)
        h = {"epoch": epoch, "train_loss": loss_sum / seen, "train_acc": correct / seen,
             "val_acc": val_acc, "val_nll": val_nll, "lr_end": sched.get_last_lr()[0],
             "train_img_per_s": seen / train_time, "epoch_min": (time.time() - t0) / 60}
        history.append(h)
        is_best = best is None or val_nll < best["val_nll"]
        if is_best:
            best = h
            torch.save(model.state_dict(), ckpt_dir / "best.pt")
        print(f"epoch {epoch:2d} | train loss {h['train_loss']:.4f} acc {h['train_acc']:.4f} | "
              f"val acc {val_acc:.4f} nll {val_nll:.4f} | {h['train_img_per_s']:.0f} img/s "
              f"{h['epoch_min']:.1f} min{'  *best' if is_best else ''}", flush=True)
        (out_dir / "history.json").write_text(json.dumps({"history": history, "best": best}, indent=2))
        if math.isnan(h["train_loss"]):
            raise SystemExit("training loss became NaN")

    # --- outputs with the best weights (field_test deliberately excluded) ---
    model.load_state_dict(torch.load(ckpt_dir / "best.pt", map_location=device))
    for split in ("pv_val", "pv_test", "field_dev"):
        rws = rows(split)
        acc, nll, out = run_eval(model, loader(rws, eval_transform(mean, std), False), device, amp, True)
        np.savez_compressed(out_dir / f"outputs_{split}.npz",
                            path=np.array([rws[i]["path"] for i in out["row"]]), **out)
        print(f"{split:9s}: n={len(rws):6d}  known-label accuracy {acc:.4f}  nll {nll:.4f}  "
              f"feat dim {out['feats'].shape[1]}", flush=True)
    print(f"best epoch {best['epoch']} (val nll {best['val_nll']:.4f}, val acc {best['val_acc']:.4f})")
    print(f"Saved -> {out_dir.resolve()}")


if __name__ == "__main__":
    main()