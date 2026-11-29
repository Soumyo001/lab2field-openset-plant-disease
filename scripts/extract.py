#!/usr/bin/env python3
"""
Step 6c (part 1) — Re-load a trained run's best checkpoint and save its outputs
(logits + pre-logit features) for more splits. Uses the run's own config.json, so the
model, class order and normalisation are exactly those used in training.

Default: pv_train (needed to FIT the Mahalanobis and KNN scores). Images go through the
evaluation transform (no augmentation).
field_test is refused unless --final is given (protocol: only at the final evaluation).

Usage (from the project root):
  python scripts/extract.py --run resnet50_s0
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import ImageRows, eval_transform, load_rows  # noqa: E402
from src.engine import build_model, run_eval  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--splits", nargs="+", default=["pv_train"])
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--final", action="store_true", help="allow field_test (final evaluation only)")
    args = ap.parse_args()
    if "field_test" in args.splits and not args.final:
        raise SystemExit("field_test is reserved for the final evaluation (pass --final then)")

    run_dir = Path("results/step6/runs") / args.run
    cfg = json.loads((run_dir / "config.json").read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"

    model = build_model(cfg["model"], len(cfg["classes"]), pretrained=False)
    model.load_state_dict(torch.load(Path("checkpoints") / args.run / "best.pt", map_location=device))
    model = model.to(device).to(memory_format=torch.channels_last)
    class_to_idx = {c: i for i, c in enumerate(cfg["classes"])}
    tf = eval_transform(cfg["mean"], cfg["std"])

    for split in args.splits:
        rows = load_rows(cfg["splits"], cfg["cache_manifest"], {split})
        loader = DataLoader(ImageRows(rows, class_to_idx, tf), batch_size=args.batch,
                            num_workers=args.workers, pin_memory=amp)
        acc, nll, out = run_eval(model, loader, device, amp, with_outputs=True)
        np.savez_compressed(run_dir / f"outputs_{split}.npz",
                            path=np.array([rows[i]["path"] for i in out["row"]]), **out)
        print(f"{split:9s}: n={len(rows):6d}  known-label accuracy {acc:.4f}  nll {nll:.4f}", flush=True)
    print(f"Saved -> {run_dir.resolve()}")


if __name__ == "__main__":
    main()