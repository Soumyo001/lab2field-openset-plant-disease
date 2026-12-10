#!/usr/bin/env python3
"""
Step 11b — WiSE-FT (Wortsman et al. 2022): interpolate the WEIGHTS of the linear probe (LP) and the
fine-tuned model (LP-FT), no training.

  theta(alpha) = (1 − alpha) · theta_LP + alpha · theta_LPFT      (every floating-point tensor)

alpha = 0 is the LP run, alpha = 1 the LP-FT run. Both start from the same pretrained backbone, so
their weights stay connected and the average is a meaningful model (that is why WiSE-FT works).
Pre-registered candidate: alpha = 0.5 (the paper's default). The other alphas only draw the curve;
none is chosen on field_dev.

Built-in check: alpha = 0 and alpha = 1 must reproduce the two runs' saved field_dev accuracy.
Writes results/step11/wise/<lp>__<ft>__a<alpha>/ (config.json + outputs_pv_val.npz +
outputs_field_dev.npz) so scripts/compare_pair.py can compare any alpha with a baseline.

Usage (from the project root):
  python scripts/wise_ft.py --lp vit_small_patch14_dinov2_frozen_s0 --ft vit_small_patch14_dinov2_lpft_s0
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

RUNS = Path("results/step6/runs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lp", required=True, help="linear-probe run (alpha = 0)")
    ap.add_argument("--ft", required=True, help="fine-tuned run started from --lp (alpha = 1)")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--splits", default="results/step5/splits.csv")
    ap.add_argument("--cache-manifest", default="results/step6/cache_manifest.csv")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    cfg_lp = json.loads((RUNS / args.lp / "config.json").read_text())
    cfg_ft = json.loads((RUNS / args.ft / "config.json").read_text())
    if cfg_lp["model"] != cfg_ft["model"] or cfg_lp["classes"] != cfg_ft["classes"]:
        raise SystemExit("the two runs use different models or class lists")
    if cfg_ft.get("init_from") != args.lp:
        raise SystemExit(f"{args.ft} was not started from {args.lp} (init_from = {cfg_ft.get('init_from')})")
    classes = cfg_lp["classes"]
    class_to_idx = {c: i for i, c in enumerate(classes)}

    sd_lp = torch.load(Path("checkpoints") / args.lp / "best.pt", map_location="cpu")
    sd_ft = torch.load(Path("checkpoints") / args.ft / "best.pt", map_location="cpu")
    if sd_lp.keys() != sd_ft.keys():
        raise SystemExit("checkpoints have different parameter names")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    model = build_model(cfg_lp["model"], len(classes), pretrained=False)
    tf = eval_transform(cfg_lp["mean"], cfg_lp["std"])
    data = {}
    for split in ("pv_val", "field_dev"):
        rws = load_rows(args.splits, args.cache_manifest, {split})
        data[split] = (rws, DataLoader(ImageRows(rws, class_to_idx, tf), batch_size=args.batch,
                                       num_workers=args.workers, pin_memory=amp))

    saved_acc = {}
    for name, run in (("lp", args.lp), ("ft", args.ft)):
        z = np.load(RUNS / run / "outputs_field_dev.npz")
        k = z["y"] >= 0
        saved_acc[name] = (z["logits"][k].argmax(1) == z["y"][k]).mean()

    out_root = Path("results/step11/wise")
    print(f"{'alpha':>6s} | {'pv_val acc':>10s} {'nll':>7s} | {'field acc':>9s} {'nll':>7s}")
    report = {}
    for a in args.alphas:
        mixed = {k: ((1 - a) * sd_lp[k].float() + a * sd_ft[k].float()).to(sd_ft[k].dtype)
                 if sd_lp[k].is_floating_point() else sd_ft[k] for k in sd_lp}
        model.load_state_dict(mixed)
        model = model.to(device).to(memory_format=torch.channels_last).eval()
        d = out_root / f"{args.lp}__{args.ft}__a{a:g}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_text(json.dumps({"classes": classes, "lp": args.lp, "ft": args.ft, "alpha": a}))
        res = {}
        for split, (rws, loader) in data.items():
            acc, nll, out = run_eval(model, loader, device, amp, True)
            np.savez_compressed(d / f"outputs_{split}.npz",
                                path=np.array([rws[i]["path"] for i in out["row"]]), **out)
            res[split] = (acc, nll)
        print(f"{a:6.2f} | {res['pv_val'][0]:10.4f} {res['pv_val'][1]:7.4f} | "
              f"{res['field_dev'][0]:9.4f} {res['field_dev'][1]:7.4f}", flush=True)
        report[f"{a:g}"] = {"pv_val_acc": res["pv_val"][0], "pv_val_nll": res["pv_val"][1],
                            "field_acc": res["field_dev"][0], "field_nll": res["field_dev"][1]}
        for end, name in ((0.0, "lp"), (1.0, "ft")):
            if a == end and abs(res["field_dev"][0] - saved_acc[name]) > 0.002:
                raise SystemExit(f"alpha={end:g} does not reproduce the saved {name} run "
                                 f"({res['field_dev'][0]:.4f} vs {saved_acc[name]:.4f}): stop and check")
    (out_root / f"wise_{args.lp}__{args.ft}.json").write_text(json.dumps(report, indent=2, default=float))
    print(f"\nSaved -> {out_root.resolve()}")


if __name__ == "__main__":
    main()