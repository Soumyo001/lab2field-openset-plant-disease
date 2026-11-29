"""
Model building and inference shared by train.py, extract.py and later steps.
"""
import numpy as np
import timm
import torch
import torch.nn.functional as F


def build_model(name, num_classes, pretrained):
    """A timm backbone with a fresh `num_classes`-way classifier head.
    pretrained=True downloads the ImageNet weights once (cached in ~/.cache/huggingface)."""
    extra = {"img_size": 224} if "vit" in name else {}
    return timm.create_model(name, pretrained=pretrained, num_classes=num_classes, **extra)


@torch.no_grad()
def run_eval(model, loader, device, amp, with_outputs=False):
    """Returns (accuracy, nll) over samples with a known label (y >= 0), plus raw outputs if asked:
    logits (float32), pre-logit features (float16), y, and the row index of every sample."""
    model.eval()
    logits_all, feats_all, y_all, idx_all = [], [], [], []
    for x, y, idx in loader:
        x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            f = model.forward_head(model.forward_features(x), pre_logits=True)
            logits = model.get_classifier()(f)
        logits_all.append(logits.float().cpu())
        y_all.append(y)
        idx_all.append(idx)
        if with_outputs:
            feats_all.append(f.float().cpu())
    logits, y = torch.cat(logits_all), torch.cat(y_all)
    k = y >= 0
    acc = (logits[k].argmax(1) == y[k]).float().mean().item() if k.any() else float("nan")
    nll = F.cross_entropy(logits[k], y[k]).item() if k.any() else float("nan")
    out = None
    if with_outputs:
        out = {"logits": logits.numpy(), "feats": torch.cat(feats_all).numpy().astype(np.float16),
               "y": y.numpy(), "row": torch.cat(idx_all).numpy()}
    return acc, nll, out