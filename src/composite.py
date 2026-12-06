"""
Background compositing for training (Step 9b): paste the PlantVillage leaf (its own pixels, via
the pre-computed v2 mask) onto a NEW background, so the lab background stops being a usable cue.

Backgrounds are generated from PlantVillage alone, never from field photos (field data is for
evaluation only). Four kinds, one chosen uniformly per composite:
  solid     one random colour
  gradient  linear blend of two random colours in a random direction
  texture   multi-scale smooth noise (fine to coarse blobs), randomly coloured
  leaves    a texture plus 2-5 OTHER leaves of the SAME class (scaled 0.4-0.9, flipped, placed
            at random) behind the target leaf: imitates field photos with several leaves, and
            same-class distractors cannot contradict the label
The target leaf stays exactly where it was; RandomResizedCrop afterwards still varies scale.
Images without a usable mask (e.g. corn healthy, leaf > 95% of the frame, so almost no background
anyway) are never composited. Neither are FRAGMENTED masks (largest connected leaf piece < 95% of
the mask; seen on frame-filling corn leaves whose mask broke into strips), which would paste a
broken leaf; they are also never used as distractors.
"""
import numpy as np
import torch
from PIL import Image
from scipy import ndimage

from src.data import ImageRows

KINDS = ("solid", "gradient", "texture", "leaves")


class MaskBank:
    """Bit-packed masks from scripts/build_masks.py, looked up by colour-image path."""

    def __init__(self, npz_path):
        z = np.load(npz_path)
        self.packed, self.shape = z["packed"], tuple(int(v) for v in z["shape"])
        self.index = {p: i for i, p in enumerate(z["path"])}

    def get(self, path):
        i = self.index.get(path)
        if i is None:
            return None
        h, w = self.shape
        return np.unpackbits(self.packed[i])[: h * w].reshape(h, w).astype(bool)


def is_fragmented(mask, min_share=0.95):
    """True if the largest connected leaf piece holds < min_share of the mask's pixels."""
    lab, n = ndimage.label(mask)
    if n <= 1:
        return False
    sizes = np.bincount(lab.ravel())[1:]
    return sizes.max() < min_share * sizes.sum()


def _texture(rng, h, w):
    acc = np.zeros((h, w, 3))
    for cell, weight in ((8, 0.25), (32, 0.5), (96, 1.0)):
        small = rng.normal(size=(h // cell + 2, w // cell + 2, 3))
        up = np.stack([np.asarray(Image.fromarray(small[..., c].astype(np.float32), mode="F")
                                  .resize((w, h), Image.BICUBIC)) for c in range(3)], -1)
        acc += weight * up
    acc = (acc - acc.mean()) / (acc.std() + 1e-6)
    base = rng.uniform(30, 225, 3)
    return np.clip(base + acc * rng.uniform(15, 60), 0, 255)


def make_background(kind, rng, h, w, distractors=()):
    """distractors: list of (rgb array, mask) of other same-class leaves (used by 'leaves')."""
    if kind == "solid":
        return np.broadcast_to(rng.uniform(0, 255, 3), (h, w, 3)).copy()
    if kind == "gradient":
        a, b = rng.uniform(0, 255, 3), rng.uniform(0, 255, 3)
        t = rng.uniform(0, 2 * np.pi)
        yy, xx = np.mgrid[:h, :w]
        s = (np.cos(t) * xx + np.sin(t) * yy)
        s = (s - s.min()) / (s.max() - s.min() + 1e-6)
        return a + (b - a) * s[..., None]
    bg = _texture(rng, h, w)
    if kind == "leaves":
        for img, m in distractors:
            scale = rng.uniform(0.4, 0.9)
            nh, nw = max(8, int(h * scale)), max(8, int(w * scale))
            li = np.asarray(Image.fromarray(img).resize((nw, nh), Image.BILINEAR)).astype(np.float64)
            lm = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((nw, nh), Image.NEAREST)) > 127
            if rng.random() < 0.5:
                li, lm = li[:, ::-1], lm[:, ::-1]
            if rng.random() < 0.5:
                li, lm = li[::-1], lm[::-1]
            y, x = rng.integers(-nh // 3, h - 2 * nh // 3), rng.integers(-nw // 3, w - 2 * nw // 3)
            ys, xs = slice(max(y, 0), min(y + nh, h)), slice(max(x, 0), min(x + nw, w))
            sub_l = li[ys.start - y: ys.stop - y, xs.start - x: xs.stop - x]
            sub_m = lm[ys.start - y: ys.stop - y, xs.start - x: xs.stop - x]
            bg[ys, xs] = np.where(sub_m[..., None], sub_l, bg[ys, xs])
    return bg


def composite(img, mask, kind, rng, distractors=()):
    h, w = mask.shape
    bg = make_background(kind, rng, h, w, distractors)
    return np.where(mask[..., None], img, bg).astype(np.uint8)


class CompositeRows(ImageRows):
    """ImageRows whose images are composited with probability p (training only)."""

    def __init__(self, rows, class_to_idx, transform, bank, p):
        super().__init__(rows, class_to_idx, transform)
        self.bank, self.p = bank, p
        self.by_class = {}
        for i, r in enumerate(rows):
            if r["path"] in bank.index:
                self.by_class.setdefault(r["label"], []).append(i)

    def _load(self, i):
        with Image.open(self.rows[i]["file"]) as im:
            return np.asarray(im.convert("RGB"))

    def __getitem__(self, i):
        r = self.rows[i]
        rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,))))   # differs per worker/epoch
        img = self._load(i)
        mask = self.bank.get(r["path"]) if rng.random() < self.p else None
        if mask is not None and mask.shape == img.shape[:2] and not is_fragmented(mask):
            kind = KINDS[rng.integers(len(KINDS))]
            distractors = []
            if kind == "leaves":
                pool = self.by_class.get(r["label"], [])
                for j in rng.choice(pool, size=min(len(pool), int(rng.integers(2, 6))), replace=False):
                    mj = self.bank.get(self.rows[j]["path"])
                    if j != i and not is_fragmented(mj):
                        distractors.append((self._load(j), mj))
            img = composite(img, mask, kind, rng, distractors)
        return self.transform(Image.fromarray(img)), self.class_to_idx.get(r["label"], -1), i
