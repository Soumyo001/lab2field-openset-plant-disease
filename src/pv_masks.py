"""
Leaf masks from PlantVillage's official raw/segmented images, and checks that a segmented image
lines up with its colour photo. Shared by background_swap.py, check_alignment.py and training.
"""
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.stats import spearmanr

BLACK = 10


def load_rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def leaf_mask(seg, erode=2):
    """True = leaf. Background = near-black pixels connected to the border, so dark lesions inside
    the leaf stay leaf. Eroded by `erode` px: the segmented leaf edge carries a JPEG/anti-alias
    fringe, and without erosion a thin ring of the ORIGINAL lab background would survive a swap."""
    dark = seg.max(axis=2) < BLACK
    lab, _ = ndimage.label(dark)
    border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    leaf = ~np.isin(lab, border[border > 0])
    return ndimage.binary_erosion(leaf, iterations=erode) if erode else leaf


def _grad(grey):
    gy, gx = np.gradient(grey.astype(np.float64))
    g = np.hypot(gx, gy)
    return g - g.mean()


def best_shift(col, seg, max_shift=20):
    """(dy, dx) that best aligns seg to col, from FFT cross-correlation of gradient magnitudes.
    Gradients, not raw values, so colour correction of the segmented image does not matter."""
    a, b = _grad(col.mean(2)), _grad(seg.mean(2))
    c = np.fft.ifft2(np.fft.fft2(a) * np.conj(np.fft.fft2(b))).real
    h, w = c.shape
    best, arg = -np.inf, (0, 0)
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            v = c[dy % h, dx % w]
            if v > best:
                best, arg = v, (dy, dx)
    return arg


def alignment(col, seg, mask):
    """Agreement of colour photo and segmented image on leaf pixels.
    r_grey: Pearson of grey levels (v1 rule). r_channel_min: lowest per-channel Spearman rank
    correlation, unchanged by any per-channel monotonic colour correction."""
    a, b = col.mean(2)[mask], seg.mean(2)[mask]
    r_grey = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else 0.0
    rs = []
    for ch in range(3):
        x, y = col[..., ch][mask], seg[..., ch][mask]
        rs.append(float(spearmanr(x, y).statistic) if x.std() > 0 and y.std() > 0 else 0.0)
    return r_grey, min(rs)

def edge_score(col, mask_raw, k=5.0):
    """Share of the mask's outline that sits on a real edge of the COLOUR photo.
    A correct mask follows the leaf border, where the photo has strong gradients; a mask that
    swallowed a piece of lab background has outline stretches across flat background.
    'Strong' = above k x the median gradient of the pixels the mask calls background (the photo's
    own noise level), so the threshold adapts to each photo's noise and lighting.
    Uses the un-eroded mask; gradient = max over a 5x5 window (tolerates a 1-2 px offset);
    outline pixels on the image border are ignored (a leaf cut by the frame has no edge there)."""
    g = ndimage.gaussian_gradient_magnitude(col.mean(2).astype(np.float64), sigma=1.0)
    outline = mask_raw & ~ndimage.binary_erosion(mask_raw)
    outline[0, :] = outline[-1, :] = outline[:, 0] = outline[:, -1] = False
    if outline.sum() < 20 or (~mask_raw).sum() < 100:
        return 0.0
    thr = k * np.median(g[~mask_raw])
    return float((ndimage.maximum_filter(g, size=5)[outline] > thr).mean())