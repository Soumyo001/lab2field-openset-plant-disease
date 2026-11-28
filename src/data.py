"""
Data loading shared by training, feature extraction and evaluation.

Images are read from the 256-px cache built in Step 6a (results/step6/cache_manifest.csv).
Labels: the 38 PlantVillage labels, sorted alphabetically -> class index 0..37.
Field images with a known label get that index; unknown-label images get -1.
"""
import csv

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

BICUBIC = T.InterpolationMode.BICUBIC


def train_transform(mean, std, size=224):
    return T.Compose([T.RandomResizedCrop(size, interpolation=BICUBIC),
                      T.RandomHorizontalFlip(),
                      T.ToTensor(), T.Normalize(mean, std)])


def eval_transform(mean, std, size=224):
    # shorter side -> 256 (no-op for cached images >= 256), then the central 224x224
    return T.Compose([T.Resize(round(size / 0.875), interpolation=BICUBIC),
                      T.CenterCrop(size),
                      T.ToTensor(), T.Normalize(mean, std)])


def load_rows(splits_csv, cache_manifest, split_names):
    """Rows of splits.csv whose split is in split_names, each with r['file'] = cached image."""
    with open(cache_manifest, newline="") as f:
        cache_of = {r["path"]: r["cache_path"] for r in csv.DictReader(f)}
    with open(splits_csv, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] in split_names]
    for r in rows:
        r["file"] = cache_of[r["path"]]
    return rows


def known_classes(splits_csv):
    """The closed label set K: labels present in pv_train, sorted."""
    with open(splits_csv, newline="") as f:
        return sorted({r["label"] for r in csv.DictReader(f) if r["split"] == "pv_train"})


class ImageRows(Dataset):
    def __init__(self, rows, class_to_idx, transform):
        self.rows, self.class_to_idx, self.transform = rows, class_to_idx, transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        with Image.open(r["file"]) as im:
            x = self.transform(im.convert("RGB"))
        return x, self.class_to_idx.get(r["label"], -1), i