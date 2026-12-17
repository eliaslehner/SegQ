"""Read aligned image/mask sets directly from Zenodo's ZIP in manifest order."""

import csv
from dataclasses import dataclass
from io import BytesIO
from zipfile import ZipFile

import numpy as np
from PIL import Image

from .download import ROOT

SLOTS = "ABCD"
SHAPE = (1024, 1536)
CLASSES = ("Background", "GIS", "Lamella", "Cracks and holes", "Vacuum")


@dataclass(frozen=True)
class Case:
    image_id: str
    image: np.ndarray
    masks: np.ndarray


def _read_tiff(archive, name):
    with Image.open(BytesIO(archive.read(name))) as image:
        if image.format != "TIFF" or image.n_frames != 1:
            raise ValueError(f"{name} must be a single TIFF plane")
        return np.asarray(image)


def load_cases(root=ROOT, limit=10):
    """Keep only one image and its four candidate masks in memory per iteration."""
    with (root / "data.csv").open(newline="", encoding="utf-8-sig") as src:
        rows = list(csv.DictReader(src))
    if not 1 <= limit <= len(rows):
        raise ValueError(f"limit must be between 1 and {len(rows)}")
    if len({r["image_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate image ID in data.csv")
    with ZipFile(root / "data.zip") as archive:
        for row in rows[:limit]:
            image_id = row["image_id"]
            image = _read_tiff(archive, row["image"])
            if image.shape != SHAPE or image.dtype.kind != "u" or image.dtype.itemsize not in (1, 2):
                raise ValueError(f"{image_id}: expected a {SHAPE} grayscale uint8 or uint16 image")
            names = [row[f"label_{slot}"] for slot in SLOTS]
            if len(set(names)) != len(SLOTS):
                raise ValueError(f"{image_id}: repeated label path")
            masks = []
            for name in names:
                mask = _read_tiff(archive, name)
                if mask.shape != image.shape or mask.dtype != np.uint8 or mask.max() >= len(CLASSES):
                    raise ValueError(f"{name}: expected an aligned uint8 mask with labels 0–4")
                masks.append(mask)
            yield Case(image_id, image, np.stack(masks))
