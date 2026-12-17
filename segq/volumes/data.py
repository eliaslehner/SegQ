"""Stage only the original images and predictions in a separate, blind input tree."""

import csv
import hashlib
import json
import re
import shutil
import zipfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import tifffile

ROOT = Path("data/volumes")
# Record, archive name, checksum, root, ROI prefix, ROI count, masks per ROI.
SPECS = {
    "cryo": ("24830753", "CryoET_Synaptic_Vesicle.zip", "2ff6a8be6d3638fdb7cb2aba563d613b",
             "CryoET_Synaptic_Vesicle", "CryoET", 47, 8),
    "placenta": ("24831145", "dataset.zip", "77b75b0c1a09e8e373da3d3d954716d4",
                 "Hackathon", "WL", 20, 10),
}


def digest(path, algorithm="sha256"):
    h = hashlib.new(algorithm, usedforsecurity=False)
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False, sort_keys=True) + "\n")


def load(path):
    return json.loads(path.read_text())


def table(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def archive(root, dataset):
    record, name, checksum, *_ = SPECS[dataset]
    root.mkdir(exist_ok=True, parents=True)
    path = root / name
    if not path.exists():
        part = path.with_suffix(".part")
        with urlopen(f"https://zenodo.org/api/records/{record}/files/{name}/content",
                     timeout=180) as src, part.open("wb") as dst:
            shutil.copyfileobj(src, dst, 2**20)
        if digest(part, "md5") != checksum:
            raise ValueError(f"Bad download {part}")
        part.replace(path)
    elif digest(path, "md5") != checksum:
        raise ValueError(f"Archive differs from Zenodo record {record}")
    return path


def inventory(names, dataset, pilot=False):
    """Strict allowlist, including when reading an existing staged tree."""
    _, _, _, base, prefix, count, k = SPECS[dataset]
    rois = ["CryoET011"] if pilot else [f"{prefix}{i:03d}" for i in range(1, count+1)]
    cases = {roi: {"image": [], "masks": []} for roi in rois}
    for path in names:
        if path.endswith("/") or not path.startswith((f"{base}/image/", f"{base}/segmentations/")):
            continue
        match = re.fullmatch(rf"{base}/image/({prefix}\d{{3}})\.tiff?", path)
        kind = "image"
        if not match:
            match = re.fullmatch(rf"{base}/segmentations/({prefix}\d{{3}})_pred_\d+\.tiff?", path)
            kind = "masks"
        if not match:
            raise ValueError(f"Unexpected member {path}")
        roi = match[1]
        if pilot and roi not in cases:
            continue
        if roi not in cases:
            raise ValueError(f"Unknown ROI {roi}")
        cases[roi][kind].append(path)
    for roi, files in cases.items():
        if len(files["image"]) != 1 or len(files["masks"]) != k or len(set(files["masks"])) != k:
            raise ValueError(f"Incomplete or duplicated input for {roi}")
        files["image"] = files["image"][0]
        files["masks"].sort()
    return cases


def inputs(root, dataset, pilot):
    if pilot and dataset != "cryo":
        raise ValueError("Only cryo has a pilot")
    return root / ("pilot" if pilot else dataset)


def stage(root, dataset, pilot=False, pilot_zip=None):
    target = inputs(root, dataset, pilot)
    path = pilot_zip if pilot and pilot_zip else archive(root, dataset)
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as src:
        cases = inventory(src.namelist(), dataset, pilot)
        hashes = {}
        for case in cases.values():
            for name in [case["image"], *case["masks"]]:
                out = target / name
                out.parent.mkdir(exist_ok=True, parents=True)
                with src.open(name) as stream, out.open("wb") as dst:
                    shutil.copyfileobj(stream, dst, 2**20)
                hashes[name] = digest(out)
    dump(target / "manifest.json", dict(dataset=dataset, pilot=pilot, cases=cases, hashes=hashes,
                                       archive_md5=digest(path, "md5") if pilot_zip else SPECS[dataset][2]))
    print(f"Staged {len(hashes)} blind files in {target}")


def manifest(root, dataset, pilot=False):
    target = inputs(root, dataset, pilot)
    info = load(target / "manifest.json")
    files = [str(p.relative_to(target)) for p in target.rglob("*") if p.is_file()]
    files.remove("manifest.json")
    if (info["dataset"] != dataset or info["pilot"] != pilot or
            set(files) != set(info["hashes"]) or inventory(files, dataset, pilot) != info["cases"]):
        raise ValueError("Unexpected files or invalid manifest")
    return info


def read_volume(path, *, shape=None, checksum=None):
    if checksum and digest(path) != checksum:
        raise ValueError(f"Changed input {path}")
    with tifffile.TiffFile(path) as f:
        series = f.series[0]
        page = f.pages[0]
        if (len(f.series) != 1 or series.axes not in {"QYX", "ZYX", "IYX"} or
                len(f.pages) != series.shape[0] or page.samplesperpixel != 1 or
                int(page.tags.valueof("Orientation", 1)) != 1):
            raise ValueError(f"Unsupported layout {series}")
        meta = dict(axes=series.axes, shape=list(series.shape), dtype=str(series.dtype),
                    pages=len(f.pages), compression=page.compression.name,
                    description=page.description, orientation=str(page.tags.valueof("Orientation")),
                    resolution_unit=str(page.tags.valueof("ResolutionUnit")),
                    x_resolution=page.tags.valueof("XResolution"),
                    y_resolution=page.tags.valueof("YResolution"))
        a = f.asarray(out="memmap" if page.is_memmappable and series.dataoffset else None,
                      maxworkers=2)
    if shape is None:
        if a.dtype.kind not in "iuf" or not np.isfinite(a).all():
            raise ValueError("Expected a finite image")
        meta.update(min=float(a.min()), max=float(a.max()))
    else:
        if a.shape != tuple(shape) or a.dtype.kind not in "biu":
            raise ValueError(f"Misaligned or invalid labels in {path}")
        # A mask is a single foreground class. Never merge unexpected instance IDs.
        if a.dtype.kind == "u" and a.itemsize == 1:
            if a.max() > 1:
                raise ValueError(f"Non-binary labels in {path}")
            a = a.view(bool)
        else:
            if a.min() < 0 or a.max() > 1:
                raise ValueError(f"Non-binary labels in {path}")
            a = a.astype(bool)
        n = int(np.count_nonzero(a))
        meta.update(foreground=n, background=a.size-n)
    return a, meta
