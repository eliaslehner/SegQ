"""Prepare the four-mask development features without reading the answer key."""

import argparse
import json
import platform
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np
import PIL
from scipy.sparse.csgraph import connected_components

from .download import FILES, ROOT, verify
from .fibsem import load_cases
from .four_features import INPUTS, features
from .four_models import synthetic_examples
from .rank import digest, revision
from .split import SEED, SIZES, SPLIT_FILE, partitions

OUTPUT = Path("runs/four")
TRAIN = SIZES["train"]
DEV = TRAIN + SIZES["validation"]
CORRELATION = 0.95


def sources(*names):
    return {f: digest(Path(__file__).with_name(f)) for f in names}


def specification():
    return dict(archive_md5=FILES["data.zip"], split_sha256=digest(SPLIT_FILE),
                features=list(INPUTS), seed=SEED, similarity_threshold=CORRELATION,
                source_sha256=sources("fibsem.py", "scoring.py", "split.py", "four_features.py",
                                      "four_models.py", "four_data.py"))


def development_ids(groups):
    ids = [cid for cid, split in groups.items() if split in ("train", "validation")]
    if [groups[i] for i in ids] != ["train"] * TRAIN + ["validation"] * (DEV - TRAIN):
        raise ValueError("Unexpected development split")
    return ids


def similarity_filter(thumbnails, n_train):
    """Exclude training images connected to validation, including indirect links."""
    corr = np.corrcoef(thumbnails)
    if not np.isfinite(corr).all():
        raise ValueError("Cannot group constant thumbnails")
    _, labels = connected_components(corr >= CORRELATION, directed=False)
    return ~np.isin(labels[:n_train], labels[n_train:])


def _one(index, case):
    x = features(case.image, case.masks)
    small = cv.resize(case.image.astype(np.float32), (48, 32), interpolation=cv.INTER_AREA)
    changes = synthetic_examples(case.image, case.masks, SEED + index) if index < TRAIN else None
    return x, small.ravel(), changes


def extract(cases, ids, workers):
    # Limit outstanding full-resolution images even on Python versions without map buffers.
    results, pending = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, (case, cid) in enumerate(zip(cases, ids, strict=True)):
            if case.image_id != cid:
                raise ValueError("Unexpected image order")
            pending.append(pool.submit(_one, index, case))
            if len(pending) >= workers:
                results.append(pending.pop(0).result())
            if (index + 1) % 25 == 0:
                print(f"Read {index + 1}/{len(ids)} images", flush=True)
        results.extend(f.result() for f in pending)
    originals, thumbnails, changes = zip(*results)
    altered, retention = zip(*changes[:TRAIN])
    return dict(originals=np.stack(originals), altered=np.stack(altered),
                retention=np.stack(retention), filtered=similarity_filter(thumbnails, TRAIN))


def prepare(root, out, workers):
    if workers < 1:
        raise ValueError("Use at least one worker")
    cv.setNumThreads(1)
    ids = development_ids(partitions(root))
    verify(root / "data.zip", FILES["data.zip"])
    out.mkdir(exist_ok=True, parents=True)
    if any(out.iterdir()):
        raise FileExistsError("Choose an empty four-mask output directory")
    spec = specification()
    arrays = extract(load_cases(root, DEV), ids, workers)
    if spec != specification():
        raise ValueError("Source changed during feature extraction")
    np.savez(out / "features.npz", **arrays)
    meta = dict(revision=revision(), inputs=spec, case_ids=ids, python=platform.python_version(),
                numpy=np.__version__, pillow=PIL.__version__, opencv=cv.__version__,
                filtered_training_images=int(arrays["filtered"].sum()),
                features_sha256=digest(out / "features.npz"))
    (out / "features.json").write_text(json.dumps(meta, indent=2) + "\n")


def read_features(out, ids):
    meta = json.loads((out / "features.json").read_text())
    path = out / "features.npz"
    if (meta["inputs"] != specification() or meta["case_ids"] != ids
            or meta["features_sha256"] != digest(path)):
        raise ValueError("Feature cache or its inputs changed")
    shapes = dict(originals=(DEV, 4, len(INPUTS)), altered=(TRAIN, 8, len(INPUTS)),
                  retention=(TRAIN, 8), filtered=(TRAIN,))
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in shapes}
    for name, shape in shapes.items():
        if arrays[name].shape != shape or not np.isfinite(arrays[name]).all():
            raise ValueError(f"Bad development array {name}")
    if arrays["filtered"].dtype != bool or not arrays["filtered"].any():
        raise ValueError("No usable filtered training images")
    return arrays


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    prepare(args.data, args.out, args.workers)
