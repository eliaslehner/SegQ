"""Fit the combined ranker and freeze only out-of-sample four-mask predictions."""

import argparse
import csv
import json
import platform
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations, islice
from pathlib import Path

import cv2 as cv
import joblib
import numpy as np
import PIL
import scipy
import sklearn

from . import four_combined as model
from .download import FILES, ROOT, verify
from .fibsem import SLOTS, load_cases
from .four_data import DEV, TRAIN, development_ids, similarity_filter, sources, specification
from .four_run import batches, target_hash, targets
from .rank import digest, revision, write_rows
from .split import partitions

OUTPUT = Path("runs/four-combined")
PAIRS = tuple(combinations(range(4), 2))


def design():
    return dict(base=specification(), quality_features=list(model.four_quality.INPUTS),
                classifier=model.PARAMS, regressor=model.TREE_PARAMS,
                ridge_alpha=model.RIDGE_ALPHA, tree_weight=model.TREE_WEIGHT,
                source_sha256=sources("four_run.py", "four_quality.py", "four_combined.py",
                                      "four_combined_run.py"))


def _extract(case):
    x, overlap = model.features(case.image, case.masks)
    thumb = cv.resize(case.image.astype(np.float32), (48, 32), interpolation=cv.INTER_AREA)
    return case.image_id, x, overlap, thumb.ravel()


def extract(cases, ids, workers):
    """Keep only one group of full-resolution images in memory at a time."""
    data = []
    cases = iter(cases)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while chunk := list(islice(cases, workers)):
            data.extend(pool.map(_extract, chunk))
    if [row[0] for row in data] != ids:
        raise ValueError("Unexpected development image order")
    _, x, overlaps, thumbnails = zip(*data)
    return np.stack(x), np.stack(overlaps), similarity_filter(thumbnails, TRAIN)


def predictions(x, overlaps, flags, batch, filtered):
    """Keep the saved 125-image fit separate from the six diagnostic refits."""
    if (len(x) != DEV or len(overlaps) != DEV or flags.shape != (TRAIN, 4)
            or batch.shape != (TRAIN,) or filtered.shape != (TRAIN,)
            or filtered.dtype != bool or not filtered.any()):
        raise ValueError("Unexpected train or validation inputs")

    def fit(indices):
        return model.fit(x[indices], flags[indices], overlaps[indices])

    full = fit(np.arange(TRAIN))
    held = [None] * TRAIN
    for group in np.unique(batch):
        test = np.flatnonzero(batch == group)
        fitted = fit(np.flatnonzero(batch != group))
        for i, result in zip(test, fitted.predict_features(x[test]), strict=True):
            held[i] = result
    validation = full.predict_features(x[TRAIN:])
    strict = fit(np.flatnonzero(filtered)).predict_features(x[TRAIN:])
    return full, dict(held_batch=held, validation=validation, filtered=strict)


def splits(ids):
    return {"held_batch": ids[:TRAIN], "validation": ids[TRAIN:], "filtered": ids[TRAIN:]}


def ranking_rows(ids, results):
    for split, cases in splits(ids).items():
        for cid, prediction in zip(cases, results[split], strict=True):
            for row in model.prediction_rows(cid, prediction):
                yield dict(split=split, **row)


def run(root, out, train_key, workers=2):
    ids = development_ids(partitions(root))
    out.mkdir(exist_ok=True, parents=True)
    if any(out.iterdir()):
        raise FileExistsError("Choose an empty combined run directory")
    spec = design()
    verify(root / "data.zip", FILES["data.zip"])
    cv.setNumThreads(1)
    x, overlaps, filtered = extract(load_cases(root, DEV), ids, workers)
    # Only the training prefix supplies labels. No held-out identity enters extraction.
    flags = targets(train_key, ids[:TRAIN])
    fitted, results = predictions(x, overlaps, flags, batches(), filtered)
    if spec != design():
        raise ValueError("Source changed during training")
    write_rows(out / "rankings.csv", list(ranking_rows(ids, results)))
    write_rows(out / "overlaps.csv", [
        dict(case_id=cid, **{SLOTS[i] + SLOTS[j]: matrix[i, j] for i, j in PAIRS})
        for cid, matrix in zip(ids, overlaps, strict=True)
    ])
    joblib.dump(fitted, out / "model.joblib", compress=3)
    manifest = dict(revision=revision(), design=spec, training_flags_sha256=target_hash(flags),
                    filtered_training_images=int(filtered.sum()),
                    sha256={name: digest(out / name) for name in
                            ("rankings.csv", "overlaps.csv", "model.joblib")},
                    python=platform.python_version(), numpy=np.__version__, pillow=PIL.__version__,
                    scipy=scipy.__version__, opencv=cv.__version__, sklearn=sklearn.__version__)
    (out / "freeze.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def read_frozen(out, ids):
    """Audit the exported tables without deserializing or requiring the trained model."""
    meta = json.loads((out / "freeze.json").read_text())
    if meta["design"] != design():
        raise ValueError("Source or training specification changed")

    def table(name):
        path = out / name
        if digest(path) != meta["sha256"][name]:
            raise ValueError(f"Changed {name}")
        with path.open(newline="") as stream:
            return list(csv.DictReader(stream))

    rows = table("rankings.csv")
    expected = [(s, cid, slot) for s, cases in splits(ids).items() for cid in cases for slot in SLOTS]
    if [(r["split"], r["case_id"], r["candidate_id"]) for r in rows] != expected:
        raise ValueError("Incomplete or reordered rankings")
    for start in range(0, len(rows), 4):
        p, q, rank = (np.array([float(r[k]) for r in rows[start:start + 4]])
                      for k in ("proofread_score", "estimated_miou", "rank"))
        if not np.array_equal(rank, model.combined_ranks(p, q)):
            raise ValueError("Ranks do not match combined scores")

    pairs = table("overlaps.csv")
    if [r["case_id"] for r in pairs] != ids:
        raise ValueError("Incomplete or reordered pairwise overlaps")
    overlaps = np.tile(np.eye(4), (len(ids), 1, 1))
    for i, j in PAIRS:
        values = [float(r[SLOTS[i] + SLOTS[j]]) for r in pairs]
        overlaps[:, i, j] = overlaps[:, j, i] = values
    if not np.all((0 <= overlaps) & (overlaps <= 1)):
        raise ValueError("Invalid pairwise mIoUs")
    return rows, overlaps, meta["training_flags_sha256"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--train-key", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    run(args.data, args.out, args.train_key, args.workers)
    print(f"Saved combined model and frozen predictions to {args.out}")
