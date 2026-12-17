"""Fit and freeze one four-mask ranker. Only supervised fitting accepts training answers."""

import argparse
import csv
import hashlib
import json
from itertools import islice
from pathlib import Path

import joblib
import numpy as np
import sklearn

from .download import ROOT
from .evaluate import answer_slots
from .fibsem import SLOTS
from .four_data import (DEV, OUTPUT, TRAIN, development_ids, read_features, sources,
                        specification)
from .four_models import (METHODS, PARAMS, SELF, SUPERVISED, fit_self, fit_supervised,
                          scores)
from .rank import digest, revision, write_rows
from .scoring import ranks
from .split import SPLIT_FILE, partitions


def targets(path, ids):
    """Read exactly the training prefix, retaining only proofread flags."""
    if len(ids) != TRAIN:
        raise ValueError("Expected the training prefix")
    answers = answer_slots(path, ids)
    return np.array([[answers[cid] == s for s in SLOTS] for cid in ids])


def target_hash(flags):
    return hashlib.sha256(flags.astype(np.uint8).tobytes()).hexdigest()


def batches():
    with SPLIT_FILE.open(newline="") as stream:
        return np.array([r["batch"] for r in islice(csv.DictReader(stream), TRAIN)])


def predictions(data, batch, flags=None):
    """Always fit on training indices. Omit an entire batch for each training check."""
    x = data["originals"]
    if len(x) != DEV or len(batch) != TRAIN or (flags is not None and len(flags) != TRAIN):
        raise ValueError("Unexpected development or training size")

    def fit(indices):
        if flags is None:
            return fit_self(x[indices], data["altered"][indices], data["retention"][indices])
        return fit_supervised(x[indices], flags[indices])

    full = fit(np.arange(TRAIN))
    primary = scores(full, x)
    check = np.full_like(primary, np.nan)
    for held in np.unique(batch):
        te = np.flatnonzero(batch == held)
        check[te] = scores(fit(np.flatnonzero(batch != held)), x[te])
    check[TRAIN:] = scores(fit(np.flatnonzero(data["filtered"])), x[TRAIN:])
    return full, primary, check


def export_rows(ids, primary, check):
    if any(v.shape != (DEV, 4) or not np.isfinite(v).all() for v in (primary, check)):
        raise ValueError("Incomplete scores")
    for i, cid in enumerate(ids):
        main_rank, check_rank = ranks(primary[i]), ranks(check[i])
        for j, slot in enumerate(SLOTS):
            yield dict(case_id=cid, split="train" if i < TRAIN else "validation",
                       candidate_id=slot, score=primary[i, j], rank=main_rank[j],
                       check="held_batch" if i < TRAIN else "filtered",
                       check_score=check[i, j], check_rank=check_rank[j])


def design():
    return dict(preparation=specification(), model_params=PARAMS,
                source_sha256=sources("four_run.py"))


def run(root, out, method, train_key=None):
    if method not in METHODS or (method == SUPERVISED) != (train_key is not None):
        raise ValueError("Only supervised training requires --train-key")
    ids = development_ids(partitions(root))
    data = read_features(out, ids)
    flags = None if method == SELF else targets(train_key, ids[:TRAIN])
    path = out / (method + ".csv")
    meta = path.with_suffix(".json")
    weights = path.with_suffix(".joblib")
    if any(p.exists() for p in (path, meta, weights)):
        raise FileExistsError("Choose a fresh run directory")
    spec = design()
    model, primary, check = predictions(data, batches(), flags)
    write_rows(path, list(export_rows(ids, primary, check)))
    joblib.dump(model, weights, compress=3)
    manifest = dict(method=method, revision=revision(), design=spec, sklearn=sklearn.__version__,
                    features_manifest_sha256=digest(out / "features.json"),
                    training_flags_sha256=None if flags is None else target_hash(flags),
                    rankings_sha256=digest(path))
    meta.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Saved {method} rankings for {len(ids)} cases")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("--data", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--train-key", type=Path)
    args = parser.parse_args()
    run(args.data, args.out, args.method, args.train_key)
