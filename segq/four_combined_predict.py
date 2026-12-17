"""Rank unseen FIB-SEM quartets from data.csv and data.zip without an answer key."""

import argparse
import csv
from pathlib import Path

import joblib
import numpy as np

from .fibsem import load_cases
from .four_combined import prediction_rows
from .rank import write_rows
from .scoring import disagreement


def run(root, model_path, out, *, limit=None, maps=False):
    """Run a trusted local model on all manifest rows or a selected prefix."""
    if limit is None:
        with (root / "data.csv").open(newline="", encoding="utf-8-sig") as src:
            limit = sum(1 for _ in csv.DictReader(src))
    if limit < 1:
        raise ValueError("Provide at least one image to rank")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Choose an empty output directory")
    model = joblib.load(model_path)
    if maps:
        (out / "maps").mkdir()
    rows, paths = [], []
    for index, case in enumerate(load_cases(root, limit), 1):
        prediction = model.predict(case.image, case.masks)
        rows.extend(prediction_rows(case.image_id, prediction))
        if maps:
            path = f"maps/{index:06d}.npz"
            np.savez_compressed(out / path, disagreement=disagreement(case.masks))
            paths.append(dict(case_id=case.image_id, path=path))
    write_rows(out / "rankings.csv", rows)
    if maps:
        write_rows(out / "maps.csv", paths)
    return limit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Trusted local joblib model only")
    parser.add_argument("--data", type=Path, required=True, help="Directory with data.csv and data.zip")
    parser.add_argument("--out", type=Path, required=True, help="New or empty output directory")
    parser.add_argument("--limit", type=int, help="Score only the first N images")
    parser.add_argument("--maps", action="store_true", help="Save four-mask disagreement maps")
    args = parser.parse_args()
    count = run(args.data, args.model, args.out, limit=args.limit, maps=args.maps)
    print(f"Ranked {count} images in {args.out / 'rankings.csv'}")
