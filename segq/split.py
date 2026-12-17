"""Fixed batch split for Zenodo 24786597. No candidate identity or key is needed."""

import csv
from collections import Counter
from pathlib import Path, PurePosixPath

from .download import FILES, ROOT, verify
from .fibsem import SLOTS

SPLIT_FILE = Path(__file__).resolve().parents[1] / "splits" / "fibsem.csv"
SEED = 20261215
SIZES = {"train": 125, "validation": 25, "test": 19}
BATCHES = {f"batch_{i:02}": name for i, name in enumerate(
    ["train"] * 5 + ["validation", "test"], start=1
)}


def assignments(rows):
    """Derive groups from batch paths, checking aligned candidates and CSV order."""
    result = []
    for index, row in enumerate(rows, start=1):
        case_id = row["image_id"]
        paths = [PurePosixPath(row[col]) for col in ["image", *("label_" + s for s in SLOTS)]]
        groups = {p.parts[2] for p in paths}
        if len(groups) != 1 or not groups <= BATCHES.keys():
            raise ValueError(f"{case_id} has unknown or mixed batches")
        batch = groups.pop()
        if case_id != f"img_{index:04}" or any(p.stem != case_id for p in paths):
            raise ValueError(f"Unexpected image order or paths for {case_id}")
        result.append(dict(case_id=case_id, batch=batch, split=BATCHES[batch]))
    labels = [r["split"] for r in result]
    if labels != [name for name, count in SIZES.items() for _ in range(count)]:
        raise ValueError("Unexpected split sizes or non-contiguous partitions")
    return result


def partitions(root=ROOT, path=SPLIT_FILE):
    verify(root / "data.csv", FILES["data.csv"])
    with (root / "data.csv").open(newline="", encoding="utf-8-sig") as src:
        expected = assignments(csv.DictReader(src))
    with path.open(newline="") as src:
        if list(csv.DictReader(src)) != expected:
            raise ValueError("Split file does not match the dataset batches")
    return {r["case_id"]: r["split"] for r in expected}


if __name__ == "__main__":
    print(dict(Counter(partitions().values())))
