"""One ordered file column. Internal tables retain ties and all raw scores."""
import csv
from pathlib import Path

import numpy as np


def order(scores, paths):
    if len(paths) != len(scores) or not np.isfinite(scores).all():
        raise ValueError("Incomplete scores")
    return sorted(range(len(paths)), key=lambda i: (-scores[i], paths[i]))


def expected(cases, results, method, grouping="roi", style="basename"):
    if grouping not in ("roi", "dataset") or style not in ("basename", "relative", "archive"):
        raise ValueError("Unknown format")
    if set(cases) != set(results):
        raise ValueError("ROI coverage mismatch")
    files = {}
    for roi, case in sorted(cases.items()):
        masks = case["masks"]
        if masks != results[roi]["masks"] or len(masks) != len(set(masks)):
            raise ValueError(f"{roi} has unexpected variants")
        scores = results[roi]["scores"][method]
        key = roi if grouping == "roi" else "ranking"
        for i in order(scores, masks):
            name = masks[i]
            if style == "basename":
                name = Path(name).name
            elif style == "relative":
                name = name.split("/", 1)[1]
            files.setdefault(key+".csv", []).append(name)
    return files


def validate(folder, cases, results, method, grouping="roi", style="basename"):
    want = expected(cases, results, method, grouping, style)
    if {p.name for p in folder.iterdir()} != set(want):
        raise ValueError("Unexpected submission files")
    for file, names in want.items():
        with (folder / file).open(newline="") as f:
            rows = list(csv.reader(f, strict=True))
        if len(set(names)) != len(names) or rows != [["file"], *[[n] for n in names]]:
            raise ValueError(f"Invalid columns, membership or ranking in {file}")


def export(folder, cases, results, method, grouping="roi", style="basename"):
    files = expected(cases, results, method, grouping, style)
    folder.mkdir(parents=True, exist_ok=False)
    for file, rows in files.items():
        with (folder / file).open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["file"])
            writer.writerows([row] for row in rows)
    validate(folder, cases, results, method, grouping, style)
