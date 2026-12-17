"""Audit the small committed results bundle without TIFFs or third-party packages."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def check(folder):
    frozen = json.loads((folder/"freeze.json").read_text())
    inputs = json.loads((folder/"inputs.json").read_text())
    if (frozen["dataset"], frozen["pilot"]) != (inputs["dataset"], inputs["pilot"]):
        raise ValueError("Mismatched dataset")
    expected = {"cryo": (47,8), "placenta": (20,10)}
    count, k = expected[frozen["dataset"]]
    if frozen["pilot"]:
        count = 1
    cases = inputs["cases"]
    if len(cases) != count:
        raise ValueError("Incorrect number of ROIs")
    submission = folder/"submission"
    if {p.name for p in submission.iterdir()} != {roi+".csv" for roi in cases}:
        raise ValueError("Unexpected submission files")
    with (folder/"rankings.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != count*k:
        raise ValueError("Incorrect candidate count")
    for roi, files in cases.items():
        local = [r for r in rows if r["roi"] == roi]
        scores = {r["file"]: float(r[frozen["settings"]["primary"]]) for r in local}
        if len(local) != k or len(scores) != k or sorted(scores) != sorted(files["masks"]):
            raise ValueError(f"{roi} has duplicated or invalid variants")
        order = sorted(scores, key=lambda p: (-scores[p], p))
        if [r["file"] for r in local] != order:
            raise ValueError(f"Incorrect internal order for {roi}")
        with (submission/(roi+".csv")).open(newline="") as f:
            if list(csv.reader(f, strict=True)) != [["file"]] + [[Path(p).name] for p in order]:
                raise ValueError(f"Incorrect columns or order for {roi}")
    for path in [folder/"inputs.json", folder/"rankings.csv", *submission.iterdir()]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != frozen["files"][str(path.relative_to(folder))]:
            raise ValueError(f"Changed file {path}")
    print(f"{folder.name} verified · {count} ROIs · {count*k} original files")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", type=Path, nargs="+")
    for source in p.parse_args().folders:
        check(source)
