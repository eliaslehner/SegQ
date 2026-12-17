"""Compare a verified recapture ranking with published native-grid Dice targets."""

import argparse
import csv
from pathlib import Path

from .data import digest, dump, load, table
from .evaluate import benchmark, summary
from .recapture_run import verify

# Public reference roster. This information belongs only in the evaluator.
REFERENCES = {
    "cryo": ("CryoET008", "CryoET020", "CryoET024", "CryoET030", "CryoET042"),
    "placenta": ("WL011", "WL019"),
}
FIELDS = ("dice", "matched_dice", "surface_dice")


def _targets(path, dataset, results):
    groups = {roi: [] for roi in REFERENCES[dataset]}
    with path.open(newline="") as stream:
        rows = csv.DictReader(stream, strict=True)
        header = rows.fieldnames or []
        if len(set(header)) != len(header) or not {"roi", "index", "file", *FIELDS} <= set(header):
            raise ValueError("Invalid target columns")
        for row in rows:
            roi = row["roi"]
            if roi not in groups or None in row or None in row.values():
                raise ValueError("Unexpected target row")
            masks = results[roi]["masks"]
            i = len(groups[roi])
            if (i >= len(masks) or row["index"] != str(i)
                    or row["file"] != Path(masks[i]).name):
                raise ValueError(f"Target order or filename mismatch in {roi}")
            values = {key: float(row[key]) for key in FIELDS}
            if not all(0 <= v <= 1 for v in values.values()):
                raise ValueError(f"Invalid target Dice in {roi}")
            groups[roi].append(dict(file=row["file"], **values))
    for roi, candidates in groups.items():
        if len(candidates) != len(results[roi]["masks"]):
            raise ValueError(f"Incomplete targets for {roi}")
    return groups


def evaluate(bundle, baseline, out):
    frozen, results = verify(bundle)
    dataset = frozen["dataset"]
    source = digest(baseline / "freeze.json")
    parent = load(baseline / "freeze.json")
    if (frozen["pilot"] or parent["pilot"] or dataset != parent["dataset"]
            or source != frozen["source_sha256"]):
        raise ValueError("Expected the complete matching baseline")
    inputs = digest(baseline / "inputs.json")
    if inputs != parent["files"]["inputs.json"] or inputs != frozen["files"]["inputs.json"]:
        raise ValueError("Input manifest mismatch")
    evaluation = baseline / "evaluation"
    if load(evaluation / "audit.json")["freeze_sha256"] != source:
        raise ValueError("Baseline evaluation belongs to another freeze")

    path = evaluation / "targets.csv"
    groups = _targets(path, dataset, results)
    methods = []
    for roi, candidates in groups.items():
        outcome = dict(candidates=candidates, dice=[c["dice"] for c in candidates])
        methods.extend(benchmark(roi, results[roi], outcome))
    fields = ("top1", "tau", "rho", "pair_accuracy", "dice", "gap", "first_dice",
              "first_hit", "surface_dice")
    out.mkdir(parents=True, exist_ok=False)
    table(out / "metrics.csv", methods)
    table(out / "native.csv", summary(methods, fields))
    dump(out / "audit.json", dict(
        dataset=dataset, freeze_sha256=digest(bundle / "freeze.json"), source_sha256=source,
        inputs_sha256=inputs, targets_sha256=digest(path),
        files={name: digest(out / name) for name in ("metrics.csv", "native.csv")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "baseline", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.bundle, args.baseline, args.out)
