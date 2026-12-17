"""Evaluate training-free E2 selection and E3 review on a public FIB-SEM split.

The key identifies which TIFF to withhold. Scoring and export use the remaining
three predictions in manifest order, renamed A–C. Only then is the reference
TIFF decoded. Metrics share credit across tied winners and tied cutoff tiles.
The exported queues use row-major order for ties. The directed results also
report coverage for the exact coordinates in tiles.csv.
"""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .download import FILES, ROOT, verify
from .evaluate import answer_slots, mean_defined
from .fibsem import CLASSES, SHAPE, SLOTS, _read_tiff
from .rank import write_rows
from .review import BUDGET, TILE, tile_totals
from .scoring import dice
from .spatial_disagreement import global_map, tiles
from .spatial_predict import export_case, manifest, output_tables, queue_indices, read_trio
from .split import SIZES, partitions

TILE_COUNT = SHAPE[0] * SHAPE[1] // TILE**2
REVIEW_AREA = BUDGET / TILE_COUNT
BUDGETS = (.01, .05, REVIEW_AREA, .10, .20)
RECALL = np.linspace(0, 1, 101)


def ground_truth_errors(mask, reference):
    """Evaluation target. Every mismatch counts once, including background."""
    if mask.ndim != 2 or mask.shape != reference.shape:
        raise ValueError("Expected aligned 2D labels")
    return mask != reference


def measure(scores, errors, shared, reference, size=1, budgets=BUDGETS):
    """Score one winner at fixed area fractions, with uniform tie breaking.

    Every wrong pixel inherits the priority of its review unit. For a unit
    tied over ranks [a, b), expected inclusion is clip((budget - a)/(b - a)).
    Only the ranks of erroneous pixels are needed, even for pixel-wise AP.
    """
    if (not isinstance(size, (int, np.integer)) or size < 1 or scores.ndim != 2
            or not scores.size or not np.isfinite(scores).all()
            or not len(budgets) or not all(0 < frac <= 1 for frac in budgets)
            or errors.shape != tuple(d * size for d in scores.shape)
            or errors.shape != reference.shape or errors.shape != shared.shape):
        raise ValueError("Invalid budget, scores or alignment")
    y, x = np.nonzero(errors)
    labels = reference[y, x]
    unanimous = shared[y, x].astype(bool, copy=False)
    ordered = np.sort(scores, axis=None)
    positives = scores[y // size, x // size]
    a = ordered.size - np.searchsorted(ordered, positives, side="right")
    b = ordered.size - np.searchsorted(ordered, positives, side="left")
    areas = np.asarray(budgets) * ordered.size
    weights = np.clip((areas[:, None] - a) / (b - a), 0, 1)

    def coverage(row):
        return row.mean(axis=1) if row.shape[1] else np.full(len(areas), np.nan)

    result = dict(coverage=coverage(weights), precision=weights.sum(1) / (areas * size**2),
                  shared=coverage(weights[:, unanimous]),
                  classes=np.stack([coverage(weights[:, labels == k]) for k in range(len(CLASSES))]))
    if size == 1:
        # A score threshold includes its entire tie group. The precision at
        # each positive's threshold contributes 1/n_positive to stepwise AP.
        if positives.size:
            p = np.sort(positives)[::-1]
            true_positives = p.size - np.searchsorted(p[::-1], p)
            reviewed = ordered.size - np.searchsorted(ordered, p)
            precision = true_positives / reviewed
            # Use integer arithmetic at exact percent boundaries.
            indices = np.maximum(0, (np.arange(101) * p.size + 99) // 100 - 1)
            result.update(auprc=precision.mean(), pr=precision[indices])
        else:
            result.update(auprc=np.nan, pr=np.full(RECALL.shape, np.nan))
    return result


def _average(rows):
    """Average winners within each image, then images. Skip undefined denominators."""
    if isinstance(rows[0], dict):
        return {key: _average([row[key] for row in rows]) for key in rows[0]}
    values = np.ma.masked_invalid(np.asarray(rows, dtype=float))
    return np.asarray(np.ma.filled(values.mean(axis=0), np.nan))


def assess(case, selected, ordinary, reference):
    """Measure a fixed selection. Each image has unit weight regardless of ties."""
    if (reference.shape != case.image.shape or reference.dtype != np.uint8
            or reference.max() >= len(CLASSES)):
        raise ValueError("Expected an aligned uint8 reference with labels 0–4")
    masks = case.masks
    quality = np.array([dice(mask, reference) for mask in masks])
    # A missing foreground Dice leaves the comparison undefined.
    credit = (float(np.mean(quality[list(selected)] == quality.max()))
              if np.isfinite(quality).all() else None)
    shared = (masks[0] != reference) & (masks == masks[0]).all(0)
    winners, class_counts = [], []
    for index, directed in selected.items():
        errors = ground_truth_errors(masks[index], reference)
        class_counts.append(np.bincount(reference[errors], minlength=len(CLASSES)))
        result = {}
        for name, layer in (("ordinary", ordinary), ("directed", directed)):
            scores = tiles(layer)
            result[name] = dict(pixels=measure(layer, errors, shared, reference),
                                tiles=measure(scores, errors, shared, reference, TILE))
            if name == "directed":
                counts = tile_totals(errors).ravel()
                hits = counts[queue_indices(scores)].sum()
                result[name]["exported_tile_coverage"] = hits / counts.sum() if counts.any() else np.nan
        winners.append(result)
    return dict(case_id=case.image_id, top1=credit, winners=len(selected),
                shared_pixels=int(shared.sum()), wrong_by_class=_average(class_counts),
                methods=_average(winners))


def summarize(rows, split):
    """Average over images with defined denominators, including for tied winners."""
    classes = np.stack([r["wrong_by_class"] for r in rows])
    credits = [r["top1"] for r in rows if r["top1"] is not None]
    methods = _average([r["methods"] for r in rows])
    i = BUDGETS.index(REVIEW_AREA)
    for result in methods.values():
        result["pixels"]["pr"] = np.column_stack((RECALL, result["pixels"]["pr"]))
        coverage = result["tiles"]["coverage"][i].item()
        result["tile_coverage"] = coverage if np.isfinite(coverage) else None
    exported = methods["directed"]["exported_tile_coverage"].item()
    methods["directed"]["exported_tile_coverage"] = exported if np.isfinite(exported) else None
    return dict(split=split, batch={"train": "01–05", "validation": "06", "test": "07"}[split],
                images=len(rows), tied_images=sum(r["winners"] > 1 for r in rows),
                selection=dict(credit=sum(credits), valid_images=len(credits), top1=mean_defined(credits)),
                shared_images=sum(r["shared_pixels"] > 0 for r in rows),
                class_images=(classes > 0).sum(0).tolist(), classes=CLASSES,
                mean_wrong_by_class=classes.mean(axis=0).tolist(),
                mean_shared_pixels=float(np.mean([r["shared_pixels"] for r in rows])),
                error_images=int((classes.sum(1) > 0).sum()), budgets=BUDGETS,
                tile_size=TILE, tile_budget=BUDGET, tiles_per_image=TILE_COUNT, methods=methods)


def _table(rows):
    i = BUDGETS.index(REVIEW_AREA)
    for row in rows:
        for name, result in row["methods"].items():
            values = dict(case_id=row["case_id"], winners=row["winners"], top1=row["top1"],
                          method=name, wrong_pixels=row["wrong_by_class"].sum(),
                          shared_pixels=row["shared_pixels"], pixel_ap=result["pixels"]["auprc"].item(),
                          tile_coverage=result["tiles"]["coverage"][i],
                          exported_tile_coverage=result.get("exported_tile_coverage"),
                          tile_shared_coverage=result["tiles"]["shared"][i])
            yield {k: v if v is None or isinstance(v, str) or np.isfinite(v) else ""
                   for k, v in values.items()}


def save(path, summary, rows):
    """Use empty CSV fields and JSON null where a denominator is zero."""
    write_rows(path / "evaluation.csv", list(_table(rows)))
    output = path / "evaluation.json"
    tmp = output.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(summary, default=lambda a: np.ma.masked_invalid(a).tolist(),
                              allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")
    tmp.replace(output)


def evaluate(root, out, split="validation"):
    groups = partitions(root)
    ids = [cid for cid, group in groups.items() if group == split]
    if not ids:
        raise ValueError("Expected an existing partition")
    rows = manifest(root, SLOTS)
    if [r["image_id"] for r in rows] != list(groups):
        raise ValueError("Unexpected manifest order")
    for name in ("data.zip", "key.csv"):
        verify(root / name, FILES[name])
    end = list(groups).index(ids[-1]) + 1
    answers = answer_slots(root / "key.csv", list(groups)[:end])
    outcomes = []
    with ZipFile(root / "data.zip") as archive, output_tables(out) as writers:
        for row in rows:
            cid = row["image_id"]
            if groups[cid] != split:
                continue
            omit = answers[cid]
            case = read_trio(archive, row, SLOTS.replace(omit, ""))
            if case.image.shape != SHAPE:
                raise ValueError(f"{cid} has unexpected image dimensions")
            selected = export_case(case, writers)
            ordinary = global_map(case.masks)
            reference = _read_tiff(archive, row["label_" + omit])
            outcomes.append(assess(case, selected, ordinary, reference))
    summary = summarize(outcomes, split)
    save(out, summary, outcomes)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT)
    parser.add_argument("--split", choices=SIZES, default="validation")
    parser.add_argument("--out", type=Path, required=True, help="New or empty output directory")
    args = parser.parse_args()
    summary = evaluate(args.data, args.out, args.split)
    print(f"{args.split} E2 credit {summary['selection']['credit']}/"
          f"{summary['selection']['valid_images']} with {summary['tied_images']} tied images")
    for name, method in summary["methods"].items():
        value = method["tile_coverage"]
        coverage = f"{value:.2%}" if value is not None else "undefined"
        print(f"E3 {name} coverage at {BUDGET}/{TILE_COUNT} tiles with fractional ties {coverage}")
    exported = summary["methods"]["directed"]["exported_tile_coverage"]
    coverage = f"{exported:.2%}" if exported is not None else "undefined"
    print(f"E3 directed coverage of exported tiles with row-major ties {coverage}")
