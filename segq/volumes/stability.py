"""Stability against the full ranking and selection quality on retained candidates."""

from collections import defaultdict
from math import fsum

import numpy as np

from .data import table
from .ranking import metrics, scenarios


def _trials(path, scores):
    """Read frozen scores in original coordinates, with each candidate counted once."""
    with np.load(path, allow_pickle=False) as archive:
        methods = archive["methods"].tolist()
        labels = archive["labels"].tolist()
        members = archive["members"].tolist()
        values = archive["scores"]
    if len(methods) != len(scores) or set(methods) != set(scores):
        raise ValueError(f"Methods differ from frozen full scores in {path}")
    full = np.asarray([scores[name] for name in methods], dtype=float)
    if values.shape != (len(labels), *full.shape) or not np.array_equal(values[0], full):
        raise ValueError(f"Scenario scores differ from full run in {path}")
    for kind, members_csv, row, expected in zip(
            labels, members, values, scenarios(full.shape[1]), strict=True):
        idx = tuple(map(int, members_csv.split(",")))
        if (kind, idx) != expected:
            raise ValueError(f"Unexpected scenario {kind} {idx} in {path}")
        # A duplicate changes the peer votes, never the number of eligible files.
        keep = np.zeros(full.shape[1], dtype=bool)
        keep[list(idx)] = True
        if not np.isnan(row[:, ~keep]).all() or not np.isfinite(row[:, keep]).all():
            raise ValueError(f"Scenario membership mismatch in {path}")
        yield kind, methods, keep, row[:, keep], full[:, keep], full.max(axis=1)


def _trial(score, target, *, eligible=None):
    """For stability, the target is the original method's restricted ordering."""
    m = metrics(score, target)
    row = {name: m[name] for name in ("top1", "tau", "rho", "pair_accuracy")}
    row.update(tie_rate=int(m["ties"] > 1), mean_ties=m["ties"])
    if eligible is None:
        row.update(dice=m["dice"], gap=m["gap"], best=float(target.max()))
    else:
        row["winner_loss"] = 1 - m["top1"] if eligible else None
    return row


def _average(rows, *, dataset=False):
    """Average available entries, counting both eligible scenarios and ROIs."""
    result = dict(n_rois=len(rows) if dataset else 1,
                  n_scenarios=sum(r["n_scenarios"] for r in rows) if dataset else len(rows))
    for name in ("top1", "tau", "rho", "pair_accuracy", "tie_rate", "mean_ties",
                 "winner_loss", "dice", "gap", "best"):
        if name not in rows[0]:
            continue
        values = [r[name] for r in rows if r[name] is not None]
        result[name] = fsum(values) / len(values) if values else None
        if name in ("tau", "rho", "pair_accuracy", "winner_loss"):
            count = "eligible" if name == "winner_loss" else "n_" + name
            result[count] = sum(r[count] for r in rows) if dataset else len(values)
            roi_count = "rois_eligible" if name == "winner_loss" else "rois_" + name
            result[roi_count] = len(values) if dataset else int(bool(values))
    return result


def summarize(run, results, targets, out):
    """Write per-ROI and equal-ROI summaries of the frozen perturbations.

    results comes from run.verify(). targets maps only evaluated ROIs to their
    candidate Dice in the original order. Undefined means appear as empty cells.
    """
    if not results or not targets.keys() <= results.keys():
        raise ValueError("Expected frozen ROIs and a subset of aligned targets")
    tables = {"stability": [], "robustness": []}
    for roi, entry in sorted(results.items()):
        target = None
        if roi in targets:
            target = np.asarray(targets[roi], dtype=float)
            if (target.shape != (len(entry["masks"]),) or not np.isfinite(target).all()
                    or np.any((target < 0) | (target > 1))):
                raise ValueError(f"Invalid candidate Dice for {roi}")
        groups = defaultdict(list)
        path = run / "blind" / roi / "scenarios.npz"
        for kind, methods, keep, now, original, maxima in _trials(path, entry["scores"]):
            if target is not None:
                truth = target[keep]
                groups["robustness", kind, "uniform"].append(_trial(np.zeros_like(truth), truth))
            for i, method in enumerate(methods):
                eligible = original[i].max() == maxima[i]
                groups["stability", kind, method].append(
                    _trial(now[i], original[i], eligible=eligible))
                if target is not None:
                    groups["robustness", kind, method].append(_trial(now[i], truth))
        for (name, kind, method), trials in groups.items():
            tables[name].append(dict(roi=roi, kind=kind, method=method, **_average(trials)))

    summaries = {}
    for name, rows in tables.items():
        grouped = defaultdict(list)
        for row in rows:
            grouped[row["kind"], row["method"]].append(row)
        summaries[name] = [
            dict(kind=kind, method=method, **_average(group, dataset=True))
            for (kind, method), group in grouped.items()
        ]
        if rows:
            table(out / f"{name}.csv", rows)
            table(out / f"{name}_summary.csv", summaries[name])
    return summaries
