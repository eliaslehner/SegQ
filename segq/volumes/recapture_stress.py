"""Repeatable, synthetic tests of the overlap model's assumptions.

Voxels are exchangeable here. These are checks on sets and error dependence,
not simulations of microscopy or estimates of performance on new images.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from .ranking import metrics
from .recapture import estimate

SEED = 42
EXTRA = ("variable_loss", "nested_covers", "shared_additions")
CONDITIONS = ("nested_2", "nested_3", "shared_loss", "mixed_only", *EXTRA)


def panel(condition, seed):
    """Generate an edited panel in random order, with a separate binary target.

    The first 5–50% of 8,192 voxels are foreground. The two-family and
    shared-loss cases use identical draws apart from a common missed quarter
    of the target in every thinning. Other predictions can still detect it.
    """
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition {condition}")
    rng = np.random.default_rng(seed)
    size = 8192
    n = int(size * rng.uniform(.05, .50))
    truth = np.arange(size) < n
    masks = []
    missed = n // 4 if condition == "shared_loss" else 0
    if condition in ("variable_loss", "nested_covers"):
        missed = int(n * rng.uniform(.05, .45))
    if condition != "mixed_only":
        for _ in range(3 if condition == "nested_3" else 2):
            # One random ordering per family. The smaller draw is a subset
            # of the larger one. Across families these orderings are independent.
            order = rng.permutation(n)
            for keep in (rng.uniform(.45, .65), rng.uniform(.70, .95)):
                mask = np.zeros(size, dtype=bool)
                mask[order[:int(n * keep)]] = True
                mask[:missed] = False
                masks.append(mask)

    # Size additions relative to foreground so low prevalence need not
    # force very low precision. Every candidate has at least one error.
    for i in range(8 if condition == "mixed_only" else 4):
        mask = truth.copy()
        if condition == "mixed_only" or i < 2:
            mask[rng.choice(n, int(n * rng.uniform(.05, .40)), replace=False)] = False
        extra = int(n * rng.uniform(.05, .45))
        mask[n + rng.choice(size - n, extra, replace=False)] = True
        masks.append(mask)
    if condition == "nested_covers":
        # Remove the independent pair of background samples.
        masks[-1] |= masks[-2]
    if condition == "shared_additions":
        for mask in masks[-2:]:
            mask[n:n + n // 4] = True
    return truth, np.stack(masks)[rng.permutation(len(masks))]


def trial(truth, masks):
    """Only candidate bit counts reach the ranker. Score against truth afterwards."""
    codes = (1 << np.arange(len(masks))) @ masks
    result = estimate(np.bincount(codes, minlength=1 << len(masks)))
    target = 2 * (masks & truth).sum(axis=1) / (masks.sum(axis=1) + truth.sum())
    return result.foreground is None, {
        method: metrics(result.scores[method], target)
        for method in ("recapture", "pairwise")
    }


def summary(trials=100):
    """Average equally over trials, including fallback decisions in the metrics."""
    if trials < 1:
        raise ValueError("Expected at least one trial")
    rows = []
    for condition in CONDITIONS:
        start = SEED + (10000 if condition in EXTRA else 0)
        results = [trial(*panel(condition, start + i)) for i in range(trials)]
        for method in ("recapture", "pairwise"):
            row = dict(condition=condition, method=method, trials=trials, first_seed=start)
            for metric in ("top1", "dice", "gap", "tau"):
                values = [scores[method][metric] for _, scores in results]
                valid = [v for v in values if v is not None]
                row[metric] = float(np.mean(valid)) if valid else None
            row["fallback_rate"] = (sum(flag for flag, _ in results) / trials
                                    if method == "recapture" else None)
            rows.append(row)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Summary CSV file")
    args = parser.parse_args(argv)
    rows = summary()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
