import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from segq.volumes.ranking import scenarios

try:
    from segq.volumes.stability import summarize
except ModuleNotFoundError as e:
    if e.name != "tifffile":
        raise
    raise unittest.SkipTest("Requires volume dependencies") from e


def frozen_case(root, roi, full):
    """Make a small scenario file with ties, omissions and a duplicate vote."""
    folder = root / "blind" / roi
    folder.mkdir(parents=True)
    labels, members, values = [], [], []
    for kind, idx in scenarios(4):
        labels.append(kind)
        members.append(",".join(map(str, idx)))
        row = np.full(4, np.nan)
        row[list(idx)] = np.asarray(full)[list(idx)]
        if roi == "A":
            if kind == "omit" and 0 not in idx:
                row[1] = 0  # changed winner, full winner unavailable
            if kind == "omit" and 1 not in idx:
                row[0] = row[2]  # full winner tied
            if kind == "duplicate" and idx[-1] == 0:
                row[0] = row[1]
        values.append([row])
    np.savez(folder / "scenarios.npz", scores=values, labels=labels,
             members=members, methods=["test"])
    return {"masks": list("abcd"), "scores": {"test": full}}


def find(rows, kind, method="test"):
    return next(r for r in rows if r["kind"] == kind and r["method"] == method)


class StabilityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.results = {"A": frozen_case(self.root, "A", [4, 3, 2, 1]),
                        "B": frozen_case(self.root, "B", [4, 4, 4, 4])}
        self.targets = {"A": [1, 0.5, 0.25, 0]}

    def test_equal_roi_weight_and_conditional_winner_loss(self):
        summary = summarize(self.root, self.results, {}, self.root)
        self.assertEqual(summary["robustness"], [])
        self.assertFalse((self.root / "robustness.csv").exists())
        omit = find(summary["stability"], "omit")
        self.assertEqual(omit["n_scenarios"], 8)
        self.assertEqual(omit["eligible"], 7)
        self.assertEqual(omit["rois_eligible"], 2)
        self.assertAlmostEqual(omit["winner_loss"], (0.5 / 3 + 0 / 4) / 2)
        self.assertEqual(omit["top1"], (2.5 / 4 + 1) / 2)
        self.assertEqual(omit["rois_tau"], 1)
        self.assertEqual(omit["n_tau"], 4)
        self.assertEqual(find(summary["stability"], "triple")["tau"], 1)
        with (self.root / "stability.csv").open() as f:
            row = find([r for r in csv.DictReader(f) if r["roi"] == "B"], "omit")
            self.assertEqual(row["tau"], "")
            self.assertEqual(row["n_tau"], "0")

    def test_quality_uses_retained_candidates_and_counts_one_duplicate_slot(self):
        summary = summarize(self.root, self.results, self.targets, self.root)
        quality = summary["robustness"]
        triples = find(quality, "triple")
        self.assertEqual(triples["n_rois"], 1)
        self.assertEqual(triples["n_scenarios"], 4)
        self.assertEqual(triples["best"], 0.875)
        self.assertEqual(triples["gap"], 0)
        self.assertEqual(triples["top1"], 1)
        duplicate = find(quality, "duplicate")
        self.assertEqual(duplicate["tie_rate"], 1 / 4)
        self.assertEqual(duplicate["top1"], 3.5 / 4)
        self.assertEqual(duplicate["gap"], 0.25 / 4)
        uniform = find(quality, "duplicate", "uniform")
        self.assertEqual(uniform["dice"], 1.75 / 4)
        self.assertEqual(uniform["top1"], 1 / 4)
        self.assertIsNone(uniform["tau"])
        self.assertEqual(uniform["n_tau"], 0)
        self.assertEqual(uniform["rois_rho"], 0)
        self.assertEqual(uniform["pair_accuracy"], 0.5)

    def test_inconsistent_targets_or_scenarios_are_rejected(self):
        for targets in ({"C": [1] * 4}, {"A": [1]}, {"A": [1, 2, 3, 4]}):
            with self.assertRaises(ValueError):
                summarize(self.root, self.results, targets, self.root)
        self.results["A"]["scores"]["test"][0] += 1
        with self.assertRaises(ValueError):
            summarize(self.root, self.results, self.targets, self.root)
