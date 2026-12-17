import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from segq.volumes.recapture_stress import CONDITIONS, EXTRA, SEED, main, panel, summary, trial


class SyntheticPanels(unittest.TestCase):
    def test_fixed_trials_have_distinct_edits_and_shuffled_slots(self):
        sizes = set()
        for condition in CONDITIONS:
            best_slots = set()
            start = SEED + (10000 if condition in EXTRA else 0)
            for seed in range(start, start + 100):
                truth, masks = panel(condition, seed)
                sizes.add(truth.sum())
                self.assertFalse(np.any(np.all(masks == truth, axis=1)))
                self.assertEqual(len(set(map(bytes, np.packbits(masks, axis=1)))), len(masks))
                dice = 2 * (masks & truth).sum(axis=1) / (masks.sum(axis=1) + truth.sum())
                best_slots.add(dice.argmax())
            self.assertGreater(len(best_slots), 1)
        self.assertGreater(len(sizes), 1)

    def test_nested_families_and_shared_deletion(self):
        for families in (2, 3):
            truth, masks = panel(f"nested_{families}", SEED)
            omitted = ~np.any(masks & ~truth, axis=1)
            subsets = masks[omitted]
            self.assertEqual(len(subsets), 2 * families)
            # Each smaller thinning is contained in exactly one larger sibling.
            inclusion = (~subsets[:, None] | subsets[None, :]).all(axis=2)
            self.assertEqual(sorted(inclusion.sum(axis=1)), [1]*families + [2]*families)
            if families == 2:
                target, shared = panel("shared_loss", SEED)
                np.testing.assert_array_equal(target, truth)
                masks[omitted, :truth.sum() // 4] = False
                np.testing.assert_array_equal(shared, masks)

    def test_mixed_errors_trigger_fallback_and_share_the_baseline(self):
        truth, masks = panel("mixed_only", SEED)
        self.assertTrue(np.all(np.any(masks & ~truth, axis=1)))
        self.assertTrue(np.all(np.any(~masks & truth, axis=1)))
        fallback, scores = trial(truth, masks)
        self.assertTrue(fallback)
        self.assertEqual(scores["recapture"], scores["pairwise"])

    def test_cli_writes_repeatable_complete_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "nested" / "summary.csv"
            main(["--out", str(out)])
            with out.open(newline="") as f:
                rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), len(CONDITIONS) * 2)
        for row in rows:
            self.assertEqual(int(row["trials"]), 100)
            self.assertEqual(int(row["first_seed"]), SEED + (10000 if row["condition"] in EXTRA else 0))
            self.assertTrue(0 <= float(row["top1"]) <= 1)
            self.assertTrue(0 <= float(row["dice"]) + float(row["gap"]) <= 1)
            self.assertTrue(-1 <= float(row["tau"]) <= 1)
            if row["method"] == "pairwise":
                self.assertEqual(row["fallback_rate"], "")
            elif row["condition"] == "mixed_only":
                self.assertEqual(float(row["fallback_rate"]), 1)
            else:
                self.assertLess(float(row["fallback_rate"]), 1)
        self.assertEqual(summary(3), summary(3))
