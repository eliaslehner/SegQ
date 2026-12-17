import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from segq.evaluate import answer_slots, coverage, evaluate, frozen_rankings, mean_defined
from segq.fibsem import Case
from segq.rank import run
from segq.report import render
from segq.review import make_queues, review_weights, tile_totals


class TileTests(unittest.TestCase):
    def test_fractional_cutoff(self):
        scores = np.array([[8, 4], [4, 0]])
        weights = review_weights(scores, 2)
        np.testing.assert_array_equal(weights, [[1, 0.5], [0.5, 0]])
        errors = np.zeros((128, 128), dtype=bool)
        self.assertIsNone(coverage(weights, errors))
        errors[0, 64] = True
        self.assertEqual(coverage(weights, errors), 0.5)
        self.assertEqual(mean_defined([None, 0, 1]), 0.5)

    def test_flat_scores_and_actual_budget(self):
        scores = tile_totals(np.zeros((1024, 1536)))
        self.assertEqual(scores.shape, (16, 24))
        np.testing.assert_allclose(review_weights(scores), 38 / 384)

    def test_intensity_fallback(self):
        blank = np.zeros((512, 512), np.uint8)
        other = blank.copy()
        other[:90] = 2
        d, r, fallback, scores, weights = make_queues(blank, np.stack([blank, other, other]), 0)
        self.assertTrue(fallback)
        np.testing.assert_array_equal(r, d)
        np.testing.assert_array_equal(scores["hybrid"], scores["disagreement"])
        for w in weights.values():
            self.assertAlmostEqual(w.sum(), 38)


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "output"
        image = np.zeros((512, 512), np.uint8)
        image[100:200, 150:250] = 1
        shifted = np.roll(image, 20, axis=1)
        self.case = Case("one", image, np.stack([image, shifted, shifted, shifted]))

    def test_bad_key_is_rejected(self):
        key = self.root / "key.csv"
        key.write_text("image_id,A,B,C,D\none,proofread,model,model,proofread\n")
        with self.assertRaisesRegex(ValueError, "one proofread"):
            answer_slots(key, ["one"])

    def freeze(self):
        with patch("segq.rank.verify"), patch("segq.rank.load_cases", return_value=[self.case]):
            run(self.root, self.out, 1)

    def test_tamper_detection(self):
        self.freeze()
        with self.assertRaises(FileExistsError):
            self.freeze()
        (self.out / "rankings.csv").write_text("replaced")
        with self.assertRaisesRegex(ValueError, "changed"):
            frozen_rankings(self.out)

    def test_reference_is_removed_before_rescoring(self):
        self.freeze()
        (self.root / "key.csv").write_text("image_id,A,B,C,D\none,proofread,m1,m2,m3\n")
        with patch("segq.evaluate.verify"), patch("segq.evaluate.load_cases", return_value=[self.case]):
            stats = evaluate(self.root, self.out)
        self.assertEqual(stats["selection"]["agreement"]["top1"], 0)
        self.assertEqual(stats["selection"]["combined"]["top1"], 0.25)
        self.assertEqual(stats["selection"]["boundary"]["top1"], 1)
        self.assertEqual(stats["selection"]["combined"]["tied_cases_three_masks"], 1)
        self.assertAlmostEqual(stats["selection"]["agreement"]["dice"], 0.8)
        self.assertAlmostEqual(stats["review"]["disagreement"]["coverage"], 38 / 64)
        folder = self.out / "evaluation"
        with (folder / "models.csv").open() as f:
            models = list(csv.DictReader(f))
        self.assertEqual([r["candidate_id"] for r in models], list("BCD"))
        for slot in "BCD":
            with np.load(folder / f"one_{slot}.npz") as maps:
                self.assertFalse(maps["disagreement"].any())
        with np.load(self.out / "one.npz") as maps:
            self.assertTrue(maps["disagreement"].any())
        self.assertEqual(json.loads((folder / "summary.json").read_text()), stats)

    def test_report_includes_all_tied_models_but_no_reference_panel_as_winner(self):
        self.freeze()
        (self.root / "key.csv").write_text("image_id,A,B,C,D\none,proofread,m1,m2,m3\n")
        with patch("segq.evaluate.verify"), patch("segq.evaluate.load_cases", return_value=[self.case]):
            evaluate(self.root, self.out)
        with patch("segq.report.load_cases", return_value=[self.case]), patch(
            "segq.report.SHAPE", self.case.image.shape
        ):
            figures = render(self.root, self.out)
        self.assertEqual({p.name for p in figures.glob("*.png")},
                         {"coverage.png", "one_B.png", "one_C.png", "one_D.png"})
