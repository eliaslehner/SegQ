import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from segq import spatial_evaluation as e3
from segq.fibsem import Case
from segq.spatial_disagreement import global_map
from segq.spatial_predict import priorities
from segq.review import review_weights, tile_totals


class SpatialEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.scores = np.array([[3, 3, 2, 2], [2, 1, 1, 1]])
        self.labels = np.array([[0, 0, 0, 0], [1, 1, 1, 1]])
        self.errors = np.array([[1, 0, 0, 1], [0, 0, 1, 0]], dtype=bool)
        self.shared = self.errors & (self.labels == 1)

    def test_exact_ap_uses_complete_score_groups_and_fractional_area_uses_tie_weights(self):
        result = e3.measure(self.scores, self.errors, self.shared, self.labels,
                            budgets=(.25, .5, 1.))
        np.testing.assert_allclose(result["coverage"], [1/3, 5/9, 1])
        np.testing.assert_allclose(result["shared"], [0, 0, 1])
        np.testing.assert_allclose(result["precision"], [.5, 5/12, 3/8])
        np.testing.assert_allclose(result["classes"][0], [.5, 5/6, 1])
        self.assertTrue(np.isnan(result["classes"][2:]).all())
        self.assertAlmostEqual(result["auprc"], (.5 + .4 + .375) / 3)
        np.testing.assert_allclose(result["pr"][[0, 50, 100]], [.5, .4, .375])

    def test_constant_priority_is_chance_and_oracle_ranks_all_errors_first(self):
        chance = e3.measure(np.zeros_like(self.scores), self.errors, self.shared, self.labels)
        np.testing.assert_allclose(chance["coverage"], e3.BUDGETS)
        np.testing.assert_allclose(chance["shared"], e3.BUDGETS)
        self.assertEqual(chance["auprc"], 3/8)
        oracle = e3.measure(self.errors, self.errors, self.shared, self.labels)
        self.assertEqual(oracle["auprc"], 1.)
        np.testing.assert_allclose(oracle["precision"], 1.)

    def test_empty_target_has_undefined_recall_and_zero_precision(self):
        empty = e3.ground_truth_errors(self.labels, self.labels)
        result = e3.measure(self.scores, empty, empty, self.labels)
        self.assertTrue(np.isnan(result["auprc"]))
        self.assertTrue(np.isnan(result["coverage"]).all())
        np.testing.assert_array_equal(result["precision"], 0)
        with self.assertRaises(ValueError):
            e3.ground_truth_errors(self.labels, self.labels[:1])
        with self.assertRaises(ValueError):
            e3.measure(self.scores, empty, empty, self.labels, budgets=(0,))

    def test_missing_denominators_are_excluded_and_exported_as_null(self):
        mean = e3._average([[0, np.nan, np.nan], [1, 0, np.nan]])
        with TemporaryDirectory() as directory:
            path = Path(directory)
            results = {"auprc": np.asarray(np.nan), "coverage": [np.nan] * len(e3.BUDGETS),
                       "shared": [np.nan] * len(e3.BUDGETS)}
            row = dict(case_id="empty", winners=1, top1=None, wrong_by_class=np.zeros(5), shared_pixels=0,
                       methods={"directed": dict(pixels=results, tiles=results)})
            e3.save(path, {"mean": mean}, [row])
            self.assertEqual(json.loads((path / "evaluation.json").read_text())["mean"], [.5, 0, None])
            with (path / "evaluation.csv").open() as stream:
                self.assertEqual(next(csv.DictReader(stream))["pixel_ap"], "")

    def test_sparse_ranks_reproduce_legacy_tile_allocation(self):
        rng = np.random.default_rng(42)
        scores = rng.integers(0, 8, (16, 24))
        errors = rng.random((32, 48)) < .2
        shared = errors & (rng.random(errors.shape) < .3)
        result = e3.measure(scores, errors, shared, np.zeros_like(errors), size=2)
        weights = review_weights(scores)
        for key, target in [("coverage", errors), ("shared", shared)]:
            expected = (tile_totals(target, size=2) * weights).sum() / target.sum()
            self.assertAlmostEqual(result[key][e3.BUDGETS.index(38/384)], expected)

    def test_winner_credit_and_error_coverage_are_averaged_per_image(self):
        image = np.zeros((64, 64), np.uint8)
        masks = np.stack([image + k for k in (1, 2, 3)])
        _, selected = priorities(image, masks)
        case = Case("sample", image, masks)
        first = e3.assess(case, selected, global_map(masks), masks[0])
        self.assertEqual(first["winners"], 3)
        self.assertAlmostEqual(first["top1"], 1/3)
        # When all three predictions have identical Dice, all are correct choices.
        second = e3.assess(case, selected, global_map(masks), image + 4)
        self.assertEqual(second["top1"], 1)
        aggregate = e3.summarize([first, second], "validation")
        self.assertEqual(aggregate["selection"]["valid_images"], 2)
        self.assertAlmostEqual(aggregate["selection"]["top1"], 2/3)
        self.assertAlmostEqual(aggregate["methods"]["directed"]["tile_coverage"], 38/384)

    def test_empty_foreground_or_zero_errors_do_not_create_false_success(self):
        image = np.zeros((64, 64), np.uint8)
        masks = np.stack([image] * 3)
        _, selected = priorities(image, masks)
        row = e3.assess(Case("blank", image, masks), selected, global_map(masks), image)
        summary = e3.summarize([row], "validation")
        self.assertEqual(summary["selection"]["valid_images"], 0)
        self.assertIsNone(summary["selection"]["top1"])
        with TemporaryDirectory() as directory:
            out = Path(directory)
            e3.save(out, summary, [row])
            data = json.loads((out / "evaluation.json").read_text())
            self.assertIsNone(data["methods"]["directed"]["tile_coverage"])
            self.assertIsNone(data["methods"]["directed"]["exported_tile_coverage"])
            self.assertEqual(data["error_images"], 0)

    def test_invalid_reference_is_rejected(self):
        image = np.zeros((64, 64), np.uint8)
        masks = np.stack([image] * 3)
        for ref in (image.astype(float), image[1:], image + 5):
            with self.assertRaises(ValueError):
                e3.assess(Case("sample", image, masks), {}, global_map(masks), ref)

    def test_exported_queue_and_fractional_ties_are_reported_separately(self):
        image = np.zeros(e3.SHAPE, np.uint8)
        masks = np.ones((3, *e3.SHAPE), np.uint8)
        reference = masks[0].copy()
        reference[0, 0] = 2
        # All tiles tie. The exported queue starts with the erroneous tile.
        case = Case("uniform", image, masks)
        layer = np.zeros(e3.SHAPE, np.float32)
        row = e3.assess(case, {0: layer}, layer, reference)
        values = e3.summarize([row], "validation")["methods"]["directed"]
        self.assertAlmostEqual(values["tile_coverage"], 38/384)
        self.assertEqual(values["exported_tile_coverage"], 1.)
        reference[0, 0] = 1
        reference[-1, -1] = 2
        row = e3.assess(case, {0: layer}, layer, reference)
        values = e3.summarize([row], "validation")["methods"]["directed"]
        self.assertAlmostEqual(values["tile_coverage"], 38/384)
        self.assertEqual(values["exported_tile_coverage"], 0.)
