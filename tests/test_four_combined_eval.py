import csv
import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

if any(find_spec(pkg) is None for pkg in ("cv2", "sklearn")):
    raise unittest.SkipTest("Install requirements-four.txt for ranking evaluation")

from segq import four_combined_eval as evaluation


class CombinedEvaluationTests(unittest.TestCase):
    def test_correct_first_place_does_not_imply_correct_ranking(self):
        truth = np.array([.8, .9, .7, 1.])
        correct = evaluation.metrics(truth, truth, 3)
        self.assertEqual(correct["exact"], 1)
        self.assertEqual(correct["pair_credit"], 6)
        wrong = evaluation.metrics(np.array([.9, .8, .7, 1.]), truth, 3)
        self.assertEqual(wrong["top1"], 1)
        self.assertEqual(wrong["exact"], 0)
        self.assertEqual(wrong["pair_credit"], 5)

    def test_tied_predictions_share_credit_and_average_regret(self):
        row = evaluation.metrics(np.array([1., 1., .4, .1]), np.array([1., .8, .6, .1]), 0)
        self.assertEqual(row["top1"], .5)
        self.assertEqual(row["pair_credit"], 5.5)
        self.assertEqual(row["exact"], 0)
        self.assertAlmostEqual(row["regret"], .1)

    def test_ignore_tied_targets_and_pool_comparable_pairs(self):
        values = np.array([1., .8, .6, .1])
        tied = np.array([1., 1. - 1e-11, .6, .1])
        rows = [dict(split="validation", method="combined", mae=None,
                     **evaluation.metrics(values, truth, 0))
                for truth in (tied, values[::-1])]
        self.assertEqual(rows[0]["pairs"], 5)
        self.assertEqual(rows[0]["exact"], 0)
        result = evaluation.summarize(rows)["validation"]["combined"]
        self.assertAlmostEqual(result["pairwise_accuracy"], 5/11)
        self.assertNotIn("mae", result)

    def test_invalid_frozen_scores_fail_before_reading_answers(self):
        with (patch.object(evaluation, "partitions", return_value={}),
              patch.object(evaluation, "development_ids", return_value=["a"]),
              patch.object(evaluation, "read_frozen", side_effect=ValueError("broken ranking")),
              patch.object(evaluation, "answer_slots") as answers):
            with self.assertRaisesRegex(ValueError, "broken ranking"):
                evaluation.evaluate(None, None, None)
            answers.assert_not_called()

    def test_baseline_split_and_reference_alignment(self):
        ids = ["first", "second"]
        splits = [("held_batch", ids[0]), ("validation", ids[1]), ("filtered", ids[1])]
        slots = "ABCD"
        frozen = [dict(case_id=cid, split=split, candidate_id=slot,
                       estimated_miou=str(1-i/10), rank=str(4-i))
                  for split, cid in splits for i, slot in enumerate(slots)]
        overlaps = np.stack([np.eye(4), np.eye(4)])
        overlaps[0, 0] = overlaps[0, :, 0] = [1., .9, .8, .7]
        overlaps[1, 3] = overlaps[1, :, 3] = [.7, .8, .9, 1.]
        flags = np.array([[True, False, False, False]])
        training_hash = evaluation.target_hash(flags)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "freeze.json").write_text("{}")
            baseline = [dict(case_id=cid, split="train" if cid == "first" else "validation",
                             candidate_id=slot, score=i/4, rank=4-i, check=split,
                             check_score=1-i/4, check_rank=i+1)
                        for split, cid in (splits[0], splits[2]) for i, slot in enumerate(slots)]
            evaluation.write_rows(path / "supervised.csv", baseline)
            (path / "features.json").write_text("{}")
            meta = dict(method="supervised", design=evaluation.design(),
                        features_manifest_sha256=evaluation.digest(path / "features.json"),
                        training_flags_sha256=training_hash,
                        rankings_sha256=evaluation.digest(path / "supervised.csv"))
            (path / "supervised.json").write_text(json.dumps(meta))
            target = path / "evaluation"
            key = {"first": "A", "second": "D"}
            with (patch.object(evaluation, "TRAIN", 1),
                  patch.object(evaluation, "partitions", return_value={}),
                  patch.object(evaluation, "development_ids", return_value=ids),
                  patch.object(evaluation, "read_frozen", return_value=(frozen, overlaps, training_hash)),
                  patch.object(evaluation, "verify"),
                  patch.object(evaluation, "answer_slots", return_value=key) as answers):
                summary = evaluation.evaluate(path, path, target, baseline=path)
                with self.assertRaises(FileExistsError):
                    evaluation.evaluate(path, path, target, baseline=path)
                answers.reset_mock()
                (path / "supervised.csv").write_text("stale")
                with self.assertRaisesRegex(ValueError, "Changed ranking"):
                    evaluation.evaluate(path, path, path / "second", baseline=path)
                answers.assert_not_called()
                # Without an explicit comparison run the old baseline is irrelevant.
                standalone = evaluation.evaluate(path, path, path / "standalone")
                for split in summary:
                    self.assertEqual(set(standalone[split]), {"combined", "quality"})
                    self.assertEqual(standalone[split]["combined"], summary[split]["combined"])
            self.assertEqual(summary["held_batch"]["supervised"]["top1"], 1)
            self.assertEqual(summary["validation"]["supervised"]["top1"], 1)
            self.assertEqual(summary["filtered"]["supervised"]["top1"], 0)
            self.assertEqual(summary["validation"]["combined"]["exact"], 1)
            self.assertEqual(summary["validation"]["quality"]["exact"], 0)
            self.assertAlmostEqual(summary["held_batch"]["quality"]["mae"], 0)
            self.assertAlmostEqual(summary["filtered"]["quality"]["mae"], .2)
            self.assertEqual(json.loads((target / "summary.json").read_text())["splits"], summary)
            with (target / "cases.csv").open(newline="") as src:
                self.assertEqual(len(list(csv.DictReader(src))), 9)

    def test_corrupted_ranks_or_scores(self):
        rows = [dict(score=1., rank=2.5) for _ in range(4)]
        self.assertEqual(evaluation.validated_scores(rows, "rank", "score").shape, (1, 4))
        for bad in [0.5, -0.3, np.nan, np.inf]:
            rows[1]["score"] = bad
            with self.assertRaises(ValueError):
                evaluation.validated_scores(rows, "rank", "score")

    def test_tampered_or_incomplete_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "scores.csv"
            p.write_text("case_id,split,candidate_id\n" + "".join(f"a,train,{s}\n" for s in "ABCD"))
            original = evaluation.digest(p)
            self.assertEqual(len(evaluation.read_table(p, ["a"], original)), 4)
            p.write_text(p.read_text().replace(",D", ",B"))
            for expected in [original, evaluation.digest(p)]:
                with self.assertRaises(ValueError):
                    evaluation.read_table(p, ["a"], expected)
