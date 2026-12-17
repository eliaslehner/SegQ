import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from segq.blind_review import review
from segq.evaluate import evaluate
from segq.fibsem import Case
from segq.rank import run
from segq.report import render


class BlindTests(unittest.TestCase):
    def test_test_batch_requires_explicit_evaluation_before_opening_files(self):
        with patch("segq.evaluate.frozen_rankings", return_value=dict.fromkeys(range(151))), \
                patch("segq.evaluate.verify") as verify:
            with self.assertRaisesRegex(ValueError, "final test"):
                evaluate()
            verify.assert_not_called()

    def test_tied_queues_without_key(self):
        image = np.zeros((512, 512), np.uint8)
        image[100:300, 50:70] = 1
        cases = [Case("demo", image, np.stack([image]*4))]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "scores"
            with patch("segq.rank.verify"), patch("segq.rank.load_cases", return_value=cases):
                run(root, out, 1)
            with patch("segq.blind_review.partitions", return_value={"demo": "test"}), \
                    patch("segq.blind_review.verify"), patch("segq.blind_review.load_cases", return_value=cases):
                stats = review(root, out)
            self.assertEqual(stats["winner_queues"], 4)
            self.assertEqual(stats["tiles"], 256)
            with (out / "blind" / "tiles.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(sum(float(r["disagreement_weight"]) for r in rows), 4 * 38)
            with self.assertRaisesRegex(ValueError, "evaluated run"):
                render(root, out)
