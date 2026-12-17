import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

if any(find_spec(pkg) is None for pkg in ("cv2", "sklearn")):
    raise unittest.SkipTest("Install requirements-four.txt for combined ranking")

from segq import four_combined as model, four_combined_run as run


class CombinedTests(unittest.TestCase):
    def test_only_first_place_uses_the_classifier(self):
        scores = [.15, .95, .86, .2]
        quality = [.92, .71, .8, .99]
        np.testing.assert_array_equal(model.combined_ranks(scores, quality), [3, 1, 4, 2])
        # A classifier tie is resolved by quality before ranking all other masks.
        np.testing.assert_array_equal(model.combined_ranks([.9, .9, .1, .2], quality), [1, 4, 3, 2])
        np.testing.assert_array_equal(model.combined_ranks([.9] * 4, [.8, .9, .9, .8]),
                                      [3.5, 1.5, 1.5, 3.5])
        for bad in ([1.] * 3, [0., 1., 0., np.nan], [1.01] * 4):
            with self.assertRaises(ValueError):
                model.combined_ranks(scores, bad)

    @patch.dict(model.PARAMS, n_estimators=8)
    @patch.dict(model.TREE_PARAMS, n_estimators=8)
    def test_fit_feature_scopes_and_anonymous_prediction(self):
        rng = np.random.default_rng(42)
        image = rng.integers(0, 256, (40, 60), dtype=np.uint8)
        masks = rng.integers(0, 5, (4, *image.shape), dtype=np.uint8)
        x, overlaps = model.features(image, masks)
        self.assertEqual(len(set(model.INPUTS)), 158)
        flags = np.array([[0, 1, 0, 0]])
        fitted = model.fit(x[None], flags, overlaps[None])
        self.assertEqual(fitted.classifier.n_features_in_, 158)
        self.assertEqual(fitted.trees.n_features_in_, 112)
        self.assertEqual(fitted.linear.n_features_in_, 112)
        # One training quartet fits a single leaf, so its value is the chosen row mean.
        np.testing.assert_allclose(fitted.trees.predict(x[:, 46:]), overlaps[1].mean())
        initial = fitted.predict(image, masks)
        order = [1, 3, 2, 0]
        permuted = fitted.predict(image, masks[order])
        for field in ("rank", "proofread_score", "estimated_miou"):
            np.testing.assert_array_equal(getattr(initial, field)[order], getattr(permuted, field))
        x[:, :46] = 0
        np.testing.assert_array_equal(initial.estimated_miou,
                                      fitted.predict_features(x[None])[0].estimated_miou)

    def test_bad_labels_or_overlap_tables(self):
        x = np.zeros((1, 4, 158))
        valid = np.array([[1, 0, 0, 0]])
        for flags, matrix in [(valid * 0, np.eye(4)), (1 - valid, np.eye(4)),
                              (valid, np.triu(np.ones((4, 4)))), (valid, np.zeros((4, 4)))]:
            with self.assertRaises(ValueError):
                model.fit(x, flags, matrix[None])

    @patch.object(run, "DEV", 6)
    @patch.object(run, "TRAIN", 4)
    def test_no_held_out_targets_in_either_fit(self):
        case = np.arange(6)
        x = case[:, None, None] * np.ones((6, 4, 158))
        flags = np.eye(4)
        overlaps = case[:, None, None] * np.ones((6, 4, 4))
        with patch.object(model, "fit") as fit:
            fit.return_value.predict_features.side_effect = lambda x: x[:, 0, 0].tolist()
            _, results = run.predictions(x, overlaps, flags, np.array([1, 1, 2, 2]),
                                         np.array([True, False, False, True]))
        self.assertEqual(results, dict(held_batch=[0, 1, 2, 3], validation=[4, 5], filtered=[4, 5]))
        fits = [[0, 1, 2, 3], [2, 3], [0, 1], [0, 3]]
        for call, indices in zip(fit.call_args_list, fits, strict=True):
            for value, data in zip(call.args, (x, flags, overlaps), strict=True):
                np.testing.assert_array_equal(value, data[indices])

    @patch.object(run, "TRAIN", 1)
    def test_freeze_validates_rank_even_after_rehashing(self):
        result = model.Prediction(np.full(4, .25), np.array([1., .9, .8, .7]), np.arange(1, 5))
        ids = ["a", "b"]
        rows = list(run.ranking_rows(ids, {s: [result] for s in run.splits(ids)}))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            run.write_rows(out / "overlaps.csv", [
                dict(case_id=cid, AB=.1, AC=.2, AD=.3, BC=.4, BD=.5, CD=.6) for cid in ids
            ])
            for corrupt in (False, True):
                if corrupt:
                    rows[0]["rank"] = 4
                run.write_rows(out / "rankings.csv", rows)
                hashes = {k: run.digest(out / k) for k in ("rankings.csv", "overlaps.csv")}
                meta = dict(design=run.design(), sha256=hashes, training_flags_sha256="flags")
                (out / "freeze.json").write_text(json.dumps(meta))
                if corrupt:
                    with self.assertRaisesRegex(ValueError, "Ranks"):
                        run.read_frozen(out, ids)
                else:
                    saved, matrices, key_hash = run.read_frozen(out, ids)
                    self.assertEqual((len(saved), key_hash), (12, "flags"))
                    np.testing.assert_equal(matrices[1, 2], [.2, .4, 1., .6])
