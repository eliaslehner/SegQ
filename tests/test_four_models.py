import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np

if any(find_spec(pkg) is None for pkg in ("cv2", "sklearn")):
    raise unittest.SkipTest("Install requirements-four.txt for the four-mask models")

from segq.four_features import features
from segq.four_models import (PARAMS, fit_self, fit_supervised, perturbations, predict,
                              scores, synthetic_examples)
from tests.feature_assertions import assert_feature_rows_equal


class ModelTests(unittest.TestCase):
    def setUp(self):
        image = np.zeros((36, 44), np.uint8)
        image[6:30, 8:30] = 2
        self.image = image
        self.masks = np.stack([np.roll(image, i, 0) for i in [0, 1, 1, 3]])
        self.masks[3, 14, 14] = 3

    def test_interventions_compare_only_the_changed_slot_with_its_source(self):
        before = self.masks.copy()
        p = [3, 2, 0, 1]
        x, y = synthetic_examples(self.image, self.masks, 123)
        xp, yp = synthetic_examples(self.image, self.masks[p], 123)
        np.testing.assert_array_equal(before, self.masks)
        assert_feature_rows_equal(x.reshape(4, 2, -1)[p], xp.reshape(4, 2, -1))
        np.testing.assert_array_equal(y.reshape(4, 2)[p], yp.reshape(4, 2))
        self.assertTrue(((0 <= y) & (y < 1)).all())
        self.assertEqual(y[7], 0.5 * (2 * 527 / (527 + 528)))
        self.assertFalse((perturbations(self.masks[3], 123)[1] == 3).any())
        for i, mask in enumerate(self.masks):
            for j, changed in enumerate(perturbations(mask, 123)):
                group = before.copy()
                group[i] = changed
                assert_feature_rows_equal(x[2*i+j], features(self.image, group)[i])

    @patch.dict(PARAMS, n_estimators=8)
    def test_anonymous_training_prediction_and_ties(self):
        p = [2, 0, 3, 1]
        x = features(self.image, self.masks)[None]
        mix, target = synthetic_examples(self.image, self.masks, 91)
        flags = np.array([[0, 0, 0, 1]])
        for original, permuted in (
            (fit_self(x, mix[None], target[None]),
             fit_self(x[:, p], mix[None, ::-1], target[None, ::-1])),
            (fit_supervised(x, flags), fit_supervised(x[:, p], flags[:, p])),
        ):
            values = predict(original, self.image, self.masks)
            np.testing.assert_array_equal(values[p], predict(permuted, self.image, self.masks[p]))
            np.testing.assert_array_equal(values, scores(original, x)[0])
            self.assertEqual(values[1], values[2])

    def test_reject_misaligned_examples_and_bad_labels(self):
        x = np.ones((2, 4, 46))
        for bad in (np.zeros((2, 4)), np.ones((2, 4)), np.ones((2, 1))):
            with self.assertRaises(ValueError):
                fit_supervised(x, bad)
        with self.assertRaises(ValueError):
            fit_self(x, np.ones((1, 8, 46)), np.ones((1, 8)))
