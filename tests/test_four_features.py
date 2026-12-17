import unittest
from importlib.util import find_spec
from itertools import permutations

import numpy as np

if find_spec("cv2") is None:
    raise unittest.SkipTest("Install OpenCV for the optional SEM feature extractor")

from segq.four_features import INPUTS, PRESENCE, features
from tests.feature_assertions import assert_feature_rows_equal


class FourFeatureTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((48, 64), dtype=np.uint16)
        self.image[8:40, 8:56] = 10000
        self.masks = np.zeros((4, *self.image.shape), dtype=np.uint8)
        self.masks[:, 8:40, 8:56] = 2

    def columns(self):
        return dict(zip(INPUTS, features(self.image, self.masks).T))

    def test_permutation_equivariance(self):
        rng = np.random.default_rng(814)
        masks = rng.integers(0, 5, size=self.masks.shape, dtype=np.uint8)
        result = features(self.image, masks)
        self.assertEqual(len(set(INPUTS)), 46)
        self.assertEqual(result.shape, (4, 46))
        self.assertEqual(result.dtype, np.float64)
        for name in PRESENCE:
            self.assertEqual(np.unique(result[:, INPUTS.index(name)]).size, 1)
        for order in permutations(range(4)):
            ids = list(order)
            assert_feature_rows_equal(features(self.image, masks[ids]), result[ids])

    def test_strict_majority_excludes_two_two_and_counts_single_pixels(self):
        self.masks[:3, 21, 21] = 3
        self.masks[:2, 23, 23] = 3
        x = self.columns()
        np.testing.assert_array_equal(x["pixels_3"], [2, 2, 1, 0])
        np.testing.assert_array_equal(x["votes_3"], [3] * 4)
        np.testing.assert_array_equal(x["max_interior_3"], [1] * 4)
        np.testing.assert_allclose(x["log_median_pixels_3"], np.log1p(1.5))
        np.testing.assert_allclose(x["consensus_3"], [2/3, 2/3, 1, 0])
        np.testing.assert_allclose(x["coverage_3"], [1, 1, 1, 0])
        np.testing.assert_allclose(x["support_3"], [0.5, 0.5, 1, -1])
        np.testing.assert_allclose(x["size_ratio_3"], [1/3, 1/3, 0, -1])
        np.testing.assert_allclose(x["peers_3"], [2/9, 2/9, 1/3, 7/9])
        np.testing.assert_allclose(x["triangle_3"], [17/18, 17/18, 7/9, 1/9])

    def test_missing_classes_and_duplicate_shapes(self):
        x = self.columns()
        for name in ("agree_low_3", "agree_high_3", "peers_3", "support_3", "coverage_3"):
            np.testing.assert_array_equal(x[name], [-1] * 4)
        np.testing.assert_array_equal(x["triangle_3"], [0] * 4)
        np.testing.assert_allclose(x["area_2"], 0.5)
        np.testing.assert_allclose(x["largest_share_2"], 1.)
        np.testing.assert_allclose(x["roughness_2"], (16 * 24 - 14 * 22) / np.sqrt(16 * 24))
        self.assertTrue(np.all(x["edge_2"] > 0))
        self.masks[0, 22, 24] = 3
        np.testing.assert_array_equal(self.columns()["peers_3"], [-1, 0, 0, 0])
        self.assertTrue(np.isfinite(features(self.image * 0, self.masks * 0)).all())

    def test_rejects_wrong_count_misalignment_and_bad_labels(self):
        for masks in (self.masks[:3], self.masks[:, 1:], self.masks.astype(float), self.masks + 3):
            with self.assertRaises(ValueError):
                features(self.image, masks)
        with self.assertRaises(ValueError):
            features(np.full(self.image.shape, np.nan), self.masks)
