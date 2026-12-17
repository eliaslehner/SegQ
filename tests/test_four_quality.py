import unittest
from importlib.util import find_spec
from itertools import permutations

import numpy as np

if find_spec("scipy") is None:
    raise unittest.SkipTest("Install SciPy for the optional SEM quality features")

from segq.four_quality import INPUTS, features


class FourQualityTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((48, 64), dtype=np.uint16)
        self.image[8:40, 12:52] = 50000
        self.masks = np.zeros((4, *self.image.shape), dtype=np.uint8)
        self.masks[:, 8:40, 12:52] = 2

    def test_feature_rows_and_both_pair_axes_follow_slot_order(self):
        rng = np.random.default_rng(921)
        masks = rng.integers(0, 5, size=self.masks.shape, dtype=np.uint8)
        x, pairs = features(self.image, masks)
        self.assertEqual(len(set(INPUTS)), 112)
        self.assertEqual(x.shape, (4, 112))
        self.assertEqual(pairs.shape, (4, 4))
        self.assertEqual(x.dtype, np.float64)
        self.assertEqual(pairs.dtype, np.float64)
        for order in permutations(range(4)):
            ids = list(order)
            shuffled, permuted = features(self.image, masks[ids])
            np.testing.assert_array_equal(shuffled, x[ids])
            np.testing.assert_array_equal(permuted, pairs[ids][:, ids])

    def test_full_resolution_iou_can_include_a_defect_missing_from_the_grid(self):
        image = np.zeros((300, 400), dtype=np.uint8)
        masks = np.zeros((4, *image.shape), dtype=np.uint8)
        masks[:, :10, :10] = 2
        masks[0, 3, 5] = 3
        x, pairs = features(image, masks)
        columns = dict(zip(INPUTS, x.T))
        expected = np.ones((4, 4))
        expected[0, 1:] = expected[1:, 0] = (99 / 100 + 0) / 2
        np.testing.assert_array_equal(pairs, expected)
        np.testing.assert_array_equal(columns["c3_present_grid"], 0)
        np.testing.assert_array_equal(columns["c3_present_full"], [1, 0, 0, 0])
        np.testing.assert_allclose(columns["c3_fraction"], [1 / image.size, 0, 0, 0])
        np.testing.assert_array_equal(columns["c3_peer_iou_sorted_2"], [0, 1, 1, 1])
        np.testing.assert_array_equal(columns["consensus_fg_iou"], 1.)
        np.testing.assert_array_equal(columns["agreement_fg_sorted_0"], .495)

    def test_boundary_shape_and_peer_support_under_intensity_scaling(self):
        self.masks[3] = np.roll(self.masks[3], 8, axis=1)
        x, _ = features(self.image, self.masks)
        scaled, _ = features(self.image / 65535, self.masks)
        np.testing.assert_allclose(scaled, x, atol=1e-12)
        c = dict(zip(INPUTS, x.T))
        self.assertGreater(c["c2_edge_strength"][0], c["c2_edge_strength"][3])
        self.assertLess(c["boundary_edge_distance"][0], c["boundary_edge_distance"][3])
        np.testing.assert_allclose(c["c2_boundary_per_area"], 284 / (32 * 40))
        np.testing.assert_array_equal(c["c2_bbox_fill"], 1.)
        np.testing.assert_array_equal(c["c2_peer_boundary_support"][:3], 1.)
        self.assertLess(c["c2_peer_boundary_support"][3], 1.)
        self.assertEqual(c["peer_unanimous_fraction"][3], 1.)
        self.assertEqual(c["disagree_peer_unanimous"][3], 16 * 32 / self.image.size)
        self.assertEqual(c["disagree_peer_unanimous"][0], 0.)

    def test_empty_foreground_is_finite_and_off_diagonal_iou_is_zero(self):
        x, pairs = features(self.image * 0, self.masks * 0)
        self.assertTrue(np.isfinite(x).all())
        np.testing.assert_array_equal(pairs, np.eye(4))
        np.testing.assert_array_equal(x[:, INPUTS.index("agreement_mean")], 0.)
        np.testing.assert_array_equal(x[:, INPUTS.index("c4_centroid_x")], .5)

    def test_rejects_unaligned_images_and_invalid_labels(self):
        for bad in (self.masks[:3], self.masks[:, :-1], self.masks.astype(float), self.masks + 3):
            with self.assertRaises(ValueError):
                features(self.image, bad)
        with self.assertRaises(ValueError):
            features(np.full(self.image.shape, np.nan), self.masks)
