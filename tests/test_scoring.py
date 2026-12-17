import unittest

import numpy as np

from segq.scoring import dice, disagreement, features, intensity_residual, rank, ranks


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.truth = np.zeros((20, 20), dtype=np.uint8)
        self.truth[6:11, 6:11] = 1

    def test_foreground_macro_dice(self):
        a = np.array([0, 1, 1, 0], np.uint8)
        b = np.array([0, 1, 1, 2], np.uint8)
        self.assertEqual(dice(a, b), 0.5)
        self.assertEqual(dice(a, a), 1)
        self.assertTrue(np.isnan(dice(a * 0, a * 0)))

    def test_midranks_and_full_fallback(self):
        np.testing.assert_array_equal(ranks([4, 3, 4, -2]), [1.5, 3, 1.5, 4])
        masks = np.zeros((4, 10, 10), dtype=np.uint8)
        result = rank(*features(masks[0], masks))
        np.testing.assert_array_equal(result.winners("combined"), np.arange(4))
        self.assertEqual(len(result.flags), 3)

    def test_missing_signal_never_breaks_a_tie(self):
        result = rank(np.eye(3), np.array([1.0, np.nan, 2.0]))
        np.testing.assert_array_equal(result.ranks["combined"], [2, 2, 2])

    def test_shared_errors_and_intensity_collapse(self):
        for offset in (2, 3):
            shifted = np.roll(self.truth, offset, axis=1)
            models = np.stack([shifted] * 3)
            self.assertFalse(disagreement(models).any())
            residual = intensity_residual(self.truth, shifted)
            if offset == 2:
                np.testing.assert_array_equal(residual > 0, self.truth != shifted)
            else:
                self.assertIsNone(residual)
            masks = np.stack([self.truth, *models])
            result = rank(*features(self.truth, masks))
            self.assertAlmostEqual(result.agreement[0], 1 - offset / 5)
            np.testing.assert_array_equal(result.winners("agreement"), [1, 2, 3])
            np.testing.assert_array_equal(result.winners("boundary"), [0])
            np.testing.assert_allclose(disagreement(masks), (self.truth != shifted) / 4)

    def test_permutation(self):
        masks = np.stack([np.roll(self.truth, i, axis=1) for i in [0, 1, 2, 7]])
        order = [2, 3, 1, 0]
        a = rank(*features(self.truth, masks))
        b = rank(*features(self.truth, masks[order]))
        for k in a.ranks:
            np.testing.assert_array_equal(a.ranks[k][order], b.ranks[k])
