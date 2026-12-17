"""Known foreground counts and invariance checks for the blind estimator."""
import unittest

import numpy as np

from segq.volumes.ranking import scores
from segq.volumes.recapture import estimate


def histogram(masks):
    pattern = sum(mask.astype(int) << i for i, mask in enumerate(masks))
    return np.bincount(pattern.ravel(), minlength=1 << len(masks))


def lattice():
    # 1,000 foreground voxels, two independent axes of missing data.
    x, y, z = np.indices((14, 10, 10))
    truth = x < 10
    masks = [x < 6, x < 8, truth & (y < 6), truth & (y < 8),
             (truth & (z < 9)) | ((x == 10) & (y == 0)), truth | (x > 10)]
    return truth, masks


class Recapture(unittest.TestCase):
    def test_exact_conditional_counts_even_with_false_positives(self):
        truth, masks = lattice()
        result = estimate(histogram(masks))
        self.assertEqual(result.foreground, 1000)
        np.testing.assert_array_equal(result.anchors, [False, True, False, True, False, False])
        actual = [2 * (m & truth).sum() / (m.sum() + truth.sum()) for m in masks]
        np.testing.assert_array_equal(result.scores["recapture"], actual)
        self.assertEqual(result.scores["recapture"].argmax(), 4)

    def test_permutation_copy_and_empty_mask(self):
        _, masks = lattice()
        names = [2, 1, 0, 3, 5, 5, 4, 1]
        variants = [masks[i] for i in names] + [np.zeros_like(masks[0])]
        original = estimate(histogram(masks))
        copy = estimate(histogram(variants))
        self.assertEqual(copy.foreground, original.foreground)
        np.testing.assert_array_equal(copy.scores["recapture"][:-1],
                                      original.scores["recapture"][names])
        self.assertEqual(copy.scores["recapture"][-1], 0)
        # Repeated slots and omitted masks must work without the raw TIFFs.
        reduced = estimate(histogram(masks), names)
        for key in ("unique", "recapture"):
            np.testing.assert_array_equal(reduced.scores[key], original.scores[key][names])

    def test_no_capture_evidence_falls_back_to_one_vote_per_mask(self):
        _, masks = lattice()
        hist = histogram(masks)
        for idx in ([0, 1, 1, 5], [0, 0, 0], [1, 3, 4], [2, 3]):
            with self.subTest(idx=idx):
                r = estimate(hist, idx)
                baseline = scores(hist, np.eye(6), {"individual": np.zeros(6)}, idx)
                self.assertIsNone(r.foreground)
                for key in ("pairwise", "unique"):
                    np.testing.assert_array_equal(r.scores[key], baseline[key])
                np.testing.assert_array_equal(r.scores["recapture"], baseline["unique"])
        np.testing.assert_array_equal(estimate([100, 0, 0, 0]).scores["recapture"], [1, 1])

    def test_disjoint_or_impossible_captures(self):
        x = np.arange(100)
        for second in (x >= 60, x >= 59):
            r = estimate(histogram([x < 60, second, x < 100]))
            self.assertEqual(r.pairs, int(second[59]))
            self.assertIsNone(r.foreground)
            self.assertTrue(np.isfinite(r.scores["recapture"]).all())

    def test_no_triple_overlap_does_not_invent_captured_voxels(self):
        _, masks = lattice()
        isolated = np.indices(masks[0].shape)[0] == 13
        result = estimate(histogram([*masks, isolated]))
        self.assertEqual(result.foreground, 1000)
        self.assertEqual(result.scores["recapture"][-1], 0.)

    def test_shared_missing_slab_with_independent_background_captures(self):
        x, y, z = np.indices((20, 10, 10))
        truth = x < 10
        # Both omissions miss 20% together. Two independent supersets
        # and a mixed mask supply a check on the total foreground.
        masks = [(x < 8) & (y < 7), (x < 8) & (z < 7),
                 truth | (y < 2), truth | (z < 2),
                 ((x < 9) & (x > 0)) | (x == 10)]
        result = estimate(histogram(masks))
        self.assertEqual(result.foreground, 1000)
        self.assertEqual(result.basis, "background")
        expected = [2 * (m & truth).sum() / (m.sum() + truth.sum()) for m in masks]
        np.testing.assert_array_equal(result.scores["recapture"], expected)
        reduced = estimate(histogram(masks), [0, 1, 2, 3])
        self.assertEqual(reduced.basis, "foreground")
        self.assertEqual(reduced.foreground, 800)

    def test_inputs(self):
        for bad in ([0, 0, 0, 0], [1, 0, -1, 1], [1, 1, 1], [0, 1], [0., 1., 1., 0.]):
            with self.assertRaises(ValueError):
                estimate(bad)
        for bad in ([1], [-1, 1], [1, 2], [1.5, 1]):
            with self.assertRaises(ValueError):
                estimate([1, 2, 3, 4], bad)
