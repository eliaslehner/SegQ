import unittest

import numpy as np

from segq.scoring import disagreement
from segq.spatial_disagreement import candidate, counts, global_map, tiles


class DisagreementTests(unittest.TestCase):
    def setUp(self):
        self.masks = np.array([[[0, 1, 1, 0]], [[0, 1, 2, 1]], [[0, 2, 3, 1]],
                               [[0, 3, 4, 0]]], dtype=np.uint8)

    def test_quartet_counts_and_modal_difference(self):
        np.testing.assert_array_equal(counts(self.masks, 0), [[0, 2, 3, 2]])
        np.testing.assert_allclose(candidate(self.masks, 0), [[0, 2/3, 1, 2/3]])
        np.testing.assert_array_equal(global_map(self.masks), [[0, .5, .75, .5]])
        np.testing.assert_array_equal(global_map(self.masks), disagreement(self.masks))

    def test_trio_and_reordering(self):
        trio = self.masks[:3]
        np.testing.assert_array_equal(candidate(trio, 0), [[0, .5, 1, 1]])
        np.testing.assert_allclose(global_map(trio), [[0, 1/3, 2/3, 1/3]])
        np.testing.assert_array_equal(candidate(trio, 0), candidate(trio[::-1], 2))
        np.testing.assert_array_equal(global_map(trio), global_map(trio[::-1]))

    def test_one_vs_rest_counts_each_class_transition_twice(self):
        np.testing.assert_array_equal(counts(self.masks, 0, label=2), [[0, 1, 1, 0]])
        np.testing.assert_array_equal(global_map(self.masks, label=1), [[0, .5, .25, .5]])
        totals = sum(counts(self.masks, 0, label=k) for k in range(5))
        np.testing.assert_array_equal(totals, 2 * counts(self.masks, 0))

    def test_tile_edges_and_input_checks(self):
        scores = np.zeros((128, 192))
        scores[63, 64] = scores[64, 128] = 1
        np.testing.assert_array_equal(tiles(scores) * 4096, [[0, 1, 0], [0, 0, 1]])
        for invalid in [self.masks[:2], self.masks.astype(float), self.masks + 1]:
            with self.assertRaises(ValueError):
                global_map(invalid)
        with self.assertRaises(ValueError):
            candidate(self.masks, -1)
        with self.assertRaises(ValueError):
            candidate(self.masks, 1, label=5)
        with self.assertRaises(ValueError):
            tiles(scores[:, :-1])
