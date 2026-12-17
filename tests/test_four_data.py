import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np

if any(find_spec(pkg) is None for pkg in ("cv2", "sklearn")):
    raise unittest.SkipTest("Install requirements-four.txt for development preparation")

from segq.fibsem import Case
from segq.four_data import DEV, TRAIN, development_ids, extract, similarity_filter


class DevelopmentTests(unittest.TestCase):
    def test_only_development_ids(self):
        groups = {i: ("train" if i < TRAIN else "validation" if i < DEV else "test")
                  for i in range(DEV + 19)}
        self.assertEqual(development_ids(groups), list(range(DEV)))
        groups[2] = "test"
        with self.assertRaises(ValueError):
            development_ids(groups)

    def test_filter_includes_transitive_neighbors(self):
        a = np.array([1., -1., 0, 0])
        b = np.array([0., 0., 1., -1.])
        angles = np.radians([90, 30, 15, 0])
        thumbs = [a*np.cos(t) + b*np.sin(t) for t in angles]
        np.testing.assert_array_equal(similarity_filter(thumbs, 3), [True, False, False])

    @patch("segq.four_data.TRAIN", 1)
    def test_synthetic_examples_only_from_training(self):
        rng = np.random.default_rng(42)
        image = rng.integers(0, 256, (48, 64), np.uint8)
        masks = np.zeros((4, 48, 64), dtype=np.uint8)
        masks[:, 8:42, 6:55] = 2
        cases = [Case("a", image, masks), Case("b", image[::-1], masks*0)]
        result = extract(cases, ["a", "b"], 2)
        self.assertEqual(result["originals"].shape, (2, 4, 46))
        self.assertEqual(result["altered"].shape, (1, 8, 46))
        self.assertEqual(result["retention"].shape, (1, 8))
        with self.assertRaises(ValueError):
            extract(cases, ["b", "a"], 1)
