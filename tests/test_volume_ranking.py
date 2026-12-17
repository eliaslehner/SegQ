import json
import unittest
from collections import Counter

import numpy as np

from segq.volumes.ranking import metrics, scenarios, scores


def histogram(masks):
    codes = sum(mask.astype(int) << i for i, mask in enumerate(masks))
    return np.bincount(codes.ravel(), minlength=1 << len(masks))


def dice(a, b):
    total = a.sum() + b.sum()
    return 2 * (a & b).sum() / total if total else 1.0


class VolumeRanking(unittest.TestCase):
    def test_histogram_matches_voxel_comparisons_in_every_scenario(self):
        rng = np.random.default_rng(42)
        k = 8
        masks = rng.random((k, 2, 6, 8)) < 0.3
        masks[0] = masks[1]
        masks[2] = False
        surface = rng.random((k, k))
        surface = (surface + surface.T) / 2
        np.fill_diagonal(surface, 1)
        hist = histogram(masks)
        individual = {"image3d": rng.random(k), "individual": rng.random(k)}
        for kind, members in scenarios(k):
            with self.subTest(kind=kind, members=members):
                result = scores(hist, surface, individual, members)
                selected = masks[list(members)]
                for signal, values in individual.items():
                    np.testing.assert_array_equal(result[signal], values[list(members)])
                for i, mask in enumerate(selected):
                    peers = np.delete(selected, i, 0)
                    majority = peers.sum(axis=0) > len(peers) / 2
                    self.assertAlmostEqual(result["loo"][i], dice(mask, majority))
                    self.assertAlmostEqual(result["pairwise"][i],
                                           np.mean([dice(mask, p) for p in peers]))
                    contacts = surface[members[i], list(members)]
                    self.assertAlmostEqual(result["surface"][i], np.delete(contacts, i).mean())
                    unique = [p for p in np.unique(peers, axis=0) if not np.array_equal(mask, p)]
                    expected = np.mean([dice(mask, p) for p in unique]) if unique else 1
                    self.assertAlmostEqual(result["unique"][i], expected)

    def test_permutation_and_duplication(self):
        rng = np.random.default_rng(13)
        k = 10
        hist = rng.integers(0, 1000000, 1 << k)
        x = rng.random((k, k))
        surface = (x + x.T) / 2
        np.fill_diagonal(surface, 1)
        individual = {"individual": rng.random(k)}
        full = scores(hist, surface, individual, range(k))
        for kind, idx in scenarios(k):
            if kind in {"reverse", "shuffle", "duplicate"}:
                result = scores(hist, surface, individual, idx)
                signals = ["unique", "individual"] if kind == "duplicate" else full
                for signal in signals:
                    np.testing.assert_array_equal(full[signal][list(idx)], result[signal])

    def test_all_empty_duplicate_and_two_peer_majority_tie(self):
        masks = np.zeros((3, 3, 2, 2), dtype=bool)
        independent = {"individual": [0, 0, 0]}
        result = scores(histogram(masks), np.ones((3, 3)), independent, range(3))
        for method in ("pairwise", "loo", "surface", "unique"):
            np.testing.assert_array_equal(result[method], np.ones(3))
        masks[0, 0] = True
        result = scores(histogram(masks), np.eye(3), independent, range(3))
        np.testing.assert_array_equal(result["loo"], [0, 1, 1])
        np.testing.assert_array_equal(result["pairwise"], [0, 0.5, 0.5])
        np.testing.assert_array_equal(result["unique"], [0, 0, 0])
        np.testing.assert_array_equal(result["hybrid"], [4 / 3, 7 / 3, 7 / 3])

    def test_enumeration(self):
        for k, triples, halves in [(8, 56, 70), (10, 120, 252)]:
            runs = list(scenarios(k))
            self.assertEqual(runs, list(scenarios(k)))
            self.assertEqual(len(set(runs)), len(runs))
            self.assertEqual(Counter(kind for kind, _ in runs), {
                "full": 1, "triple": triples, "half": halves, "omit": k,
                "duplicate": k, "reverse": 1, "shuffle": 1,
            })

    def test_invalid_inputs(self):
        for idx in [[0], [-1, 1], [1, 3]]:
            with self.assertRaises(ValueError):
                scores(np.ones(8, int), np.eye(3), {"individual": np.ones(3)}, idx)
        with self.assertRaises(ValueError):
            scores(np.ones(7, int), np.eye(3), {"individual": np.ones(3)}, range(3))
        with self.assertRaises(ValueError):
            metrics([1, 2], [np.nan, 0])


class RankingMetrics(unittest.TestCase):
    def test_tied_winners_and_tied_targets(self):
        # One concordant pair, three reversals, one predicted and one true tie.
        result = metrics([1, 1, 0, 0.5], [1, 0.25, 1, 0.5])
        self.assertEqual(result["ties"], 2)
        self.assertEqual(result["dice"], 0.625)
        self.assertEqual(result["gap"], 0.375)
        self.assertEqual(result["top1"], 0.5)
        self.assertEqual(result["pair_accuracy"], 0.3)
        self.assertEqual(result["tau"], -0.4)
        self.assertAlmostEqual(result["rho"], -7 / 18)
        json.dumps(result, allow_nan=False)

    def test_undefined_correlations_and_no_comparable_pairs(self):
        tied = metrics([1, 1, 1], [1, 0, 0])
        self.assertIsNone(tied["rho"])
        self.assertIsNone(tied["tau"])
        self.assertEqual(tied["pair_accuracy"], 0.5)
        self.assertEqual(tied["top1"], 1 / 3)
        same = metrics([3, 2, 1], [0.8, 0.8, 0.8])
        self.assertEqual(same["top1"], 1)
        self.assertIsNone(same["pair_accuracy"])
        self.assertIsNone(same["rho"])
        self.assertIsNone(same["tau"])
        self.assertEqual(same["gap"], 0)

    def test_correlations_against_scipy(self):
        try:
            from scipy.stats import kendalltau, spearmanr
        except ImportError:
            self.skipTest("SciPy is optional in the 2D environment")
        rng = np.random.default_rng(22)
        for _ in range(25):
            a, b = rng.integers(0, 5, (2, 10))
            actual = metrics(a, b)
            self.assertAlmostEqual(actual["tau"], kendalltau(a, b).statistic)
            self.assertAlmostEqual(actual["rho"], spearmanr(a, b).statistic)
