import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

try:
    import cc3d
    import tifffile
except ImportError as exc:
    raise unittest.SkipTest("Install requirements-volumes.txt") from exc

from segq.volumes.data import dump
from segq.volumes.evaluate import benchmark, coverage, evaluate, object_errors, shared_errors
from segq.volumes.run import hashes


class VolumeEvaluation(unittest.TestCase):
    def test_tied_selection_and_export(self):
        row = dict(masks=["b","a"], scores={"pairwise":[.9,.9]}, matched={})
        outcomes = [dict(file=f, surface_dice=d, matched_dice=d) for f,d in zip("ba",[.5,.9])]
        actual = benchmark("demo", row, dict(candidates=outcomes, dice=[.6,.8]))[0]
        self.assertAlmostEqual(actual["top1"], .5)
        self.assertAlmostEqual(actual["first_hit"], 1.)
        self.assertAlmostEqual(actual["surface_dice"], .7)
        self.assertAlmostEqual(actual["dice"], .7)
        self.assertAlmostEqual(actual["first_dice"], .8)

    def test_object_overlap_graph(self):
        gt = np.zeros((4,4,30), bool)
        empty = object_errors(np.zeros_like(gt, dtype=np.uint16), gt)
        self.assertTrue(all(v == 0 for v in empty.values()))
        for x in (0, 7, 14, 21):
            gt[1,1,x:x+5] = True
        labels = cc3d.connected_components(gt, connectivity=6)
        pred = np.zeros_like(gt)
        pred[1,1,:12] = True
        pred[1,1,[14,18,29]] = True
        self.assertEqual(object_errors(labels, pred),
                         dict(reference_components=4, missed=1, partial_under_half=1,
                              split_flags=1, merge_flags=1, extra_components=1))

    def test_identity_shared_errors_and_no_error(self):
        x = np.packbits([1,0,1,1])
        pair = shared_errors([x,x],[3,3],4)[0]
        self.assertEqual((pair["joint"],pair["phi"]), (3,1))
        self.assertIsNone(coverage(np.zeros(4), np.ones(4), np.ones(4)))
        self.assertAlmostEqual(coverage(np.arange(4), np.ones(4), np.ones(4)), .1)
        self.assertAlmostEqual(coverage(np.arange(4), np.ones(4), np.ones(4), .25), .25)

    def test_corruption_stops_evaluation_before_reference(self):
        with tempfile.TemporaryDirectory() as tmp, patch("segq.volumes.evaluate.references") as ref:
            root = Path(tmp)
            (root/"blind").mkdir()
            (root/"blind/maps.npz").write_bytes(b"frozen")
            dump(root/"freeze.json", {"files":hashes(root/"blind")})
            (root/"blind/maps.npz").write_bytes(b"edited")
            with self.assertRaisesRegex(ValueError, "changed"):
                evaluate(root)
            ref.assert_not_called()
