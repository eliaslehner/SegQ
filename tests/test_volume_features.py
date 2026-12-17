import json
import unittest
from importlib.util import find_spec

import numpy as np

if not all(find_spec(pkg) for pkg in ("scipy", "cc3d")):
    raise unittest.SkipTest("Install the volume dependencies for 3D scoring")

from segq.volumes.features import measure, prepare


class SingleMaskTests(unittest.TestCase):
    def setUp(self):
        self.cube = np.zeros((24, 25, 26), bool)
        self.cube[8:16, 8:16, 8:16] = True

    def test_alignment_sign_and_independence(self):
        prep = prepare(self.cube)
        aligned = measure(prep, self.cube)
        shifted = measure(prep, np.roll(self.cube, 4, axis=1))
        inverted = measure(prepare(17 - 4*self.cube), self.cube)
        self.assertEqual(aligned, measure(prep, self.cube))
        json.dumps(aligned, allow_nan=False)
        for key in ("image2d", "image3d", "individual"):
            self.assertGreater(aligned[key], shifted[key])
            self.assertAlmostEqual(aligned[key], inverted[key], places=5)
        self.assertAlmostEqual(aligned["image3d_step"], -inverted["image3d_step"], places=5)
        self.assertEqual(aligned["structure"], shifted["structure"])
        self.assertEqual(aligned["internal_faces"], 6*8**2)
        self.assertEqual(aligned["image2d_faces"], 4*8**2)
        self.assertEqual(aligned["image3d_faces"], 6*8**2)
        self.assertEqual(aligned["structure"], 7/8)
        self.assertEqual(aligned["individual"], (2*aligned["image3d"] + 7/8) / 3)

    def test_only_axial_transition(self):
        slab = np.zeros_like(self.cube)
        slab[:11] = True
        prep = prepare(slab)
        row = measure(prep, slab)
        # A cropped step has only one transition. The frame is not a surface.
        self.assertEqual(row["internal_faces"], 25*26)
        self.assertEqual(row["clipped_components"], 1)
        self.assertEqual(row["image2d"], 0.)
        self.assertTrue(row["image2d_no_gradient"])
        self.assertEqual(row["axial"], row["image3d"])
        profile = prep.xyz[:, 0, 0].astype(float)
        edge = profile[10] - profile[11]
        control = (profile[7] - profile[8] + profile[13] - profile[14])/2
        self.assertAlmostEqual(row["image3d_gradient"], (edge - control) / (edge + control))
        self.assertAlmostEqual(row["image3d_step"], profile[13] - profile[8])
        self.assertEqual(row["image3d_contrast"], 1.)
        self.assertAlmostEqual(row["continuity_z"], 20/21)

    def test_pooled_xy_ignores_slice_order(self):
        order = np.random.default_rng(42).permutation(len(self.cube))
        shuffled = self.cube[order]
        a = measure(prepare(self.cube), self.cube)
        b = measure(prepare(shuffled), shuffled)
        self.assertEqual(a["image2d"], b["image2d"])
        self.assertGreater(a["continuity_z"], b["continuity_z"])
        self.assertNotEqual(a["image3d"], b["image3d"])

    def test_bridge_fragment_and_cavity(self):
        mask = np.zeros_like(self.cube)
        mask[6:13, 6:13, 4:11] = True
        mask[6:13, 6:13, 14:21] = True
        prep = prepare(mask)
        separated = measure(prep, mask)
        self.assertEqual(separated["components"], 2)
        self.assertEqual(separated["weak_necks"], 0)
        mask[9, 9, 11:14] = True
        mask[0, 3, 5] = True
        joined = measure(prep, mask)
        self.assertEqual(joined["weak_necks"], 1)
        self.assertEqual(joined["tiny_components"], 1)
        self.assertEqual(joined["single_slice_components"], 1)
        self.assertEqual(joined["tiny_fraction"], 1/(2*7**3 + 4))
        self.assertEqual(joined["cavities"], 0)
        mask[9, 9, 7] = False
        self.assertEqual(measure(prep, mask)["cavities"], 1)
        mask[9, 9, :7] = False
        self.assertEqual(measure(prep, mask)["cavities"], 0)

    def test_flagged_fallbacks_and_invalid_inputs(self):
        prep = prepare(np.ones_like(self.cube))
        for mask in (np.zeros_like(self.cube), np.ones_like(self.cube), self.cube):
            row = measure(prep, mask)
            json.dumps(row, allow_nan=False)
            self.assertTrue(row["image3d_no_gradient"])
            self.assertTrue(row["image3d_no_contrast"])
            self.assertEqual(row["image3d"], 0.)
            self.assertEqual(row["constant_mask"], mask is not self.cube)
            if row["constant_mask"]:
                self.assertEqual(row["individual"], 0.)
        for bad in (self.cube[0], np.zeros((0, 1, 1)), np.full((2, 2, 2), np.nan)):
            with self.assertRaises(ValueError):
                prepare(bad)
        for bad in (self.cube[:-1], self.cube.astype(int)):
            with self.assertRaises(ValueError):
                measure(prep, bad)
