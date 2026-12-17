import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import tifffile
    from scipy import ndimage
except ImportError as exc:
    raise unittest.SkipTest("Install requirements-volumes.txt") from exc

from segq.volumes.data import inventory, read_volume
from segq.volumes.export import export, validate
from segq.volumes.spatial import allocation, pack_surface, review, sizes, surface_dice


class VolumeIO(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)

    def test_inventory(self):
        base = "CryoET_Synaptic_Vesicle/"
        names = [base+"image/CryoET011.tiff"]
        names += [base+f"segmentations/CryoET011_pred_{i:03}.tif" for i in range(8)]
        valid = inventory(names, "cryo", True)
        self.assertEqual(inventory(names + [base+"sample_groundtruth/CryoET011_gt.tiff"],
                                   "cryo", True), valid)
        for bad in (names[:-1], names + names[1:2], names + [base+"image/../other.tif"]):
            with self.assertRaises(ValueError):
                inventory(bad, "cryo", True)

    def test_export(self):
        cases = {i: {"masks": [f"base/seg/{i}_{j}" for j in "acb"]} for i in "ba"}
        results = {i: dict(**c, scores={"x": [1., 2., 2.]}) for i,c in cases.items()}
        folder = self.root/"sub"
        export(folder, cases, results, "x")
        self.assertEqual((folder/"a.csv").read_text(), "file\na_b\na_c\na_a\n")
        for text in ("file,rank\na_b,1\n", "file\na_c\na_a\na_b\n",
                     "file\na_b\na_c\n", "file\na_b\na_b\na_a\n", "file\nb_b\na_c\na_a\n"):
            (folder/"a.csv").write_text(text)
            with self.assertRaises(ValueError):
                validate(folder, cases, results, "x")
        export(self.root/"one", cases, results, "x", "dataset", "relative")
        self.assertEqual((self.root/"one/ranking.csv").read_text().splitlines(),
                         ["file"]+[f"seg/{i}_{j}" for i in "ab" for j in "bca"])

    def test_mask_validation(self):
        path = self.root/"a.tif"
        a = np.zeros((8, 16, 16), dtype=np.uint8)
        tifffile.imwrite(path, a)
        self.assertFalse(read_volume(path, shape=a.shape)[0].any())
        with self.assertRaises(ValueError):
            read_volume(path, shape=(8, 8, 8))
        a[-1,-1,-1] = 2
        tifffile.imwrite(path, a)
        with self.assertRaises(ValueError):
            read_volume(path, shape=a.shape)

    def test_surface_matches_edt_across_slabs(self):
        rng = np.random.default_rng(42)
        masks = rng.random((2, 35, 64, 64)) > .95
        packed = [pack_surface(m) for m in masks]
        a, b = [m & ~ndimage.binary_erosion(m, border_value=1) for m in masks]
        hits = (ndimage.distance_transform_edt(~a)[b] <= 1.5).sum()
        hits += (ndimage.distance_transform_edt(~b)[a] <= 1.5).sum()
        self.assertAlmostEqual(surface_dice(*packed), hits / (a.sum()+b.sum()))

    def test_review_budget_and_ties(self):
        code = np.zeros((34, 128, 128), dtype=np.uint16)
        code[:16] = 3
        volumes = sizes(code.shape)
        density = review(self.root/"test.npz", code, 4, [pack_surface(code > 0)])
        self.assertEqual(density["entropy"][0,0,0], 1)
        self.assertEqual(density["disagreement"][0,0,0], .5)
        weights = allocation(density["entropy"], volumes)
        self.assertAlmostEqual((weights*volumes).sum()/volumes.sum(), .1)
        self.assertTrue(np.all(weights[0] == weights[0,0,0]))
        self.assertFalse(weights[1:].any())
