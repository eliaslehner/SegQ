import csv
import tempfile
import unittest
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

if any(find_spec(pkg) is None for pkg in ("cv2", "sklearn", "joblib")):
    raise unittest.SkipTest("Install requirements-four.txt for combined inference")

import joblib

from segq.four_combined import Prediction
from segq.four_combined_predict import run


class FixtureModel:
    def predict(self, image, masks):
        np.testing.assert_array_equal(masks[:, 0, 0], [1, 1, 2, 1])
        np.testing.assert_equal(image[0, 0], 1025)
        return Prediction(proofread_score=np.array([0.1, 0.9, 0.2, 0.1]),
                          estimated_miou=np.array([0.6, 0.7, 0.8, 0.6]),
                          rank=np.array([3.5, 1., 2., 3.5]))


class CombinedPredictionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "predictions"
        self.model = self.root / "trusted.joblib"
        joblib.dump(FixtureModel(), self.model)
        (self.root / "data.csv").write_text(
            "image_id,image,label_A,label_B,label_C,label_D\n"
            "../escape,image,a,b,c,d\nsecond,image,a,b,c,d\n"
        )
        with ZipFile(self.root / "data.zip", "w") as archive:
            for name, value in zip(["image", "a", "b", "c", "d"], [1025, 1, 1, 2, 1]):
                stream = BytesIO()
                dtype = np.uint16 if name == "image" else np.uint8
                Image.fromarray(np.full((6, 8), value, dtype=dtype)).save(stream, "TIFF")
                archive.writestr(name, stream.getvalue())

    def rows(self, filename):
        with (self.out / filename).open(newline="") as stream:
            return list(csv.DictReader(stream))

    @patch("segq.fibsem.SHAPE", (6, 8))
    def test_all_images_without_key_and_safe_map_paths(self):
        run(self.root, self.model, self.out, maps=True)
        rows = self.rows("rankings.csv")
        self.assertEqual([(r["case_id"], r["candidate_id"]) for r in rows],
                         [(cid, s) for cid in ("../escape", "second") for s in "ABCD"])
        self.assertEqual([float(r["rank"]) for r in rows[:4]], [3.5, 1, 2, 3.5])
        self.assertEqual(float(rows[1]["proofread_score"]), 0.9)
        self.assertEqual(float(rows[1]["estimated_miou"]), 0.7)
        maps = self.rows("maps.csv")
        self.assertEqual(maps, [{"case_id": "../escape", "path": "maps/000001.npz"},
                                {"case_id": "second", "path": "maps/000002.npz"}])
        with np.load(self.out / maps[0]["path"], allow_pickle=False) as data:
            np.testing.assert_array_equal(data["disagreement"], np.full((6, 8), 0.25))

    @patch("segq.fibsem.SHAPE", (6, 8))
    def test_limit_no_maps_and_no_overwrite(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            run(self.root, self.model, self.out, limit=0)
        run(self.root, self.model, self.out, limit=1)
        self.assertEqual(len(self.rows("rankings.csv")), 4)
        self.assertEqual(list(self.out.iterdir()), [self.out / "rankings.csv"])
        with self.assertRaises(FileExistsError):
            run(self.root, self.model, self.out)
