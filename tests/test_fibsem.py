import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

from segq.download import verify
from segq.fibsem import load_cases


class LoaderTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "data.csv").write_text(
            "image_id,image,label_A,label_B,label_C,label_D\n"
            "second,image,a,b,c,d\nfirst,missing,x,y,z,w\n"
        )

    def archive(self, last=4):
        with ZipFile(self.root / "data.zip", "w") as archive:
            for name, value in zip(["image", "a", "b", "c", "d"], [1025, 1, 2, 3, last]):
                stream = BytesIO()
                array = np.full((6, 8), value, dtype=np.uint16 if name == "image" else np.uint8)
                Image.fromarray(array).save(stream, "TIFF")
                archive.writestr(name, stream.getvalue())

    @patch("segq.fibsem.SHAPE", (6, 8))
    def test_limit_preserves_manifest_order_and_bit_depth_without_key(self):
        self.archive()
        case, = load_cases(self.root, 1)
        self.assertEqual(case.image_id, "second")
        self.assertEqual(int(case.image.max()), 1025)
        np.testing.assert_array_equal(case.masks[:, 0, 0], [1, 2, 3, 4])

    @patch("segq.fibsem.SHAPE", (6, 8))
    def test_invalid_class(self):
        self.archive(last=5)
        with self.assertRaisesRegex(ValueError, "labels"):
            list(load_cases(self.root, 1))

    def test_invalid_limit_and_checksum(self):
        with self.assertRaisesRegex(ValueError, "limit"):
            list(load_cases(self.root, 3))
        with self.assertRaisesRegex(ValueError, "checksum"):
            verify(self.root / "data.csv", "incorrect")
