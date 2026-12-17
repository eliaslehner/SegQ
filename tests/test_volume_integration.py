"""From a ZIP with an unreadable annotation to eight validated original filenames."""

import io
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

try:
    import cc3d
    import scipy
    import tifffile
except ImportError as exc:
    raise unittest.SkipTest("Install requirements-volumes.txt") from exc

from segq.volumes.data import inputs, stage
from segq.volumes.check import check
from segq.volumes.evaluate import evaluate
from segq.volumes.export import export
from segq.volumes import recapture_run
from segq.volumes.report import snapshot
from segq.volumes.run import run, verify


def tiff(a):
    f = io.BytesIO()
    tifffile.imwrite(f, a, photometric="minisblack")
    return f.getvalue()


class BlindIntegration(unittest.TestCase):
    def test_pilot_never_reads_annotations(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            source = root/"pilot.zip"
            base = "CryoET_Synaptic_Vesicle/"
            x = np.zeros((9,64,64), dtype=np.float32)
            x[:,20:40,20:40] = 1
            with zipfile.ZipFile(source, "w") as archive:
                archive.writestr(base+"image/CryoET011.tiff", tiff(x))
                archive.writestr(base+"sample_groundtruth/CryoET011_gt.tiff", b"unreadable")
                for i in range(8):
                    mask = np.roll(x, max(0,i-1), axis=-1).astype("uint8")
                    archive.writestr(base+f"segmentations/CryoET011_pred_{i:03}.tif", tiff(mask))
            original = zipfile.ZipFile.open
            def protected(z, name, *args, **kwargs):
                if "sample_groundtruth" in str(name):
                    raise AssertionError("Unexpected annotation access")
                return original(z, name, *args, **kwargs)
            with patch.object(zipfile.ZipFile, "open", protected):
                stage(root, "cryo", True, source)
            self.assertFalse(any("groundtruth" in str(p) for p in inputs(root,"cryo",True).rglob("*")))
            source.unlink()
            dest = root/"run"
            run(root, "cryo", dest, pilot=True)
            _, rows = verify(dest)
            self.assertEqual(rows["CryoET011"]["duplicates"], [[1,0]])
            # The re-ranker needs no image, reference or target table.
            portable = root/"recapture"
            original_open = Path.open
            def no_labels(path, *args, **kwargs):
                if "evaluation" in path.parts or path.suffix in (".tif", ".tiff", ".zip"):
                    raise AssertionError(f"Unexpected read of {path}")
                return original_open(path, *args, **kwargs)
            with patch.object(Path, "open", no_labels):
                recapture_run.rank(dest, portable)
                frozen, reranked = recapture_run.verify(portable)
                self.assertTrue(frozen["pilot"])
                self.assertEqual(reranked["CryoET011"]["scores"]["unique"],
                                 rows["CryoET011"]["scores"]["unique"])
                with self.assertRaises(FileExistsError):
                    recapture_run.rank(dest, portable)
                (portable/"sensitivity.csv").write_text("changed")
                with self.assertRaisesRegex(ValueError, "Changed file"):
                    recapture_run.verify(portable)
            snapshot(dest, root/"bundle")
            check(root/"bundle")
            (root/"bundle/submission/CryoET011.csv").write_text("file\n")
            with self.assertRaisesRegex(ValueError, "columns or order"):
                check(root/"bundle")
            export(root/"combined", rows, rows, "loo", "dataset", "archive")
            self.assertEqual(len((root/"combined/ranking.csv").read_text().splitlines()), 9)
            with patch("segq.volumes.evaluate.references") as ref:
                with self.assertRaisesRegex(ValueError, "complete frozen"):
                    evaluate(dest, root)
                ref.assert_not_called()
            (dest/"blind/submission/CryoET011.csv").write_text("file\n")
            with self.assertRaisesRegex(ValueError, "changed"):
                verify(dest)
