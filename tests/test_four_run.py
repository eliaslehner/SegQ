import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

if any(find_spec(pkg) is None for pkg in ("cv2", "sklearn")):
    raise unittest.SkipTest("Install requirements-four.txt for ranking")

from segq.four_run import SELF, SUPERVISED, TRAIN, predictions, run, targets


class RunTests(unittest.TestCase):
    def test_key_scope(self):
        with self.assertRaises(ValueError):
            run(None, None, SELF, Path("key.csv"))
        with self.assertRaises(ValueError):
            run(None, None, SUPERVISED)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "key.csv"
            ids = [str(i) for i in range(TRAIN)]
            path.write_text("image_id,A,B,C,D\n" + "".join(i + ",a,b,proofread,d\n" for i in ids)
                            + "validation,proofread,proofread,proofread,proofread\n")
            flags = targets(path, ids)
            self.assertTrue(flags[:, 2].all())
            self.assertEqual(flags.sum(), TRAIN)
            with self.assertRaises(ValueError):
                targets(path, ids + ["validation"])

    @patch("segq.four_run.DEV", 6)
    @patch("segq.four_run.TRAIN", 4)
    def test_provenance_of_every_fit(self):
        x = np.arange(6)[:, None, None] * np.ones((6, 4, 46))
        data = dict(originals=x, altered=x[:4], retention=x[:4], filtered=[False, True, True, False])
        batch = np.array([1, 1, 2, 2])

        def predict(model, inputs):
            return np.zeros((len(inputs), 4))

        with (patch("segq.four_run.scores", side_effect=predict),
              patch("segq.four_run.fit_self") as train_self,
              patch("segq.four_run.fit_supervised") as train_supervised):
            predictions(data, batch)
            train_supervised.assert_not_called()
            predictions(data, batch, x[:4])
            for model in (train_self, train_supervised):
                self.assertEqual(model.call_count, 4)
                for call, ids in zip(model.call_args_list, ([0, 1, 2, 3], [2, 3], [0, 1], [1, 2])):
                    for group in call.args:
                        np.testing.assert_array_equal(group[:, 0, 0], ids)
