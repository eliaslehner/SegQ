import csv
import io
import itertools
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

from segq import spatial_predict as predict
from segq.review import BUDGET, TILE


def write_case(root, image, masks):
    slots = "ABCD"[:len(masks)]
    header = ["image_id", "image", *["label_" + s for s in slots]]
    with (root / "data.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerow(["sample", "image.tif", *[s + ".tif" for s in slots]])
    with ZipFile(root / "data.zip", "w") as archive:
        for name, array in zip(["image", *slots], [image, *masks], strict=True):
            raw = io.BytesIO()
            Image.fromarray(array).save(raw, "TIFF")
            archive.writestr(name + ".tif", raw.getvalue())


def records(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


class PredictionTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.out = self.root / "output"
        self.image = np.zeros((384, 512), np.uint16)
        self.image[90:240, 150:250] = 1000
        mask = (self.image > 0).astype(np.uint8)
        self.masks = np.stack([mask, np.roll(mask, 6, 0), np.roll(mask, 24, 1)])

    def test_key_free_cli_exports_rank_and_tile_coordinates_for_each_winner(self):
        write_case(self.root, self.image, self.masks)
        subprocess.run([sys.executable, "-m", "segq.spatial_predict", "--data", str(self.root),
                        "--out", str(self.out)], check=True, capture_output=True, text=True)
        ranks = records(self.out / "rankings.csv")
        self.assertEqual(len(ranks), 3)
        self.assertEqual({r["candidate_id"] for r in ranks}, set("ABC"))
        self.assertEqual(sum(float(r["rank"]) for r in ranks), 6)
        self.assertAlmostEqual(sum(float(r["selection_weight"]) for r in ranks), 1)
        queue = records(self.out / "tiles.csv")
        winners = {r["candidate_id"] for r in ranks if float(r["selection_weight"])}
        self.assertEqual({t["candidate_id"] for t in queue}, winners)
        for winner in winners:
            rows = [t for t in queue if t["candidate_id"] == winner]
            self.assertEqual(len(rows), BUDGET)
            coords = {(int(r["y"]), int(r["x"])) for r in rows}
            self.assertEqual(len(coords), BUDGET)
            self.assertTrue(all(y in range(0, 384, TILE) and x in range(0, 512, TILE)
                                for y, x in coords))
            scores = [float(t["directed"]) for t in rows]
            self.assertEqual(scores, sorted(scores, reverse=True))
        with self.assertRaises(FileExistsError):
            predict.run(self.root, self.out)

    def test_swapping_candidates_preserves_ranks_and_review_maps(self):
        ranking, maps = predict.priorities(self.image, self.masks)
        self.assertEqual(len(maps), 1)
        for perm in itertools.permutations(range(3)):
            order = list(perm)
            permuted, changed = predict.priorities(self.image, self.masks[order])
            np.testing.assert_array_equal(permuted, ranking[order])
            self.assertEqual({order[i] for i in changed}, set(maps))
            for i, layer in changed.items():
                np.testing.assert_array_equal(layer, maps[order[i]])

    def test_tied_masks_have_separate_queues_and_stable_cutoff_order(self):
        write_case(self.root, self.image, self.masks[[0, 0, 0]])
        (self.root / "key.csv").write_bytes(b"not a key")
        predict.run(self.root, self.out, budget=2)
        ranks = records(self.out / "rankings.csv")
        for r in ranks:
            self.assertEqual(float(r["rank"]), 2)
            self.assertAlmostEqual(float(r["selection_weight"]), 1/3)
        queue = records(self.out / "tiles.csv")
        self.assertEqual([(r["candidate_id"], int(r["x"]), int(r["y"])) for r in queue],
                         [(s, x, 0) for s in "ABC" for x in (0, TILE)])

    def test_quartet_or_duplicate_is_rejected_before_tiff_reads(self):
        write_case(self.root, self.image, self.masks[[0, 1, 2, 0]])
        path = self.root / "data.csv"
        with patch.object(predict, "_read_tiff") as read:
            for manifest in (path.read_text(),
                             "image_id,image,label_A,label_B,label_C\none,i,a,a,c\n",
                             "image_id,image,label_A,label_B,label_C\none,i,a,b,c,d\n",
                             "image_id,image,label_A,label_B,label_C\none,i,a,b,c\none,j,d,e,f\n",
                             "image_id,image,label_A,label_B,label_C\n"):
                path.write_text(manifest)
                with self.assertRaises(ValueError):
                    predict.run(self.root, self.out)
            read.assert_not_called()

    def test_reject_invalid_planes_and_budget(self):
        for masks in [self.masks[:2], self.masks[[0, 1, 2, 0]], self.masks[:, :, :-1],
                      self.masks.astype(float), self.masks + 4]:
            with self.assertRaises(ValueError):
                predict.priorities(self.image, masks)
        for image in [self.image.astype(float), self.image[:, :-1], self.image[:, :, None]]:
            with self.assertRaises(ValueError):
                predict.priorities(image, self.masks)
        write_case(self.root, self.image, self.masks)
        for budget in (0, -1, 49):
            with self.assertRaises(ValueError):
                predict.run(self.root, self.root / str(budget), budget=budget)


class BenchmarkIsolationTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.image = np.zeros((384, 512), np.uint8)
        self.image[100:160, 90:160] = 1
        self.masks = np.stack([self.image, np.roll(self.image, 3, 0), np.roll(self.image, 50, 1)])
        (self.root / "key.csv").write_text("image_id,A,B,C,D\nsample,m1,proofread,m2,m3\n")

    def test_reference_is_read_after_export_and_cannot_change_predictions(self):
        from segq import spatial_evaluation as evaluate

        def benchmark(reference, name):
            out = self.root / name
            write_case(self.root, self.image, np.insert(self.masks, 1, reference, axis=0))
            events = []

            original_read = predict._read_tiff

            def read(archive, path):
                events.append(path)
                return original_read(archive, path)

            def score(image, masks):
                events.append("scoring")
                np.testing.assert_array_equal(masks, self.masks)
                return original(image, masks)

            def export(*args):
                result = predict.export_case(*args)
                events.append("exported")
                return result

            original = predict.priorities
            with (patch.object(evaluate, "partitions", return_value={"sample": "validation"}),
                  patch.object(evaluate, "SHAPE", self.image.shape),
                  patch.object(evaluate, "verify"),
                  patch.object(predict, "_read_tiff", side_effect=read),
                  patch.object(evaluate, "_read_tiff", side_effect=read),
                  patch.object(predict, "priorities", side_effect=score),
                  patch.object(evaluate, "export_case", side_effect=export)):
                summary = evaluate.evaluate(self.root, out)
            self.assertEqual(events, ["image.tif", "A.tif", "C.tif", "D.tif",
                                      "scoring", "exported", "B.tif"])
            self.assertEqual(len(records(out / "rankings.csv")), 3)
            self.assertEqual({r["candidate_id"] for r in records(out / "rankings.csv")}, set("ABC"))
            self.assertEqual({r["method"] for r in records(out / "evaluation.csv")},
                             {"ordinary", "directed"})
            return summary

        first = benchmark(self.masks[0], "first")
        second = benchmark(self.masks[2], "second")
        self.assertNotEqual(first["selection"]["top1"], second["selection"]["top1"])
        for table in ("rankings.csv", "tiles.csv"):
            self.assertEqual((self.root / "first" / table).read_bytes(),
                             (self.root / "second" / table).read_bytes())

    def test_reject_bad_key_before_feature_extraction(self):
        from segq import spatial_evaluation as evaluate

        write_case(self.root, self.image, np.stack([self.image] * 4))
        (self.root / "key.csv").write_text("image_id,A,B,C,D\nsample,m1,proofread,m2,proofread\n")
        with (patch.object(evaluate, "partitions", return_value={"sample": "validation"}),
              patch.object(evaluate, "verify"), patch.object(predict, "features") as features):
            with self.assertRaisesRegex(ValueError, "one proofread"):
                evaluate.evaluate(self.root, self.root / "out")
            features.assert_not_called()
