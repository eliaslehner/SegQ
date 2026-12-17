import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import cc3d
    import tifffile
except ImportError as exc:
    raise unittest.SkipTest("Install requirements-volumes.txt") from exc

from segq.volumes.data import digest, dump, load, table
from segq.volumes.recapture_eval import REFERENCES, _targets, evaluate


class RecaptureEvaluation(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.bundle, self.parent, self.out = root/"bundle", root/"parent", root/"report"
        self.bundle.mkdir()
        evaluation = self.parent/"evaluation"
        evaluation.mkdir(parents=True)
        self.audit, self.targets = evaluation/"audit.json", evaluation/"targets.csv"
        self.results, self.rows = {}, []
        for roi in REFERENCES["placenta"]:
            masks = [f"example/{roi}_{i}.tif" for i in range(10)]
            scores = dict(recapture=[1, 1]+[0]*8, pairwise=list(range(10)), unique=[0]*10)
            self.results[roi] = dict(masks=masks, scores=scores, matched={})
            for i, mask in enumerate(masks):
                self.rows.append(dict(roi=roi, index=i, file=Path(mask).name,
                                      dice=1-i/10, matched_dice=0, surface_dice=i/10))
        table(self.targets, self.rows)
        dump(self.parent/"inputs.json", {"synthetic": True})
        files = {"inputs.json": digest(self.parent/"inputs.json")}
        parent = dict(pilot=False, dataset="placenta", files=files)
        dump(self.parent/"freeze.json", parent)
        source = digest(self.parent/"freeze.json")
        dump(self.audit, {"freeze_sha256": source})
        self.frozen = dict(**parent, source_sha256=source, settings={"primary": "recapture"})
        dump(self.bundle/"freeze.json", self.frozen)
        verified = patch("segq.volumes.recapture_eval.verify", return_value=(self.frozen, self.results))
        self.verify = verified.start()
        self.addCleanup(verified.stop)

    def test_native_metrics_shared_tie_and_file_order(self):
        evaluate(self.bundle, self.parent, self.out)
        self.verify.assert_called_once_with(self.bundle)
        with (self.out/"native.csv").open(newline="") as stream:
            scores = {r["method"]: r for r in csv.DictReader(stream)}
        self.assertEqual(set(scores), {"uniform", "pairwise", "unique", "recapture"})
        self.assertEqual(float(scores["uniform"]["top1"]), .1)
        result = scores["recapture"]
        self.assertEqual(result["n_top1"], "2")
        self.assertEqual(float(result["top1"]), .5)
        self.assertEqual(float(result["first_hit"]), 1)
        self.assertEqual(float(result["dice"]), .95)
        self.assertEqual(float(result["surface_dice"]), .05)
        audit = load(self.out/"audit.json")
        self.assertEqual(audit["targets_sha256"], digest(self.targets))
        self.assertEqual(audit["files"]["metrics.csv"], digest(self.out/"metrics.csv"))
        with self.assertRaises(FileExistsError):
            evaluate(self.bundle, self.parent, self.out)

    def test_reject_mismatch_before_reading_targets(self):
        with patch("segq.volumes.recapture_eval._targets") as read:
            for change in (dict(dataset="cryo"), dict(pilot=True), dict(source_sha256="bad"),
                           dict(files={"inputs.json": "bad"})):
                with patch.dict(self.frozen, change), self.assertRaises(ValueError):
                    evaluate(self.bundle, self.parent, self.out)
            dump(self.audit, {"freeze_sha256": "bad"})
            with self.assertRaisesRegex(ValueError, "another freeze"):
                evaluate(self.bundle, self.parent, self.out)
            self.verify.side_effect = ValueError("invalid ranking")
            with self.assertRaisesRegex(ValueError, "invalid ranking"):
                evaluate(self.bundle, self.parent, self.out)
            read.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_incomplete_duplicate_or_misaligned_targets(self):
        for rows in (self.rows[:-1], self.rows[10:], self.rows + self.rows[:1],
                     self.rows[::-1], [self.rows[0]] + self.rows[:-1]):
            table(self.targets, rows)
            with self.assertRaises(ValueError):
                _targets(self.targets, "placenta", self.results)
        for key, value in (("roi", "other"), ("index", 1), ("file", "other.tif"),
                           ("dice", "nan"), ("matched_dice", -1), ("surface_dice", 1.01)):
            with self.subTest(field=key), patch.dict(self.rows[0], {key: value}):
                table(self.targets, self.rows)
                with self.assertRaises(ValueError):
                    _targets(self.targets, "placenta", self.results)
