"""Verify the shipped model and all final rankings without loading a pickle or TIFFs."""

import csv
import hashlib
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = "34a67074fcc669447a0ec3fd72e386ad1e9dce71249a697a09b7690137f38b05"
# Digests cover each ordered sequence of (CSV basename, NUL, exact CSV bytes).
VOLUMES = {
    "cryo": ("CryoET", 47, 8, "28cb171a202c3191e40c2dd083be2ec5122ea92917f2975b3750edcbb8b73cc5"),
    "placenta": ("WL", 20, 10, "71c2877b2ac8d2082cacb952bfe69a04c0a6189a7133dde4bd32bd031612164d"),
}


class ReleaseTests(unittest.TestCase):
    def test_e1_model_and_training_sources_match_the_freeze(self):
        folder = ROOT / "research/four-combined"
        freeze = json.loads((folder / "freeze.json").read_text())
        self.assertEqual(freeze["sha256"]["model.joblib"], MODEL)
        self.assertEqual(hashlib.sha256((folder / "model.joblib").read_bytes()).hexdigest(), MODEL)
        design = freeze["design"]
        self.assertEqual(hashlib.sha256((ROOT / "splits/fibsem.csv").read_bytes()).hexdigest(),
                         design["base"]["split_sha256"])
        for section in (design, design["base"]):
            for filename, expected in section["source_sha256"].items():
                with self.subTest(source=filename):
                    data = (ROOT / "segq" / filename).read_bytes()
                    self.assertEqual(hashlib.sha256(data).hexdigest(), expected)

    def test_volume_rankings_have_complete_rosters_and_frozen_order(self):
        for dataset, (prefix, count, candidates, expected) in VOLUMES.items():
            folder = ROOT / "research/volumes/recapture" / dataset / "submission"
            files = sorted(folder.glob("*.csv"))
            self.assertEqual([p.stem for p in files], [f"{prefix}{i:03d}" for i in range(1, count + 1)])
            digest = hashlib.sha256()
            for path in files:
                with self.subTest(roi=path.stem), path.open(newline="") as stream:
                    rows = list(csv.reader(stream, strict=True))
                    self.assertEqual(rows[0], ["file"])
                    self.assertEqual(len(rows), candidates + 1)
                    for row in rows[1:]:
                        self.assertEqual(len(row), 1)
                        self.assertRegex(row[0], rf"^{path.stem}_pred_\d+\.tif$")
                    self.assertEqual(len({r[0] for r in rows[1:]}), candidates)
                    digest.update(path.name.encode() + b"\0" + path.read_bytes())
            self.assertEqual(digest.hexdigest(), expected, dataset)
