import csv
import unittest

from segq.split import SPLIT_FILE, assignments


def manifest():
    rows = []
    for i in range(1, 170):
        image = f"img_{i:04}"
        batch = (i - 1) // 25 + 1
        path = f"data/hackathon/batch_{batch:02}/sem/{image}.tif"
        rows.append({"image_id": image, "image": path, **{
            "label_" + s: path.replace("sem", "mask-" + s) for s in "ABCD"
        }})
    return rows


class SplitTests(unittest.TestCase):
    def test_exact_frozen_groups(self):
        with SPLIT_FILE.open(newline="") as src:
            rows = list(csv.DictReader(src))
        self.assertEqual(assignments(manifest()), rows)
        self.assertEqual([r["split"] for r in rows], ["train"]*125 + ["validation"]*25 + ["test"]*19)
        groups = {name: {r["batch"] for r in rows if r["split"] == name}
                  for name in ("train", "validation", "test")}
        self.assertEqual(sum(map(len, groups.values())), 7)
        self.assertEqual(groups["test"], {"batch_07"})

    def test_mixed_candidates_and_duplicates_fail(self):
        rows = manifest()
        rows[0]["label_D"] = rows[0]["label_D"].replace("batch_01", "batch_07")
        with self.assertRaisesRegex(ValueError, "mixed"):
            assignments(rows)
        rows[0] = rows[1]
        with self.assertRaisesRegex(ValueError, "order"):
            assignments(rows)
        with self.assertRaisesRegex(ValueError, "sizes"):
            assignments(manifest()[:-1])
