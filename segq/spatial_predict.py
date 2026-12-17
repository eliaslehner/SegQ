"""Select among three FIB-SEM predictions (E2) and export review tiles (E3).

Supply data.csv with image_id,image,label_A,label_B,label_C and a data.zip
containing the referenced single-plane TIFFs. Images must be grayscale uint8
or uint16. Masks must be aligned uint8 planes with classes 0 through 4.
Each tied winner gets its own alternative queue. Coordinates are zero-based
pixel offsets. Ties at the cutoff use row-major order for display.
"""

import argparse
import csv
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from .fibsem import CLASSES, SLOTS, Case, _read_tiff
from .review import BUDGET, TILE
from .scoring import features, rank
from .spatial_disagreement import candidate, tiles

TRIO = SLOTS[:3]


def manifest(root, slots=TRIO):
    """Reject ambiguous manifests, especially a fourth label in inference mode."""
    fields = ["image_id", "image", *["label_" + s for s in slots]]
    with (root / "data.csv").open(newline="", encoding="utf-8-sig") as src:
        reader = csv.DictReader(src)
        if sorted(reader.fieldnames or []) != sorted(fields):
            raise ValueError(f"Expected CSV fields {', '.join(fields)}")
        rows = list(reader)
    if not rows or len({r["image_id"] for r in rows}) != len(rows):
        raise ValueError("Provide at least one row and a unique image_id per row")
    for row in rows:
        if None in row or not all((row[k] or "").strip() for k in fields):
            raise ValueError("Missing or extra manifest fields")
        if len({row[k] for k in fields[1:]}) != len(fields) - 1:
            raise ValueError("Image and label paths must be distinct within each case")
    return rows


def read_trio(archive, row, slots):
    """Read exactly the three named predictions. Other TIFFs stay unopened."""
    if len(slots) != 3 or len(set(slots)) != 3 or not set(slots) <= set(SLOTS):
        raise ValueError("Expected three different slots")
    image = _read_tiff(archive, row["image"])
    masks = np.stack([_read_tiff(archive, row["label_" + s]) for s in slots])
    return Case(row["image_id"], image, masks)


def priorities(image, masks):
    """Compute midranks and a directed disagreement map for each top choice."""
    if (image.ndim != 2 or not image.size or image.dtype.kind != "u"
            or image.dtype.itemsize not in (1, 2) or any(d % TILE for d in image.shape)):
        raise ValueError(f"Expected a grayscale uint8 or uint16 image divisible into {TILE}px tiles")
    if (masks.shape != (3, *image.shape) or masks.dtype != np.uint8
            or masks.max() >= len(CLASSES)):
        raise ValueError("Expected three aligned uint8 masks with labels 0–4")
    ranking = rank(*features(image, masks))
    return ranking.ranks["combined"], {
        i: candidate(masks, i) for i in ranking.winners("combined")
    }


@contextmanager
def output_tables(out):
    """Publish both tables together only after all inputs have been processed."""
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Choose a new or empty output directory")
    with TemporaryDirectory(dir=out) as tmp:
        ranks, queue = (Path(tmp) / name for name in ("rankings.csv", "tiles.csv"))
        with (ranks.open("w", newline="", encoding="utf-8") as a,
              queue.open("w", newline="", encoding="utf-8") as b):
            ranking = csv.writer(a, lineterminator="\n")
            tiles_out = csv.writer(b, lineterminator="\n")
            ranking.writerow(("case_id", "candidate_id", "rank", "selection_weight"))
            tiles_out.writerow(("case_id", "candidate_id", "priority", "x", "y", "directed"))
            yield ranking, tiles_out
        for path in (ranks, queue):
            path.rename(out / path.name)


def queue_indices(scores, budget=BUDGET):
    """Keep row-major order inside each tied group for the exported queue."""
    return np.argsort(-scores, axis=None, kind="stable")[:budget]


def export_case(case, writers, budget=BUDGET):
    """Assign A–C in trio order, without carrying over any omitted slot."""
    if (not isinstance(budget, int) or isinstance(budget, bool)
            or not 1 <= budget <= case.image.size // TILE**2):
        raise ValueError("Tile budget must be positive and fit in the image")
    ranks, maps = priorities(case.image, case.masks)
    ranking, queue = writers
    for i in np.argsort(ranks, kind="stable"):
        weight = 1 / len(maps) if i in maps else 0
        ranking.writerow((case.image_id, TRIO[i], ranks[i], weight))
        if i not in maps:
            continue
        scores = tiles(maps[i])
        for position, flat in enumerate(queue_indices(scores, budget), 1):
            y, x = np.unravel_index(flat, scores.shape)
            queue.writerow((case.image_id, TRIO[i], position, x * TILE, y * TILE, scores[y, x]))
    return maps


def run(root, out, budget=BUDGET):
    """Run on a prediction-only manifest. No reference, key or fitted model is needed."""
    rows = manifest(root)
    with ZipFile(root / "data.zip") as archive, output_tables(out) as writers:
        for row in rows:
            export_case(read_trio(archive, row, TRIO), writers, budget)
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Folder with data.csv and data.zip")
    parser.add_argument("--out", type=Path, required=True, help="New or empty output directory")
    parser.add_argument("--budget", type=int, default=BUDGET,
                        help=f"Number of {TILE} × {TILE} tiles per queue (default {BUDGET})")
    args = parser.parse_args()
    count = run(args.data, args.out, args.budget)
    print(f"Ranked three predictions for each of {count} images. Saved tables in {args.out}")
