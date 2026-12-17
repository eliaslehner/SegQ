"""Build anonymous four-mask review queues for the full frozen baseline."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .download import FILES, ROOT, verify
from .evaluate import frozen_rankings
from .fibsem import SLOTS, load_cases
from .rank import digest, revision, write_rows
from .review import BUDGET, TILE, make_queues, tile_rows
from .split import SPLIT_FILE, partitions


def winners(rows, method):
    values = [float(r[method + "_rank"]) for r in rows]
    return "".join(r["candidate_id"] for r, v in zip(rows, values) if v == min(values))


def review(root, out):
    groups = partitions(root)
    blind = frozen_rankings(out)
    if list(blind) != list(groups):
        raise ValueError("Expected the complete frozen ranking in split order")
    verify(root / "data.zip", FILES["data.zip"])
    target = out / "blind"
    target.mkdir(exist_ok=True)
    records, seen = [], set()
    with (target / "tiles.csv").open("w", newline="") as stream:
        writer = None
        for case in load_cases(root, len(groups)):
            cid = case.image_id
            fingerprint = hashlib.sha256(case.image.tobytes()).digest()
            if fingerprint in seen:
                raise ValueError("Duplicate image pixels. Check the split before fitting.")
            seen.add(fingerprint)
            names = {m: winners(blind[cid], m) for m in ("agreement", "boundary", "combined")}
            fallback = tiles = 0
            with np.load(out / f"{cid}.npz") as src:
                original = src["disagreement"]
            for slot in names["combined"]:
                d, _, missing, scores, weights = make_queues(case.image, case.masks, SLOTS.index(slot))
                if not np.array_equal(d, original):
                    raise ValueError(f"{cid} disagreement map does not match the ranking run")
                fallback += int(missing)
                for row in tile_rows(cid, slot, scores, weights):
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                    tiles += 1
            records.append(dict(case_id=cid, split=groups[cid], **names,
                                intensity_fallbacks=fallback, tiles=tiles))
    write_rows(target / "cases.csv", records)
    with (out / "stability.csv").open(newline="") as src:
        changes = Counter(r["action"] for r in csv.DictReader(src) if int(r["changed"]))
    summary = {
        "revision": revision(), "split_sha256": digest(SPLIT_FILE),
        "rankings_sha256": digest(out / "rankings.csv"),
        "tiles_sha256": digest(target / "tiles.csv"),
        "images": len(records), "distinct_images": len(seen), "masks": len(records) * len(SLOTS),
        "groups": dict(Counter(groups.values())), "tile_size": TILE, "review_budget": BUDGET,
        "changed_winners": dict(changes),
        "agreement_and_boundary_same_top_set": sum(r["agreement"] == r["boundary"] for r in records),
        "combined_ties": sum(len(r["combined"]) > 1 for r in records),
        "winner_queues": sum(len(r["combined"]) for r in records),
        "intensity_fallbacks": sum(r["intensity_fallbacks"] for r in records),
        "tiles": sum(r["tiles"] for r in records),
    }
    (target / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=Path("runs/baseline169"))
    args = parser.parse_args()
    print(json.dumps(review(args.data, args.out), indent=2))
