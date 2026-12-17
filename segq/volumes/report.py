"""Small, portable results bundle. Keep dense 3D maps under the verified run."""

import argparse
import csv
import shutil
from pathlib import Path

import numpy as np

from .data import load, table
from .export import order, validate
from .run import PRIMARY, verify


def audit(roi, row, folder):
    meta = row["metadata"]
    masks = row["masks"]
    scores = row["scores"][PRIMARY]
    ranked = order(scores, masks)
    fg = [m["foreground"] for m in row["mask_metadata"]]
    if any(m["shape"] != meta["shape"] for m in row["mask_metadata"]):
        raise ValueError(f"Misaligned {roi}")
    with (folder/"review.csv").open(newline="") as f:
        priorities = list(csv.DictReader(f))
    size = int(np.prod(meta["shape"]))
    if sum(int(r["voxels"]) for r in priorities) != size:
        raise ValueError("Block volume mismatch")
    with np.load(folder/"maps.npz") as maps:
        votes = maps["votes"]
        if votes.shape != tuple(meta["shape"]) or int(votes.sum()) != sum(fg):
            raise ValueError("Map and mask sizes differ")
        n = len(masks)
        variability = np.count_nonzero((votes > 0) & (votes < n)) / size
    duplicate = ["=".join(Path(masks[j]).stem.split("_")[-1] for j in pair)
                 for pair in row["duplicates"]]
    # Store every distinct TIFF tag combination observed over image and masks.
    group = [meta, *row["mask_metadata"]]
    fields = ("axes", "orientation", "x_resolution", "y_resolution",
              "resolution_unit", "description")
    tags = {key: " | ".join(sorted(set(str(m[key]) for m in group))) for key in fields}
    best = ranked[0]
    return dict(roi=roi, shape_zyx="x".join(map(str, meta["shape"])), **tags,
                raw=meta["dtype"], image_min=meta["min"], image_max=meta["max"],
                labels=" | ".join(sorted(set(m["dtype"] for m in row["mask_metadata"]))),
                fg_min=min(fg)/size, fg_max=max(fg)/size, variable_fraction=variability,
                duplicates=" ".join(duplicate), first=Path(masks[best]).name,
                lead=scores[best]-scores[ranked[1]], candidates=n,
                seconds=row["seconds"], peak_worker_mib=row["peak_mib"]), priorities[:5]


def snapshot(run, out):
    frozen, results = verify(run)
    blind = run/"blind"
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(run/"freeze.json", out/"freeze.json")
    for name in ("inputs.json", "rankings.csv"):
        shutil.copyfile(blind/name, out/name)
    shutil.copytree(blind/"submission", out/"submission")
    validate(out/"submission", load(out/"inputs.json")["cases"], results, PRIMARY)
    inventory, review = [], []
    for roi, row in results.items():
        stats, priorities = audit(roi, row, blind/roi)
        inventory.append(stats)
        review.extend(priorities)
    table(out/"inventory.csv", inventory)
    table(out/"priority.csv", review)
    print("Verified", frozen["dataset"], len(results), "ROIs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    snapshot(a.run, a.out)
