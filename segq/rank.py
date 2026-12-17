"""Freeze the reference-free rankings before running segq.evaluate."""

import argparse
import csv
import hashlib
import json
import platform
import subprocess
from pathlib import Path

import numpy as np
import PIL

from .download import FILES, ROOT, verify
from .fibsem import SLOTS, load_cases
from .scoring import METHODS, disagreement, features, rank

OUTPUT = Path("runs/pilot")


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes():
    return {f: digest(Path(__file__).with_name(f)) for f in ("scoring.py", "rank.py", "fibsem.py")}


def revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def ranking_rows(case_id, slots, ranking):
    return [
        {
            "case_id": case_id, "candidate_id": slot,
            "agreement": ranking.agreement[i], "edge_support": ranking.edges[i],
            **{name + "_rank": ranking.ranks[name][i] for name in METHODS},
            "flags": "|".join(ranking.flags),
        }
        for i, slot in enumerate(slots)
    ]


def stability_rows(case_id, pairs, edges, original):
    """Compare winner sets among survivors. Duplicate copies share an identity."""
    for action in ("omit", "duplicate"):
        for i, slot in enumerate(SLOTS):
            ids = list(range(len(SLOTS)))
            if action == "omit":
                ids.remove(i)
            else:
                ids.append(i)
            perturbed = rank(pairs[np.ix_(ids, ids)], edges[ids])
            previous = original.ranks["combined"][ids]
            before = {SLOTS[j] for j in ids if original.ranks["combined"][j] == previous.min()}
            after = {SLOTS[ids[j]] for j in perturbed.winners("combined")}
            yield dict(case_id=case_id, action=action, slot=slot,
                       before="".join(sorted(before)), after="".join(sorted(after)),
                       changed=int(before != after))


def run(root=ROOT, out=OUTPUT, limit=10):
    for name in ("data.csv", "data.zip"):
        verify(root / name, FILES[name])
    out.mkdir(parents=True, exist_ok=True)
    if (out / "freeze.json").exists():
        raise FileExistsError(f"Frozen run at {out}. Choose a new output directory.")
    rows, checks, ids = [], [], []
    for case in load_cases(root, limit):
        ids.append(case.image_id)
        pairs, edges = features(case.image, case.masks)
        result = rank(pairs, edges)
        rows.extend(ranking_rows(case.image_id, SLOTS, result))
        checks.extend(stability_rows(case.image_id, pairs, edges, result))
        np.savez_compressed(out / f"{case.image_id}.npz", disagreement=disagreement(case.masks))
    write_rows(out / "rankings.csv", rows)
    write_rows(out / "stability.csv", checks)
    manifest = {
        "revision": revision(), "source_sha256": source_hashes(), "case_ids": ids,
        "rankings_sha256": digest(out / "rankings.csv"),
        "zenodo_record": 24786597, "archive_md5": FILES["data.zip"],
        "python": platform.python_version(), "numpy": np.__version__, "pillow": PIL.__version__,
    }
    (out / "freeze.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()
    info = run(args.data, args.out, args.limit)
    print(f"Saved blind rankings for {len(info['case_ids'])} images to {args.out}")
