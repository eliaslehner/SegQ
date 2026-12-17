"""Rescore a verified blind volume run and freeze a portable, replayable bundle."""
import argparse
import json
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import run
from .check import check
from .data import digest, dump, load, table
from .export import export, order
from .ranking import metrics
from .recapture import CONTAINMENT, estimate

PRIMARY = "recapture"
SETTINGS = dict(primary=PRIMARY, containment=CONTAINMENT, fallback="unique",
                export_ties="lexical", order_seed=42)


def _code():
    return {name: digest(Path(__file__).with_name(name))
            for name in ("recapture.py", "recapture_run.py", "ranking.py",
                         "data.py", "run.py", "export.py", "check.py")}


def _sensitivity(hist, full):
    """Repeat selection after dropping or copying each slot, including re-identification of anchors."""
    k = len(full.scores[PRIMARY])
    idx = np.arange(k)
    for variant in (idx[::-1], np.random.default_rng(42).permutation(idx)):
        changed = estimate(hist, variant)
        for key, scores in full.scores.items():
            if not np.array_equal(changed.scores[key], scores[variant]):
                raise ValueError(f"{key} changed with input order")
    losses = []
    fallback = 0
    original = full.scores[PRIMARY]
    for i in idx:
        copied = np.append(idx, i)
        if not np.array_equal(estimate(hist, copied).scores[PRIMARY], original[copied]):
            raise ValueError("An extra copy changed the ranking")
        keep = np.delete(idx, i)
        reduced = estimate(hist, keep)
        fallback += int(reduced.foreground is None)
        if original[keep].max() == original.max():
            losses.append(1 - metrics(reduced.scores[PRIMARY], original[keep])["top1"])
    return dict(omissions=k, eligible=len(losses), winner_loss=float(np.mean(losses)),
                omission_fallbacks=fallback, copies_checked=k, permutations_checked=2)


def _materialize(folder, manifest, histograms):
    cases = load(manifest)["cases"]
    if cases.keys() != histograms.keys():
        raise ValueError("Histogram roster mismatch")
    shutil.copyfile(manifest, folder/"inputs.json")
    # One row per ROI. Index j counts voxels with foreground bit pattern j.
    (folder/"histograms.json").write_text("{\n" + ",\n".join(
        f"  {json.dumps(roi)}: {json.dumps(histograms[roi])}" for roi in sorted(cases)
    ) + "\n}\n")
    results, rows, stability = {}, [], []
    for roi, case in sorted(cases.items()):
        masks = case["masks"]
        hist = histograms[roi]
        if len(hist) != 1 << len(masks):
            raise ValueError(f"Incorrect number of histogram bins for {roi}")
        result = estimate(hist)
        scores = {key: v.tolist() for key, v in result.scores.items()}
        results[roi] = dict(masks=masks, scores=scores, matched={})
        for position, i in enumerate(order(scores[PRIMARY], masks), 1):
            values = {key: v[i] for key, v in scores.items()}
            rows.append(dict(roi=roi, position=position, file=masks[i], **values,
                             ties=scores[PRIMARY].count(values[PRIMARY]),
                             anchor=bool(result.anchors[i])))
        stability.append(dict(roi=roi, basis=result.basis, capture_pairs=result.pairs,
                              estimated_foreground=result.foreground,
                              fallback=result.foreground is None,
                              **_sensitivity(hist, result)))
    table(folder/"rankings.csv", rows)
    table(folder/"sensitivity.csv", stability)
    export(folder/"submission", cases, results, PRIMARY)
    return results


def rank(source, out):
    code = _code()
    parent_digest = digest(source/"freeze.json")
    parent, rows = run.verify(source)
    hist = {roi: row["histogram"] for roi, row in rows.items()}
    cases = load(source/"blind/inputs.json")["cases"]
    for roi, row in rows.items():
        if (row["roi"] != roi or row["masks"] != cases[roi]["masks"]
                or sum(hist[roi]) != np.prod(row["metadata"]["shape"])):
            raise ValueError(f"Misaligned histogram for {roi}")
    out.mkdir(parents=True, exist_ok=False)
    results = _materialize(out, source/"blind/inputs.json", hist)
    for roi, row in rows.items():
        for key in ("pairwise", "unique"):
            if row["scores"][key] != results[roi]["scores"][key]:
                raise ValueError(f"Failed to reproduce {key} for {roi}")
    if code != _code() or parent_digest != digest(source/"freeze.json"):
        raise ValueError("Source or code changed while ranking")
    dump(out/"freeze.json", dict(dataset=parent["dataset"], pilot=parent["pilot"],
         source_sha256=parent_digest, files=run.hashes(out), settings=SETTINGS,
         code=code, numpy=np.__version__, frozen=datetime.now(timezone.utc).isoformat()))
    print("Freeze SHA-256", digest(out/"freeze.json"))


def verify(folder):
    """Verify the complete ranking from counts, without TIFFs or reference data."""
    check(folder)
    frozen = load(folder/"freeze.json")
    if frozen["code"] != _code() or frozen["settings"] != SETTINGS:
        raise ValueError("Scoring code or settings changed")
    hist = load(folder/"histograms.json")
    with tempfile.TemporaryDirectory() as work:
        results = _materialize(Path(work), folder/"inputs.json", hist)
        if frozen["files"] != run.hashes(Path(work)):
            raise ValueError("Replay differs from frozen ranking")
    if any(digest(folder/name) != sha for name, sha in frozen["files"].items()):
        raise ValueError("Changed file in bundle")
    return frozen, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    steps = parser.add_subparsers(dest="action", required=True)
    create = steps.add_parser("rank")
    create.add_argument("--run", type=Path, required=True)
    create.add_argument("--out", type=Path, required=True)
    steps.add_parser("verify").add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    if args.action == "rank":
        rank(args.run, args.out)
    else:
        for folder in args.folders:
            verify(folder)
            print("Replayed", folder, digest(folder/"freeze.json"))


if __name__ == "__main__":
    main()
