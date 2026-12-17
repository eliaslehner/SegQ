"""Compare frozen four-mask rankings against the proofread slot and foreground mIoU."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np

from .download import FILES, ROOT, verify
from .evaluate import answer_slots
from .fibsem import SLOTS
from .four_combined_run import OUTPUT, read_frozen
from .four_data import TRAIN, development_ids
from .four_run import design, target_hash
from .rank import digest, revision, write_rows
from .scoring import ranks
from .split import partitions

LEFT, RIGHT = np.triu_indices(4, 1)


def read_table(path, ids, expected_hash):
    if digest(path) != expected_hash:
        raise ValueError(f"Changed ranking file {path}")
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    actual = [(r["case_id"], r["split"], r["candidate_id"]) for r in rows]
    expected = [(cid, "train" if i < TRAIN else "validation", s)
                for i, cid in enumerate(ids) for s in SLOTS]
    if actual != expected:
        raise ValueError("Missing or reordered candidate rows")
    return rows


def validated_scores(rows, field, score_field):
    """Check that the reported ranks agree with all four classifier scores."""
    values = np.array([float(r[field]) for r in rows]).reshape(-1, 4)
    scores = np.array([float(r[score_field]) for r in rows]).reshape(-1, 4)
    if not np.all((0 <= scores) & (scores <= 1)):
        raise ValueError("Invalid tree score")
    if not np.array_equal(values, np.stack([ranks(x) for x in scores])):
        raise ValueError("Invalid midranks")
    return scores


def baseline_scores(baseline, ids, training_hash):
    """Use the full fit only for batch 06 validation. The other checks need separate fits."""
    meta = json.loads((baseline / "supervised.json").read_text())
    if (meta["method"] != "supervised" or meta["design"] != design()
            or meta["features_manifest_sha256"] != digest(baseline / "features.json")
            or meta["training_flags_sha256"] != training_hash):
        raise ValueError("Mismatched baseline design, features or training labels")
    rows = read_table(baseline / "supervised.csv", ids, meta["rankings_sha256"])
    if any(r["check"] != ("held_batch" if r["split"] == "train" else "filtered") for r in rows):
        raise ValueError("Unexpected baseline validation scheme")
    primary = validated_scores(rows, "rank", "score")
    checks = validated_scores(rows, "check_rank", "check_score")
    return {"held_batch": checks, "validation": primary, "filtered": checks}


def metrics(scores, truth, ref):
    """Higher scores rank first. Only six decisive, correct pairs earn an exact ranking."""
    winners = np.isclose(scores, scores.max(), atol=1e-12, rtol=0)
    actual = truth[LEFT] - truth[RIGHT]
    predicted = scores[LEFT] - scores[RIGHT]
    valid = np.abs(actual) > 1e-10
    predicted[np.abs(predicted) < 1e-12] = 0
    credit = (1 + np.sign(actual[valid]) * np.sign(predicted[valid])) / 2
    return dict(top1=float(winners[ref]) / int(winners.sum()), top_count=int(winners.sum()),
                exact=int(credit.sum() == 6), pairs=int(valid.sum()), pair_credit=float(credit.sum()),
                regret=float(truth.max() - truth[winners].mean()))


def comparisons(ids, rows, baseline, overlaps, answers):
    indices = {cid: i for i, cid in enumerate(ids)}
    for start in range(0, len(rows), 4):
        quartet = rows[start:start + 4]
        cid, split = quartet[0]["case_id"], quartet[0]["split"]
        i, ref = indices[cid], SLOTS.index(answers[cid])
        truth = overlaps[i, ref]
        quality = np.array([float(r["estimated_miou"]) for r in quartet])
        # Combined ranks are authoritative. The highest estimated mIoU may come second.
        combined = -np.array([float(r["rank"]) for r in quartet])
        methods = {}
        if baseline is not None:
            methods["supervised"] = baseline[split][i]
        methods.update(quality=quality, combined=combined)
        for method, scores in methods.items():
            mae = float(np.abs(quality - truth).mean()) if method == "quality" else None
            yield dict(case_id=cid, split=split, method=method, **metrics(scores, truth, ref), mae=mae)


def summarize(rows):
    summary = {}
    for split, method in dict.fromkeys((r["split"], r["method"]) for r in rows):
        cases = [r for r in rows if r["split"] == split and r["method"] == method]
        pairs = sum(r["pairs"] for r in cases)
        credit = sum(r["pair_credit"] for r in cases)
        result = dict(images=len(cases), ties=sum(r["top_count"] > 1 for r in cases),
                      exact_count=sum(r["exact"] for r in cases), pairs=pairs,
                      pairwise_accuracy=credit / pairs if pairs else None,
                      **{k: mean(r[k] for r in cases) for k in ("top1", "exact", "regret")})
        if method == "quality":
            result["mae"] = mean(r["mae"] for r in cases)
        summary.setdefault(split, {})[method] = result
    return summary


def evaluate(root, out, target, baseline=None):
    ids = development_ids(partitions(root))
    frozen, overlaps, training_hash = read_frozen(out, ids)
    scores = baseline_scores(baseline, ids, training_hash) if baseline is not None else None
    verify(root / "key.csv", FILES["key.csv"])
    answers = answer_slots(root / "key.csv", ids)
    flags = np.array([[s == answers[cid] for s in SLOTS] for cid in ids[:TRAIN]])
    if training_hash != target_hash(flags):
        raise ValueError("Training labels do not match the dataset")
    rows = list(comparisons(ids, frozen, scores, overlaps, answers))
    summary = summarize(rows)
    report = dict(revision=revision(), freeze_sha256=digest(out / "freeze.json"), splits=summary)
    if baseline is not None:
        report["baseline_sha256"] = digest(baseline / "supervised.csv")
    target.mkdir(parents=True, exist_ok=False)
    write_rows(target / "cases.csv", rows)
    (target / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--target", type=Path)
    parser.add_argument("--baseline", type=Path, help="Optional supervised baseline run")
    args = parser.parse_args()
    summary = evaluate(args.data, args.out, args.target or args.out / "evaluation", args.baseline)
    for split, results in summary.items():
        for method, row in results.items():
            pairs = f"{row['pairwise_accuracy']:.1%}" if row["pairs"] else "n/a"
            print(f"{split:12} {method:12} top1 {row['top1']:6.1%}  pairs {pairs}"
                  f"  exact {row['exact_count']}/{row['images']} ({row['exact']:.1%})")
