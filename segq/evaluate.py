"""Evaluate a frozen run, then rerank the three predictions without the proofread mask."""

import argparse
import csv
import json
from itertools import islice
from pathlib import Path
from statistics import mean

import numpy as np

from .download import FILES, ROOT, verify
from .fibsem import SLOTS, load_cases
from .rank import OUTPUT, digest, ranking_rows, source_hashes, write_rows
from .review import BUDGET, QUEUES, TILE, make_queues, tile_rows, tile_totals
from .scoring import METHODS, dice, features, rank
from .split import SIZES

BASELINES = (*METHODS, "random")


def frozen_rankings(out):
    manifest = json.loads((out / "freeze.json").read_text())
    path = out / "rankings.csv"
    if source_hashes() != manifest["source_sha256"] or digest(path) != manifest["rankings_sha256"]:
        raise ValueError("Scorer or rankings changed since the blind run")
    with path.open(newline="") as src:
        rows = list(csv.DictReader(src))
    expected = [(i, s) for i in manifest["case_ids"] for s in SLOTS]
    if [(r["case_id"], r["candidate_id"]) for r in rows] != expected:
        raise ValueError("Incomplete or reordered rankings")
    return {i: rows[n * 4:n * 4 + 4] for n, i in enumerate(manifest["case_ids"])}


def answer_slots(path, case_ids):
    answers = {}
    with path.open(newline="", encoding="utf-8-sig") as src:
        for row in islice(csv.DictReader(src), len(case_ids)):
            slots = [s for s in SLOTS if row[s] == "proofread"]
            if len(slots) != 1:
                raise ValueError("Expected one proofread mask per case")
            answers[row["image_id"]] = slots[0]
    if list(answers) != list(case_ids):
        raise ValueError("Answer key does not match the frozen case order")
    return answers


def mean_defined(values):
    values = [float(v) for v in values if v is not None and np.isfinite(v)]
    return mean(values) if values else None


def select(ranks):
    ranks = np.asarray(ranks)
    return np.flatnonzero(ranks == ranks.min())


def selection_rows(case_id, blind, ref_index, result, quality, missed, crack_pixels):
    """Uniformly average over tied winners. The random baseline uses a full tie."""
    for method in BASELINES:
        if method == "random":
            four, three = np.arange(4), np.arange(3)
        else:
            four = select([float(r[method + "_rank"]) for r in blind])
            three = result.winners(method)
        yield selection_metrics(case_id, method, ref_index, four, three, quality,
                                missed, crack_pixels)


def selection_metrics(case_id, method, ref_index, four, three, quality, missed, crack_pixels):
    """Evaluate winner indices in the four-mask and three-mask coordinate systems."""
    score = mean_defined(quality[three])
    return {
        "case_id": case_id, "method": method,
        "top1": float(ref_index in four) / len(four), "top_count": len(four),
        "selected_count": len(three), "dice": score,
        "gap": float(np.nanmax(quality)) - score if score is not None else None,
        "crack_pixels": crack_pixels, "missed_crack_pixels": float(missed[three].mean()),
    }


def coverage(weights, errors):
    counts = tile_totals(errors)
    total = counts.sum()
    return float((weights * counts).sum() / total) if total else None


def review_case(out, case, masks, slots, winners, reference, tiles):
    """Evaluate every tied winner separately and give the image unit weight."""
    unanimous = (masks == masks[0]).all(axis=0)
    results = {name: [] for name in (*QUEUES, "random")}
    fallbacks = 0
    for winner in winners:
        slot = slots[winner]
        d, r, fallback, scores, weights = make_queues(case.image, masks, winner)
        fallbacks += int(fallback)
        tiles.extend(tile_rows(case.image_id, slot, scores, weights))
        np.savez_compressed(out / f"{case.image_id}_{slot}.npz",
                            disagreement=d, intensity=r, fallback=fallback)
        # The reference is used only after the priority maps and queues are fixed.
        errors = masks[winner] != reference
        shared = errors & unanimous
        for name, w in weights.items():
            results[name].append((coverage(w, errors), coverage(w, shared)))
    for name, values in results.items():
        yield {
            "case_id": case.image_id, "queue": name, "winners": len(winners),
            "intensity_fallbacks": fallbacks, "valid_winners": sum(v[0] is not None for v in values),
            "coverage": mean_defined(v[0] for v in values),
            "shared_coverage": mean_defined(v[1] for v in values),
        }


def selection_summary(selection):
    result = {}
    for name in dict.fromkeys(r["method"] for r in selection):
        rows = [r for r in selection if r["method"] == name]
        result[name] = {
            **{k: mean_defined(r[k] for r in rows) for k in ("top1", "dice", "gap")},
            "valid_dice": sum(r["dice"] is not None for r in rows),
            "tied_cases_four_masks": sum(r["top_count"] > 1 for r in rows),
            "tied_cases_three_masks": sum(r["selected_count"] > 1 for r in rows),
            "crack_pixels": sum(r["crack_pixels"] for r in rows),
            "missed_crack_pixels": sum(r["missed_crack_pixels"] for r in rows),
        }
    return result


def summarize(selection, review):
    summary = {"images": len({r["case_id"] for r in selection}), "tile_size": TILE,
               "budget": BUDGET, "selection": selection_summary(selection), "review": {}}
    for name in (*QUEUES, "random"):
        rows = [r for r in review if r["queue"] == name]
        stats = {"fallbacks": sum(r["intensity_fallbacks"] for r in rows)}
        for k in ("coverage", "shared_coverage"):
            stats[k] = mean_defined(r[k] for r in rows)
            stats[k + "_n"] = sum(r[k] is not None for r in rows)
        summary["review"][name] = stats
    return summary


def evaluate_cases(root, out, *, include_test=False):
    blind = frozen_rankings(out)
    if len(blind) > SIZES["train"] + SIZES["validation"] and not include_test:
        raise ValueError("This run includes the final test batch. Reserve --include-test for the final comparison.")
    for name in ("data.csv", "data.zip", "key.csv"):
        verify(root / name, FILES[name])
    answers = answer_slots(root / "key.csv", blind)
    target = out / "evaluation"
    target.mkdir(exist_ok=True)
    models, selection, review, tiles = [], [], [], []
    for case in load_cases(root, len(blind)):
        ref = SLOTS.index(answers[case.image_id])
        reference = case.masks[ref]
        slots = SLOTS.replace(SLOTS[ref], "")
        masks = np.delete(case.masks, ref, axis=0)
        result = rank(*features(case.image, masks))
        quality = np.array([dice(m, reference) for m in masks])
        for i, row in enumerate(ranking_rows(case.image_id, slots, result)):
            models.append({**row, "dice_to_reference": quality[i]})
        cracks = reference == 3
        missed = np.count_nonzero(cracks & (masks != 3), axis=(1, 2))
        selection.extend(selection_rows(case.image_id, blind[case.image_id], ref, result,
                                        quality, missed, int(cracks.sum())))
        # E3 keeps the original combined-rank winner fixed across review methods.
        review.extend(review_case(target, case, masks, slots, result.winners("combined"),
                                  reference, tiles))
    for name, rows in (("models", models), ("tiles", tiles)):
        write_rows(target / f"{name}.csv", rows)
    return selection, review


def save_results(target, selection, review):
    write_rows(target / "selection.csv", selection)
    write_rows(target / "review.csv", review)
    summary = summarize(selection, review)
    (target / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


def evaluate(root=ROOT, out=OUTPUT, *, include_test=False):
    selection, review = evaluate_cases(root, out, include_test=include_test)
    return save_results(out / "evaluation", selection, review)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--include-test", action="store_true", help="Unseal final test answers")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.data, args.out, include_test=args.include_test), indent=2))
