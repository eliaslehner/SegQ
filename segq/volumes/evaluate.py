"""Read references only after an integrity-checked, complete, blind freeze."""

import argparse
import io
import time
import zipfile
from pathlib import Path

import cc3d
import numpy as np
import tifffile

from .data import ROOT, SPECS, archive, digest, dump, inputs, load, read_volume, table
from .export import order
from .ranking import metrics
from .run import code_hashes, rss, stride_b, verify
from .spatial import allocation, blocks, hits, pack_surface, sizes, surface_dice


def references(data, dataset):
    """Evaluator only. Use the reference value to compute outcomes, never scoring classes."""
    with zipfile.ZipFile(archive(data, dataset)) as z:
        prefix = SPECS[dataset][3] + "/sample_groundtruth/"
        for name in sorted(z.namelist()):
            if name.startswith(prefix) and name.endswith(("_gt.tiff", "_gt.tif")):
                roi = Path(name).stem.removesuffix("_gt")
                with tifffile.TiffFile(io.BytesIO(z.read(name))) as f:
                    series = f.series[0]
                    if (len(f.series) != 1 or series.axes not in {"QYX", "ZYX", "IYX"}
                            or len(f.pages) != series.shape[0] or f.pages[0].samplesperpixel != 1
                            or int(f.pages[0].tags.valueof("Orientation", 1)) != 1):
                        raise ValueError(f"Unsupported reference layout {name}")
                    a = f.asarray(maxworkers=2)
                if a.ndim != 3 or a.dtype.kind not in "biu" or a.min() < 0 or a.max() > 1:
                    raise ValueError(f"Unexpected reference {name}")
                yield roi, a.astype(bool, copy=False)


def dice(a, b):
    total = np.count_nonzero(a) + np.count_nonzero(b)
    return 2 * np.count_nonzero(a & b) / total if total else 1.


def object_errors(labels, mask):
    """Overlap graph for the disconnected vesicle task only. Any contact is an edge."""
    pred = cc3d.connected_components(mask, connectivity=6)
    count = int(pred.max())
    ids = labels > 0
    size = np.bincount(labels[ids], minlength=1)
    covered = np.bincount(labels[mask], minlength=len(size))
    both = ids & mask
    pairs = np.unique(labels[both].astype(np.int64) * (count+1) + pred[both])
    degrees = np.bincount(pairs // (count+1), minlength=len(size))
    other = np.bincount(pairs % (count+1), minlength=count+1)
    return dict(reference_components=len(size)-1,
                missed=int(np.sum(covered[1:] == 0)),
                partial_under_half=int(np.sum((covered[1:] > 0) & (2*covered[1:] < size[1:]))),
                split_flags=int(np.sum(degrees[1:] > 1)),
                merge_flags=int(np.sum(other[1:] > 1)),
                extra_components=int(np.sum(other[1:] == 0)))


def coverage(error, priority, volume, budget=.10):
    n = int(error.sum())
    if not n:
        return None
    return float((error * allocation(priority, volume, budget)).sum() / n)


def shared_errors(packed, counts, n):
    """Pearson phi between binary error indicators, all voxels included."""
    result = []
    for i, a in enumerate(counts):
        for j, b in enumerate(counts[:i]):
            joint = hits(packed[i], packed[j])
            den = (a*b*(n-a)*(n-b))**.5
            result.append(dict(i=i, j=j, joint=joint,
                               phi=(joint*n-a*b)/den if den else None))
    return result


def compare(roi, row, truth, folder, data, dataset, hashes, settings):
    names = row["masks"]
    k = len(names)
    samples = stride_b(truth.shape)
    with np.load(folder/"maps.npz") as maps:
        votes = maps["votes"]
        priorities = {key: maps["block_"+key] for key in ("disagreement", "entropy")}
        density = maps["boundary_density"]
    if truth.shape != votes.shape or truth.shape != tuple(row["metadata"]["shape"]):
        raise ValueError("Reference alignment mismatch")
    volume = sizes(truth.shape)
    unanimous = (votes == 0) | (votes == k)
    primary = np.asarray(row["scores"][settings["primary"]])
    winners = np.flatnonzero(primary == primary.max())
    target_surface = pack_surface(truth)
    labels = cc3d.connected_components(truth, connectivity=6) if dataset == "cryo" else None
    outcomes, packed, counts, review = [], [], [], []
    for i, name in enumerate(names):
        mask, _ = read_volume(inputs(data, dataset, False)/name,
                              shape=truth.shape, checksum=hashes[name])
        error = mask ^ truth
        counts.append(int(np.count_nonzero(error)))
        packed.append(np.packbits(error))
        actual = dict(roi=roi, index=i, file=Path(name).name, dice=dice(mask, truth),
                      matched_dice=dice(mask[samples], truth[samples]),
                      surface_dice=surface_dice(pack_surface(mask), target_surface),
                      errors=counts[-1], common_errors=int(np.count_nonzero(error & unanimous)))
        if labels is not None:
            actual.update(object_errors(labels, mask))
        outcomes.append(actual)
        if i in winners:
            wrong = blocks(error)
            common = blocks(error & unanimous)
            for key, priority in dict(**priorities, boundary=density[i],
                                      uniform=np.zeros_like(volume)).items():
                review.append(dict(roi=roi, index=i, method=key, errors=actual["errors"],
                                   common=actual["common_errors"],
                                   coverage=coverage(wrong, priority, volume, settings["budget"]),
                                   common_coverage=coverage(common, priority, volume, settings["budget"])))
    errors = shared_errors(packed, counts, truth.size)
    return dict(dice=[a["dice"] for a in outcomes], candidates=outcomes, review=review,
                correlations=errors, reference_foreground=int(truth.sum()))


def average(values):
    available = [v for v in values if v is not None]
    return float(np.mean(available)) if available else None


def summary(rows, fields):
    output = []
    for name in sorted({r["method"] for r in rows}):
        rr = [r for r in rows if r["method"] == name]
        means = {}
        for key in fields:
            by_roi = [average(r[key] for r in rr if r["roi"] == roi)
                      for roi in sorted({r["roi"] for r in rr})]
            means[key] = average(by_roi)
            means["n_"+key] = sum(v is not None for v in by_roi)
        output.append(dict(method=name, **means))
    return output


def benchmark(roi, row, result):
    methods = []
    outcomes = result["candidates"]
    native = np.array(result["dice"])
    matched = np.array([a["matched_dice"] for a in outcomes])
    surfaces = np.array([a["surface_dice"] for a in outcomes])
    for grid, scores, target in (("native", {**row["scores"], "uniform": np.zeros(len(native))}, native),
                                 ("matched", row["matched"], matched)):
        for name, vector in scores.items():
            score = np.array(vector)
            m = metrics(score, target)
            index = order(score, row["masks"])[0]
            uniform = name == "uniform"
            methods.append(dict(roi=roi, grid=grid, method=name,
                                first_file=None if uniform else outcomes[index]["file"],
                                first_dice=None if uniform else float(target[index]),
                                first_hit=None if uniform else int(target[index] == target.max()),
                                best=float(target.max()), **m,
                                surface_dice=float(surfaces[score == score.max()].mean())
                                if grid == "native" else None))
    return methods


def evaluate(run, data=ROOT):
    from .stability import summarize
    start = time.perf_counter()
    frozen, results = verify(run)
    dataset = frozen["dataset"]
    info = load(run/"blind/inputs.json")
    if (frozen["pilot"] or len(results) != SPECS[dataset][5] or
            info["archive_md5"] != SPECS[dataset][2]):
        raise ValueError("Evaluation requires a complete frozen challenge run")
    # The evaluator reads frozen feature values. It never imports features.py.
    # Verify the original code for the operations we actually repeat.
    current = code_hashes()
    if any(frozen["code"][name] != current[name] for name in current if name != "features.py"):
        raise ValueError("Check out the scoring revision recorded in freeze.json")
    out = run/"evaluation"
    out.mkdir(exist_ok=False)
    targets, methods, reviews, candidates, correlations = {}, [], [], [], []
    for roi, truth in references(data, dataset):
        if roi in targets or roi not in results:
            raise ValueError("Unexpected reference")
        result = compare(roi, results[roi], truth, run/"blind"/roi, data, dataset,
                         info["hashes"], frozen["settings"])
        dump(out/(roi+".json"), result)
        targets[roi] = result["dice"]
        methods.extend(benchmark(roi, results[roi], result))
        reviews.extend(result["review"])
        candidates.extend(result["candidates"])
        correlations.extend(dict(roi=roi, **c) for c in result["correlations"])
        print(roi, "evaluated", flush=True)
    if len(targets) != (5 if dataset == "cryo" else 2):
        raise ValueError("Reference count mismatch")
    for name, rows in (("metrics", methods), ("review", reviews), ("targets", candidates),
                       ("correlations", correlations)):
        table(out/(name+".csv"), rows)
    for grid in ("native", "matched"):
        fields = ["top1","tau","rho","pair_accuracy","dice","gap","first_dice","first_hit"]
        if grid == "native":
            fields.append("surface_dice")
        table(out/(grid+".csv"), summary([r for r in methods if r["grid"] == grid], fields))
    table(out/"coverage.csv", summary(reviews, ["coverage", "common_coverage"]))
    summarize(run, results, targets, out)
    dump(out/"audit.json", dict(freeze_sha256=digest(run/"freeze.json"),
                                 seconds=round(time.perf_counter()-start, 3), peak_mib=rss()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT)
    args = parser.parse_args()
    evaluate(args.run, args.data)
