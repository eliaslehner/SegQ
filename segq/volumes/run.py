"""Blind run, perturbations, hash freeze and submission export. No annotation reader."""

import argparse
import importlib.metadata
import platform
import resource
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .data import ROOT, SPECS, digest, dump, inputs, load, manifest, read_volume, stage, table
from .export import export, order, validate
from .ranking import scenarios, scores
from .spatial import frequencies, pack_surface, review, sizes, surface_dice

PRIMARY = "pairwise"
SIGNALS = ("image2d", "image3d", "structure", "individual")


def rss():
    # ru_maxrss measures the high water mark for this process, including earlier ROIs.
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss /
                 (2**20 if sys.platform == "darwin" else 1024), 2)


def stride_b(shape):
    return tuple(slice(None, None, 2 if n > 260 else 1) for n in shape)


def perturb(folder, hist, matrix, individual, k):
    full, tests, labels, members = {}, [], [], []
    for kind, idx in scenarios(k):
        now = scores(hist, matrix, individual, idx)
        if kind == "full":
            full = now
        if kind in {"shuffle", "reverse"}:
            for name, vector in now.items():
                if not np.array_equal(vector, full[name][list(idx)]):
                    raise ValueError(f"{name} changed with order")
        # Save scores in original coordinates. The extra slot has the same score
        # as its twin. It influences voting but gets no extra selection credit.
        row = np.full((len(full), k), np.nan)
        for j, name in enumerate(full):
            row[j, list(idx)] = now[name]
        tests.append(row)
        labels.append(kind)
        members.append(",".join(map(str, idx)))
    np.savez_compressed(folder/"scenarios.npz", scores=np.stack(tests),
                        methods=list(full), labels=labels, members=members)
    return {key: v.tolist() for key, v in full.items()}


def compute(target, dest, dataset, roi, case, hashes):
    from .features import measure, prepare

    t = time.perf_counter()
    folder = dest/roi
    folder.mkdir(exist_ok=True)
    names = case["masks"]
    k = len(names)
    image = case["image"]
    raw, meta = read_volume(target/image, checksum=hashes[image])
    step = 1 if dataset == "cryo" else 2
    shape = raw.shape
    sample = np.ascontiguousarray(raw[::step, ::step, ::step], dtype=np.float32)
    prep = prepare(sample)
    code = np.zeros(shape, np.uint16)
    masks, surfaces, features = [], [], []
    for i, name in enumerate(names):
        mask, metadata = read_volume(target/name, shape=shape, checksum=hashes[name])
        masks.append(metadata)
        for z in range(0, len(mask), 16):
            code[z:z+16] |= mask[z:z+16].astype(np.uint16) << i
        features.append(measure(prep, np.ascontiguousarray(mask[::step, ::step, ::step])))
        surfaces.append(pack_surface(mask))
    del prep, mask, raw, sample
    matrix = np.eye(k)
    for i in range(k):
        for j in range(i):
            matrix[i, j] = matrix[j, i] = surface_dice(surfaces[i], surfaces[j])
    hist = frequencies(code, k)
    matched = frequencies(code[stride_b(shape)], k)
    signals = {name: [f[name] for f in features] for name in SIGNALS}
    full = perturb(folder, hist, matrix, signals, k)
    comparison = scores(matched, matrix, signals, range(k))
    # Equality over all voxels, including background.
    bins = np.flatnonzero(hist)
    duplicates = [[i, j] for i in range(k) for j in range(i)
                  if not np.any(((bins >> i) ^ (bins >> j)) & 1)]
    queues = review(folder/"maps.npz", code, k, surfaces)
    rows = []
    volume = sizes(shape)
    for z, y, x in np.ndindex(volume.shape):
        rows.append(dict(roi=roi, z=z*16, y=y*64, x=x*64, voxels=int(volume[z,y,x]),
                         **{key: a[z,y,x] for key, a in queues.items()}))
    table(folder/"review.csv", sorted(rows, key=lambda r: -r["disagreement"]))
    result = dict(roi=roi, **case, metadata=meta, mask_metadata=masks, step=step,
                  features=features, surface=matrix.tolist(), histogram=hist.tolist(),
                  duplicates=duplicates, scores=full,
                  matched={key: comparison[key].tolist() for key in ("pairwise", "loo")},
                  seconds=round(time.perf_counter()-t, 3), peak_mib=rss())
    dump(folder/"scores.json", result)
    print(f"{roi} {result['seconds']} s, worker peak {result['peak_mib']} MiB", flush=True)
    return result


def code_hashes():
    here = Path(__file__).parent
    return {name: digest(here/name) for name in ("__init__.py", "data.py", "run.py",
            "features.py", "ranking.py", "spatial.py", "export.py")}


def hashes(base):
    return {str(p.relative_to(base)): digest(p) for p in sorted(base.rglob("*"))
            if p.is_file() and p.name != ".DS_Store"}


def rankings(results):
    rows = []
    for roi, row in sorted(results.items()):
        masks, scores_by_method = row["masks"], row["scores"]
        for pos, i in enumerate(order(scores_by_method[PRIMARY], masks), 1):
            values = {}
            for method, v in scores_by_method.items():
                values[method] = v[i]
                values[method+"_rank"] = 1+sum(s > v[i] for s in v)+(v.count(v[i])-1)/2
                values[method+"_ties"] = v.count(v[i])
            rows.append(dict(roi=roi, position=pos, file=masks[i],
                             foreground=row["mask_metadata"][i]["foreground"],
                             **values, **{k: v for k, v in row["features"][i].items()
                                         if k not in values}))
    return rows


def run(root, dataset, out, pilot=False, jobs=1):
    start = time.perf_counter()
    info = manifest(root, dataset, pilot)
    target = inputs(root, dataset, pilot)
    blind = out/"blind"
    source = code_hashes()
    out.mkdir(parents=True, exist_ok=False)
    blind.mkdir()
    dump(blind/"inputs.json", info)
    cases = info["cases"]
    # One worker is sufficient for the large sCT volumes on a 16 GiB laptop.
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = {roi: pool.submit(compute, target, blind, dataset, roi, case, info["hashes"])
                   for roi, case in cases.items()}
        results = {roi: f.result() for roi, f in futures.items()}
    for roi, result in results.items():
        if result["roi"] != roi:
            raise ValueError("ROI mismatch")
    table(blind/"rankings.csv", rankings(results))
    export(blind/"submission", cases, results, PRIMARY)
    if code_hashes() != source:
        raise ValueError("Scoring code changed mid-run")
    versions = {pkg: importlib.metadata.version(pkg) for pkg in
                ("numpy", "scipy", "connected-components-3d", "tifffile", "imagecodecs")}
    rev = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    freeze = dict(dataset=dataset, pilot=pilot, jobs=jobs, record=SPECS[dataset][0],
                  revision=rev.stdout.strip(), code=source, python=platform.python_version(),
                  platform=platform.platform(), packages=versions,
                  settings=dict(primary=PRIMARY, hybrid_weights=[2, 1], surface_voxels=1.5,
                                review_block=[16,64,64], budget=.1, order_seed=42,
                                feature_stride=1 if dataset == "cryo" else 2,
                                score_ties="midrank", export_ties="lexical", vote_ties="background"),
                  files=hashes(blind), seconds=round(time.perf_counter()-start, 3),
                  frozen=datetime.now(timezone.utc).isoformat())
    dump(out/"freeze.json", freeze)
    print("Freeze SHA-256", digest(out/"freeze.json"))


def verify(out):
    frozen = load(out/"freeze.json")
    blind = out/"blind"
    if frozen["files"] != hashes(blind):
        raise ValueError("Frozen outputs changed")
    info = load(blind/"inputs.json")
    if info["dataset"] != frozen["dataset"] or info["pilot"] != frozen["pilot"]:
        raise ValueError("Run identity mismatch")
    results = {roi: load(blind/roi/"scores.json") for roi in info["cases"]}
    validate(blind/"submission", info["cases"], results, frozen["settings"]["primary"])
    return frozen, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    steps = parser.add_subparsers(dest="action", required=True)
    for action in ("stage", "rank", "export", "verify"):
        sub = steps.add_parser(action)
        if action in ("stage", "rank"):
            sub.add_argument("dataset", choices=SPECS)
            sub.add_argument("--data", type=Path, default=ROOT)
            sub.add_argument("--pilot", action="store_true")
        if action != "stage":
            sub.add_argument("--run", type=Path, required=True)
        if action == "rank":
            sub.add_argument("--jobs", type=int, default=1)
        if action == "export":
            sub.add_argument("--out", type=Path, required=True)
            sub.add_argument("--method", default=PRIMARY)
            sub.add_argument("--grouping", choices=["roi", "dataset"], default="roi")
            sub.add_argument("--style", choices=["basename", "relative", "archive"], default="basename")
    args = parser.parse_args()
    if args.action == "stage":
        stage(args.data, args.dataset, args.pilot)
    elif args.action == "rank":
        run(args.data, args.dataset, args.run, args.pilot, args.jobs)
    else:
        freeze, rows = verify(args.run)
        print("Verified", len(rows), "ROIs", digest(args.run/"freeze.json"))
        if args.action == "export":
            export(args.out, load(args.run/"blind/inputs.json")["cases"], rows,
                   args.method, args.grouping, args.style)


if __name__ == "__main__":
    main()
