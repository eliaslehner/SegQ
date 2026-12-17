"""Training-free comparison of binary 3D candidates and tie-aware evaluation.

The matched-grid baselines use pairwise Dice and leave-one-out majority voting.
Both are computed from anonymous voxel counts. No fused volume is produced.
"""

from itertools import combinations
from math import fsum, sqrt

import numpy as np


def _dice(intersection, total):
    """Foreground Dice. Two empty foregrounds agree by convention."""
    return np.divide(2.0 * intersection, total, out=np.ones(total.shape), where=total > 0)


def _peer_mean(matrix):
    """Exclude each candidate's own slot and sum in a permutation-invariant order."""
    peers = matrix[~np.eye(len(matrix), dtype=bool)].reshape(len(matrix), -1)
    return np.sort(peers, axis=1).mean(axis=1)


def _midranks(values):
    # Ascending ranks so that a larger score always indicates better quality.
    order = np.sign(values[:, None] - values)
    return (len(values) + 1 + order.sum(axis=1)) / 2


def scores(hist, surface, individual, indices):
    """Rescore any ordered subset or multiset of candidates from one ROI.

    hist[j] counts voxels whose foreground votes form bit pattern j, with
    candidate i at bit i. surface contains symmetric pairwise surface Dice.
    individual contains one independent measurement per original candidate
    for each signal, including the composite named 'individual'.

    All output arrays follow indices (including repeated slots). Higher wins.
    """
    counts = np.asarray(hist)
    surface = np.asarray(surface, dtype=float)
    idx = np.asarray(indices)
    n, k = len(idx), len(surface)
    if (surface.shape != (k, k) or counts.shape != (1 << k,)
            or counts.dtype.kind not in "ui" or np.any(counts < 0)
            or not np.isfinite(surface).all()):
        raise ValueError("Expected finite k by k surface scores and 2**k voxel counts")
    if (idx.ndim != 1 or n < 2 or idx.dtype.kind not in "ui"
            or idx.min() < 0 or idx.max() >= k):
        raise ValueError("Expected at least two valid candidate indices")
    out = {}
    for name, vector in individual.items():
        vector = np.asarray(vector, dtype=float)
        if vector.shape != (k,) or not np.isfinite(vector).all():
            raise ValueError(f"Expected {k} finite scores for {name}")
        out[name] = vector[idx]

    # Sum intersections before dividing, regardless of occupancy per slice.
    codes = np.flatnonzero(counts)
    if not len(codes):
        raise ValueError("Empty ROI")
    counts = counts[codes].astype(np.int64)
    votes = (codes >> idx.astype(np.int64)[:, None]) & 1
    weighted = votes * counts
    sizes = weighted.sum(axis=1)
    overlap = weighted @ votes.T
    totals = sizes[:, None] + sizes
    pair = _dice(overlap, totals)
    out["pairwise"] = _peer_mean(pair)
    out["surface"] = _peer_mean(surface[np.ix_(idx, idx)])

    # Remove exactly one vote. A tie among the remaining votes is background.
    majority = 2 * (votes.sum(axis=0) - votes) > n - 1
    out["loo"] = _dice((weighted * majority).sum(axis=1), sizes + majority @ counts)

    # Exact equality of foreground sets, even across differently named files.
    # Score one representative per group and give its score to every copy.
    first = (2 * overlap == totals).argmax(axis=1)
    keep, inverse = np.unique(first, return_inverse=True)
    if len(keep) == 1:
        out["unique"] = np.ones(n)  # all identical, no independent peer
    else:
        out["unique"] = _peer_mean(pair[np.ix_(keep, keep)])[inverse]

    out["hybrid"] = (2 * _midranks(out["pairwise"]) + _midranks(out["individual"])) / 3
    return out


def scenarios(k):
    """Enumerate perturbations in original zero-based candidate coordinates."""
    if k < 3:
        raise ValueError("Need at least three predictions for omission and triple tests")
    full = tuple(range(k))
    yield "full", full
    for triple in combinations(full, 3):
        yield "triple", triple
    if k // 2 >= 4:
        for half in combinations(full, k // 2):
            yield "half", half
    for i in full:
        yield "omit", full[:i] + full[i + 1:]
    for i in full:
        yield "duplicate", full + (i,)
    yield "reverse", full[::-1]
    yield "shuffle", tuple(np.random.default_rng(42).permutation(k).tolist())


def metrics(score, target):
    """Compare scores with reference Dice (larger is better for both).

    Exact first-place ties share credit, selected Dice and regret. For pair
    accuracy skip target ties and score a predicted tie as half correct.
    Undefined correlations and accuracy on zero comparable pairs are None.
    """
    x, y = np.asarray(score, dtype=float), np.asarray(target, dtype=float)
    if (x.ndim != 1 or x.shape != y.shape or not x.size
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("Expected matching, nonempty finite score and target vectors")

    chosen = y[x == x.max()]
    best = y.max()
    a = np.sign(x[:, None] - x)
    b = np.sign(y[:, None] - y)
    # Count both directions of every pair. The factor of two cancels.
    comparable = int(np.count_nonzero(b))
    net = float((a * b).sum())
    denominator = sqrt(np.count_nonzero(a) * comparable)
    tau = net / denominator if denominator else None
    accuracy = (1 + net / comparable) / 2 if comparable else None

    # Each row sum equals twice the centered midrank for that item.
    u, v = a.sum(axis=1), b.sum(axis=1)
    norm = sqrt((u @ u) * (v @ v))
    rho = float(u @ v) / norm if norm else None
    return {
        "top1": int(np.count_nonzero(chosen == best)) / len(chosen),
        "tau": tau,
        "rho": rho,
        "pair_accuracy": accuracy,
        "dice": fsum(chosen) / len(chosen),
        "gap": fsum(best - chosen) / len(chosen),
        "ties": len(chosen),
    }
