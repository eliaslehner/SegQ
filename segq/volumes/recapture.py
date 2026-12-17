"""Estimate foreground Dice from anonymous overlap counts in one volume.

No file identities, pixels, other ROIs or training labels enter estimate().
The assumptions are strong: the anchor masks must be high-precision samples
with approximately independent omissions, also inside each candidate.
"""

from dataclasses import dataclass

import numpy as np

from .ranking import _dice, _peer_mean

CONTAINMENT = 0.99


@dataclass(frozen=True)
class Estimate:
    scores: dict[str, np.ndarray]
    foreground: float | None
    anchors: np.ndarray
    pairs: int
    basis: str


def _captures(overlap, sizes):
    """Keep the largest sample in each near-nested family.

    A broad mask containing several smaller ones may include extra objects.
    Use it as evidence for nesting but exclude it from the capture samples.
    """
    inside = ((sizes[:, None] > 0) & (sizes[:, None] < sizes)
              & (overlap >= CONTAINMENT * sizes[:, None]))
    pool = (inside.any(axis=0) | inside.any(axis=1)) & (inside.sum(axis=0) < 2)
    anchors = pool & ~inside[:, pool].any(axis=1)
    comparable = (overlap > 0) & (overlap < CONTAINMENT * np.minimum(sizes[:, None], sizes))
    a, b = np.where(np.triu(anchors[:, None] & anchors & comparable, 1))
    active = np.zeros_like(anchors)
    active[a] = active[b] = True
    return active, a, b


def _conditional(votes, captures, counts, anchors, a, b, weights):
    """Estimate the captured class inside each candidate, allowing zero overlap."""
    triple = votes @ (weights * captures[a] * captures[b]).T
    numerator = counts[:, a] * counts[:, b]
    conditional = np.divide(numerator, triple, where=triple > 0,
                            out=np.full_like(triple, np.nan))
    # With no recaptures use only the directly observed lower bound.
    result = counts[:, anchors].max(axis=1)
    valid = np.any(triple > 0, axis=1)
    result[valid] = np.maximum(result[valid], np.nanmedian(conditional[valid], axis=1))
    return result


def _background_check(overlap, sizes, votes, weights, anchors, n):
    """Can independent complements explain mixed mask volumes better?

    Only exact covers of every anchor qualify as potential supersets.
    Their complements sample background. Use other, mixed masks to
    cross-check the foreground and complementary population estimates.
    """
    volume = weights.sum()
    covers = np.all(overlap[:, anchors] == sizes[anchors], axis=1) & (sizes < volume)
    if covers.sum() < 2:
        return None
    bg = volume - sizes
    common = volume - sizes[:, None] - sizes + overlap
    separate = overlap < CONTAINMENT * np.minimum(sizes[:, None], sizes)
    a, b = np.where(np.triu(covers[:, None] & covers & separate & (common > 0), 1))
    if not a.size:
        return None
    alternative = float(volume - np.median(bg[a] * bg[b] / common[a, b]))
    if not sizes[anchors].max() <= alternative <= sizes[covers].min():
        return None

    # For a mixed candidate, expect p*N + q*(V-N) positives. Estimate p
    # on observed foreground, q on observed background. Avoid counting
    # the captures themselves as votes for either population estimate.
    outside = sizes[:, None] - overlap
    mixed = (~covers & ~anchors & np.any(outside[:, covers] > 0, axis=1)
             & np.any(overlap[:, anchors] > 0, axis=1))
    if not mixed.any():
        return None
    p = np.median(overlap[mixed][:, anchors] / sizes[anchors], axis=1)
    q = np.median(outside[mixed][:, covers] / bg[covers], axis=1)

    def loss(count):
        return np.median(np.abs(p * count + q * (volume - count) - sizes[mixed]))

    if loss(alternative) >= loss(n):
        return None
    fp = _conditional(votes, 1 - votes, outside, covers, a, b, weights)
    return alternative, np.maximum(sizes - fp, overlap[:, anchors].max(axis=1))


def estimate(histogram, indices=None):
    """Rank the specified slots from a joint histogram (slot i at bit i).

    Repeated slots affect the original pairwise control only. If the
    population is unidentifiable, use mean Dice with distinct peers.
    """
    counts = np.asarray(histogram)
    k = counts.size.bit_length() - 1
    if (k < 2 or counts.shape != (1 << k,) or counts.dtype.kind not in "iu"
            or np.any(counts < 0) or not counts.any()):
        raise ValueError("Expected 2**k nonnegative integer counts for a nonempty ROI")
    idx = np.arange(k) if indices is None else np.asarray(indices)
    if (idx.ndim != 1 or idx.size < 2 or idx.dtype.kind not in "iu"
            or idx.min() < 0 or idx.max() >= k):
        raise ValueError("Expected at least two valid slots")

    codes = np.flatnonzero(counts)
    weights = counts[codes].astype(float)
    votes = (codes >> idx.astype(np.int64)[:, None]) & 1
    overlap = (votes * weights) @ votes.T
    sizes = overlap.diagonal()
    total = sizes[:, None] + sizes
    dice = _dice(overlap, total)
    # Equal foreground sets have zero symmetric difference.
    first = (2 * overlap == total).argmax(axis=1)
    keep, inverse = np.unique(first, return_inverse=True)
    distinct = (_peer_mean(dice[np.ix_(keep, keep)]) if keep.size > 1 else np.ones(1))
    scores = {"pairwise": _peer_mean(dice), "unique": distinct[inverse]}
    overlap = overlap[np.ix_(keep, keep)]
    sizes, votes = sizes[keep], votes[keep]
    anchors, a, b = _captures(overlap, sizes)
    population = None
    basis = "unique"
    if a.size:
        # If A and B independently retain true foreground, |A∩B| / |A|
        # estimates B's sampling rate. Use the same identity within each C.
        n = float(np.median(sizes[a] * sizes[b] / overlap[a, b]))
        if sizes[anchors].max() <= n <= weights.sum():
            dual = _background_check(overlap, sizes, votes, weights, anchors, n)
            if dual is None:
                basis = "foreground"
                tp = _conditional(votes, votes, overlap, anchors, a, b, weights)
            else:
                basis = "background"
                n, tp = dual
            population = n
            proxy = 2 * np.minimum(tp, np.minimum(sizes, n)) / (sizes + n)
            scores["recapture"] = proxy[inverse]
    if population is None:
        scores["recapture"] = scores["unique"].copy()
    return Estimate(scores, population, anchors[inverse], len(a), basis)
