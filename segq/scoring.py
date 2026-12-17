"""Pure scoring functions. Inputs are images and anonymous masks only."""

from dataclasses import dataclass
from math import fsum

import numpy as np

from .fibsem import CLASSES

METHODS = ("agreement", "boundary", "combined")


def normalize(image):
    low, high = np.percentile(image, (1, 99))
    if high == low:
        return np.zeros(image.shape, dtype=np.float32)
    return np.clip((image.astype(np.float32) - float(low)) / float(high - low), 0, 1)


def dice(a, b):
    """Macro Dice across foreground classes present in either mask."""
    n = len(CLASSES)
    counts = np.bincount((n * a + b).ravel(), minlength=n * n).reshape(n, n)
    sizes = (counts.sum(axis=0) + counts.sum(axis=1))[1:]
    valid = sizes > 0
    if not valid.any():
        return np.nan
    return float((2 * counts.diagonal()[1:][valid] / sizes[valid]).mean())


def boundary(mask):
    edges = np.zeros_like(mask, dtype=bool)
    horizontal = mask[:, 1:] != mask[:, :-1]
    vertical = mask[1:] != mask[:-1]
    edges[:, 1:] |= horizontal
    edges[:, :-1] |= horizontal
    edges[1:] |= vertical
    edges[:-1] |= vertical
    edges[[0, -1], :] = False
    edges[:, [0, -1]] = False
    return edges


def edge_support(mask, gradient):
    edges = boundary(mask)
    if not edges.any() or not gradient.any():
        return np.nan
    # Two rounds of four-neighbour dilation give a band of Manhattan radius 2.
    band = edges.copy()
    for _ in range(2):
        old = band.copy()
        band[1:] |= old[:-1]
        band[:-1] |= old[1:]
        band[:, 1:] |= old[:, :-1]
        band[:, :-1] |= old[:, 1:]
    band[edges] = False
    band[[0, -1], :] = False
    band[:, [0, -1]] = False
    if not band.any():
        return np.nan
    return float(np.median(gradient[edges]) - np.median(gradient[band]))


def ranks(scores):
    """Descending midranks, with an unavailable signal tied across the case."""
    x = np.asarray(scores)
    if not np.isfinite(x).all():
        return np.full(len(x), (len(x) + 1) / 2)
    return 0.5 + (x[:, None] > x).sum(axis=0) + 0.5 * (x[:, None] == x).sum(axis=0)


@dataclass(frozen=True)
class Ranking:
    agreement: np.ndarray
    edges: np.ndarray
    ranks: dict[str, np.ndarray]

    @property
    def flags(self):
        reasons = []
        if not np.isfinite(self.agreement).all():
            reasons.append("no_comparable_foreground")
        if not np.isfinite(self.edges).all():
            reasons.append("boundary_unavailable")
        if len(self.winners("combined")) > 1:
            reasons.append("top_tie")
        return reasons

    def winners(self, method):
        r = self.ranks[method]
        return np.flatnonzero(r == r.min())


def features(image, masks):
    if masks.ndim != 3 or masks.shape[1:] != image.shape or len(masks) < 2:
        raise ValueError("Expected at least two aligned 2D masks")
    gradient = np.hypot(*np.gradient(normalize(image)))
    edges = np.array([edge_support(m, gradient) for m in masks])
    pairs = np.empty((len(masks), len(masks)))
    for i, mask in enumerate(masks):
        for j in range(i + 1):
            pairs[i, j] = pairs[j, i] = dice(mask, masks[j])
    return pairs, edges


def rank(pairs, edges):
    pairs = pairs.copy()
    np.fill_diagonal(pairs, np.nan)
    agreement = []
    for row in pairs:
        valid = row[np.isfinite(row)]
        agreement.append(fsum(valid) / len(valid) if len(valid) else np.nan)
    a, b = ranks(agreement), ranks(edges)
    # A missing signal has equal midrank everywhere, so it cannot change the order.
    return Ranking(np.array(agreement), edges, {
        "agreement": a, "boundary": b, "combined": ranks(-(a + b) / 2)
    })


def disagreement(masks):
    votes = np.maximum.reduce([(masks == c).sum(axis=0, dtype=np.uint8)
                               for c in range(len(CLASSES))])
    return 1 - votes.astype(np.float32) / len(masks)


def intensity_residual(image, mask):
    """Distance to assigned median minus distance to nearest present median."""
    x = normalize(image)
    medians = np.full(len(CLASSES), np.nan, dtype=np.float32)
    for c in np.unique(mask):
        medians[c] = np.median(x[mask == c])
    values = np.unique(medians[np.isfinite(medians)])
    if len(values) < 2:
        return None
    nearest = np.full_like(x, np.inf)
    for value in values:
        np.minimum(nearest, np.abs(x - value), out=nearest)
    return np.abs(x - medians[mask]) - nearest
