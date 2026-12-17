"""Reference-free FIB-SEM maps for a supplied quartet (E1) or prediction trio (E3)."""

import numpy as np

from .fibsem import CLASSES
from .review import TILE, tile_totals
from .scoring import disagreement


def _integer(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _validate(masks, label):
    if (masks.ndim != 3 or len(masks) not in (3, 4) or not masks.size
            or masks.dtype.kind not in "ui" or masks.min() < 0 or masks.max() >= len(CLASSES)):
        raise ValueError("Expected three or four aligned label planes with integer classes 0–4")
    if label is not None and (not _integer(label) or label not in range(len(CLASSES))):
        raise ValueError("Class must be in 0–4")


def counts(masks, index, label=None):
    """Number of peers disagreeing with this candidate, optionally one class vs rest."""
    _validate(masks, label)
    if not _integer(index) or index not in range(len(masks)):
        raise ValueError("Candidate is outside the supplied set")
    categories = masks if label is None else masks == label
    return (categories != categories[index]).sum(axis=0, dtype=np.uint8)


def candidate(masks, index, label=None):
    """Fraction of the other masks that disagree, normalized by two or three peers."""
    return counts(masks, index, label).astype(np.float32) / (len(masks) - 1)


def global_map(masks, label=None):
    """Fraction of all votes outside a modal class, as in the original review queue."""
    _validate(masks, label)
    if label is None:
        return disagreement(masks)
    votes = (masks == label).sum(axis=0, dtype=np.uint8)
    return np.minimum(votes, len(masks) - votes).astype(np.float32) / len(masks)


def tiles(scores, size=TILE):
    """Mean score per disjoint, aligned square tile. Coordinates are row, column."""
    if (scores.ndim != 2 or not scores.size or not _integer(size) or size < 1
            or not np.isfinite(scores).all()):
        raise ValueError("Expected a finite 2D map and a positive tile size")
    return tile_totals(scores, size) / size**2
