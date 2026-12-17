"""Review queues from the model-only run. No reference enters these maps."""

import numpy as np

from .scoring import boundary, disagreement, intensity_residual

TILE = 64
BUDGET = 38
QUEUES = ("disagreement", "intensity", "hybrid", "boundary_density")


def tile_totals(array, size=TILE):
    height, width = array.shape
    if height % size or width % size:
        raise ValueError("The tile size must divide both image dimensions")
    tiles = array.reshape(height // size, size, width // size, size)
    return tiles.sum(axis=(1, 3), dtype=np.float64)


def review_weights(scores, budget=BUDGET):
    """Expected inclusion per tile under uniform tie breaking at the cutoff."""
    if not 0 < budget <= scores.size or not np.isfinite(scores).all():
        raise ValueError("Invalid budget or scores")
    cutoff = np.partition(scores.ravel(), -budget)[-budget]
    weights = (scores > cutoff).astype(float)
    tied = scores == cutoff
    weights[tied] = (budget - weights.sum()) / tied.sum()
    return weights


def make_queues(image, masks, winner):
    d = disagreement(masks)
    r = intensity_residual(image, masks[winner])
    fallback = r is None
    if fallback:
        r = d
    scores = {
        "disagreement": tile_totals(d) / TILE**2,
        "intensity": tile_totals(r) / TILE**2,
    }
    scores["hybrid"] = (scores["disagreement"] + scores["intensity"]) / 2
    # Exploratory control for concentration of errors around object boundaries.
    scores["boundary_density"] = tile_totals(boundary(masks[winner])) / TILE**2
    weights = {k: review_weights(v) for k, v in scores.items()}
    weights["random"] = np.full_like(scores["hybrid"], BUDGET / scores["hybrid"].size)
    return d, r, fallback, scores, weights


def tile_rows(case_id, slot, scores, weights):
    """One row per tile, highest disagreement first. Coordinates are zero-based."""
    for flat in np.argsort(-scores["disagreement"], axis=None, kind="stable"):
        row, col = np.unravel_index(flat, scores["disagreement"].shape)
        yield {
            "case_id": case_id, "candidate_id": slot, "x": col * TILE, "y": row * TILE,
            **{k: scores[k][row, col] for k in QUEUES},
            **{k + "_weight": weights[k][row, col] for k in QUEUES},
        }
