"""Two ExtraTrees objectives on the same four anonymous candidate masks."""

import cv2 as cv
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

from .four_features import INPUTS, features
from .scoring import dice
from .split import SEED

SELF = "self_supervised"
SUPERVISED = "supervised"
METHODS = (SELF, SUPERVISED)
PARAMS = dict(n_estimators=200, max_features=0.7, min_samples_leaf=2,
              random_state=SEED, n_jobs=1)


def perturbations(mask, seed):
    """Disturb alignment and defect labels separately, sharing draws across slots."""
    rng = np.random.default_rng(seed)
    dx, dy = rng.integers(1, 7, size=2) * rng.choice([-1, 1], size=2)
    transform = np.array([[1, 0, dx], [0, 1, dy]], np.float32)
    moved = cv.warpAffine(mask, transform, mask.shape[::-1], flags=cv.INTER_NEAREST,
                          borderMode=cv.BORDER_REPLICATE)
    defect = mask.copy()
    if (mask == 3).any():
        defect[mask == 3] = 2
    else:
        cells = np.flatnonzero(mask == 2)
        if not len(cells):
            raise ValueError("A training mask has no lamella to perturb")
        y, x = np.unravel_index(rng.choice(cells), mask.shape)
        cv.circle(defect, (int(x), int(y)), int(rng.integers(0, 5)), 3, -1)
        defect[mask != 2] = mask[mask != 2]
    return moved, defect


def synthetic_examples(image, masks, seed):
    """Replace only one mask in a quartet and keep the changed candidate's row."""
    changed = masks.copy()
    rows, targets = [], []
    for i, mask in enumerate(masks):
        for altered in perturbations(mask, seed):
            target = dice(altered, mask)
            if not 0 <= target < 1:
                raise ValueError("Synthetic example must change the original foreground")
            changed[i] = altered
            rows.append(features(image, changed)[i])
            targets.append(target)
        changed[i] = mask
    return np.stack(rows), np.asarray(targets)


def _fit(model, x, y):
    """Canonical sample order keeps the fit independent of candidate letters."""
    x = x.reshape(-1, len(INPUTS))
    y = y.ravel()
    if len(x) != len(y) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Invalid training rows")
    order = np.lexsort(np.column_stack((x, y)).T)
    return model.fit(x[order], y[order])


def fit_self(originals, altered, retention):
    """Estimate Dice relative to the anonymous source, assigning originals 1."""
    n = len(originals)
    if (originals.shape != (n, 4, len(INPUTS)) or altered.shape != (n, 8, len(INPUTS))
            or retention.shape != (n, 8) or np.any((retention < 0) | (retention >= 1))):
        raise ValueError("Expected four originals and eight synthetic changes per image")
    x = np.concatenate((originals, altered), axis=1)
    y = np.concatenate((np.ones((n, 4)), retention), axis=1)
    return _fit(ExtraTreesRegressor(**PARAMS), x, y)


def fit_supervised(originals, proofread):
    """Use one binary target per candidate, with exactly one positive per training image."""
    n = len(originals)
    if (originals.shape != (n, 4, len(INPUTS)) or proofread.shape != (n, 4)
            or not np.isin(proofread, [0, 1]).all() or not (proofread.sum(axis=1) == 1).all()):
        raise ValueError("Expected exactly one proofread flag per quartet")
    return _fit(ExtraTreesClassifier(**PARAMS), originals, proofread.astype(int))


def scores(model, x):
    """Higher is better. Scores are used only for within-image ranking."""
    if x.ndim != 3 or x.shape[1:] != (4, len(INPUTS)) or not np.isfinite(x).all():
        raise ValueError("Expected finite four-mask feature matrices")
    flat = x.reshape(-1, len(INPUTS))
    if isinstance(model, ExtraTreesClassifier):
        values = model.predict_proba(flat)[:, 1]
    else:
        values = model.predict(flat)
    return values.reshape(len(x), 4)


def predict(model, image, masks):
    """Score one new image with all four masks in input order, without a key."""
    return scores(model, features(image, masks)[None])[0]
