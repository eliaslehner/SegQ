"""Identify the proofread mask, then order the remaining masks by estimated quality."""

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from . import four_features, four_quality
from .fibsem import SLOTS
from .four_models import PARAMS
from .scoring import ranks

INPUTS = four_features.INPUTS + four_quality.INPUTS
QUALITY = slice(len(four_features.INPUTS), None)
# QualityRegressor uses only the 112-feature quality branch.
TREE_PARAMS = dict(n_estimators=300, max_depth=10, min_samples_leaf=5,
                   max_features=.8, random_state=17, n_jobs=1)
RIDGE_ALPHA = 100.
TREE_WEIGHT = .8


def features(image, masks):
    """Keep anonymous pairwise overlaps separate from the classifier input."""
    original = four_features.features(image, masks)
    peer, overlap = four_quality.features(image, masks)
    return np.column_stack((original, peer)), overlap


def combined_ranks(proofread_score, estimated_miou):
    """Reserve first place for the classifier. Quality resolves a tied first choice."""
    p, q = np.asarray(proofread_score), np.asarray(estimated_miou)
    for values in (p, q):
        if values.shape != (4,) or not np.all((0 <= values) & (values <= 1)):
            raise ValueError("Expected four finite scores in [0, 1]")
    first = p == p.max()
    first &= q == q[first].max()
    # Equal scores after both comparisons share the same midrank.
    return ranks(np.where(first, 2., q))


@dataclass(frozen=True)
class Prediction:
    proofread_score: np.ndarray
    estimated_miou: np.ndarray
    rank: np.ndarray


def prediction_rows(case_id, prediction):
    for j, slot in enumerate(SLOTS):
        yield dict(case_id=case_id, candidate_id=slot,
                   proofread_score=prediction.proofread_score[j],
                   estimated_miou=prediction.estimated_miou[j], rank=prediction.rank[j])


def _validate(x):
    if (x.ndim != 3 or x.shape[1:] != (4, len(INPUTS))
            or not len(x) or not np.isfinite(x).all()):
        raise ValueError("Expected a finite feature matrix for each quartet")


@dataclass
class CombinedRanker:
    classifier: ExtraTreesClassifier
    trees: ExtraTreesRegressor
    linear: Pipeline
    columns: tuple[str, ...] = INPUTS

    def predict_features(self, x):
        """Return one prediction per quartet in input order."""
        _validate(x)
        if self.columns != INPUTS:
            raise ValueError("The saved model uses a different feature layout")
        flat = x.reshape(-1, len(INPUTS))
        proofread = self.classifier.predict_proba(flat)[:, 1]
        peer = flat[:, QUALITY]
        quality = (TREE_WEIGHT * self.trees.predict(peer)
                   + (1 - TREE_WEIGHT) * self.linear.predict(peer))
        quality = np.clip(quality, 0, 1)
        return [Prediction(p, q, combined_ranks(p, q))
                for p, q in zip(proofread.reshape(-1, 4), quality.reshape(-1, 4))]

    def predict(self, image, masks):
        """Rank a new image and four anonymous masks without an answer key."""
        x, _ = features(image, masks)
        return self.predict_features(x[None])[0]


def fit(x, flags, overlaps):
    """Fit on training quartets only. Each proofread flag selects one mIoU target row."""
    _validate(x)
    if (flags.shape != (len(x), 4) or not np.isin(flags, (0, 1)).all()
            or not (flags.sum(axis=1) == 1).all()):
        raise ValueError("Expected one proofread flag per training image")
    if (overlaps.shape != (len(x), 4, 4) or not np.all((0 <= overlaps) & (overlaps <= 1))
            or not np.array_equal(overlaps, overlaps.transpose(0, 2, 1))
            or not (overlaps.diagonal(axis1=1, axis2=2) == 1).all()):
        raise ValueError("Expected symmetric pairwise mIoUs with a unit diagonal")
    flat = x.reshape(-1, len(INPUTS))
    labels = flags.astype(int).ravel()
    # Match the canonical classifier ordering used by four_models.
    order = np.lexsort(np.column_stack((flat, labels)).T)
    classifier = ExtraTreesClassifier(**PARAMS).fit(flat[order], labels[order])

    # Retain the original training row order for the regression branch.
    target = overlaps[flags.astype(bool)].ravel()
    peer = flat[:, QUALITY]
    trees = ExtraTreesRegressor(**TREE_PARAMS).fit(peer, target)
    linear = make_pipeline(StandardScaler(), Ridge(alpha=RIDGE_ALPHA)).fit(peer, target)
    return CombinedRanker(classifier, trees, linear)
