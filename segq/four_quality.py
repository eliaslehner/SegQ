"""Adapt the team's 112 SEM mask-quality features to four anonymous candidates.

Full-resolution overlap and class fractions retain small defects that can disappear
on the regular grid used for shape, boundary and intensity measurements.
"""

from itertools import combinations

import numpy as np
from scipy import ndimage as ndi

CLASSES = range(5)
REGION = (
    "peer_iou_sorted_0", "peer_iou_sorted_1", "peer_iou_sorted_2", "fraction",
    "fraction_delta_peers", "present_full", "present_grid", "components_log",
    "largest_component_fraction", "small_component_fraction", "holes_fraction",
    "boundary_per_area", "edge_strength", "edge_distance", "intensity_mean",
    "intensity_std", "centroid_x", "centroid_y", "bbox_fill", "peer_boundary_support",
)
INPUTS = (
    "agreement_fg_sorted_0", "agreement_fg_sorted_1", "agreement_fg_sorted_2",
    "agreement_mean", "agreement_std", "peer_unanimous_fraction",
    "disagree_peer_unanimous", "disagree_peer_majority", "consensus_fg_iou",
    "boundary_fraction", "boundary_edge_strength", "boundary_edge_distance",
) + tuple(f"c{k}_{name}" for k in CLASSES for name in REGION)


def _ious(a, b):
    """Class IoUs. Leave an empty union undefined until aggregation."""
    counts = np.bincount((5 * a + b).ravel(), minlength=25).reshape(5, 5)
    shared = counts.diagonal()
    union = counts.sum(0) + counts.sum(1) - shared
    return np.divide(shared, union, out=np.full(5, np.nan), where=union > 0)


def _foreground(values):
    return np.nanmean(values[1:]) if np.isfinite(values[1:]).any() else 0.


def _border(mask):
    """Mark both sides of each horizontal or vertical transition."""
    out = np.zeros_like(mask, dtype=bool)
    horizontal = mask[:, 1:] != mask[:, :-1]
    vertical = mask[1:] != mask[:-1]
    out[:, 1:] |= horizontal
    out[:, :-1] |= horizontal
    out[1:] |= vertical
    out[:-1] |= vertical
    return out


def _region(binary, border, votes, image, gradient, distance, xx, yy):
    """Geometry and image statistics for one class on the sampling grid."""
    n = binary.sum()
    if not n:
        return (0., 0., 0., 0., 0., 0., 0., max(image.shape), 0., 0., .5, .5, 0., 0.)
    labels, count = ndi.label(binary)
    sizes = np.bincount(labels.ravel())[1:]
    ys, xs = np.where(binary)
    box = (ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1)
    has_edge = border.any()
    intensity = image[binary]
    return (
        1., np.log1p(count), sizes.max() / n, sizes[sizes < 8].sum() / n,
        (ndi.binary_fill_holes(binary) & ~binary).mean(), border.sum() / n,
        gradient[border].mean() if has_edge else 0.,
        distance[border].mean() if has_edge else max(image.shape),
        intensity.mean(), intensity.std(), xx[binary].mean(), yy[binary].mean(), n / box,
        # Candidate contributes one vote at each of its own border pixels.
        (votes[border] >= 3).mean() if has_edge else 0.,
    )


def features(image, masks):
    """Return anonymous feature rows (4, 112) and pairwise foreground mIoUs (4, 4)."""
    image, masks = np.asarray(image), np.asarray(masks)
    if (image.ndim != 2 or min(image.shape) < 2 or image.dtype.kind not in "uif"
            or not np.isfinite(image).all()):
        raise ValueError("Expected a finite grayscale image at least two pixels per side")
    if masks.shape != (4, *image.shape) or masks.dtype != np.uint8 or masks.max() > 4:
        raise ValueError("Expected four aligned uint8 label masks with classes 0 through 4")

    per_class = np.full((4, 4, 5), np.nan)
    pair = np.eye(4)
    for i, j in combinations(range(4), 2):
        per_class[i, j] = per_class[j, i] = _ious(masks[i], masks[j])
        pair[i, j] = pair[j, i] = _foreground(per_class[i, j])
    fractions = np.stack([np.bincount(m.ravel(), minlength=5) for m in masks]) / image.size

    sy, sx = (image.shape[0] + 255) // 256, (image.shape[1] + 383) // 384
    gray = image[::sy, ::sx].astype(float)
    small = masks[:, ::sy, ::sx]
    lo, hi = np.percentile(gray, [1, 99])
    gray = np.clip((gray - lo) / max(hi - lo, 1e-8), 0., 1.)
    smooth = ndi.gaussian_filter(gray, .8)
    gradient = np.hypot(ndi.sobel(smooth, 0), ndi.sobel(smooth, 1))
    gradient /= max(np.percentile(gradient, 95), 1e-8)
    distance = ndi.distance_transform_edt(gradient < np.percentile(gradient, 85))
    h, w = gray.shape
    yy, xx = np.mgrid[:h, :w]
    xx, yy = xx / max(w - 1, 1), yy / max(h - 1, 1)

    totals = np.stack([(small == k).sum(0) for k in CLASSES])
    rows = []
    for i, mask in enumerate(small):
        peers = [j for j in range(4) if j != i]
        # Fix the reduction order to keep even the last bit independent of slot order.
        agreement = np.sort(pair[i, peers])
        votes = totals - np.stack([mask == k for k in CLASSES])
        majority = votes.argmax(0)
        confidence = votes.max(0)
        border = _border(mask)
        rows.append([
            *agreement, agreement.mean(), agreement.std(), (confidence == 3).mean(),
            ((mask != majority) & (confidence == 3)).mean(),
            ((mask != majority) & (confidence >= 2)).mean(),
            _foreground(_ious(mask, majority)), border.mean(),
            gradient[border].mean() if border.any() else 0.,
            distance[border].mean() if border.any() else max(h, w),
        ])

    for k in CLASSES:
        regions = small == k
        borders = [_border(region) for region in regions]
        support = sum(b.astype(np.uint8) for b in borders)
        for i, region in enumerate(regions):
            peers = [j for j in range(4) if j != i]
            fraction = fractions[i, k]
            # Only the per-class peer features encode joint absence as agreement.
            agreement = np.sort(np.nan_to_num(per_class[i, peers, k], nan=1.))
            rows[i].extend((
                *agreement, fraction, fraction - np.median(fractions[peers, k]), fraction > 0,
                *_region(region, borders[i], support, gray, gradient, distance, xx, yy),
            ))
    result = np.asarray(rows, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite SEM quality features")
    return result, pair
