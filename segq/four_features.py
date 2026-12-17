"""Adapt the team's 46 SEM quality features to four anonymous candidates.

These features extend the team's initial three-mask prototype.
Each output row refers to its input mask. No slot or provenance enters the features.
"""

from itertools import combinations
from math import fsum

import cv2 as cv
import numpy as np

COMMON = (1, 2, 4)
CORE = tuple(
    f"{stem}_{k}" for k in COMMON for stem in (
        "agree_low", "agree_high", "edge", "rel_edge", "roughness", "rel_rough",
        "largest_share", "area", "peers", "support",
    )
)
PRESENCE = ("votes_3", "min_agree_high_1", "min_agree_high_2", "min_agree_high_4",
            "max_interior_3", "max_agree_low_3", "log_median_pixels_3")
OVERLAP = ("agree_low_3", "agree_high_3", "peers_3", "consensus_3", "triangle_3",
           "support_3", "coverage_3", "size_ratio_3")
INPUTS = CORE + PRESENCE + OVERLAP + ("pixels_3",)


def _ratio(num, den, empty=-1.0):
    return np.divide(num, den, out=np.full(den.shape, empty, dtype=float), where=den > 0)


def _overlap(masks, k):
    """Full-resolution class overlap. A strict majority needs three or four votes."""
    binary = [(m == k).view(np.uint8) for m in masks]
    sizes = np.array([cv.countNonZero(b) for b in binary])
    majority = (sum(binary) >= 3).view(np.uint8)
    area = cv.countNonZero(majority)
    shared = np.array([cv.countNonZero(b & majority) for b in binary])
    pair = np.full((4, 4), -1.0)
    for i, j in combinations(range(4), 2):
        den = sizes[i] + sizes[j]
        if den:
            pair[i, j] = pair[j, i] = 2 * cv.countNonZero(binary[i] & binary[j]) / den

    # Keep the original -1 sentinel in the extrema for jointly absent classes.
    # Peer agreement averages the defined pairs among the three other masks.
    low, high, peers, triangle = (np.empty(4) for _ in range(4))
    for i in range(4):
        others = [j for j in range(4) if j != i]
        low[i], high[i] = pair[i, others].min(), pair[i, others].max()
        valid = [(j, h) for j, h in combinations(others, 2) if pair[j, h] >= 0]
        peers[i] = fsum(pair[j, h] for j, h in valid) / len(valid) if valid else -1
        # Average the three-mask triangle over the same defined peer pairs.
        triangle[i] = fsum((1 + (pair[i, j] + pair[i, h]) - pair[j, h]) / 2
                           for j, h in valid) / max(len(valid), 1)

    return dict(pixels=sizes, agree_low=low, agree_high=high, peers=peers,
                consensus=_ratio(2 * shared, sizes + area), triangle=triangle,
                support=_ratio(shared, sizes), coverage=shared / area if area else np.full(4, -1.),
                size_ratio=_ratio(sizes - area, sizes + area, 0.0))


def _morphology(small, gradient, k):
    """Measure inner-boundary contrast and shape at half resolution."""
    kernel = np.ones((3, 3), np.uint8)
    edge, roughness, largest_share, area = (np.empty(4) for _ in range(4))
    for i, mask in enumerate(small):
        region = (mask == k).view(np.uint8)
        size = cv.countNonZero(region)
        _, _, stats, _ = cv.connectedComponentsWithStats(region)
        inner = region - cv.erode(region, kernel)
        edge[i] = cv.mean(gradient, mask=inner)[0]
        roughness[i] = cv.countNonZero(inner) / np.sqrt(max(size, 1))
        largest_share[i] = stats[1:, cv.CC_STAT_AREA].max(initial=0) / max(size, 1)
        area[i] = size / region.size
    return dict(edge=edge, rel_edge=edge / (fsum(edge) / 4 + 1e-5), roughness=roughness,
                rel_rough=roughness / (fsum(roughness) / 4 + 1e-5),
                largest_share=largest_share, area=area)


def _interior(mask):
    defect = mask == 3
    if not defect.any():
        return 0.0
    footprint = ((mask == 2) | defect).view(np.uint8)
    depth = cv.distanceTransform(footprint, cv.DIST_L2, 3)
    return (depth[defect] > 4).mean()


def features(image, masks):
    """Return a finite (4, 46) float64 matrix in INPUTS order for one 2D SEM image."""
    image, masks = np.asarray(image), np.asarray(masks)
    if (image.ndim != 2 or min(image.shape) < 2 or image.dtype.kind not in "uif"
            or not np.isfinite(image).all()):
        raise ValueError("Expected a finite grayscale image at least two pixels per side")
    if masks.shape != (4, *image.shape) or masks.dtype != np.uint8 or masks.max() > 4:
        raise ValueError("Expected four aligned uint8 label masks with classes 0 through 4")
    gray = cv.resize(image.astype(np.float32), None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA)
    gray = (gray - gray.mean()) / max(float(gray.std()), 1e-6)
    smooth = cv.GaussianBlur(gray, (5, 5), 1)
    gradient = cv.magnitude(cv.Sobel(smooth, cv.CV_32F, 1, 0), cv.Sobel(smooth, cv.CV_32F, 0, 1))
    small = [cv.resize(m, gray.shape[::-1], interpolation=cv.INTER_NEAREST) for m in masks]

    columns = {}
    for k in COMMON:
        fields = _overlap(masks, k)
        fields.update(_morphology(small, gradient, k))
        columns.update({f"{name}_{k}": values for name, values in fields.items()})
        columns[f"min_agree_high_{k}"] = fields["agree_high"].min()
    defects = _overlap(masks, 3)
    columns.update({f"{name}_3": values for name, values in defects.items()})
    columns["max_interior_3"] = max(_interior(mask) for mask in masks)
    columns["max_agree_low_3"] = defects["agree_low"].max()
    columns["log_median_pixels_3"] = np.log1p(np.median(defects["pixels"]))
    columns["votes_3"] = np.count_nonzero(defects["pixels"])
    result = np.empty((4, len(INPUTS)))
    for j, name in enumerate(INPUTS):
        result[:, j] = columns[name]
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite SEM features")
    return result
