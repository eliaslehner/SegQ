"""Training-free evidence from one ZYX image and one binary mask at a time.

All distances and sizes refer to the supplied analysis grid. No peer masks,
filenames or reference annotations enter either preparation or scoring.
"""

from dataclasses import dataclass

import cc3d
import numpy as np
from scipy.ndimage import gaussian_filter


@dataclass(frozen=True)
class Prepared:
    image: np.ndarray
    xy: np.ndarray
    xyz: np.ndarray


def prepare(image):
    """Scale to the volume range and cache independent XY and XYZ smoothings."""
    x = np.asarray(image, dtype=np.float32, order="C")
    if x.ndim != 3 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected a finite nonempty ZYX image")
    x = x - x.min()
    high = x.max()
    if high:
        x /= high
    xy = gaussian_filter(x, (0, 1, 1))
    return Prepared(x, xy, gaussian_filter(xy, (1, 0, 0)))


def _profile(image, idx, stride, inside):
    """Measure normal differences at faces and at two matched control positions.

    idx is the lower of two voxel indices across a label change. The two
    samples at -2 and +3 lie 2.5 grid steps from the intervening face.
    """
    a = image.ravel()
    left, right = a[idx], a[idx + stride]
    low, high = a[idx - 2*stride], a[idx + 3*stride]
    control = (np.abs(low - a[idx - 3*stride]) + np.abs(a[idx + 4*stride] - high)) / 2
    step = high - low
    np.negative(step, out=step, where=~inside)  # outside minus inside
    return (len(idx), np.abs(right - left).sum(dtype=float), control.sum(dtype=float),
            step.sum(dtype=float), np.abs(step).sum(dtype=float),
            (left + right - (low + high)).sum(dtype=float) / 2)


def _summarize(profile, key):
    """Pool faces before dividing. Preserve each diagnostic and any fallback."""
    n, edge, control, step, absolute, ridge = map(float, profile)
    gradient = (edge - control) / (edge + control) if edge + control else 0.
    contrast = abs(step) / absolute if absolute else 0.
    return {
        key: (2*gradient + contrast) / 3,
        key + "_faces": int(n),
        key + "_gradient": gradient,
        key + "_contrast": contrast,
        key + "_step": step / n if n else 0.,
        key + "_ridge": ridge / n if n else 0.,
        key + "_no_gradient": not (edge + control),
        key + "_no_contrast": not absolute,
    }


def _faces(prep, mask, volume):
    """Compute internal surface and adjacent-plane Dice without padding the crop."""
    change = np.zeros_like(mask)
    xy, xyz, z = np.zeros((3, 6))
    faces = adjacent = 0
    row = {}
    for axis, name in enumerate("zyx"):
        m = mask.swapaxes(0, axis)
        d = change.swapaxes(0, axis)
        np.not_equal(m[1:], m[:-1], out=d[:-1])
        count = int(np.count_nonzero(d[:-1]))
        total = 2*volume - int(np.count_nonzero(m[0])) - int(np.count_nonzero(m[-1]))
        row["continuity_" + name] = 1 - count / total if total else 0.
        faces += count
        adjacent += total
        # Require both controls. Never wrap samples around the ROI or invent
        # background beyond a crop. Reuse this buffer for the next axis.
        d[:3] = d[-4:] = False
        indices = np.flatnonzero(change)
        for start in range(0, len(indices), 262144):
            idx = indices[start:start+262144]
            stride = mask.strides[axis]  # contiguous bool, one byte per cell
            inside = mask.ravel()[idx]
            profile = _profile(prep.xyz, idx, stride, inside)
            xyz += profile
            if axis == 0:
                z += profile
            else:
                xy += _profile(prep.xy, idx, stride, inside)
    row.update(internal_faces=faces, faces_per_voxel=faces / volume if volume else 0.,
               continuity=1 - faces / adjacent if adjacent else 0.)
    row.update(_summarize(xy, "image2d"))
    row.update(_summarize(xyz, "image3d"))
    row.update(_summarize(z, "axial"))
    return row


def _cavities(mask):
    """26-connected background regions that do not touch any crop face."""
    bg, count = cc3d.connected_components(~mask, connectivity=26, return_N=True)
    interior = np.ones(count + 1, dtype=bool)
    interior[0] = False
    for axis in range(3):
        x = bg.swapaxes(0, axis)
        interior[x[0]] = False
        interior[x[-1]] = False
    return int(np.count_nonzero(interior))


def _weak_necks(mask, labels):
    """Count components with multiple substantial cores after one face erosion.

    This can flag a thin bridge or natural branching. Keep it diagnostic.
    Each surviving core belongs to exactly one original foreground component.
    """
    core = mask.copy()
    for axis in range(3):
        m, out = mask.swapaxes(0, axis), core.swapaxes(0, axis)
        out[1:] &= m[:-1]
        out[:-1] &= m[1:]
    regions, count = cc3d.connected_components(core, connectivity=6, return_N=True)
    parent = np.zeros(count + 1, dtype=labels.dtype)
    parent[regions] = labels
    sizes = np.bincount(regions.ravel())
    owners = parent[1:][sizes[1:] >= 8]
    return int(np.count_nonzero(np.bincount(owners) > 1))


def _objects(mask, volume):
    labels = cc3d.connected_components(mask, connectivity=6)
    stats = cc3d.statistics(labels, no_slice_conversion=True)
    sizes = stats["voxel_counts"][1:]
    boxes = stats["bounding_boxes"][1:]
    clipped = (boxes[:, ::2] == 0) | (boxes[:, 1::2] == np.array(mask.shape) - 1)
    tiny = sizes < 8
    return dict(
        components=len(sizes),
        clipped_components=int(np.count_nonzero(clipped.any(axis=1))),
        single_slice_components=int(np.count_nonzero(boxes[:, 0] == boxes[:, 1])),
        median_size=float(np.median(sizes)) if len(sizes) else 0.,
        largest_size=int(sizes.max(initial=0)),
        tiny_components=int(np.count_nonzero(tiny)),
        tiny_fraction=int(sizes[tiny].sum()) / volume if volume else 0.,
        cavities=_cavities(mask),
        weak_necks=_weak_necks(mask, labels),
    )


def measure(prep, mask):
    """Return scores and diagnostics for one candidate. Higher scores win.

    The 3D image score gets twice the weight of the structural prior. The
    latter rewards adjacent-plane overlap and discounts the fraction of
    foreground in components smaller than a 2×2×2 block. Smooth but oversized
    masks can benefit, so preserve the independent scores for comparison.
    """
    # cc3d requires a writable buffer even for a non-mutating label pass.
    # Uncompressed TIFFs may be read-only memory maps.
    m = np.require(mask, requirements=["C", "W"])
    if m.shape != prep.image.shape or m.dtype != bool:
        raise ValueError("Expected one aligned boolean ZYX mask")
    volume = int(np.count_nonzero(m))
    row = _faces(prep, m, volume)
    row.update(_objects(m, volume))
    for name, region in (("fg", m), ("bg", ~m)):
        values = prep.image[region]
        row[name + "_mean"] = float(values.mean(dtype=float)) if values.size else 0.
        row[name + "_std"] = float(values.std(dtype=float)) if values.size else 0.
    row["constant_mask"] = volume in (0, m.size)
    row["structure"] = 0. if row["constant_mask"] else row["continuity"] * (1 - row["tiny_fraction"])
    row["individual"] = (2*row["image3d"] + row["structure"]) / 3
    return row
