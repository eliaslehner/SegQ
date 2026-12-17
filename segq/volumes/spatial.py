"""Surface agreement and review queues in native voxel coordinates."""
import numpy as np


def edge(mask):
    """Foreground voxels with a face-adjacent background inside the field."""
    out = np.zeros_like(mask)
    for axis in range(3):
        v, w = mask.swapaxes(0, axis), out.swapaxes(0, axis)
        diff = v[1:] != v[:-1]
        w[1:] |= diff
        w[:-1] |= diff
    out &= mask
    return out


def _extend(a, axis):
    b = a.copy()
    src, dst = a.swapaxes(0, axis), b.swapaxes(0, axis)
    dst[1:] |= src[:-1]
    dst[:-1] |= src[1:]
    return b


def near(boundary):
    """Euclidean <=1.5 voxels, i.e. center, faces and edge neighbors."""
    x = _extend(boundary, 2)
    xy = _extend(x, 1)
    x |= _extend(boundary, 1)
    xy[1:] |= x[:-1]
    xy[:-1] |= x[1:]
    return xy


def blocks(volume):
    """Sum over disjoint 16 by 64 by 64 blocks. Preserve the final short slab."""
    z, y, x = volume.shape
    if y % 64 or x % 64:
        raise ValueError("Expected XY dimensions divisible by 64")
    per_plane = volume.reshape(z, y//64, 64, x//64, 64).sum(axis=(2, 4))
    return np.add.reduceat(per_plane, np.arange(0, z, 16), axis=0)


def sizes(shape):
    z, y, x = shape
    depths = np.minimum(z - np.arange(0, z, 16), 16)
    return np.broadcast_to(depths[:, None, None] * 64**2, (len(depths), y//64, x//64))


def pack_surface(mask):
    # Two-plane halo covers both operations. Pack before the next mask.
    inner, band, tiles = [], [], []
    for z in range(0, len(mask), 16):
        lo = max(z - 2, 0)
        region = slice(z-lo, z-lo+16)
        e = edge(mask[lo:z+18])
        inner.append(np.packbits(e[region]))
        band.append(np.packbits(near(e)[region]))
        tiles.append(blocks(e[region]))
    return np.concatenate(inner), np.concatenate(band), np.concatenate(tiles)


def hits(a, b):
    return int(np.bitwise_count(a & b).sum())


def surface_dice(a, b):
    count = int(a[2].sum()) + int(b[2].sum())
    return (hits(a[0], b[1]) + hits(b[0], a[1])) / count if count else 1.


def frequencies(code, k):
    freq = np.zeros(2**k, dtype=np.int64)
    for z in range(0, len(code), 8):
        freq += np.bincount(code[z:z+8].ravel(), minlength=len(freq))
    return freq


def review(path, code, k, surfaces):
    """Store both voxel maps losslessly as one count volume plus lookup tables."""
    votes = np.bitwise_count(code)
    p = np.arange(k+1, dtype=float) / k
    d = np.minimum(np.arange(k+1), k-np.arange(k+1)) / k
    h = np.zeros(k+1)
    t = d[1:-1]
    h[1:-1] = -t*np.log2(t) - (1-t)*np.log2(1-t)
    volume = sizes(code.shape)
    queues = {}
    for key, lut in (("disagreement", d), ("entropy", h)):
        sums = [blocks(lut[votes[z:z+16]]) for z in range(0, len(code), 16)]
        queues[key] = (np.concatenate(sums) / volume).round(12)
    edges = np.stack([s[2] for s in surfaces]) / volume
    np.savez_compressed(path, votes=votes, disagreement=d, entropy=h, foreground_fraction=p,
                        boundary_density=edges, **{"block_"+k: v for k, v in queues.items()})
    return queues


def allocation(priority, volume, budget=.10):
    """Expected inspected fraction in each block. Share a tie by voxel volume."""
    _, inverse = np.unique(-priority.ravel(), return_inverse=True)
    weights = np.bincount(inverse, weights=volume.ravel())
    remaining = budget * volume.sum() - (np.cumsum(weights) - weights)
    return np.clip(remaining / weights, 0, 1)[inverse].reshape(volume.shape)
