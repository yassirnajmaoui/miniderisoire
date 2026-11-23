"""Finding the phantom in a PET volume and reducing it to one 2D rod image.

PET volumes routinely contain voxels (edge slices, scatter tails,
reconstruction artefacts) that are orders of magnitude brighter than the
phantom.  Nothing here uses the image maximum: every slice is clipped at its
own high percentile, and the rod slices are found with a scale-free score,
the correlation between band-passed slices a few mm apart.  Rods run along z,
so their pattern repeats from slice to slice; noise and outliers do not.

Coordinates are world mm: pixel (i, j) is at ``origin + (i, j) * spacing``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage, stats


@dataclass
class Slab2D:
    """2D image (x, y) in mm; pixel (i, j) is at (x0 + i * dx, y0 + j * dy)."""
    data: np.ndarray
    dx: float
    dy: float
    x0: float
    y0: float

    def meshgrid(self) -> tuple[np.ndarray, np.ndarray]:
        x = self.x0 + self.dx * np.arange(self.data.shape[0])
        y = self.y0 + self.dy * np.arange(self.data.shape[1])
        return np.meshgrid(x, y, indexing="ij")

    def extent(self) -> list[float]:
        nx, ny = self.data.shape
        return [self.x0 - self.dx / 2, self.x0 + (nx - 0.5) * self.dx,
                self.y0 - self.dy / 2, self.y0 + (ny - 0.5) * self.dy]


def clip_slices(data: np.ndarray, percentile: float = 99.9) -> np.ndarray:
    """Clip every slice to [0, its own high percentile] (estimated on a subsample)."""
    sub = data[::2, ::2, :].reshape(-1, data.shape[2])
    hi = np.percentile(sub, percentile, axis=0)
    return np.clip(data, 0, hi[None, None, :]).astype(np.float32)


def bin_xy(data: np.ndarray, factor: int) -> np.ndarray:
    if factor <= 1:
        return data
    nx, ny = (data.shape[0] // factor) * factor, (data.shape[1] // factor) * factor
    d = data[:nx, :ny]
    return d.reshape(nx // factor, factor, ny // factor, factor, -1).mean(axis=(1, 3))


def slice_consistency(clipped: np.ndarray, spacing, gap_mm: float = 3.0) -> np.ndarray:
    """Correlation of each band-passed slice with the one ``gap_mm`` further along z
    (assigned to the slice half-way between).  High where rods are, ~0 for noise."""
    factor = max(1, int(round(1.0 / spacing[0])))
    b = bin_xy(clipped, factor)
    px = spacing[0] * factor
    bp = (ndimage.gaussian_filter(b, (0.75 / px, 0.75 / px, 0))
          - ndimage.gaussian_filter(b, (4.0 / px, 4.0 / px, 0)))
    bp = bp.reshape(-1, bp.shape[2])
    bp -= bp.mean(axis=0)
    norm = np.sqrt(np.sum(bp * bp, axis=0)) + 1e-30
    gap = max(1, int(round(gap_mm / spacing[2])))
    score = np.zeros(clipped.shape[2])
    corr = np.sum(bp[:, :-gap] * bp[:, gap:], axis=0) / (norm[:-gap] * norm[gap:])
    score[gap // 2:gap // 2 + len(corr)] = corr
    return score


def longest_run(scores: np.ndarray, rel_threshold: float = 0.5, trim: float = 0.1):
    """Longest run of slices whose (median-smoothed) score exceeds a fraction of the
    smoothed peak, shortened by ``trim`` of its length at each end.  Returns [z0, z1)."""
    sm = ndimage.median_filter(scores, size=5, mode="nearest")
    on = sm > rel_threshold * sm.max()
    labels, n = ndimage.label(on)
    if n == 0 or sm.max() <= 0:
        raise ValueError("no slices with rod structure found")
    sizes = ndimage.sum(on, labels, range(1, n + 1))
    z = np.flatnonzero(labels == 1 + int(np.argmax(sizes)))
    cut = int(trim * len(z))
    return int(z[0] + cut), int(z[-1] + 1 - cut)


def find_axis_xy(clipped: np.ndarray, spacing, z_range, origin=(0.0, 0.0),
                 blur_mm: float = 10.0) -> np.ndarray:
    """Rough phantom axis (x, y) in mm: peak of the blurred mean of the rod slices.
    It can be pulled ~15 mm towards the hottest sector; registration corrects that."""
    proj = clipped[:, :, z_range[0]:z_range[1]].mean(axis=2)
    sm = ndimage.gaussian_filter(proj, (blur_mm / spacing[0], blur_mm / spacing[1]))
    i, j = np.unravel_index(np.argmax(sm), sm.shape)
    return np.array([origin[0] + i * spacing[0], origin[1] + j * spacing[1]])


def crop_xy(data: np.ndarray, spacing, center_mm, half_width_mm: float, origin=(0.0, 0.0)):
    """Square xy crop around ``center_mm`` (zero padded); returns (crop, x0, y0)."""
    out = []
    for ax in (0, 1):
        c = int(round((center_mm[ax] - origin[ax]) / spacing[ax]))
        h = int(np.ceil(half_width_mm / spacing[ax]))
        out.append((c - h, c + h + 1))
    (i0, i1), (j0, j1) = out
    nx, ny = data.shape[:2]
    pad = ((max(0, -i0), max(0, i1 - nx)), (max(0, -j0), max(0, j1 - ny)))
    crop = data[max(0, i0):min(nx, i1), max(0, j0):min(ny, j1)]
    if any(p for pair in pad for p in pair):
        crop = np.pad(crop, pad + ((0, 0),) * (data.ndim - 2))
    return np.array(crop), origin[0] + i0 * spacing[0], origin[1] + j0 * spacing[1]


def slab_image(data: np.ndarray, clipped: np.ndarray, spacing, center_mm, z_range,
               half_width_mm: float, origin=(0.0, 0.0), correct_tilt: bool = True,
               trim: float = 0.1):
    """Average the slab into one 2D image with a trimmed mean along z: rods do not
    change along z, so the trimmed mean is unbiased for symmetric noise and rejects
    isolated outlier voxels without clipping intensities.  With ``correct_tilt`` each
    slice is first shifted so that the phantom centroid (measured on the ``clipped``
    volume) follows a straight line fitted along z; a tilted phantom would otherwise
    blur the average.  The shift is applied only when the drift over the slab exceeds
    half a pixel.  Returns (Slab2D, tilt mm per slice)."""
    z0, z1 = z_range
    crop, x0, y0 = crop_xy(data[:, :, z0:z1], spacing, center_mm, half_width_mm, origin)
    crop = crop.astype(np.float64)
    tilt = np.zeros(2)
    if correct_tilt and z1 - z0 >= 5:
        ref, _, _ = crop_xy(clipped[:, :, z0:z1], spacing, center_mm, half_width_mm, origin)
        X, Y = np.meshgrid(np.arange(crop.shape[0]), np.arange(crop.shape[1]), indexing="ij")
        cents = []
        for k in range(crop.shape[2]):
            s = ndimage.gaussian_filter(ref[:, :, k], 2.0)
            lo, hi = np.percentile(s, [50, 99])
            w = np.clip(s - lo, 0, hi - lo)
            cents.append([np.sum(w * X) / w.sum(), np.sum(w * Y) / w.sum()])
        cents = np.array(cents)
        z = np.arange(len(cents)) - (len(cents) - 1) / 2
        slope = np.array([np.polyfit(z, cents[:, 0], 1)[0], np.polyfit(z, cents[:, 1], 1)[0]])
        tilt = slope * np.array(spacing[:2])
        if np.max(np.abs(slope)) * (len(z) - 1) > 0.5:
            for k in range(crop.shape[2]):
                crop[:, :, k] = ndimage.shift(crop[:, :, k], -slope * z[k], order=3, mode="nearest")
    return Slab2D(stats.trim_mean(crop, trim, axis=2), spacing[0], spacing[1], x0, y0), tilt
