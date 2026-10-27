"""Synthetic mini-Derenzo volumes with a known Gaussian blur, pose and artefacts.

The generator is independent of the analytic model in ``fit.py``: rods are
rasterised on a supersampled grid, blurred with ``gaussian_filter`` and block
averaged to the output pixels.  Optional artefacts mimic real PET volumes:
very hot edge slices and isolated hot voxels far brighter than the phantom.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .io import Template, Volume
from .register import Pose, place

FWHM_PER_SIGMA = 2.0 * np.sqrt(2.0 * np.log(2.0))


def rod_slice(template: Template, pose: Pose, fwhm: float, shape: tuple[int, int],
              spacing: float, hot: float = 1.0, wall: float = 0.4,
              supersample: int = 4) -> np.ndarray:
    """One blurred 2D slice; pixel (i, j) is centred at (i * spacing, j * spacing) mm."""
    nx, ny = shape
    f = spacing / supersample
    xf = -spacing / 2 + f * (np.arange(nx * supersample) + 0.5)
    yf = -spacing / 2 + f * (np.arange(ny * supersample) + 0.5)
    X, Y = np.meshgrid(xf, yf, indexing="ij")
    fine = np.zeros(X.shape)
    for r_in, r_out in template.exclude_annuli:
        if r_in > 10:  # the outer wall; the central channel is left cold
            r = np.hypot(X - pose.center[0], Y - pose.center[1]) / pose.scale
            fine[(r >= r_in + 0.5) & (r <= r_in + 1.5)] = wall
    for (cx, cy), d in zip(place(template.centers, pose), template.rod_diameters()):
        fine[(X - cx) ** 2 + (Y - cy) ** 2 <= (d / 2) ** 2] = hot
    if fwhm > 0:
        fine = ndimage.gaussian_filter(fine, fwhm / FWHM_PER_SIGMA / f, mode="constant", truncate=5)
    return fine.reshape(nx, supersample, ny, supersample).mean(axis=(1, 3))


def synthetic_volume(template: Template, pose: Pose, fwhm: float = 1.5,
                     shape: tuple[int, int, int] = (260, 260, 60), spacing: float = 0.5,
                     rod_slices: tuple[int, int] = (10, 40), noise: float = 0.03,
                     hot_edges: bool = True, n_outliers: int = 200, rng=None) -> Volume:
    """Rods in ``rod_slices`` [z0, z1), a warm uniform section above them, noise
    relative to the rod activity, and optional outliers 1000x hotter than the rods."""
    rng = np.random.default_rng(rng)
    nx, ny, nz = shape
    data = np.zeros(shape, dtype=np.float32)
    rods = rod_slice(template, pose, fwhm, (nx, ny), spacing)
    X, Y = np.meshgrid(spacing * np.arange(nx), spacing * np.arange(ny), indexing="ij")
    uniform = 0.5 * (np.hypot(X - pose.center[0], Y - pose.center[1]) < 35.0 * pose.scale)
    uniform = ndimage.gaussian_filter(uniform, fwhm / FWHM_PER_SIGMA / spacing)
    z0, z1 = rod_slices
    data[:, :, z0:z1] = rods[:, :, None]
    data[:, :, z1:min(nz, z1 + 10)] = uniform[:, :, None]
    data += noise * rng.standard_normal(shape).astype(np.float32)
    if hot_edges:
        data[:, :, :2] += 1000.0 * rng.random((nx, ny, 2)).astype(np.float32) ** 8
        data[:, :, -2:] += 1000.0 * rng.random((nx, ny, 2)).astype(np.float32) ** 8
    if n_outliers:
        idx = tuple(rng.integers(0, n, n_outliers) for n in shape)
        data[idx] = 1000.0
    return Volume(data, (spacing, spacing, spacing), "synthetic")
