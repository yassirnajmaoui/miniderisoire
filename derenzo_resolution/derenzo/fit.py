"""FWHM of the rod images for the smallest rods.

For a rod size, every rod of the sector is modelled as a 2D Gaussian with one
width shared by the sector, its own amplitude, a common background and a
small common shift:

    v(r) = bg + sum_i A_i exp(-|r - c_i - shift|^2 / (2 s^2))

The amplitudes and background enter linearly and are solved by least squares
for each trial (s, shift) (variable projection); s and the shift are fitted.
All rods are fitted together because neighbouring small rods overlap.

The result is the FWHM of the rod *image*, 2.355 s: it includes the rod's own
width (a 1.2 mm disc alone has a Gaussian-equivalent FWHM of about 0.7 mm) and
the pixel size.  It is only meaningful for rods that are small compared with
the resolution, hence the default sizes 1.2 and 1.6 mm.  The blur is assumed
isotropic; far from the scanner axis it is elongated radially and this value
is a mix of the radial and tangential widths.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .io import Template
from .locate import Slab2D
from .register import Pose, place

FWHM_PER_SIGMA = 2.0 * np.sqrt(2.0 * np.log(2.0))
FWHM_SIZES = (1.2, 1.6)  # mm, rod sizes whose image FWHM is measured
SIGMA_LIMITS = (0.1, 5.0)  # mm
SIGMA_START = 0.9  # mm
MAX_SHIFT = 1.0  # mm
ROI_PITCH_FRACTION = 0.75
GUARD_MM = 2.5  # fitted pixels stay this far from other sectors' rods and excluded rings


@dataclass
class SectorPixels:
    diameter: float
    rods: np.ndarray  # (n, 2) placed rod centres, mm
    flat: np.ndarray  # flat indices of the fitted pixels in the slab
    x: np.ndarray
    y: np.ndarray
    values: np.ndarray


@dataclass
class RodFWHM:
    diameter: float
    n_rods: int
    n_pixels: int
    fwhm: float
    fwhm_err: float
    shift: np.ndarray
    rms: float  # residual RMS relative to the median rod amplitude
    success: bool


@dataclass
class FitResult:
    sectors: list  # RodFWHM per fitted rod size, smallest first
    model: np.ndarray  # model image on the slab grid, NaN outside the fitted pixels


def sector_rois(slab: Slab2D, template: Template, pose: Pose) -> list:
    """Flat slab indices of the fitted pixels of each sector, smallest rods first."""
    rods = place(template.centers, pose)
    radii = template.rod_diameters() / 2
    X, Y = slab.meshgrid()
    x, y = X.ravel(), Y.ravel()
    r_axis = np.hypot(x - pose.center[0], y - pose.center[1])
    candidates = np.flatnonzero(r_axis <= pose.scale * template.radius + 1.0)
    # per sector: distance from each candidate pixel to the nearest rod centre and rod edge
    centre_dist = np.full((template.n_sectors, candidates.size), np.inf)
    edge_dist = np.full((template.n_sectors, candidates.size), np.inf)
    for k in range(template.n_sectors):
        own = template.sector == k
        d = np.sqrt((x[candidates, None] - rods[own, 0]) ** 2 + (y[candidates, None] - rods[own, 1]) ** 2)
        centre_dist[k] = d.min(axis=1)
        edge_dist[k] = (d - radii[own]).min(axis=1)
    # keep away from activity the sector model does not contain (wall, fill channel)
    excluded = np.zeros(candidates.size, dtype=bool)
    for r_in, r_out in template.exclude_annuli:
        r = r_axis[candidates]
        excluded |= (r >= r_in * pose.scale - GUARD_MM) & (r <= r_out * pose.scale + GUARD_MM)
    out = []
    for k in range(template.n_sectors):
        pitch = template.pitches[k] * pose.scale
        others = np.delete(edge_dist, k, axis=0).min(axis=0)
        sel = ((centre_dist[k] <= ROI_PITCH_FRACTION * pitch) & (others > GUARD_MM)
               & (centre_dist[k] <= centre_dist.min(axis=0)) & ~excluded)
        out.append(candidates[sel])
    return out


def design_matrix(sp: SectorPixels, sigma: float, dx: float, dy: float) -> np.ndarray:
    """Columns: one unit Gaussian per rod, then a constant."""
    d2 = (sp.x[:, None] - sp.rods[None, :, 0] - dx) ** 2 + (sp.y[:, None] - sp.rods[None, :, 1] - dy) ** 2
    g = np.exp(-d2 / (2 * sigma * sigma))
    return np.column_stack([g, np.ones(sp.x.size)])


def linear_part(sp: SectorPixels, p: np.ndarray):
    """Best amplitudes and background for (sigma, dx, dy); returns (model, coefficients)."""
    m = design_matrix(sp, p[0], p[1], p[2])
    coef, *_ = np.linalg.lstsq(m, sp.values, rcond=None)
    return m @ coef, coef


def _residual(p: np.ndarray, sp: SectorPixels) -> np.ndarray:
    model, _ = linear_part(sp, p)
    return model - sp.values


def _stderr(res) -> np.ndarray:
    n, m = res.jac.shape
    dof = max(n - m, 1)
    cov = np.linalg.pinv(res.jac.T @ res.jac) * (2 * res.cost / dof)
    return np.sqrt(np.clip(np.diag(cov), 0, None))


def fit_rod_fwhm(slab: Slab2D, template: Template, pose: Pose,
                 sizes: tuple[float, ...] = FWHM_SIZES) -> FitResult:
    rods = place(template.centers, pose)
    X, Y = slab.meshgrid()
    x, y = X.ravel(), Y.ravel()
    rois = sector_rois(slab, template, pose)
    model = np.full(slab.data.size, np.nan)
    fits = []
    for k in range(template.n_sectors):
        d = float(template.diameters[k])
        if not np.any(np.isclose(d, sizes, atol=0.05)):
            continue
        flat = rois[k]
        sp = SectorPixels(d, rods[template.sector == k], flat, x[flat], y[flat],
                          slab.data.ravel()[flat].astype(float))
        res = least_squares(_residual, np.array([SIGMA_START, 0.0, 0.0]), args=(sp,),
                            bounds=([SIGMA_LIMITS[0], -MAX_SHIFT, -MAX_SHIFT],
                                    [SIGMA_LIMITS[1], MAX_SHIFT, MAX_SHIFT]), x_scale="jac")
        fitted, coef = linear_part(sp, res.x)
        model[flat] = fitted
        amp = float(np.median(coef[:-1]))
        rms = float(np.sqrt(np.mean(res.fun ** 2)) / abs(amp)) if amp != 0 else float("nan")
        err = _stderr(res)
        fits.append(RodFWHM(d, len(sp.rods), flat.size, FWHM_PER_SIGMA * float(res.x[0]),
                            FWHM_PER_SIGMA * float(err[0]), res.x[1:].copy(), rms,
                            bool(res.success)))
    return FitResult(fits, model.reshape(slab.data.shape))
