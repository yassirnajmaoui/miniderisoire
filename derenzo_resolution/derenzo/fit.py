"""Effective FWHM per rod size by fitting blurred discs to each sector.

A uniform disc of radius R blurred by an isotropic Gaussian of width s, seen
at distance d from its centre, equals the probability that a 2D Gaussian
centred at distance d falls inside the disc:

    disc(d; R, s) = ncx2.cdf((R / s)^2, df=2, nc=(d / s)^2)

(the Marcum-Q expression).  Each sector is modelled as
``bg + A * sum_rods disc(|r - c_i - shift|; R, s)`` over the pixels closer to
its rods than to any other sector's rods.  Free parameters: s, A, bg and a
small sector shift; R is the nominal rod radius.  Pixel integration is
approximated by adding (dx^2 + dy^2) / 24 to s^2.

The result is an *effective* Gaussian FWHM.  Iterative reconstruction is
neither Gaussian nor shift-invariant; check the residual map before
interpreting it as the scanner PSF.  Uncertainties assume uncorrelated
pixel noise and are therefore optimistic for reconstructed images.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import ncx2

from .io import Template
from .locate import Slab2D
from .register import Pose, place

FWHM_PER_SIGMA = 2.0 * np.sqrt(2.0 * np.log(2.0))
SIGMA_LIMITS = (0.02, 5.0)  # mm
MAX_SHIFT = 1.0  # mm, per sector
N_LOCAL = 4  # per-sector parameters besides the width: amplitude, background, shift x, y
ROI_PITCH_FRACTION = 0.75
GUARD_MM = 2.5  # fitted pixels stay this far from other sectors' rods and excluded rings


@dataclass
class SectorData:
    index: int
    diameter: float
    rods: np.ndarray  # (n, 2) placed rod centres, mm
    flat: np.ndarray  # flat pixel indices into the slab
    x: np.ndarray
    y: np.ndarray
    values: np.ndarray
    pair_pix: np.ndarray  # (pixel, rod) pairs close enough to matter
    pair_rod: np.ndarray


@dataclass
class SectorFit:
    diameter: float
    n_rods: int
    n_pixels: int
    fwhm: float
    fwhm_err: float
    amplitude: float
    background: float
    shift: np.ndarray
    rms: float  # residual RMS relative to the amplitude
    success: bool


@dataclass
class FitResult:
    sectors: list  # SectorFit per rod size, smallest first
    global_fwhm: float
    global_fwhm_err: float
    model: np.ndarray  # model image on the slab grid, NaN outside the fitted pixels


def blurred_disc(d2: np.ndarray, radius: float, sigma2: float) -> np.ndarray:
    """Disc of unit height convolved with a Gaussian; ``d2`` is the squared distance."""
    return ncx2.cdf(radius * radius / sigma2, 2, d2 / sigma2)


def sector_data(slab: Slab2D, template: Template, pose: Pose) -> list:
    """Pixels and rods of each sector, smallest rods first."""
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
        own = np.flatnonzero(template.sector == k)
        pitch = template.pitches[k] * pose.scale
        others = np.delete(edge_dist, k, axis=0).min(axis=0)
        sel = ((centre_dist[k] <= ROI_PITCH_FRACTION * pitch) & (others > GUARD_MM)
               & (centre_dist[k] <= centre_dist.min(axis=0)) & ~excluded)
        flat = candidates[sel]
        px, py = x[flat], y[flat]
        reach = template.diameters[k] / 2 + 6 * SIGMA_LIMITS[1] / 2 + MAX_SHIFT
        d2 = (px[:, None] - rods[own, 0][None, :]) ** 2 + (py[:, None] - rods[own, 1][None, :]) ** 2
        pair_pix, pair_rod = np.nonzero(d2 <= reach * reach)
        out.append(SectorData(k, float(template.diameters[k]), rods[own], flat, px, py,
                              slab.data.ravel()[flat].astype(float), pair_pix, pair_rod))
    return out


def sector_model(sd: SectorData, sigma: float, local: np.ndarray, pixel_var: float) -> np.ndarray:
    """``local`` = (amplitude, background, shift x, shift y)."""
    amp, bg, dx, dy = local
    rods = sd.rods + [dx, dy]
    d2 = ((sd.x[sd.pair_pix] - rods[sd.pair_rod, 0]) ** 2
          + (sd.y[sd.pair_pix] - rods[sd.pair_rod, 1]) ** 2)
    total = np.bincount(sd.pair_pix, blurred_disc(d2, sd.diameter / 2, sigma * sigma + pixel_var),
                        minlength=sd.x.size)
    return bg + amp * total


def _residual_sector(p: np.ndarray, sd: SectorData, pixel_var: float) -> np.ndarray:
    return sector_model(sd, p[0], p[1:], pixel_var) - sd.values


def _residual_joint(p: np.ndarray, sds: list, pixel_var: float) -> np.ndarray:
    parts = []
    for k, sd in enumerate(sds):
        local = p[1 + N_LOCAL * k:1 + N_LOCAL * (k + 1)]
        parts.append(sector_model(sd, p[0], local, pixel_var) - sd.values)
    return np.concatenate(parts)


def _stderr(res) -> np.ndarray:
    n, m = res.jac.shape
    dof = max(n - m, 1)
    cov = np.linalg.pinv(res.jac.T @ res.jac) * (2 * res.cost / dof)
    return np.sqrt(np.clip(np.diag(cov), 0, None))


def _initial(sd: SectorData, sigma: float, pixel_var: float) -> np.ndarray:
    """Amplitude and background by linear least squares at the starting width."""
    shape = sector_model(sd, sigma, np.array([1.0, 0.0, 0.0, 0.0]), pixel_var)
    a = np.column_stack([shape, np.ones_like(shape)])
    (amp, bg), *_ = np.linalg.lstsq(a, sd.values, rcond=None)
    return np.array([sigma, amp, bg, 0.0, 0.0])


def fit_sectors(slab: Slab2D, template: Template, pose: Pose, sigma0: float = 0.7) -> FitResult:
    pixel_var = (slab.dx ** 2 + slab.dy ** 2) / 24
    sds = sector_data(slab, template, pose)
    lo = [SIGMA_LIMITS[0], -np.inf, -np.inf, -MAX_SHIFT, -MAX_SHIFT]
    hi = [SIGMA_LIMITS[1], np.inf, np.inf, MAX_SHIFT, MAX_SHIFT]
    model = np.full(slab.data.size, np.nan)
    fits, params = [], []
    for sd in sds:
        res = least_squares(_residual_sector, _initial(sd, sigma0, pixel_var), args=(sd, pixel_var),
                            bounds=(lo, hi), x_scale="jac")
        err = _stderr(res)
        sigma, amp, bg, dx, dy = res.x
        model[sd.flat] = sector_model(sd, sigma, res.x[1:], pixel_var)
        rms = float(np.sqrt(np.mean(res.fun ** 2)) / abs(amp)) if amp != 0 else float("nan")
        fits.append(SectorFit(sd.diameter, len(sd.rods), sd.x.size, FWHM_PER_SIGMA * sigma,
                              FWHM_PER_SIGMA * err[0], float(amp), float(bg), np.array([dx, dy]),
                              rms, bool(res.success)))
        params.append(res.x)

    # one shared width for all sectors, started from the median per-sector width
    p0 = [float(np.median([p[0] for p in params]))]
    lo_j, hi_j = [SIGMA_LIMITS[0]], [SIGMA_LIMITS[1]]
    for p in params:
        p0 += list(p[1:])
        lo_j += lo[1:]
        hi_j += hi[1:]
    p0 = np.clip(p0, np.array(lo_j) + 1e-9, np.array(hi_j) - 1e-9)
    res = least_squares(_residual_joint, p0, args=(sds, pixel_var), bounds=(lo_j, hi_j),
                        x_scale="jac")
    err = _stderr(res)
    return FitResult(fits, FWHM_PER_SIGMA * float(res.x[0]), FWHM_PER_SIGMA * float(err[0]),
                     model.reshape(slab.data.shape))
