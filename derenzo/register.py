"""Placing the rod template on the 2D slab image.

The pose is (centre x, y; rotation theta; mirror; isotropic scale).  Both the
image and a rendering of the template are band-passed, which removes the warm
background, the absolute intensity scale and slow non-uniformities, and the
pose maximising their normalized cross-correlation (NCC) is kept:

1. coarse: every 2 degrees, both mirror states, translation by FFT cross-correlation;
2. fine: Nelder-Mead on (x, y, theta, scale) from the best coarse pose.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.optimize import minimize

from .io import Template
from .locate import Slab2D

SCALE_LIMITS = (0.93, 1.07)


@dataclass
class Pose:
    center: np.ndarray  # mm, (x, y)
    theta: float  # rad
    mirror: bool
    scale: float = 1.0
    ncc: float = float("nan")
    ambiguity: float = float("nan")  # best other-mirror or other-angle score / best score


def place(centers: np.ndarray, pose: Pose) -> np.ndarray:
    """Template coordinates -> image coordinates (mm)."""
    p = np.array(centers, dtype=float)
    if pose.mirror:
        p[:, 1] = -p[:, 1]
    c, s = np.cos(pose.theta), np.sin(pose.theta)
    rot = np.array([[c, -s], [s, c]])
    return pose.center + pose.scale * p @ rot.T


def render(template: Template, slab: Slab2D, pose: Pose, edge_mm: float = 0.25) -> np.ndarray:
    """Rods as soft-edged unit discs on the slab grid."""
    out = np.zeros(slab.data.shape)
    pts = place(template.centers, pose)
    radii = template.rod_diameters() / 2
    nx, ny = out.shape
    for (cx, cy), r in zip(pts, radii):
        reach = r + 6 * edge_mm
        i0 = max(0, int(np.floor((cx - reach - slab.x0) / slab.dx)))
        i1 = min(nx, int(np.ceil((cx + reach - slab.x0) / slab.dx)) + 1)
        j0 = max(0, int(np.floor((cy - reach - slab.y0) / slab.dy)))
        j1 = min(ny, int(np.ceil((cy + reach - slab.y0) / slab.dy)) + 1)
        if i0 >= i1 or j0 >= j1:
            continue
        x = slab.x0 + slab.dx * np.arange(i0, i1) - cx
        y = slab.y0 + slab.dy * np.arange(j0, j1) - cy
        d = np.sqrt(x[:, None] ** 2 + y[None, :] ** 2)
        out[i0:i1, j0:j1] += 1.0 / (1.0 + np.exp(np.clip((d - r) / edge_mm, -50, 50)))
    return out


def bandpass(a: np.ndarray, dx: float, dy: float, fine_mm: float = 0.5,
             coarse_mm: float = 4.0) -> np.ndarray:
    return (ndimage.gaussian_filter(a, (fine_mm / dx, fine_mm / dy))
            - ndimage.gaussian_filter(a, (coarse_mm / dx, coarse_mm / dy)))


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    den = np.sqrt(np.sum(a * a) * np.sum(b * b))
    return float(np.sum(a * b) / den) if den > 0 else 0.0


def _best_shift(f_img: np.ndarray, tmpl_bp: np.ndarray, max_shift_px: np.ndarray):
    """Circular cross-correlation peak within +/- max_shift_px; returns (score, di, dj)."""
    t = tmpl_bp - tmpl_bp.mean()
    corr = np.fft.irfft2(f_img * np.conj(np.fft.rfft2(t)), s=t.shape)
    corr /= np.sqrt(np.sum(t * t)) + 1e-30
    nx, ny = corr.shape
    di = np.fft.fftfreq(nx, 1.0 / nx)
    dj = np.fft.fftfreq(ny, 1.0 / ny)
    allowed = (np.abs(di)[:, None] <= max_shift_px[0]) & (np.abs(dj)[None, :] <= max_shift_px[1])
    corr = np.where(allowed, corr, -np.inf)
    i, j = np.unravel_index(np.argmax(corr), corr.shape)
    return float(corr[i, j]), float(di[i]), float(dj[j])


def coarse_register(slab: Slab2D, template: Template, center_guess: np.ndarray,
                    max_shift_mm: float = 25.0, step_deg: float = 2.0):
    """Returns (best pose, score table of shape (2, n_angles), angles)."""
    img_bp = bandpass(slab.data, slab.dx, slab.dy)
    f_img = np.fft.rfft2(img_bp - img_bp.mean())
    norm_img = np.sqrt(np.sum((img_bp - img_bp.mean()) ** 2))
    max_shift_px = np.array([max_shift_mm / slab.dx, max_shift_mm / slab.dy])
    angles = np.radians(np.arange(0.0, 360.0, step_deg))
    scores = np.zeros((2, len(angles)))
    best = None
    for m, mirror in enumerate((False, True)):
        for k, theta in enumerate(angles):
            pose = Pose(center_guess, theta, mirror)
            t = bandpass(render(template, slab, pose), slab.dx, slab.dy)
            score, di, dj = _best_shift(f_img, t, max_shift_px)
            scores[m, k] = score / norm_img
            if best is None or scores[m, k] > best[0]:
                shift = np.array([di * slab.dx, dj * slab.dy])
                best = (scores[m, k], Pose(center_guess + shift, theta, mirror))
    return best[1], scores, angles


def _neg_ncc(p: np.ndarray, template: Template, slab: Slab2D, mirror: bool,
             img_bp: np.ndarray) -> float:
    if not SCALE_LIMITS[0] <= p[3] <= SCALE_LIMITS[1]:
        return 1.0
    pose = Pose(p[:2], p[2], mirror, p[3])
    return -ncc(bandpass(render(template, slab, pose), slab.dx, slab.dy), img_bp)


def register(slab: Slab2D, template: Template, center_guess: np.ndarray,
             max_shift_mm: float = 25.0) -> Pose:
    coarse, scores, angles = coarse_register(slab, template, center_guess, max_shift_mm)
    img_bp = bandpass(slab.data, slab.dx, slab.dy)
    x0 = np.array([coarse.center[0], coarse.center[1], coarse.theta, 1.0])
    simplex = np.array([x0, x0 + [0.5, 0, 0, 0], x0 + [0, 0.5, 0, 0],
                        x0 + [0, 0, np.radians(1.0), 0], x0 + [0, 0, 0, 0.01]])
    res = minimize(_neg_ncc, x0, args=(template, slab, coarse.mirror, img_bp),
                   method="Nelder-Mead",
                   options={"initial_simplex": simplex, "xatol": 1e-3, "fatol": 1e-5,
                            "maxiter": 600})
    m = 1 if coarse.mirror else 0
    k = int(np.argmin(np.abs(angles - coarse.theta)))
    dang = np.abs((angles - angles[k] + np.pi) % (2 * np.pi) - np.pi)
    runner_up = max(scores[1 - m].max(), scores[m][dang > np.radians(20)].max())
    return Pose(res.x[:2].copy(), float(res.x[2] % (2 * np.pi)), coarse.mirror, float(res.x[3]),
                ncc=-float(res.fun), ambiguity=float(runner_up / scores[m, k]))


def slice_ncc(clipped: np.ndarray, spacing, template: Template, pose: Pose,
              half_width_mm: float, origin=(0.0, 0.0)) -> np.ndarray:
    """NCC of every slice of the volume with the placed template (band-passed)."""
    from .locate import crop_xy
    crop, x0, y0 = crop_xy(clipped, spacing, pose.center, half_width_mm, origin)
    grid = Slab2D(crop[:, :, 0], spacing[0], spacing[1], x0, y0)
    t = bandpass(render(template, grid, pose), spacing[0], spacing[1]).ravel()
    t -= t.mean()
    bp = (ndimage.gaussian_filter(crop, (0.5 / spacing[0], 0.5 / spacing[1], 0))
          - ndimage.gaussian_filter(crop, (4.0 / spacing[0], 4.0 / spacing[1], 0)))
    bp = bp.reshape(-1, crop.shape[2])
    bp -= bp.mean(axis=0)
    den = np.sqrt(np.sum(bp * bp, axis=0) * np.sum(t * t)) + 1e-30
    return (t @ bp) / den
