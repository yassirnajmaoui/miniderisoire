"""Surface matching: an alternative to the intensity (NCC) registration.

The rod surfaces are matched instead of the intensities, following the
"head and hat" approach with a distance transform, refined by iterative
closest point (ICP); see Hajnal et al., Medical Image Registration, ch. 3.4.2.

* Head: the rod edges in the image (Marr-Hildreth): zero crossings of the
  Laplacian of Gaussian (sigma ``EDGE_SIGMA_MM``) whose log gradient magnitude
  is above an Otsu threshold.  The log puts the weak edges of the small rods and
  the strong edges of the large rods on a common scale; no intensity threshold
  is used, so neither is the maximum.
* Hat: points sampled every ``HAT_STEP_MM`` on the template rod circles.
* Cost: mean over the hat points of the squared distance to the nearest edge,
  read from the Euclidean distance transform of the edge map and truncated at
  ``MAX_DIST_MM`` to reject outliers (unresolved rods, missed edges):

      C(p) = mean_q min(D(T_p(q)), MAX_DIST_MM)^2

1. coarse: every 2 degrees, both mirror states, translation by FFT
   correlation of the rasterised hat with the truncated D^2 (as for NCC);
2. fine: ICP with a closed-form similarity fit (Umeyama) to the closest edge
   pixels, using only pairs closer than ``MAX_DIST_MM``.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from .io import Template
from .locate import Slab2D
from .register import SCALE_LIMITS, Pose, bandpass, ncc, place, render

EDGE_SIGMA_MM = 0.5
HAT_STEP_MM = 0.25
MAX_DIST_MM = 2.0
ICP_ITERATIONS = 100
ICP_TOLERANCE_MM = 1e-4


def otsu_threshold(values: np.ndarray, bins: int = 256) -> float:
    """Threshold maximising the between-class variance of ``values``."""
    hist, edges = np.histogram(values, bins=bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    w0 = np.cumsum(hist).astype(float)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers)
    mean0 = m0 / np.maximum(w0, 1)
    mean1 = (m0[-1] - m0) / np.maximum(w1, 1)
    between = w0 * w1 * (mean0 - mean1) ** 2
    return float(centers[np.argmax(between)])


def edge_map(slab: Slab2D) -> np.ndarray:
    """Rod edges: zero crossings of the Laplacian of Gaussian with a strong gradient."""
    sigma = (EDGE_SIGMA_MM / slab.dx, EDGE_SIGMA_MM / slab.dy)
    lap = ndimage.gaussian_laplace(slab.data, sigma)
    pos = lap > 0
    # mark the pixel of each sign-changing pair that is closer to the crossing
    zc = np.zeros(pos.shape, dtype=bool)
    change = pos[:-1, :] != pos[1:, :]
    first = np.abs(lap[:-1, :]) <= np.abs(lap[1:, :])
    zc[:-1, :] |= change & first
    zc[1:, :] |= change & ~first
    change = pos[:, :-1] != pos[:, 1:]
    first = np.abs(lap[:, :-1]) <= np.abs(lap[:, 1:])
    zc[:, :-1] |= change & first
    zc[:, 1:] |= change & ~first
    smooth = ndimage.gaussian_filter(slab.data, sigma)
    grad = np.hypot(ndimage.sobel(smooth, axis=0) / slab.dx, ndimage.sobel(smooth, axis=1) / slab.dy)
    log_grad = np.log(grad + 1e-30)
    return zc & (log_grad > otsu_threshold(log_grad[zc]))


def hat_points(template: Template) -> np.ndarray:
    """Points on the template rod circles (template coordinates, mm)."""
    out = []
    for (cx, cy), d in zip(template.centers, template.rod_diameters()):
        n = max(8, int(np.ceil(np.pi * d / HAT_STEP_MM)))
        a = 2 * np.pi * np.arange(n) / n
        out.append(np.column_stack([cx + 0.5 * d * np.cos(a), cy + 0.5 * d * np.sin(a)]))
    return np.vstack(out)


class Head:
    """Edge map of the slab, its truncated distance transform (for the cost) and a
    k-d tree of the edge pixels (for the exact closest points of ICP)."""

    def __init__(self, slab: Slab2D):
        self.slab = slab
        self.edges = edge_map(slab)
        dist = ndimage.distance_transform_edt(~self.edges, sampling=(slab.dx, slab.dy))
        self.dist = np.minimum(dist, MAX_DIST_MM)
        i, j = np.nonzero(self.edges)
        self.edge_points = np.column_stack([slab.x0 + slab.dx * i, slab.y0 + slab.dy * j])
        self.tree = cKDTree(self.edge_points)

    def pixel(self, pts: np.ndarray) -> np.ndarray:
        """Fractional pixel coordinates (2, n) of points in mm."""
        return np.array([(pts[:, 0] - self.slab.x0) / self.slab.dx,
                         (pts[:, 1] - self.slab.y0) / self.slab.dy])

    def cost(self, pts: np.ndarray) -> float:
        d = ndimage.map_coordinates(self.dist, self.pixel(pts), order=1, mode="constant",
                                    cval=MAX_DIST_MM)
        return float(np.mean(d * d))

    def closest(self, pts: np.ndarray):
        """Closest edge pixel (mm) of every point, and the distance to it."""
        d, k = self.tree.query(pts)
        return self.edge_points[k], d


def similarity_fit(src: np.ndarray, dst: np.ndarray):
    """Least-squares s, R, t with dst ~ s R src + t (Umeyama 1991, no reflection)."""
    ms, md = src.mean(axis=0), dst.mean(axis=0)
    a, b = src - ms, dst - md
    u, sv, vt = np.linalg.svd(b.T @ a / len(src))
    sign = np.diag([1.0, np.sign(np.linalg.det(u @ vt))])
    rot = u @ sign @ vt
    s = float(np.trace(np.diag(sv) @ sign) / np.mean(np.sum(a * a, axis=1)))
    return s, rot, md - s * rot @ ms


def coarse_surface(head: Head, template: Template, center_guess: np.ndarray,
                   max_shift_mm: float = 25.0, step_deg: float = 2.0):
    """Returns (best pose, cost table of shape (2, n_angles), angles)."""
    slab = head.slab
    f_cost = np.fft.rfft2(head.dist ** 2)
    hat = hat_points(template)
    nx, ny = slab.data.shape
    di = np.fft.fftfreq(nx, 1.0 / nx)
    dj = np.fft.fftfreq(ny, 1.0 / ny)
    allowed = ((np.abs(di)[:, None] <= max_shift_mm / slab.dx)
               & (np.abs(dj)[None, :] <= max_shift_mm / slab.dy))
    angles = np.radians(np.arange(0.0, 360.0, step_deg))
    costs = np.zeros((2, len(angles)))
    best = None
    for m, mirror in enumerate((False, True)):
        for k, theta in enumerate(angles):
            pose = Pose(center_guess, theta, mirror)
            ij = np.rint(head.pixel(place(hat, pose))).astype(int)
            inside = (ij[0] >= 0) & (ij[0] < nx) & (ij[1] >= 0) & (ij[1] < ny)
            raster = np.zeros((nx, ny))
            np.add.at(raster, (ij[0][inside], ij[1][inside]), 1.0)
            # c[s] = sum_x raster[x] cost[x + s]; points outside the crop count as MAX_DIST_MM
            corr = np.fft.irfft2(f_cost * np.conj(np.fft.rfft2(raster)), s=(nx, ny))
            corr = (corr + (~inside).sum() * MAX_DIST_MM ** 2) / len(hat)
            corr = np.where(allowed, corr, np.inf)
            i, j = np.unravel_index(np.argmin(corr), corr.shape)
            costs[m, k] = corr[i, j]
            if best is None or costs[m, k] < best[0]:
                shift = np.array([di[i] * slab.dx, dj[j] * slab.dy])
                best = (costs[m, k], Pose(center_guess + shift, theta, mirror))
    return best[1], costs, angles


def icp(head: Head, template: Template, pose: Pose) -> tuple[Pose, int]:
    """Trimmed ICP from ``pose``; returns the refined pose and the iterations used."""
    hat = hat_points(template)
    center, theta, scale = pose.center.copy(), pose.theta, pose.scale
    for it in range(1, ICP_ITERATIONS + 1):
        pts = place(hat, Pose(center, theta, pose.mirror, scale))
        q, d = head.closest(pts)
        keep = d < MAX_DIST_MM
        if keep.sum() < 10:
            break
        s, rot, t = similarity_fit(pts[keep], q[keep])
        s = float(np.clip(s * scale, *SCALE_LIMITS)) / scale
        new_center = s * rot @ center + t
        phi = float(np.arctan2(rot[1, 0], rot[0, 0]))
        # change of the pose, as a displacement at the template radius (~40 mm)
        step = np.hypot(*(new_center - center)) + (abs(s - 1) + abs(phi)) * 40.0
        center = new_center
        theta = float((theta + phi) % (2 * np.pi))
        scale = scale * s
        if step < ICP_TOLERANCE_MM:
            break
    return Pose(center, theta, pose.mirror, scale), it


def register_surface(slab: Slab2D, template: Template, center_guess: np.ndarray,
                     max_shift_mm: float = 25.0) -> Pose:
    """Surface-matching pose.  ``ncc`` is the band-passed NCC at that pose (the same
    acceptance test as the intensity method); ``ambiguity`` is best / runner-up cost."""
    head = Head(slab)
    coarse, costs, angles = coarse_surface(head, template, center_guess, max_shift_mm)
    pose, _ = icp(head, template, coarse)
    m = 1 if coarse.mirror else 0
    k = int(np.argmin(np.abs(angles - coarse.theta)))
    dang = np.abs((angles - angles[k] + np.pi) % (2 * np.pi) - np.pi)
    runner_up = min(costs[1 - m].min(), costs[m][dang > np.radians(20)].min())
    pose.ambiguity = float(costs[m, k] / runner_up)
    pose.ncc = ncc(bandpass(render(template, slab, pose), slab.dx, slab.dy),
                   bandpass(slab.data, slab.dx, slab.dy))
    return pose


def surface_distance(slab: Slab2D, template: Template, pose: Pose) -> dict:
    """RMS distance (mm) of the hat points to the nearest edge, over the points closer
    than MAX_DIST_MM, and the fraction of such points."""
    head = Head(slab)
    _, d = head.closest(place(hat_points(template), pose))
    keep = d < MAX_DIST_MM
    return {"rms_mm": float(np.sqrt(np.mean(d[keep] ** 2))) if keep.any() else float("nan"),
            "inlier_fraction": float(keep.mean())}
