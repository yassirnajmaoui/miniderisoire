"""Peak-to-valley ratios (PVR) between neighbouring rods.

Same profile and metric as PetSpatialResolvability (Toussaint & Loignon-Houle)
and Hallen et al., EJNMMI Phys 7, 12 (2020), so that results are directly
comparable.  For every pair of neighbouring rods a line profile is drawn from
``c_i - d/2 u`` to ``c_j + d/2 u``; it is split into the first rod [0, d], the
gap [d, p] and the second rod [p, p + d] (p = centre-to-centre distance), each
reduced to its central 30 %.  Then

    PVR = (mean(first rod) + mean(second rod)) / 2 / mean(gap)

and VPR = 1 / PVR.  A pair is resolved by the Rayleigh criterion when
VPR <= 0.735, i.e. PVR >= 1.36.  Profiles are sampled at 10 000 points with
nearest-neighbour lookup, as in the reference.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .io import Template
from .locate import Slab2D
from .register import Pose, place

RAYLEIGH_VPR = 0.735
ROI_FRACTION = 0.3
N_SAMPLES = 10000
PAIR_TOLERANCE = 0.1  # neighbours: centre distance within 10 % of the sector pitch


@dataclass
class SectorPVR:
    diameter: float
    pvr: np.ndarray  # one value per neighbouring pair

    @property
    def n_pairs(self) -> int:
        return int(len(self.pvr))

    @property
    def mean(self) -> float:
        return float(np.mean(self.pvr)) if len(self.pvr) else float("nan")

    @property
    def std(self) -> float:
        return float(np.std(self.pvr)) if len(self.pvr) else float("nan")

    @property
    def mean_vpr(self) -> float:
        return float(np.mean(1.0 / self.pvr)) if len(self.pvr) else float("nan")

    @property
    def resolved_pct(self) -> float:
        """Percentage of pairs resolved by the Rayleigh criterion."""
        if not len(self.pvr):
            return float("nan")
        return float(100.0 * np.mean(1.0 / self.pvr <= RAYLEIGH_VPR))


def neighbour_pairs(centers: np.ndarray, pitch: float) -> list:
    """Index pairs (i < j) whose distance is within PAIR_TOLERANCE of ``pitch``."""
    d = np.hypot(centers[:, None, 0] - centers[None, :, 0], centers[:, None, 1] - centers[None, :, 1])
    i, j = np.nonzero(np.triu(np.abs(d - pitch) <= PAIR_TOLERANCE * pitch, k=1))
    return list(zip(i.tolist(), j.tolist()))


def sample_nearest(slab: Slab2D, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    i = np.clip(np.rint((x - slab.x0) / slab.dx).astype(int), 0, slab.data.shape[0] - 1)
    j = np.clip(np.rint((y - slab.y0) / slab.dy).astype(int), 0, slab.data.shape[1] - 1)
    return slab.data[i, j]


def pair_pvr(slab: Slab2D, ci: np.ndarray, cj: np.ndarray, d: float) -> float:
    p = float(np.hypot(cj[0] - ci[0], cj[1] - ci[1]))
    u = (cj - ci) / p
    start = ci - 0.5 * d * u
    t = np.linspace(0.0, p + d, N_SAMPLES)  # distance along the profile
    vals = sample_nearest(slab, start[0] + t * u[0], start[1] + t * u[1])
    rod_cut = (1.0 - ROI_FRACTION) / 2 * d
    gap = p - d
    gap_cut = (1.0 - ROI_FRACTION) / 2 * gap
    first = vals[(t >= rod_cut) & (t <= d - rod_cut)]
    valley = vals[(t >= d + gap_cut) & (t <= p - gap_cut)]
    second = vals[(t >= p + rod_cut) & (t <= p + d - rod_cut)]
    with np.errstate(divide="ignore", invalid="ignore"):
        return float((0.5 * first.mean() + 0.5 * second.mean()) / valley.mean())


def compute_pvr(slab: Slab2D, template: Template, pose: Pose) -> list:
    """PVR of every neighbouring pair, per rod size (smallest first)."""
    rods = place(template.centers, pose)
    out = []
    for k in range(template.n_sectors):
        c = rods[template.sector == k]
        d = float(template.diameters[k])
        values = [pair_pvr(slab, c[i], c[j], d)
                  for i, j in neighbour_pairs(c, template.pitches[k] * pose.scale)]
        out.append(SectorPVR(d, np.array(values)))
    return out


def longest_row(centers: np.ndarray, pitch: float, axis: np.ndarray) -> np.ndarray:
    """Indices of the rods on the longest straight row of neighbours, ordered along it.
    Ties go to the row whose midpoint is closest to ``axis`` (away from the wall)."""
    best, best_key = None, None
    for i, j in neighbour_pairs(centers, pitch):
        u = (centers[j] - centers[i]) / np.hypot(*(centers[j] - centers[i]))
        rel = centers - centers[i]
        on = np.flatnonzero(np.abs(rel[:, 0] * u[1] - rel[:, 1] * u[0]) < 0.2 * pitch)
        row = on[np.argsort(rel[on] @ u)]
        mid = centers[row].mean(axis=0)
        key = (len(row), -np.hypot(*(mid - axis)))
        if best_key is None or key > best_key:
            best, best_key = row, key
    return best if best is not None else np.arange(min(1, len(centers)))
