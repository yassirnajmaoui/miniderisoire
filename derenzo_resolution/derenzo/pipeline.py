"""End to end: NIfTI volume -> rod slab -> template pose -> PVR per rod size and
FWHM of the smallest rods.

1. clip every slice at its own 99.9th percentile (no global maximum is ever used);
2. rough rod slab: slices whose band-passed pattern repeats 3 mm further along z;
3. rough axis from the blurred slab, template pose by NCC on the slab image;
4. final rod slab: slices that match the placed template; average the raw slices
   (trimmed mean along z, no clipping) and re-register; repeat until the slices
   no longer change;
   (``method="surface"`` registers by surface matching instead, see surface.py);
5. peak-to-valley ratio of every neighbouring rod pair, per rod size;
6. FWHM of the rod images for the smallest rods (1.2 and 1.6 mm by default).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .fit import FWHM_SIZES, FitResult, fit_rod_fwhm
from .io import Template, Volume, load_template, load_volume
from .locate import Slab2D, clip_slices, find_axis_xy, longest_run, slab_image, slice_consistency
from .pvr import compute_pvr
from .register import Pose, register, slice_ncc
from .surface import register_surface

METHODS = ("ncc", "surface")

# Correct placements on real scans score 0.8-0.9; placements on noise score ~0.3.
MIN_NCC = 0.5
MARGIN_MM = 30.0  # crop margin around the rods: the rough axis can be ~25 mm off
SLAB_ITERATIONS = 3


class RegistrationError(RuntimeError):
    pass


@dataclass
class Result:
    name: str
    spacing: tuple
    origin: tuple  # RAS mm of voxel (0, 0, 0); all positions below are in RAS mm
    oblique: bool
    axis_guess: np.ndarray  # mm, before registration
    z_range: tuple  # [z0, z1) slices averaged
    tilt: np.ndarray  # phantom axis drift, mm per slice (x, y)
    scores: np.ndarray  # template NCC per slice
    slab: Slab2D
    pose: Pose
    pvr: list  # SectorPVR per rod size, smallest first
    fit: FitResult  # rod-image FWHM of the smallest rods
    method: str = "ncc"  # registration method


def register_slab(slab: Slab2D, template: Template, center_guess: np.ndarray,
                  max_shift_mm: float, method: str) -> Pose:
    if method == "ncc":
        return register(slab, template, center_guess, max_shift_mm)
    if method == "surface":
        return register_surface(slab, template, center_guess, max_shift_mm)
    raise ValueError(f"unknown registration method {method!r}; use one of {METHODS}")


def analyze_volume(vol: Volume, template: Template, z_range=None, center_mm=None,
                   fwhm_sizes=FWHM_SIZES, method: str = "ncc") -> Result:
    clipped = clip_slices(vol.data)
    half_width = template.radius + MARGIN_MM
    origin = vol.origin[:2]
    rough_z = z_range if z_range is not None else longest_run(slice_consistency(clipped, vol.spacing))
    guess = (np.asarray(center_mm, dtype=float) if center_mm is not None
             else find_axis_xy(clipped, vol.spacing, rough_z, origin))
    slab, tilt = slab_image(clipped, clipped, vol.spacing, guess, rough_z, half_width, origin)
    pose = register_slab(slab, template, guess, 25.0, method)

    # final slab from the slices that match the placed template; repeated with the
    # refined pose until the slices no longer change (a wrong first pose picks a
    # wrong slab, and the refined pose then picks the right one)
    final_z = None
    for _ in range(SLAB_ITERATIONS):
        scores = slice_ncc(clipped, vol.spacing, template, pose, half_width, origin)
        new_z = z_range if z_range is not None else longest_run(scores)
        if new_z == final_z:
            break
        final_z = new_z
        slab, tilt = slab_image(vol.data, clipped, vol.spacing, pose.center, final_z, half_width,
                                origin)
        pose = register_slab(slab, template, pose.center, 5.0, method)
    else:
        raise RegistrationError(
            f"{vol.name}: the rod slices and the pose do not settle (slices "
            f"{final_z[0]}-{final_z[1] - 1}); the {method} registration is unreliable here.")
    if pose.ncc < MIN_NCC:
        raise RegistrationError(
            f"{vol.name}: template match is poor (NCC {pose.ncc:.2f} < {MIN_NCC}); slices "
            f"{final_z[0]}-{final_z[1] - 1}, axis guess ({guess[0]:.1f}, {guess[1]:.1f}) mm. "
            "Check the image or give --z-range / --center.")
    pvr = compute_pvr(slab, template, pose)
    fit = fit_rod_fwhm(slab, template, pose, tuple(fwhm_sizes))
    return Result(vol.name, vol.spacing, vol.origin, vol.oblique, guess, tuple(final_z), tilt,
                  scores, slab, pose, pvr, fit, method)


def analyze(path: str | Path, template: Template | None = None, z_range=None,
            center_mm=None, fwhm_sizes=FWHM_SIZES, method: str = "ncc") -> Result:
    if template is None:
        template = load_template()
    return analyze_volume(load_volume(path), template, z_range, center_mm, fwhm_sizes, method)
