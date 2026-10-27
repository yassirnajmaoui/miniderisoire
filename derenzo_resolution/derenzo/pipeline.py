"""End to end: NIfTI volume -> rod slab -> template pose -> FWHM per rod size.

1. clip every slice at its own 99.9th percentile (no global maximum is ever used);
2. rough rod slab: slices whose band-passed pattern repeats 3 mm further along z;
3. rough axis from the blurred slab, template pose by NCC on the slab image;
4. final rod slab: slices that match the placed template; average the raw slices
   (trimmed mean along z, no clipping) and re-register;
5. fit the blurred-rod model to each sector.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .fit import FitResult, fit_sectors
from .io import Template, Volume, load_template, load_volume
from .locate import Slab2D, clip_slices, find_axis_xy, longest_run, slab_image, slice_consistency
from .register import Pose, register, slice_ncc

# Correct placements on real scans score 0.8-0.9; placements on noise score ~0.3.
MIN_NCC = 0.5
MARGIN_MM = 30.0  # crop margin around the rods: the rough axis can be ~15 mm off


class RegistrationError(RuntimeError):
    pass


@dataclass
class Result:
    name: str
    spacing: tuple
    axis_guess: np.ndarray  # mm, before registration
    z_range: tuple  # [z0, z1) slices averaged
    tilt: np.ndarray  # phantom axis drift, mm per slice (x, y)
    scores: np.ndarray  # template NCC per slice
    slab: Slab2D
    pose: Pose
    fit: FitResult


def analyze_volume(vol: Volume, template: Template, z_range=None, center_mm=None) -> Result:
    clipped = clip_slices(vol.data)
    half_width = template.radius + MARGIN_MM
    rough_z = z_range if z_range is not None else longest_run(slice_consistency(clipped, vol.spacing))
    guess = (np.asarray(center_mm, dtype=float) if center_mm is not None
             else find_axis_xy(clipped, vol.spacing, rough_z))
    slab, tilt = slab_image(clipped, clipped, vol.spacing, guess, rough_z, half_width)
    pose = register(slab, template, guess)

    scores = slice_ncc(clipped, vol.spacing, template, pose, half_width)
    final_z = z_range if z_range is not None else longest_run(scores)
    slab, tilt = slab_image(vol.data, clipped, vol.spacing, pose.center, final_z, half_width)
    pose = register(slab, template, pose.center, max_shift_mm=5.0)
    if pose.ncc < MIN_NCC:
        raise RegistrationError(
            f"{vol.name}: template match is poor (NCC {pose.ncc:.2f} < {MIN_NCC}); slices "
            f"{final_z[0]}-{final_z[1] - 1}, axis guess ({guess[0]:.1f}, {guess[1]:.1f}) mm. "
            "Check the image or give --z-range / --center.")
    fit = fit_sectors(slab, template, pose)
    return Result(vol.name, vol.spacing, guess, tuple(final_z), tilt, scores, slab, pose, fit)


def analyze(path: str | Path, template: Template | None = None, z_range=None,
            center_mm=None) -> Result:
    if template is None:
        template = load_template()
    return analyze_volume(load_volume(path), template, z_range, center_mm)
