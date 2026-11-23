"""Loading PET volumes (NIfTI, via SimpleITK) and the rod template (JSON).

Volumes are returned as float32 arrays indexed (x, y, z), reoriented so that
the indices increase towards Right, Anterior and Superior, together with the
voxel spacing and the world position of voxel (0, 0, 0).  World coordinates
follow the NIfTI header convention (RAS, mm): voxel (i, j, k) is at
origin + (i, j, k) * spacing.
"""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import SimpleITK as sitk

# Data Spectrum / Biodex mini-Derenzo, rods 1.2 ... 4.8 mm, pitch = 2 x diameter.
NOMINAL_DIAMETERS = (1.2, 1.6, 2.4, 3.2, 4.0, 4.8)
DEFAULT_TEMPLATE = Path(__file__).with_name("mini_derenzo.json")


@dataclass
class Volume:
    data: np.ndarray  # (x, y, z)
    spacing: tuple[float, float, float]  # mm
    name: str = ""
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)  # RAS mm of voxel (0, 0, 0)
    oblique: bool = False  # header axes not aligned with RAS; origin/spacing approximate


@dataclass
class Template:
    """Rod centres (mm) relative to the phantom axis, one sector per rod size."""
    centers: np.ndarray  # (n, 2)
    sector: np.ndarray  # (n,) sector index of each rod
    diameters: np.ndarray  # (n_sectors,) rod diameter, mm
    pitches: np.ndarray  # (n_sectors,) centre-to-centre spacing in the template, mm
    exclude_annuli: list = field(default_factory=list)  # [(r_in, r_out), ...] mm

    @property
    def n_sectors(self) -> int:
        return len(self.diameters)

    @property
    def radius(self) -> float:
        """Radius of the disc that contains every rod."""
        r = np.hypot(self.centers[:, 0], self.centers[:, 1])
        return float(np.max(r + self.diameters[self.sector] / 2))

    def rod_diameters(self) -> np.ndarray:
        return self.diameters[self.sector]


def load_volume(path: str | Path) -> Volume:
    """Read a NIfTI file.  ITK picks gzip handling from the file name, so a file with
    another name (``x_nii.gz``) is read through a correctly named symlink."""
    path = Path(path)
    if path.name.endswith((".nii", ".nii.gz")):
        img = _read_nifti(path)
    else:
        with open(path, "rb") as f:
            gzipped = f.read(2) == b"\x1f\x8b"
        with tempfile.TemporaryDirectory() as tmp:
            link = Path(tmp) / ("image.nii.gz" if gzipped else "image.nii")
            os.symlink(path.resolve(), link)
            img = _read_nifti(link)
    if img.GetDimension() == 4:
        size = list(img.GetSize())
        size[3] = 0
        img = sitk.Extract(img, size, [0, 0, 0, 0])
    if img.GetDimension() != 3:
        raise ValueError(f"{path}: expected a 3D image, got {img.GetDimension()}D")
    img = sitk.DICOMOrient(img, "RAS")
    data = sitk.GetArrayFromImage(img).astype(np.float32).transpose(2, 1, 0)
    data[~np.isfinite(data)] = 0.0
    sx, sy, sz = img.GetSpacing()
    # ITK works in LPS: RAS x and y are the negated ITK x and y
    ox, oy, oz = img.GetOrigin()
    oblique = not np.allclose(img.GetDirection(), (-1, 0, 0, 0, -1, 0, 0, 0, 1), atol=1e-4)
    return Volume(np.ascontiguousarray(data), (float(sx), float(sy), float(sz)), path.name,
                  (-float(ox), -float(oy), float(oz)), oblique)


def _read_nifti(path: Path) -> sitk.Image:
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(path))
    reader.SetImageIO("NiftiImageIO")
    return reader.Execute()


def load_template(path: str | Path = DEFAULT_TEMPLATE,
                  diameters: tuple[float, ...] | None = NOMINAL_DIAMETERS) -> Template:
    """Read a geometry JSON (``sectors`` with ``centers``, ``rod_diameter``, ``spacing``).

    ``diameters`` (any order) replace the stored ones, matched by size; pass None to
    keep the values in the file.
    """
    with open(path) as f:
        g = json.load(f)
    sectors = sorted(g["sectors"], key=_sector_size)
    if diameters is not None and len(diameters) != len(sectors):
        raise ValueError(f"{len(diameters)} diameters given for {len(sectors)} sectors")
    centers, sector, diam, pitch = [], [], [], []
    for k, s in enumerate(sectors):
        c = np.asarray(s["centers"], dtype=float)
        centers.append(c)
        sector.append(np.full(len(c), k))
        d = float(sorted(diameters)[k]) if diameters is not None else float(s["rod_diameter"])
        diam.append(d)
        pitch.append(float(s.get("spacing") or _median_nn_distance(c)))
    return Template(np.concatenate(centers), np.concatenate(sector), np.array(diam),
                    np.array(pitch), [tuple(a) for a in g.get("exclude_annuli", [])])


def _sector_size(s: dict) -> float:
    return float(s.get("rod_diameter") or s.get("spacing"))


def _median_nn_distance(c: np.ndarray) -> float:
    d = np.hypot(c[:, None, 0] - c[None, :, 0], c[:, None, 1] - c[None, :, 1])
    d[d == 0] = np.inf
    return float(np.median(d.min(axis=1)))
