"""Console table, JSON summary and a one-page PDF check figure.

Positions are world coordinates in mm, RAS as in the NIfTI header.
"""
from __future__ import annotations

import json

import numpy as np
from scipy import ndimage

from .io import Template
from .pipeline import Result
from .pvr import RAYLEIGH_VPR, longest_row, neighbour_pairs
from .register import place


METHOD_NAMES = {"ncc": "intensity NCC", "surface": "surface matching"}
AMBIGUITY_NAMES = {"ncc": "runner-up/best", "surface": "best/runner-up cost"}


def slice_z_mm(r: Result, k) -> np.ndarray:
    """World z (RAS mm) of slice index ``k``."""
    return r.origin[2] + r.spacing[2] * np.asarray(k, dtype=float)


def format_table(r: Result) -> str:
    p = r.pose
    z_lo, z_hi = slice_z_mm(r, [r.z_range[0], r.z_range[1] - 1])
    lines = [
        f"=== {r.name} ===",
        f"  rod slices {r.z_range[0]}-{r.z_range[1] - 1} (z {z_lo:.2f} to {z_hi:.2f} mm, "
        f"{r.z_range[1] - r.z_range[0]} averaged), tilt ({r.tilt[0]:.4f}, {r.tilt[1]:.4f}) mm/slice",
        f"  phantom axis (x, y) = ({p.center[0]:.2f}, {p.center[1]:.2f}) mm RAS, rotation "
        f"{np.degrees(p.theta):.2f} deg{', mirrored' if p.mirror else ''}, scale {p.scale:.4f}",
        f"  registration: {METHOD_NAMES[r.method]}; template match NCC {p.ncc:.3f} "
        f"({AMBIGUITY_NAMES[r.method]} {p.ambiguity:.2f})",
    ]
    if r.oblique:
        lines.append("  note: oblique header; positions use the nearest RAS-aligned axes")
    lines += [
        "",
        f"  peak-to-valley ratio between neighbouring rods (resolved: PVR >= {1 / RAYLEIGH_VPR:.2f})",
        "  rod diameter (mm)   pairs   mean PVR     SD   mean VPR   resolved pairs",
    ]
    for s in r.pvr:
        lines.append(f"  {s.diameter:17.1f}   {s.n_pairs:5d}   {s.mean:8.2f}   {s.std:4.2f}"
                     f"   {s.mean_vpr:8.3f}   {s.resolved_pct:12.1f} %")
    if r.fit.sectors:
        lines += ["", "  FWHM of the rod images (includes the rod's own width)",
                  "  rod diameter (mm)   FWHM (mm)   +/- (mm)   rods   rel. RMS"]
        for s in r.fit.sectors:
            flag = "" if s.success else "   (fit did not converge)"
            lines.append(f"  {s.diameter:17.1f}   {s.fwhm:9.3f}   {s.fwhm_err:8.3f}   {s.n_rods:4d}"
                         f"   {s.rms:8.3f}{flag}")
    return "\n".join(lines)


def to_dict(r: Result) -> dict:
    p = r.pose
    return {
        "name": r.name,
        "coordinates": "world mm, RAS (NIfTI header convention)",
        "origin_mm": [float(v) for v in r.origin],
        "oblique_header": bool(r.oblique),
        "spacing_mm": list(r.spacing),
        "rod_slices": [int(r.z_range[0]), int(r.z_range[1])],
        "rod_slices_z_mm": [float(v) for v in slice_z_mm(r, [r.z_range[0], r.z_range[1] - 1])],
        "tilt_mm_per_slice": [float(v) for v in r.tilt],
        "registration_method": r.method,
        "pose": {"center_mm": [float(v) for v in p.center], "rotation_deg": float(np.degrees(p.theta)),
                 "mirrored": bool(p.mirror), "scale": float(p.scale), "ncc": float(p.ncc),
                 "ambiguity": float(p.ambiguity)},
        "rayleigh_vpr": RAYLEIGH_VPR,
        "pvr": [{"rod_diameter_mm": s.diameter, "n_pairs": s.n_pairs, "mean_pvr": s.mean,
                 "std_pvr": s.std, "mean_vpr": s.mean_vpr, "resolved_pct": s.resolved_pct,
                 "pvr_per_pair": [float(v) for v in s.pvr]}
                for s in r.pvr],
        "rod_image_fwhm": [{"rod_diameter_mm": s.diameter, "fwhm_mm": s.fwhm,
                            "fwhm_err_mm": s.fwhm_err, "n_rods": s.n_rods, "n_pixels": s.n_pixels,
                            "shift_mm": [float(v) for v in s.shift], "relative_rms": s.rms,
                            "converged": s.success}
                           for s in r.fit.sectors],
    }


def save_json(r: Result, path) -> None:
    with open(path, "w") as f:
        json.dump(to_dict(r), f, indent=2)


def row_profile(r: Result, template: Template, k: int, step: float = 0.05):
    """Profile along the longest row of rods of sector ``k`` (linear interpolation),
    from one diameter before the first rod to one diameter after the last.
    Returns (distance mm, values, rod positions along the line mm, end points)."""
    c = place(template.centers, r.pose)[template.sector == k]
    row = longest_row(c, template.pitches[k] * r.pose.scale, r.pose.center)
    d = template.diameters[k]
    start, end = c[row[0]], c[row[-1]]
    length = float(np.hypot(*(end - start)))
    u = (end - start) / length if length > 0 else np.array([1.0, 0.0])
    t = np.arange(-d, length + d + step / 2, step)
    x = start[0] + t * u[0]
    y = start[1] + t * u[1]
    coords = np.array([(x - r.slab.x0) / r.slab.dx, (y - r.slab.y0) / r.slab.dy])
    values = ndimage.map_coordinates(r.slab.data, coords, order=1, mode="nearest")
    rods_t = (c[row] - start) @ u
    return t, values, rods_t, (start - d * u, end + d * u)


def save_pdf(r: Result, template: Template, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    slab = r.slab
    colors = plt.get_cmap("tab10")
    fig = plt.figure(figsize=(13, 16))
    grid = fig.add_gridspec(4, 6, height_ratios=[1.0, 0.5, 0.5, 0.42])
    fig.suptitle(f"{r.name}    (world coordinates, RAS mm from the NIfTI header)")

    # rod slab, placed rods, neighbour pairs and the profile lines
    a = fig.add_subplot(grid[0, 0:3])
    lo, hi = np.percentile(slab.data, [1, 99.7])
    a.imshow(slab.data.T, origin="lower", extent=slab.extent(), cmap="gray", vmin=lo, vmax=hi)
    rods = place(template.centers, r.pose)
    for k in range(template.n_sectors):
        c = rods[template.sector == k]
        for i, j in neighbour_pairs(c, template.pitches[k] * r.pose.scale):
            a.plot(c[[i, j], 0], c[[i, j], 1], color=colors(k), lw=0.4, alpha=0.6)
        for x, y in c:
            a.add_patch(Circle((x, y), template.diameters[k] / 2, fill=False, lw=0.6, color=colors(k)))
    profiles = [row_profile(r, template, k) for k in range(template.n_sectors)]
    for k, (_, _, _, (p0, p1)) in enumerate(profiles):
        a.plot([p0[0], p1[0]], [p0[1], p1[1]], color="yellow", lw=1.0)
        a.text(p1[0], p1[1], f" {template.diameters[k]:.1f}", color="yellow", fontsize=7)
    a.set_title("rod slab, placed rods, neighbour pairs (colour) and profile lines (yellow)",
                fontsize=9)
    a.set_xlabel("x, R (mm)")
    a.set_ylabel("y, A (mm)")

    # peak-to-valley ratio
    a = fig.add_subplot(grid[0, 3:6])
    d = [s.diameter for s in r.pvr]
    a.errorbar(d, [s.mean for s in r.pvr], [s.std for s in r.pvr], fmt="o-", capsize=3,
               label="mean PVR (+/- SD over pairs)")
    a.axhline(1 / RAYLEIGH_VPR, color="k", ls="--", lw=1,
              label=f"Rayleigh criterion, PVR = {1 / RAYLEIGH_VPR:.2f}")
    a.set_ylim(bottom=0)
    a.set_xlabel("rod diameter (mm)")
    a.set_ylabel("peak-to-valley ratio")
    a.legend(fontsize=8, loc="upper left")
    a.set_title("peak-to-valley ratio per rod size", fontsize=9)

    # one profile per rod size
    for k, (t, values, rods_t, _) in enumerate(profiles):
        a = fig.add_subplot(grid[1 + k // 3, 2 * (k % 3):2 * (k % 3) + 2])
        a.plot(t, values, color=colors(k), lw=1.2)
        for rt in rods_t:
            a.axvline(rt, color="gray", ls=":", lw=0.8)
        a.set_title(f"{template.diameters[k]:.1f} mm rods: profile through {len(rods_t)} rods",
                    fontsize=9)
        a.set_xlabel("distance along the line (mm)", fontsize=8)
        a.tick_params(labelsize=7)
        if k % 3 == 0:
            a.set_ylabel("intensity", fontsize=8)

    # tables: rod slab and placement, then results
    p = r.pose
    z_lo, z_hi = slice_z_mm(r, [r.z_range[0], r.z_range[1] - 1])
    rows = [
        ["rod slices averaged", f"{r.z_range[0]}-{r.z_range[1] - 1} ({r.z_range[1] - r.z_range[0]} slices)"],
        ["z range", f"{z_lo:.2f} to {z_hi:.2f} mm"],
        ["tilt", f"({r.tilt[0]:.4f}, {r.tilt[1]:.4f}) mm/slice"],
        ["phantom axis (x, y)", f"({p.center[0]:.2f}, {p.center[1]:.2f}) mm"],
        ["rotation", f"{np.degrees(p.theta):.2f} deg{', mirrored' if p.mirror else ''}"],
        ["scale", f"{p.scale:.4f}"],
        ["registration", METHOD_NAMES[r.method]],
        ["template match NCC", f"{p.ncc:.3f} ({AMBIGUITY_NAMES[r.method]} {p.ambiguity:.2f})"],
    ]
    a = fig.add_subplot(grid[3, 0:3])
    a.axis("off")
    tab = a.table(cellText=rows, colLabels=["rod slab and placement", ""], loc="center",
                  cellLoc="left", colWidths=[0.42, 0.58])
    tab.auto_set_font_size(False)
    tab.set_fontsize(8)
    tab.scale(1, 1.3)

    fwhm = {}
    for s in r.fit.sectors:
        fwhm[s.diameter] = f"{s.fwhm:.2f} +/- {s.fwhm_err:.2f}"
    rows = [[f"{s.diameter:.1f}", f"{s.n_pairs}", f"{s.mean:.2f} +/- {s.std:.2f}",
             f"{s.mean_vpr:.3f}", f"{s.resolved_pct:.0f} %", fwhm.get(s.diameter, "")]
            for s in r.pvr]
    a = fig.add_subplot(grid[3, 3:6])
    a.axis("off")
    tab = a.table(cellText=rows, loc="center", cellLoc="center",
                  colLabels=["rod (mm)", "pairs", "PVR", "VPR", "resolved", "FWHM (mm)"],
                  colWidths=[0.12, 0.1, 0.22, 0.12, 0.14, 0.22])
    tab.auto_set_font_size(False)
    tab.set_fontsize(8)
    tab.scale(1, 1.3)

    a.set_title("results (FWHM: rod image, smallest rods only)", fontsize=9)

    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(path)
    plt.close(fig)
