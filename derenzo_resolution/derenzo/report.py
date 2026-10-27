"""Console table, JSON summary and a one-page PDF check figure."""
from __future__ import annotations

import json

import numpy as np

from .io import Template
from .pipeline import Result
from .register import place


def format_table(r: Result) -> str:
    p = r.pose
    lines = [
        f"=== {r.name} ===",
        f"  rod slices {r.z_range[0]}-{r.z_range[1] - 1} ({r.z_range[1] - r.z_range[0]} averaged), "
        f"tilt ({r.tilt[0]:.4f}, {r.tilt[1]:.4f}) mm/slice",
        f"  phantom axis ({p.center[0]:.2f}, {p.center[1]:.2f}) mm, rotation "
        f"{np.degrees(p.theta):.2f} deg{', mirrored' if p.mirror else ''}, scale {p.scale:.4f}",
        f"  template match NCC {p.ncc:.3f} (runner-up/best {p.ambiguity:.2f})",
        "",
        "  rod diameter (mm)   FWHM (mm)   +/- (mm)   rods   rel. RMS",
    ]
    for s in r.fit.sectors:
        flag = "" if s.success else "   (fit did not converge)"
        lines.append(f"  {s.diameter:17.1f}   {s.fwhm:9.3f}   {s.fwhm_err:8.3f}   {s.n_rods:4d}"
                     f"   {s.rms:8.3f}{flag}")
    lines += ["", f"  global FWHM (one width for all sizes): "
                  f"{r.fit.global_fwhm:.3f} +/- {r.fit.global_fwhm_err:.3f} mm"]
    return "\n".join(lines)


def to_dict(r: Result) -> dict:
    p = r.pose
    return {
        "name": r.name,
        "spacing_mm": list(r.spacing),
        "rod_slices": [int(r.z_range[0]), int(r.z_range[1])],
        "tilt_mm_per_slice": [float(v) for v in r.tilt],
        "pose": {"center_mm": [float(v) for v in p.center], "rotation_deg": float(np.degrees(p.theta)),
                 "mirrored": bool(p.mirror), "scale": float(p.scale), "ncc": float(p.ncc),
                 "ambiguity": float(p.ambiguity)},
        "sectors": [{"rod_diameter_mm": s.diameter, "fwhm_mm": s.fwhm, "fwhm_err_mm": s.fwhm_err,
                     "n_rods": s.n_rods, "n_pixels": s.n_pixels, "amplitude": s.amplitude,
                     "background": s.background, "shift_mm": [float(v) for v in s.shift],
                     "relative_rms": s.rms, "converged": s.success}
                    for s in r.fit.sectors],
        "global_fwhm_mm": r.fit.global_fwhm,
        "global_fwhm_err_mm": r.fit.global_fwhm_err,
    }


def save_json(r: Result, path) -> None:
    with open(path, "w") as f:
        json.dump(to_dict(r), f, indent=2)


def save_pdf(r: Result, template: Template, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    slab = r.slab
    fig, ax = plt.subplots(2, 2, figsize=(12, 11))
    fig.suptitle(r.name)

    a = ax[0, 0]
    lo, hi = np.percentile(slab.data, [1, 99.7])
    a.imshow(slab.data.T, origin="lower", extent=slab.extent(), cmap="gray", vmin=lo, vmax=hi)
    rods = place(template.centers, r.pose)
    colors = plt.get_cmap("tab10")
    for (x, y), k in zip(rods, template.sector):
        a.add_patch(Circle((x, y), template.diameters[k] / 2, fill=False, lw=0.6, color=colors(k)))
    a.set_title(f"rod slab (slices {r.z_range[0]}-{r.z_range[1] - 1}) and placed rods, "
                f"NCC {r.pose.ncc:.2f}", fontsize=9)
    a.set_xlabel("x (mm)")
    a.set_ylabel("y (mm)")

    a = ax[0, 1]
    resid = slab.data - r.fit.model
    lim = np.nanpercentile(np.abs(resid), 99)
    im = a.imshow(resid.T, origin="lower", extent=slab.extent(), cmap="RdBu_r", vmin=-lim, vmax=lim)
    fig.colorbar(im, ax=a, shrink=0.8)
    a.set_title("data - model (fitted pixels only); should look like noise", fontsize=9)
    a.set_xlabel("x (mm)")

    a = ax[1, 0]
    d = [s.diameter for s in r.fit.sectors]
    a.errorbar(d, [s.fwhm for s in r.fit.sectors], [s.fwhm_err for s in r.fit.sectors],
               fmt="o-", capsize=3, label="per rod size")
    a.axhline(r.fit.global_fwhm, color="k", ls="--", lw=1,
              label=f"global {r.fit.global_fwhm:.2f} mm")
    a.set_xlabel("rod diameter (mm)")
    a.set_ylabel("effective FWHM (mm)")
    a.legend(fontsize=8)
    a.set_title("fitted FWHM per rod size", fontsize=9)

    a = ax[1, 1]
    a.plot(r.scores, lw=1)
    a.axvspan(r.z_range[0], r.z_range[1] - 1, color="orange", alpha=0.3, label="averaged slices")
    a.set_xlabel("slice")
    a.set_ylabel("template NCC per slice")
    a.legend(fontsize=8)
    a.set_title("rod slab detection", fontsize=9)

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
