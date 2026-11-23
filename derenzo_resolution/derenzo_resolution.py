#!/usr/bin/env python3
"""Peak-to-valley ratio per rod size and FWHM of the smallest rods from a
mini-Derenzo PET phantom image.

    python3 derenzo_resolution.py image.nii.gz [--pdf report.pdf] [--json out.json]
    python3 derenzo_resolution.py --demo
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

from derenzo.fit import FWHM_SIZES
from derenzo.io import DEFAULT_TEMPLATE, NOMINAL_DIAMETERS, load_template, load_volume
from derenzo.pipeline import METHODS, RegistrationError, analyze_volume
from derenzo.register import Pose
from derenzo.report import format_table, save_json, save_pdf
from derenzo.synthetic import synthetic_volume


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="*", help="NIfTI volumes (.nii / .nii.gz)")
    ap.add_argument("--template", default=str(DEFAULT_TEMPLATE),
                    help="rod geometry JSON (default: the bundled mini-Derenzo)")
    ap.add_argument("--rod-diameters", type=float, nargs="+", default=list(NOMINAL_DIAMETERS),
                    help="rod diameters in mm, one per sector (default: nominal 1.2 ... 4.8)")
    ap.add_argument("--pdf", help="check figure; with several images, '{name}' is replaced")
    ap.add_argument("--json", help="numbers as JSON; with several images, '{name}' is replaced")
    ap.add_argument("--z-range", type=int, nargs=2, metavar=("Z0", "Z1"),
                    help="slices [Z0, Z1) to average instead of automatic detection")
    ap.add_argument("--center", type=float, nargs=2, metavar=("X", "Y"),
                    help="approximate phantom axis, world RAS mm (as in the NIfTI header)")
    ap.add_argument("--fwhm-sizes", type=float, nargs="*", default=list(FWHM_SIZES),
                    help="rod sizes (mm) whose image FWHM is measured (default 1.2 1.6)")
    ap.add_argument("--method", choices=METHODS, default="ncc",
                    help="registration: intensity NCC (default) or surface matching of the rod edges")
    ap.add_argument("--demo", action="store_true",
                    help="analyse a synthetic phantom (Gaussian blur, FWHM 1.5 mm)")
    args = ap.parse_args(argv)

    template = load_template(args.template, args.rod_diameters)
    if args.demo:
        pose = Pose(np.array([70.0, 58.0]), np.radians(37.0), True)
        volumes = [synthetic_volume(template, pose, fwhm=1.5, rng=0)]
        volumes[0].name = "demo (Gaussian blur, FWHM 1.5 mm)"
    elif args.images:
        volumes = None
    else:
        ap.error("give at least one image, or --demo")

    paths = [None] if args.demo else args.images
    failed = 0
    for k, path in enumerate(paths):
        vol = volumes[k] if args.demo else load_volume(path)
        try:
            result = analyze_volume(vol, template, args.z_range, args.center, args.fwhm_sizes,
                                    args.method)
        except RegistrationError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            failed += 1
            continue
        print(format_table(result))
        print()
        stem = vol.name.split(".")[0].replace(" ", "_")
        if args.pdf:
            save_pdf(result, template, args.pdf.replace("{name}", stem))
        if args.json:
            save_json(result, args.json.replace("{name}", stem))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
