# Mini-Derisoire

Spatial resolution from a mini-Derenzo hot-rod PET phantom, with no manual placement. Give it
any 3D NIfTI volume containing the phantom. It finds the phantom and the rod slices, places
the known rod pattern, and reports:

* the **peak-to-valley ratio (PVR)** between every pair of neighbouring rods, per rod size;
* the **FWHM of the rod images** for the smallest rods (1.2 and 1.6 mm by default).

Pure Python (NumPy, SciPy, SimpleITK, Matplotlib).

## Use

```bash
pip install -r requirements.txt

python3 derenzo_resolution.py --demo                       # synthetic phantom, Gaussian blur 1.5 mm
python3 derenzo_resolution.py scan.nii.gz --pdf report.pdf --json report.json
python3 derenzo_resolution.py a.nii.gz b.nii.gz --pdf "{name}.pdf"
python3 derenzo_resolution.py --help
```

Example (`recon_image-1.nii.gz`, 800 x 800 x 161 voxels of 0.5 mm):

```
=== recon_image-1.nii.gz ===
  rod slices 25-82 (z -11.00 to 17.50 mm, 58 averaged), tilt (-0.0139, 0.0012) mm/slice
  phantom axis (x, y) = (1.01, 0.33) mm RAS, rotation 2.12 deg, scale 0.9948
  template match NCC 0.920 (runner-up/best 0.58)

  peak-to-valley ratio between neighbouring rods (resolved: PVR >= 1.36)
  rod diameter (mm)   pairs   mean PVR     SD   mean VPR   resolved pairs
                1.2     194       1.12   0.07      0.892            0.0 %
                1.6     104       2.05   0.16      0.491          100.0 %
                2.4      45       6.81   0.94      0.150          100.0 %
                3.2      18      11.08   1.21      0.091          100.0 %
                4.0       9      14.01   2.13      0.073          100.0 %
                4.8       9      14.65   2.73      0.071          100.0 %

  FWHM of the rod images (includes the rod's own width)
  rod diameter (mm)   FWHM (mm)   +/- (mm)   rods   rel. RMS
                1.2       2.121      0.008     76      0.052
                1.6       2.074      0.006     43      0.041
```

The PDF shows:
- the rod slab with the placed rods, the neighbour pairs and the profile lines;
- PVR (mean +/- SD over pairs) against rod size, with the Rayleigh criterion;
- one intensity profile per rod size, along the longest row of rods in that sector (the
  inner edge on ties), with the rod centres marked;
- tables of the rod slab and placement (slices averaged, z range, tilt, axis, rotation,
  match score) and of the results.

All positions (PDF axes, console, JSON, `--center`) are world mm in the NIfTI header's RAS
convention.

Options:
- `--template` (another rod geometry JSON);
- `--rod-diameters` (one per sector; default nominal 1.2, 1.6, 2.4, 3.2, 4.0, 4.8 mm);
- `--fwhm-sizes` (rod sizes for the FWHM; default 1.2 1.6);
- `--method surface` (register by surface matching instead of intensity NCC; see below);
- manual overrides `--z-range Z0 Z1` (slice indices, counted from the inferior end) and
  `--center X Y` for unusual scans.

## Measurements

**Peak-to-valley ratio**, the same profile and metric as
[PetSpatialResolvability](https://github.com/MaxTousss/PetSpatialResolvability) and Hallen
*et al.* (EJNMMI Phys 7:12, 2020), so values are directly comparable:
- For each pair of neighbouring rods (centre distance within 10 % of the sector pitch), a
  line profile runs from half a diameter before the first rod to half a diameter past the
  second.
- It is split into the first rod, the gap and the second rod, and each part is reduced to
  its central 30 %.
- PVR = mean of the two rod means / mean of the gap; VPR = 1 / PVR.
- A pair is resolved (Rayleigh) when VPR <= 0.735, i.e. PVR >= 1.36.
- Profiles are sampled at 10 000 points with nearest-neighbour lookup, as in the reference.

**Rod-image FWHM**, for the smallest rods:
- All rods of the sector are fitted together (neighbours overlap) as 2D Gaussians with one
  shared width, a free amplitude per rod, a common background and a small common shift.
- The amplitudes and background are solved linearly for each trial width.
- The value is the FWHM of the rod *image*, so it includes the rod's own width (a 1.2 mm disc
  alone is about 0.7 mm) and the pixel size. That is why it is reported only for rods small
  compared with the resolution.

## Method

PET volumes contain voxels far brighter than the phantom (edge slices, outliers). No step uses
the image maximum.

1. **Load** with SimpleITK, reoriented so that indices increase towards R, A and S.
2. **Clip** each slice at its own 99.9th percentile. This is used only for detection.
3. **Rough rod slab**: the correlation between band-passed slices 3 mm apart. Rods repeat
   along z; noise and outliers do not. The longest run of high correlation is kept.
4. **Rough axis**: the peak of the heavily blurred slab mean. It can be off by ~25 mm.
5. **Registration**: the band-passed slab and a rendering of the template are compared by
   normalized cross-correlation. The search covers every 2 degrees, both mirror states and
   FFT translation within +/-25 mm. It is then refined by Nelder-Mead over position, angle
   and scale.
6. **Final rod slab**: the slices whose NCC with the placed template is high. They are
   averaged with a z-trimmed mean of the raw data, which is unbiased for symmetric noise and
   rejects outliers without clipping. A linear tilt is corrected if present, and the
   template is registered again. This is repeated until the slices no longer change; if they
   do not settle, the scan is rejected.
7. **PVR** for every rod size, and **rod-image FWHM** for the smallest rods.

## Surface matching (`--method surface`)

An alternative registration that matches the rod surfaces instead of the intensities
("head and hat" with a distance transform, refined by ICP):
- head: rod edges, the zero crossings of the Laplacian of Gaussian (0.5 mm) whose log gradient
  is above an Otsu threshold;
- hat: points every 0.25 mm on the template rod circles;
- cost: mean squared distance from the hat points to the nearest edge (distance transform,
  truncated at 2 mm); the same global search as NCC (2 degree steps, both mirror states, FFT
  translation), then trimmed ICP with a closed-form similarity fit.

It is about twice as fast and agrees with NCC on the test scans (within 0.05 mm on scans 1-2,
0.4 mm on scan 3). When the small rods are unresolved (blur of about 2 mm or more) their edges
disappear, and it can prefer a pose rotated by 60 degrees (each sector on its neighbour); the
pipeline then rejects the scan rather than report a wrong pose. NCC is the default.

## Template

`derenzo/mini_derenzo.json` holds the rod centres (mm, relative to the phantom axis) measured
from a good scan. Its lattice pitch is ~2.5 % below nominal 2 x d. The registration fits a
scale (bounded to 0.93-1.07), so the template adapts to each scan.

## Caveats

* PVR of the smallest rods depends on sub-pixel rod placement: with 0.5 mm pixels the central
  30 % of a 1.2 mm rod is about one pixel. On the test scans, refining each sector's position
  separately changed PVR by at most 0.17, and by 0.02 or less in most sectors.
* Without a warm background the gap between large rods is near zero, so their PVR is large
  and noisy. VPR (0 to 1) is shown beside it.
* The rod-image FWHM assumes a round blur. Far from the scanner axis PET blur is elongated
  radially (depth-of-interaction parallax), and the value is then a mix of the radial and
  tangential widths. The PVR of pairs oriented differently also differs.
* Iterative reconstruction is not shift-invariant: resolution can differ between rod sizes
  and positions.

## Validation

* PVR on a profile with known rod and gap levels: exact.
* Rod-image FWHM on rods drawn as exact Gaussians: within 0.1 %.
* Synthetic volumes with noise, 1000x hot edge slices and outlier voxels, random pose and
  mirror: pose within 0.1 mm / 0.3 deg. PVR is within 10 % of the noiseless value for the
  1.2, 1.6 and 2.4 mm rods (the larger rods' gaps are near zero, so their PVR is unbounded).
* The three scans in `miniderisoire-tests/`: correct placement (NCC 0.80-0.92) by both
  methods, and PVR increasing with rod size.

## Tests

```bash
pytest -q test_derenzo_resolution.py                  # ~70 s, includes the real scans if present
pytest -q -m "not slow" test_derenzo_resolution.py    # synthetic only
```

## Layout

| File | Contents |
|---|---|
| `derenzo_resolution.py` | command line |
| `derenzo/io.py` | NIfTI loading (SimpleITK), rod template |
| `derenzo/locate.py` | per-slice clipping, rod slab, rough axis, slab image |
| `derenzo/register.py` | template rendering, NCC registration, per-slice template match |
| `derenzo/surface.py` | surface matching: edges, distance transform, ICP |
| `derenzo/pvr.py` | neighbour pairs, peak-to-valley ratios |
| `derenzo/fit.py` | rod-image FWHM of the smallest rods |
| `derenzo/pipeline.py` | end to end |
| `derenzo/report.py` | console table, JSON, PDF |
| `derenzo/synthetic.py` | synthetic volumes with known blur and artefacts |

## Notice

Note: This project is mostly a product of large language models.
