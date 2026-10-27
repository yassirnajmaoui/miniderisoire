# derenzo_resolution

Effective spatial resolution (FWHM per rod size) from a mini-Derenzo hot-rod PET phantom,
with no manual placement. Give it any 3D NIfTI volume containing the phantom; it finds the
phantom and the rod slices, places the known rod pattern, and fits a blurred-rod model to
each sector.

Pure Python (NumPy, SciPy, SimpleITK, Matplotlib).

## Use

```bash
pip install -r requirements.txt

python3 derenzo_resolution.py --demo                       # synthetic phantom, true FWHM 1.5 mm
python3 derenzo_resolution.py scan.nii.gz --pdf report.pdf --json report.json
python3 derenzo_resolution.py a.nii.gz b.nii.gz --pdf "{name}.pdf"
python3 derenzo_resolution.py --help
```

Example (`recon_image-1.nii.gz`, 800 x 800 x 161 voxels of 0.5 mm):

```
=== recon_image-1.nii.gz ===
  rod slices 25-82 (58 averaged), tilt (0.0135, -0.0016) mm/slice
  phantom axis (198.74, 199.42) mm, rotation 182.12 deg, scale 0.9948
  template match NCC 0.920 (runner-up/best 0.58)

  rod diameter (mm)   FWHM (mm)   +/- (mm)   rods   rel. RMS
                1.2       1.954      0.014     76      0.020
                1.6       1.803      0.009     43      0.023
                2.4       1.254      0.022     21      0.052
                3.2       1.408      0.022     10      0.051
                4.0       1.449      0.015      6      0.036
                4.8       1.412      0.017      6      0.044

  global FWHM (one width for all sizes): 1.549 +/- 0.007 mm
```

The PDF has four panels: the rod slab with the placed rods, the fit residual (it should look
like noise), FWHM against rod size, and the per-slice template match used to choose the slab.

Options: `--template` (another rod geometry JSON), `--rod-diameters` (one per sector;
default nominal 1.2, 1.6, 2.4, 3.2, 4.0, 4.8 mm), and manual overrides `--z-range Z0 Z1`
and `--center X Y` for unusual scans.

## Method

PET volumes contain voxels far brighter than the phantom (edge slices, outliers). No step
uses the image maximum.

1. **Load** with SimpleITK, reoriented to LPS (the mirror search makes handedness irrelevant).
2. **Clip** each slice at its own 99.9th percentile. This is used only for detection.
3. **Rough rod slab**: the correlation between band-passed slices 3 mm apart. Rods repeat
   along z; noise and outliers do not. The longest run of high correlation is kept.
4. **Rough axis**: the peak of the heavily blurred slab mean. It can be off by ~15 mm.
5. **Registration**: the band-passed slab and a rendering of the template are compared by
   normalized cross-correlation. The search covers every 2 degrees, both mirror states and
   FFT translation within +/-25 mm. It is then refined by Nelder-Mead over position, angle
   and scale.
6. **Final rod slab**: the slices whose NCC with the placed template is high. They are
   averaged with a z-trimmed mean of the raw data, which is unbiased for symmetric noise and
   rejects outliers without clipping. A linear tilt is corrected if present, and the
   template is registered again.
7. **Fit**, per sector: `bg + A * sum_i disc(|r - c_i - shift|; R, sigma)`, where
   `disc = ncx2.cdf((R/sigma)^2, 2, (d/sigma)^2)` is a uniform disc convolved with a
   Gaussian. R is the nominal radius; sigma, A, bg and the shift are free. Fitted pixels
   stay 2.5 mm away from other sectors' rods, the wall and the fill channel. A joint fit
   with one shared sigma gives the global value.

## Template

`derenzo/mini_derenzo.json` holds the rod centres (mm, relative to the phantom axis) measured
from a good scan. Its lattice pitch is ~2.5 % below nominal 2 x d. The registration fits a
scale (bounded to 0.93-1.07), so the template adapts to each scan.

## Caveats

* The fitted FWHM is an **effective Gaussian width**. Iterative reconstruction is neither
  Gaussian nor shift-invariant, so the per-size values differ. Check the residual map:
  structured residuals (e.g. elongated rods) mean the isotropic Gaussian is a poor
  description.
* The FWHM depends on the assumed rod diameter, especially for the large rods.
* Uncertainties assume uncorrelated pixel noise and are optimistic for reconstructed images.

## Validation

* Disc model against a numerical convolution: < 1 % of the rod height.
* Noiseless synthetic slices, FWHM 1.0-3.5 mm: within 0.5 % for all sizes except the
  1.2 mm rods at FWHM >= 2.5 mm (within 2.5 %).
* Synthetic volumes with noise, 1000x hot edge slices and outlier voxels, random pose and
  mirror: pose within 0.1 mm / 0.3 deg, FWHM within 4 % per size and 2 % globally.
* The three scans in `miniderisoire-tests/`: correct placement (NCC 0.80-0.92).

## Tests

```bash
pytest -q test_derenzo_resolution.py                  # ~2 min, includes the real scans if present
pytest -q -m "not slow" test_derenzo_resolution.py    # synthetic only, ~40 s
```

## Layout

| File | Contents |
|---|---|
| `derenzo_resolution.py` | command line |
| `derenzo/io.py` | NIfTI loading (SimpleITK), rod template |
| `derenzo/locate.py` | per-slice clipping, rod slab, rough axis, slab image |
| `derenzo/register.py` | template rendering, NCC registration, per-slice template match |
| `derenzo/fit.py` | blurred-disc model, FWHM per rod size and global |
| `derenzo/pipeline.py` | end to end |
| `derenzo/report.py` | console table, JSON, PDF |
| `derenzo/synthetic.py` | synthetic volumes with known FWHM and artefacts |
