"""Tests: pytest -q test_derenzo_resolution.py   (add -m "not slow" to skip the real scans)"""
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk
from scipy import ndimage

from derenzo.fit import FWHM_PER_SIGMA, blurred_disc
from derenzo.io import NOMINAL_DIAMETERS, load_template, load_volume
from derenzo.locate import clip_slices, longest_run, slice_consistency
from derenzo.pipeline import RegistrationError, analyze, analyze_volume
from derenzo.register import Pose
from derenzo.synthetic import synthetic_volume

TEMPLATE = load_template()
REAL_SCANS = Path(__file__).resolve().parents[2] / "miniderisoire-tests"


def test_template_has_nominal_diameters():
    assert np.allclose(TEMPLATE.diameters, sorted(NOMINAL_DIAMETERS))
    assert np.bincount(TEMPLATE.sector).tolist() == [76, 43, 21, 10, 6, 6]


def test_blurred_disc_matches_numerical_convolution():
    radius, sigma, f = 1.2, 0.6, 0.01
    x = np.arange(-6, 6, f) + f / 2
    X, Y = np.meshgrid(x, x, indexing="ij")
    disc = (X ** 2 + Y ** 2 <= radius ** 2).astype(float)
    num = ndimage.gaussian_filter(disc, sigma / f, truncate=6)
    j = len(x) // 2
    d = x[j:]
    ana = blurred_disc(d ** 2, radius, sigma ** 2)
    assert np.max(np.abs(num[j:, j] - ana)) < 0.01


def test_load_volume_forces_nifti_and_keeps_spacing(tmp_path):
    a = np.zeros((7, 5, 3), dtype=np.float32)  # (z, y, x) for SimpleITK
    a[6, 4, 2] = 1.0
    img = sitk.GetImageFromArray(a)
    img.SetSpacing((0.4, 0.5, 2.0))
    path = tmp_path / "scan_nii.gz"  # mangled extension
    sitk.WriteImage(img, str(tmp_path / "scan.nii.gz"))
    (tmp_path / "scan.nii.gz").rename(path)
    vol = load_volume(path)
    assert vol.data.shape == (3, 5, 7)
    assert vol.spacing == pytest.approx((0.4, 0.5, 2.0))
    assert vol.data.sum() == 1.0


def test_rod_slab_found_despite_hot_edges_and_outliers():
    pose = Pose(np.array([60.0, 75.0]), 0.3, False)
    vol = synthetic_volume(TEMPLATE, pose, fwhm=1.5, rod_slices=(10, 40), rng=1)
    assert vol.data.max() > 500 * np.percentile(vol.data[:, :, 10:40], 99)
    z0, z1 = longest_run(slice_consistency(clip_slices(vol.data), vol.spacing))
    assert 10 <= z0 < z1 <= 40 and z1 - z0 >= 15


@pytest.mark.parametrize("fwhm, theta, mirror, center, seed", [
    (1.0, 37.0, True, (70.0, 58.0), 0),
    (2.2, 211.0, False, (55.0, 80.0), 1),
])
def test_end_to_end_synthetic(fwhm, theta, mirror, center, seed):
    pose = Pose(np.array(center), np.radians(theta), mirror)
    vol = synthetic_volume(TEMPLATE, pose, fwhm=fwhm, rng=seed)
    r = analyze_volume(vol, TEMPLATE)
    assert r.pose.mirror == mirror
    assert np.allclose(r.pose.center, center, atol=0.1)
    dtheta = (np.degrees(r.pose.theta) - theta + 180) % 360 - 180
    assert abs(dtheta) < 0.3
    for s in r.fit.sectors:
        assert s.fwhm == pytest.approx(fwhm, rel=0.04), s.diameter
    assert r.fit.global_fwhm == pytest.approx(fwhm, rel=0.02)


def test_noise_only_volume_is_rejected():
    rng = np.random.default_rng(3)
    vol = synthetic_volume(TEMPLATE, Pose(np.array([65.0, 65.0]), 0.0, False), rng=3)
    vol.data[:] = rng.random(vol.data.shape).astype(np.float32)
    with pytest.raises((RegistrationError, ValueError)):
        analyze_volume(vol, TEMPLATE)


def test_fwhm_per_sigma():
    assert FWHM_PER_SIGMA == pytest.approx(2.3548, abs=1e-4)


@pytest.mark.slow
@pytest.mark.parametrize("i", [1, 2, 3])
def test_real_scans(i):
    path = REAL_SCANS / f"recon_image-{i}.nii.gz"
    if not path.exists():
        pytest.skip(f"{path} not available")
    r = analyze(path, TEMPLATE)
    assert r.pose.ncc > 0.7
    assert r.pose.ambiguity < 0.8
    assert 20 <= r.z_range[0] < r.z_range[1] <= 92
    for s in r.fit.sectors:
        assert s.success and 0.5 < s.fwhm < 5.0
