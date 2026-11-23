"""Tests: pytest -q test_derenzo_resolution.py   (add -m "not slow" to skip the real scans)"""
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

from derenzo.fit import FWHM_PER_SIGMA, fit_rod_fwhm
from derenzo.io import NOMINAL_DIAMETERS, load_template, load_volume
from derenzo.locate import Slab2D, clip_slices, longest_run, slice_consistency
from derenzo.pipeline import RegistrationError, analyze, analyze_volume
from derenzo.pvr import compute_pvr, longest_row, pair_pvr
from derenzo.register import Pose, place
from derenzo.surface import Head, hat_points, icp, otsu_threshold
from derenzo.synthetic import rod_slice, synthetic_volume

TEMPLATE = load_template()
REAL_SCANS = Path(__file__).resolve().parents[2] / "miniderisoire-tests"


def test_template_has_nominal_diameters():
    assert np.allclose(TEMPLATE.diameters, sorted(NOMINAL_DIAMETERS))
    assert np.bincount(TEMPLATE.sector).tolist() == [76, 43, 21, 10, 6, 6]


POSE = Pose(np.array([70.0, 58.0]), np.radians(37.0), True)


def test_pvr_of_a_known_profile():
    # rods of height 3 on a background of 1: the central 30 % of each segment is flat
    slab = Slab2D(np.ones((80, 20)), 0.1, 0.1, 0.0, 0.0)
    slab.data[10:22, :] = 3.0  # rod 1, x in [1.0, 2.2)
    slab.data[34:46, :] = 3.0  # rod 2, x in [3.4, 4.6)
    pvr = pair_pvr(slab, np.array([1.55, 1.0]), np.array([3.95, 1.0]), 1.2)
    assert pvr == pytest.approx(3.0)


def test_pvr_pairs_and_trend():
    slab = Slab2D(rod_slice(TEMPLATE, POSE, 1.5, (260, 260), 0.5), 0.5, 0.5, 0.0, 0.0)
    pvr = compute_pvr(slab, TEMPLATE, POSE)
    assert [s.n_pairs for s in pvr] == [194, 104, 45, 18, 9, 9]
    means = [s.mean for s in pvr]
    assert all(b > a for a, b in zip(means, means[1:]))
    assert pvr[0].mean > 1.0 and pvr[0].resolved_pct == 100.0
    flat = Slab2D(np.full((260, 260), 2.0), 0.5, 0.5, 0.0, 0.0)
    assert np.allclose(compute_pvr(flat, TEMPLATE, POSE)[0].pvr, 1.0)


def test_longest_row_is_a_straight_lattice_row():
    for k, n in enumerate([11, 8, 6, 4, 3, 3]):
        c = TEMPLATE.centers[TEMPLATE.sector == k]
        row = longest_row(c, TEMPLATE.pitches[k], np.zeros(2))
        assert len(row) == n
        steps = np.hypot(*np.diff(c[row], axis=0).T)
        assert np.allclose(steps, TEMPLATE.pitches[k], rtol=1e-6)


def test_rod_image_fwhm_of_gaussian_rods():
    # rods drawn as exact Gaussians: the fit must return their FWHM
    slab = Slab2D(np.zeros((260, 260)), 0.5, 0.5, 0.0, 0.0)
    X, Y = slab.meshgrid()
    sigma = 0.9
    for (cx, cy) in place(TEMPLATE.centers, POSE):
        slab.data += np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * sigma ** 2))
    fits = fit_rod_fwhm(slab, TEMPLATE, POSE).sectors
    assert [s.diameter for s in fits] == [1.2, 1.6]
    for s in fits:
        assert s.fwhm == pytest.approx(FWHM_PER_SIGMA * sigma, rel=1e-3)


def test_load_volume_forces_nifti_and_keeps_spacing(tmp_path):
    a = np.zeros((7, 5, 3), dtype=np.float32)  # (z, y, x) for SimpleITK
    a[6, 4, 2] = 1.0
    img = sitk.GetImageFromArray(a)
    img.SetSpacing((0.4, 0.5, 2.0))
    img.SetOrigin((10.0, 20.0, 30.0))  # ITK LPS, identity direction
    path = tmp_path / "scan_nii.gz"  # mangled extension
    sitk.WriteImage(img, str(tmp_path / "scan.nii.gz"))
    (tmp_path / "scan.nii.gz").rename(path)
    vol = load_volume(path)
    assert vol.data.shape == (3, 5, 7)
    assert vol.spacing == pytest.approx((0.4, 0.5, 2.0))
    assert vol.data.sum() == 1.0
    assert not vol.oblique
    # the hot voxel is at LPS (10.8, 22, 42), i.e. RAS (-10.8, -22, 42)
    i, j, k = np.argwhere(vol.data == 1.0)[0]
    world = np.array(vol.origin) + np.array([i, j, k]) * np.array(vol.spacing)
    assert world == pytest.approx((-10.8, -22.0, 42.0))
    assert vol.origin == pytest.approx((-10.8, -22.0, 30.0))


def test_rod_slab_found_despite_hot_edges_and_outliers():
    pose = Pose(np.array([60.0, 75.0]), 0.3, False)
    vol = synthetic_volume(TEMPLATE, pose, fwhm=1.5, rod_slices=(10, 40), rng=1)
    assert vol.data.max() > 500 * np.percentile(vol.data[:, :, 10:40], 99)
    z0, z1 = longest_run(slice_consistency(clip_slices(vol.data), vol.spacing))
    assert 10 <= z0 < z1 <= 40 and z1 - z0 >= 15


def test_otsu_separates_two_clusters():
    rng = np.random.default_rng(0)
    values = np.concatenate([rng.normal(0.0, 1.0, 1000), rng.normal(10.0, 1.0, 300)])
    assert 2.0 < otsu_threshold(values) < 8.0


def test_icp_converges_to_the_rod_edges():
    # noiseless rods: ICP from a pose 1 mm and 2 degrees off returns to the true pose
    slab = Slab2D(rod_slice(TEMPLATE, POSE, 1.5, (260, 260), 0.5), 0.5, 0.5, 0.0, 0.0)
    head = Head(slab)
    start = Pose(POSE.center + [0.7, -0.7], POSE.theta + np.radians(2.0), POSE.mirror)
    pose, _ = icp(head, TEMPLATE, start)
    assert np.allclose(pose.center, POSE.center, atol=0.05)
    assert abs(np.degrees(pose.theta - POSE.theta)) < 0.1
    assert head.cost(place(hat_points(TEMPLATE), pose)) < head.cost(place(hat_points(TEMPLATE), start))


@pytest.mark.parametrize("fwhm, theta, mirror, center, seed, method", [
    (1.0, 37.0, True, (70.0, 58.0), 0, "ncc"),
    (2.2, 211.0, False, (55.0, 80.0), 1, "ncc"),
    (1.0, 37.0, True, (70.0, 58.0), 0, "surface"),
    # no 2.2 mm case for surface matching: with the small rods unresolved it can
    # prefer a pose rotated by 60 degrees (see the report)
])
def test_end_to_end_synthetic(fwhm, theta, mirror, center, seed, method):
    pose = Pose(np.array(center), np.radians(theta), mirror)
    vol = synthetic_volume(TEMPLATE, pose, fwhm=fwhm, rng=seed)
    r = analyze_volume(vol, TEMPLATE, method=method)
    assert r.pose.mirror == mirror
    assert np.allclose(r.pose.center, center, atol=0.1)
    dtheta = (np.degrees(r.pose.theta) - theta + 180) % 360 - 180
    assert abs(dtheta) < 0.3
    # PVR grows with rod size; the noiseless values are reproduced
    clean = Slab2D(rod_slice(TEMPLATE, pose, fwhm, (260, 260), 0.5), 0.5, 0.5, 0.0, 0.0)
    expected = compute_pvr(clean, TEMPLATE, pose)
    means = [s.mean for s in r.pvr]
    assert all(b > a for a, b in zip(means[:4], means[1:4]))
    for s, e in zip(r.pvr[:3], expected[:3]):
        assert s.mean == pytest.approx(e.mean, rel=0.1), s.diameter
    # the rod image is wider than the blur but narrower than blur and rod added linearly
    for s in r.fit.sectors:
        assert fwhm < s.fwhm < fwhm + s.diameter


def test_noise_only_volume_is_rejected():
    rng = np.random.default_rng(3)
    vol = synthetic_volume(TEMPLATE, Pose(np.array([65.0, 65.0]), 0.0, False), rng=3)
    vol.data[:] = rng.random(vol.data.shape).astype(np.float32)
    with pytest.raises((RegistrationError, ValueError)):
        analyze_volume(vol, TEMPLATE)


def test_fwhm_per_sigma():
    assert FWHM_PER_SIGMA == pytest.approx(2.3548, abs=1e-4)


@pytest.mark.slow
@pytest.mark.parametrize("method", ["ncc", "surface"])
@pytest.mark.parametrize("i", [1, 2, 3])
def test_real_scans(i, method):
    path = REAL_SCANS / f"recon_image-s{i}.nii.gz"
    if not path.exists():
        pytest.skip(f"{path} not available")
    r = analyze(path, TEMPLATE, method=method)
    assert r.pose.ncc > 0.7
    assert r.pose.ambiguity < 0.8
    assert 20 <= r.z_range[0] < r.z_range[1] <= 92
    assert len(r.pvr) == 6 and r.pvr[-1].mean > r.pvr[0].mean
    assert r.pvr[-1].resolved_pct == 100.0
    for s in r.fit.sectors:
        assert s.success and 1.0 < s.fwhm < 5.0
