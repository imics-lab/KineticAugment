"""Tests for the pure 3D object-representation maths (numpy / scipy only)."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from kinetic_augment.augmentations import object3d as o3


def test_backproject_inverts_weak_camera():
    scale, fs, off = np.array([0.2, 0.3]), 1.1, np.array([0.5, 0.4])
    world = np.array([[0.1, -0.2, 0.3], [-0.3, 0.1, -0.1]])
    uv = scale * fs * world[:, :2] + off
    back = o3.backproject(uv, world[:, 2], scale, fs, off)
    assert np.allclose(back, world)


def test_fit_affine_recovers_line_with_outliers():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, 400)
    y = -0.4 * x + 0.1 + rng.normal(0, 0.002, 400)
    y[:40] += 1.0  # 10 % gross outliers
    a, b = o3.fit_affine(x, y)
    assert a == pytest.approx(-0.4, abs=0.02)
    assert b == pytest.approx(0.1, abs=0.02)


def test_alignment_residual_relative_to_span():
    x = np.linspace(0, 1, 100)
    z = -0.4 * x
    a, b = o3.fit_affine(x, z)
    rel, abs_resid = o3.alignment_residual(x, z, a, b)
    assert rel == pytest.approx(0.0, abs=1e-6) and abs_resid == pytest.approx(0.0, abs=1e-6)
    rel2, _ = o3.alignment_residual(x, z, 0.0, float(np.median(z)))
    assert rel2 > 0.1  # a flat model leaves a residual relative to the span


def test_pca_box_axis_aligned_and_rotated():
    rng = np.random.default_rng(1)
    pts = rng.uniform(-1, 1, (2000, 3)) * np.array([0.10, 0.04, 0.02])
    r = Rotation.from_euler("xyz", [20, 30, 40], degrees=True).as_matrix()
    box = o3.pca_box(pts @ r.T + [1, 2, 3], trim=0.0)
    assert np.allclose(box.center, [1, 2, 3], atol=0.01)
    assert np.allclose(np.sort(box.half)[::-1], [0.10, 0.04, 0.02], atol=0.005)
    assert np.allclose(np.abs(box.axes[0] @ r[:, 0]), 1.0, atol=0.02)
    assert np.linalg.det(box.axes) == pytest.approx(1.0)


def test_cylinder_fit():
    rng = np.random.default_rng(2)
    th = rng.uniform(0, 2 * np.pi, 3000)
    h = rng.uniform(-0.1, 0.1, 3000)
    pts = np.stack([0.03 * np.cos(th), 0.03 * np.sin(th), h], 1) + [0.5, 0.5, 0.5]
    cyl = o3.fit_cylinder(pts)
    assert np.allclose(np.abs(cyl.axis), [0, 0, 1], atol=0.05)
    assert cyl.radius == pytest.approx(0.03, abs=0.004)
    assert cyl.half_length == pytest.approx(0.1, abs=0.01)


def test_box_corners_and_cylinder_outline_shapes():
    box = o3.Box(np.zeros(3), np.eye(3), np.array([1.0, 2.0, 3.0]))
    c = o3.box_corners(box)
    assert c.shape == (8, 3) and np.allclose(np.abs(c).max(0), [1, 2, 3])
    cyl = o3.Cylinder(np.zeros(3), np.array([0, 0, 1.0]), 0.5, 1.0)
    assert o3.cylinder_outline(cyl, n=12).shape == (24, 3)


def test_align_axes_fixes_sign_and_swap_flips():
    r0 = np.eye(3)
    flipped = np.diag([-1.0, -1.0, 1.0])  # 180 deg about z, a valid sign flip
    swapped = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.0]])  # axes 1 and 2 swapped
    out = o3.align_axes([r0, flipped, swapped])
    for r in out:
        assert np.allclose(r, r0)


def test_smooth_track_averages_and_handles_nan():
    c = np.arange(10, dtype=float)[:, None] * [1, 0, 0]
    c[4] = np.nan
    axes = np.tile(np.eye(3), (10, 1, 1))
    sc, sa = o3.smooth_track(c, axes, window=5)
    assert np.allclose(sc[2], [1.5, 0, 0])  # NaN frame 4 left out of the window
    assert np.isnan(sc[4]).all()
    assert np.allclose(sc[7], [7, 0, 0])
    assert np.allclose(sa[3], np.eye(3))


def test_wrist_frame_round_trip():
    r = Rotation.from_euler("z", 30, degrees=True).as_matrix()
    p = np.array([[1.0, 2.0, 3.0]])
    local = o3.to_wrist_frame(p, r, np.array([0.5, 0.5, 0.5]))
    assert np.allclose(o3.from_wrist_frame(local, r, np.array([0.5, 0.5, 0.5])), p)


def test_rigidity_zero_for_constant_and_known_for_noise():
    rots = np.tile(np.eye(3), (20, 1, 1))
    trans = np.tile([0.1, 0.0, 0.0], (20, 1))
    s = o3.rigidity(trans, rots)
    assert s["trans_std_mm"] == pytest.approx(0.0, abs=1e-9)
    assert s["rot_std_deg"] == pytest.approx(0.0, abs=1e-6)
    rots2 = np.stack([Rotation.from_euler("z", a, degrees=True).as_matrix() for a in (-10, 10) * 5])
    trans2 = np.array([[0.01, 0, 0], [-0.01, 0, 0]] * 5)
    s2 = o3.rigidity(trans2, rots2)
    assert s2["trans_std_mm"] == pytest.approx(10.0, rel=1e-6)
    assert s2["rot_std_deg"] == pytest.approx(10.0, rel=0.02)


def test_jitter_zero_for_linear_motion():
    x = np.arange(10)[:, None] * [0.01, 0, 0]
    assert o3.jitter_mm(x) == pytest.approx(0.0, abs=1e-9)
    y = x.copy()
    y[5, 1] += 0.002
    assert o3.jitter_mm(y) > 0.0


def test_project_hull_iou():
    uv = np.array([[0.2, 0.2], [0.6, 0.2], [0.6, 0.6], [0.2, 0.6]])
    mask = np.zeros((270, 480), bool)
    mask[54:162, 96:288] = True  # exactly the box area
    assert o3.hull_iou(uv, mask) > 0.9
    assert o3.hull_iou(uv + 0.5, mask) == pytest.approx(0.0, abs=0.01)


def test_subsample_cloud_caps_and_pads():
    pts = np.random.default_rng(0).normal(size=(2000, 3))
    out, n = o3.subsample_cloud(pts, 500)
    assert out.shape == (500, 3) and n == 500
    out2, n2 = o3.subsample_cloud(pts[:10], 500)
    assert n2 == 10 and np.isnan(out2[10:]).all()
