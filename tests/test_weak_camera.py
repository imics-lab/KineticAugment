"""Tests the weak camera's optional per-frame scale: projection, fit, smoothing, take, retime."""

import numpy as np
import pytest

from kinetic_augment.augmentations import tier1
from kinetic_augment.augmentations.tier1 import WeakCamera, fit_weak_camera

SIZE = (1920, 1080)


def _ramp(frames=40, points=10, seed=0):
    rng = np.random.default_rng(seed)
    world = rng.standard_normal((frames, points, 3))
    true = np.linspace(0.4, 0.8, frames)  # per metre, in pixels / 1920
    offset = 0.5 + 0.02 * rng.standard_normal((frames, 2))
    px = np.array(SIZE, dtype=float)
    image = (true[:, None, None] * world[..., :2] * 1920.0 + offset[:, None] * px) / px
    return world, image


def test_project_without_frame_scale_is_unchanged():
    offset = np.array([[0.1, 0.2], [0.3, 0.4]])
    points = np.random.default_rng(1).standard_normal((2, 5, 3))
    cam = WeakCamera((0.5, 0.5), offset, 0.0)
    assert np.array_equal(cam.project(points), 0.5 * points[..., :2] + offset[:, None])


def test_project_with_frame_scale_scales_each_frame():
    cam = WeakCamera((0.5, 0.5), np.zeros((2, 2)), 0.0, frame_scale=np.array([1.0, 2.0]))
    uv = cam.project(np.ones((2, 1, 3)))
    assert np.allclose(uv[0], 0.5) and np.allclose(uv[1], 1.0)


def test_per_frame_fit_recovers_a_scale_ramp():
    world, image = _ramp()
    cam = fit_weak_camera(world, image, pixel_size=SIZE, per_frame=True, smooth_frames=1)
    assert np.allclose(cam.project(world), image, atol=1e-6)
    assert np.isclose(np.median(cam.frame_scale), 1.0)
    assert cam.frame_scale[-1] > cam.frame_scale[0]


def test_smoothing_suppresses_a_one_frame_scale_spike():
    world, image = _ramp()
    spiked = image.copy()
    spiked[20] = (spiked[20] - spiked[20].mean(axis=0)) * 1.5 + spiked[20].mean(axis=0)
    smooth = fit_weak_camera(world, spiked, pixel_size=SIZE, per_frame=True)
    raw = fit_weak_camera(world, spiked, pixel_size=SIZE, per_frame=True, smooth_frames=1)
    assert abs(smooth.frame_scale[20] - 1) < abs(raw.frame_scale[20] - 1)


def test_frames_with_too_few_points_take_the_nearest_scale():
    world, image = _ramp()
    image[5, 1:] = np.nan  # one point left on frame 5
    cam = fit_weak_camera(world, image, pixel_size=SIZE, per_frame=True, smooth_frames=1)
    assert np.isfinite(cam.frame_scale).all()
    assert np.isclose(cam.frame_scale[5], cam.frame_scale[4])


def test_per_frame_needs_pixel_size():
    world, image = _ramp()
    with pytest.raises(ValueError):
        fit_weak_camera(world, image, per_frame=True)


def test_default_fit_has_no_frame_scale():
    world, image = _ramp()
    assert fit_weak_camera(world, image, pixel_size=SIZE).frame_scale is None


def test_take_and_resampled_carry_frame_scale():
    cam = WeakCamera((1.0, 1.0), np.zeros((3, 2)), 0.0, frame_scale=np.array([1.0, 2.0, 3.0]))
    assert cam.take(np.array([2, 0])).frame_scale.tolist() == [3.0, 1.0]
    assert np.allclose(cam.resampled(np.array([0.5])).frame_scale, [1.5])


def test_take_without_frame_scale_keeps_none():
    cam = WeakCamera((1.0, 1.0), np.zeros((3, 2)), 0.0)
    assert cam.take(np.array([1])).frame_scale is None


def test_world_shift_is_exact_on_median_scale_frames():
    cam = WeakCamera((0.5, 0.5), np.zeros((3, 2)), 0.0, frame_scale=np.array([0.5, 1.0, 2.0]))
    world = np.zeros((3, 1, 3))
    moved = cam.project(world + cam.world_shift([0.1, 0.0])) - cam.project(world)
    assert np.allclose(moved[1], [[0.1, 0.0]])
    assert np.allclose(moved[:, 0, 0], 0.1 * cam.frame_scale)


def test_uncentre_shift_keeps_points_in_frame_on_every_frame():
    uv = np.tile(np.array([[0.2, 0.5], [0.8, 0.5]]), (3, 1, 1))
    fs = np.array([0.5, 1.0, 2.0])
    for u in ([0.0, 0.0], [1.0, 1.0]):
        shift = tier1.uncentre_shift(uv, u, 0.5, fs)
        moved = uv + shift * fs[:, None, None]
        assert tier1.in_frame(moved).all()
    # without the per-frame bound the largest-scale frame would leave the frame
    naive = tier1.uncentre_shift(uv, [1.0, 1.0], 0.5)
    assert not tier1.in_frame(uv + naive * fs[:, None, None]).all()
