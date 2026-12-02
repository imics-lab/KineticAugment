"""Tests for the pure object-track helpers (numpy only)."""

import numpy as np
import pytest

from kinetic_augment.augmentations import objects as ob

NAN = np.nan


def test_box_iou_basic():
    assert ob.box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert ob.box_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert ob.box_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)


def test_box_iou_degenerate():
    assert ob.box_iou((0, 0, 0, 0), (0, 0, 0, 0)) == 0.0


def test_mask_to_box():
    m = np.zeros((10, 12), bool)
    m[2:5, 3:9] = True
    assert ob.mask_to_box(m) == (3.0, 2.0, 9.0, 5.0)
    assert ob.mask_to_box(np.zeros((4, 4), bool)) is None


def test_track_runs():
    valid = np.array([0, 1, 1, 0, 0, 1, 0, 1, 1], bool)
    assert ob.track_runs(valid) == [(1, 3), (5, 6), (7, 9)]
    assert ob.track_runs(np.zeros(3, bool)) == []


def test_fill_boxes_interpolates_short_gap_only():
    b = np.full((10, 4), NAN)
    b[0] = [0, 0, 10, 10]
    b[3] = [3, 3, 13, 13]
    b[9] = [9, 9, 19, 19]
    out = ob.fill_boxes(b, max_gap=2)
    assert np.allclose(out[1], [1, 1, 11, 11])
    assert np.allclose(out[2], [2, 2, 12, 12])
    assert np.isnan(out[4:9]).all()  # gap of 5 > 2 stays empty
    assert np.allclose(out[9], b[9])


def test_fill_boxes_gap_of_exactly_max_is_filled():
    b = np.full((5, 4), NAN)
    b[0] = 0
    b[4] = 4
    assert not np.isnan(ob.fill_boxes(b, max_gap=3)).any()
    assert np.isnan(ob.fill_boxes(b, max_gap=2)[1:4]).all()


def test_smooth_boxes_moving_average_within_runs():
    b = np.full((7, 4), NAN)
    for i in range(5):
        b[i] = [i, 0, i + 1, 1]
    b[2, 0] = 12  # spike
    out = ob.smooth_boxes(b, window=3)
    assert out[2, 0] == pytest.approx((1 + 12 + 3) / 3)
    assert out[0, 0] == pytest.approx(0.5)  # edge: mean of available
    assert np.isnan(out[5:]).all()


def test_smooth_does_not_bleed_across_gaps():
    b = np.full((6, 4), NAN)
    b[0:2] = 0
    b[4:6] = 100
    out = ob.smooth_boxes(b, window=5)
    assert np.allclose(out[0:2], 0) and np.allclose(out[4:6], 100)


def test_box_track_split_and_o2():
    b = np.full((40, 4), NAN)
    b[0:3] = [0, 0, 1, 1]
    b[10:12] = [0, 0, 1, 1]  # gap 7 -> joined
    b[30:32] = [0, 0, 1, 1]  # gap 18 > 15 -> split
    o2 = ob.build_o2(b, max_gap=15, window=5)
    runs = ob.track_runs(~np.isnan(o2[:, 0]))
    assert runs == [(0, 12), (30, 32)]


def test_center_jitter_constant_velocity_is_zero():
    b = np.array([[i * 2.0, 0, i * 2.0 + 4, 4] for i in range(6)])
    assert ob.center_jitter(b) == pytest.approx(0.0)


def test_center_jitter_known_value():
    xs = [0, 1, 3, 6]  # second differences 1, 1
    b = np.array([[x, 0, x + 2, 2] for x in xs], float)
    assert ob.center_jitter(b) == pytest.approx(1.0)


def test_center_jitter_skips_gaps_and_empty():
    b = np.full((6, 4), NAN)
    b[0] = b[1] = b[4] = b[5] = 0
    assert np.isnan(ob.center_jitter(b))


def test_area_cv():
    assert ob.area_cv([10, 10, 10]) == 0.0
    assert ob.area_cv([5, 15]) == pytest.approx(0.5)
    assert np.isnan(ob.area_cv([]))


def test_pack_unpack_roundtrip():
    rng = np.random.default_rng(0)
    m = rng.random((3, 7, 9)) > 0.5
    packed = ob.pack_masks(m)
    assert packed.dtype == np.uint8 and packed.shape == (3, (7 * 9 + 7) // 8)
    assert np.array_equal(ob.unpack_masks(packed, (7, 9)), m)
