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
    b[0] = [0, 0, 10, 10]
    b[4] = [4, 4, 14, 14]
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


# ---- fix round 1: split rule, prompts, person filter, negatives, leak


def test_fill_refuses_distant_gap_ends():
    b = np.full((6, 4), NAN)
    b[0] = [0, 0, 10, 10]
    b[5] = [500, 500, 510, 510]  # jump far above 1.5 x diagonal
    out = ob.fill_boxes(b, max_gap=15)
    assert np.isnan(out[1:5]).all()


def test_fill_refuses_big_area_change():
    b = np.full((6, 4), NAN)
    b[0] = [0, 0, 10, 10]
    b[5] = [0, 0, 100, 100]  # 100x area
    assert np.isnan(ob.fill_boxes(b, max_gap=15)[1:5]).all()


def test_o2_runs_split_on_adjacent_area_jump():
    b = np.full((8, 4), NAN)
    b[0:4] = [0, 0, 10, 10]
    b[4:8] = [0, 0, 100, 100]  # adjacent frames, 100x area: split, no gap
    o2, runs = ob.build_o2_runs(b)
    assert runs == [(0, 4), (4, 8)]
    assert np.allclose(o2[0:4, 2], 10) and np.allclose(o2[4:8, 2], 100)


def test_o2_runs_default_matches_build_o2():
    b = np.full((20, 4), NAN)
    b[0:3] = [0, 0, 10, 10]
    b[8:10] = [1, 1, 11, 11]
    o2, runs = ob.build_o2_runs(b)
    assert runs == [(0, 10)]
    assert np.allclose(o2, ob.build_o2(b), equal_nan=True)


def test_prompt_frames_first_chunk_start_and_every_tenth_o1():
    o1 = np.zeros(40, bool)
    o1[[0, 1, 2, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 20, 25]] = True
    got = ob.prompt_frames(o1, 0, 30, chunk=250, every=10)
    # O1 frames in order: k=0 -> t0, k=10 -> t13 (indices 0,1,2,5,...)
    order = np.nonzero(o1[:30])[0]
    assert got == [(int(order[0]), True), (int(order[10]), True)]


def test_prompt_frames_chunk_start_without_o1_uses_o2():
    o1 = np.zeros(10, bool)
    o1[5] = True
    got = ob.prompt_frames(o1, 0, 10, chunk=250, every=10)
    assert got[0] == (0, False)
    assert got == [(0, False), (5, True)]


def test_prompt_frames_second_chunk_restarts():
    o1 = np.ones(300, bool)
    got = ob.prompt_frames(o1, 0, 300, chunk=250, every=10)
    assert (250, True) in got and (0, True) in got and (10, True) in got


def test_is_person_like_by_iou_and_area():
    person = (0, 0, 100, 200)
    assert ob.is_person_like((5, 5, 95, 195), person)  # iou high
    assert ob.is_person_like((0, 0, 100, 90), person)  # area 9000 > 0.4 * 20000 = 8000
    assert not ob.is_person_like((10, 10, 40, 40), person)
    assert not ob.is_person_like((10, 10, 40, 40), None)


def test_person_box_from_pose():
    pose = np.zeros((33, 3))
    vis = np.zeros(33)
    pose[0, :2] = [0.4, 0.2]
    pose[5, :2] = [0.6, 0.8]
    pose[7, :2] = [0.0, 0.0]  # invisible, ignored
    vis[[0, 5]] = 0.9
    assert ob.person_box(pose, vis, min_points=2) == (0.4, 0.2, 0.6, 0.8)
    assert ob.person_box(pose, vis, min_points=3) is None


def test_negative_points_outside_box_only():
    pose = np.zeros((33, 2))
    vis = np.ones(33)
    pose[11] = [50, 50]  # inside the box
    pose[12] = [500, 500]  # outside
    pose[23] = [20, 900]
    pts = ob.negative_points(pose, vis, (0, 0, 100, 100), rows=(11, 12, 23))
    assert pts.shape == (2, 2)
    assert {tuple(p) for p in pts.tolist()} == {(500.0, 500.0), (20.0, 900.0)}
    vis[12] = 0.1
    assert len(ob.negative_points(pose, vis, (0, 0, 100, 100), rows=(11, 12, 23))) == 1


def test_boxes_to_mask_and_leak_fraction():
    boxes = np.array([[0.0, 0.0, 4.0, 2.0]])  # pixels at the mask scale already
    ex = ob.boxes_to_mask(boxes, (4, 8), 1.0)
    assert ex.sum() == 8 and ex[:2, :4].all()
    mask = np.zeros((4, 8), bool)
    mask[:, 2:6] = True  # 16 px
    sil = np.zeros((4, 8), bool)
    sil[:, 0:4] = True  # silhouette covers columns 0..3
    # mask inside sil: columns 2,3 (8 px); minus hand box rows 0-1 cols 2,3 (4 px) -> 4
    assert ob.leak_fraction(mask, sil, ex) == pytest.approx(4 / 16)
    assert np.isnan(ob.leak_fraction(np.zeros((4, 8), bool), sil, ex))


# ---------------------------------------------------------------- contact methods (Task 6)
def test_cohens_kappa_perfect_and_chance():
    a = np.array([1, 1, 0, 0, 1, 0], bool)
    assert ob.cohens_kappa(a, a) == pytest.approx(1.0)
    assert ob.cohens_kappa(a, ~a) == pytest.approx(-1.0)
    rng = np.random.default_rng(0)
    x, y = rng.random(20000) < 0.5, rng.random(20000) < 0.5
    assert abs(ob.cohens_kappa(x, y)) < 0.05


def test_cohens_kappa_known_value():
    # 2x2 table: both yes 20, a-only 5, b-only 10, both no 15 -> po 0.7, pe 0.5, kappa 0.4
    a = np.array([1] * 25 + [0] * 25, bool)
    b = np.array([1] * 20 + [0] * 5 + [1] * 10 + [0] * 15, bool)
    assert ob.cohens_kappa(a, b) == pytest.approx(0.4)


def test_cohens_kappa_degenerate_and_nan():
    z = np.zeros(10, bool)
    assert np.isnan(ob.cohens_kappa(z, z))  # chance agreement is 1: undefined
    assert np.isnan(ob.cohens_kappa(z[:0], z[:0]))
    a = np.array([1, 0, 1, 0], float)
    b = np.array([1, 0, np.nan, 1], float)  # the NaN frame is ignored: [1,0,_,0] vs [1,0,_,1]
    assert ob.cohens_kappa(a, b) == pytest.approx(ob.cohens_kappa(a[[0, 1, 3]], b[[0, 1, 3]]))


def test_windows_to_flags_inclusive_end_and_hand():
    class W:
        def __init__(self, hand, start, end):
            self.hand, self.start, self.end = hand, start, end

    wins = [W("left", 2, 4), W("right", 0, 1), W("left", 8, 20)]
    left = ob.windows_to_flags(wins, "left", 10)
    assert left.tolist() == [0, 0, 1, 1, 1, 0, 0, 0, 1, 1]
    assert ob.windows_to_flags(wins, "right", 3).tolist() == [1, 1, 0]
    assert not ob.windows_to_flags([], "left", 4).any()


def test_majority_vote():
    a = np.array([1, 1, 0, 0], bool)
    b = np.array([1, 0, 1, 0], bool)
    c = np.array([1, 0, 0, 0], bool)
    assert ob.majority_vote(a, b, c).tolist() == [True, False, False, False]
    # a tie (even count) is not a majority
    assert ob.majority_vote(a, b).tolist() == [True, False, False, False]
    with pytest.raises(ValueError):
        ob.majority_vote()


def test_disagreement_fraction():
    a = np.array([1, 1, 0, 0], bool)
    b = np.array([1, 0, 0, 0], bool)
    c = np.array([1, 1, 0, 1], bool)
    assert ob.disagreement_fraction(a, a) == 0.0
    assert ob.disagreement_fraction(a, b, c) == pytest.approx(0.5)  # frames 1 and 3 differ


def test_mask_coverage_of_box():
    m = np.zeros((20, 40), bool)
    m[0:10, 0:10] = True
    # box (0,0)-(0.5,0.5) normalised = pixels 0..20 x 0..10: 10x10 of 20x10 is covered
    assert ob.mask_coverage(m, (0.0, 0.0, 0.5, 0.5)) == pytest.approx(0.5)
    assert ob.mask_coverage(m, (0.5, 0.5, 1.0, 1.0)) == 0.0
    assert ob.mask_coverage(m, (0.0, 0.0, 0.25, 0.5)) == pytest.approx(1.0)
    assert np.isnan(ob.mask_coverage(m, (0.3, 0.3, 0.3, 0.3)))  # empty box


def test_box_coverage_of_box():
    hand = (0, 0, 10, 10)
    assert ob.box_coverage((0, 0, 10, 10), hand) == pytest.approx(1.0)
    assert ob.box_coverage((5, 0, 20, 10), hand) == pytest.approx(0.5)
    assert ob.box_coverage((20, 20, 30, 30), hand) == 0.0
    assert np.isnan(ob.box_coverage((0, 0, 1, 1), (3, 3, 3, 3)))


def test_valid_track_frames_drops_short_and_splits_on_id():
    has = np.array([1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1], bool)
    tid = np.array([0, 0, 0, 0, 1, 1, 1, -1, 2, 2, 2])
    # run 0-3 (4 frames, too short), 4-6 (3, too short) with min_len 5: nothing survives
    assert not ob.valid_track_frames(has, tid, 5).any()
    assert ob.valid_track_frames(has, tid, 3).tolist() == [1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1]
    assert ob.valid_track_frames(has, tid, 4).tolist() == [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0]


def test_precision_recall_f1():
    pred = np.array([1, 1, 0, 0, 1], bool)
    truth = np.array([1, 0, 0, 1, 1], bool)
    p, r, f = ob.precision_recall_f1(pred, truth)
    assert (p, r) == pytest.approx((2 / 3, 2 / 3))
    assert f == pytest.approx(2 / 3)
    p, r, f = ob.precision_recall_f1(np.zeros(3, bool), np.zeros(3, bool))
    assert np.isnan(p) and np.isnan(r) and np.isnan(f)


def test_cohens_kappa_constant_series_is_undefined():
    var = np.array([1, 0, 1, 0, 0, 1], bool)
    zeros = np.zeros(6, bool)
    assert np.isnan(ob.cohens_kappa(var, zeros))
    assert np.isnan(ob.cohens_kappa(zeros, var))
    assert np.isnan(ob.cohens_kappa(~zeros, var))
