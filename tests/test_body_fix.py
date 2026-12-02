"""Tests for the ETRI body error corrections (`augmentations/body_fix.py`)."""

import numpy as np
from scipy.spatial.transform import Rotation

from kinetic_augment.augmentations import body_fix as bf


def _rot(axis, deg):
    return Rotation.from_rotvec(np.radians(deg) * np.asarray(axis, dtype=float))


# ------------------------------------------------------------------ quaternions


def test_continuous_quats_flip_signs_but_keep_rotations():
    base = Rotation.from_rotvec(np.outer(np.linspace(0, 3.0, 40), [0, 0, 1]))
    q = base.as_quat()
    q[::3] *= -1  # same rotations, jumping signs
    out = bf.continuous_quats(q)
    assert np.all(np.sum(out[1:] * out[:-1], axis=-1) > 0)
    assert np.allclose(Rotation.from_quat(out).as_matrix(), base.as_matrix(), atol=1e-9)


def test_rotvec_quat_round_trip_is_continuous_per_joint():
    rv = np.zeros((30, 3, 3))
    rv[:, 1, 0] = np.linspace(0, 3.0, 30)  # crosses the quaternion sign change near pi? no: < pi
    q = bf.rotvec_to_continuous_quats(rv)
    assert q.shape == (30, 3, 4)
    assert np.all(np.sum(q[1:] * q[:-1], axis=-1) > 0)
    assert np.allclose(bf.quats_to_rotvec(q), rv, atol=1e-9)


# ------------------------------------------------------------------ filters


def test_one_euro_keeps_a_constant_and_reduces_noise():
    rng = np.random.default_rng(0)
    clean = np.tile([1.0, -2.0, 0.5], (200, 1))
    assert np.allclose(bf.one_euro(clean, 30.0), clean)
    noisy = clean + rng.normal(0, 0.01, clean.shape)
    out = bf.one_euro(noisy, 30.0)
    assert out.shape == noisy.shape
    assert np.abs(out - clean)[50:].std() < np.abs(noisy - clean)[50:].std() * 0.6


def test_one_euro_beta_cuts_lag_on_fast_motion():
    t = np.arange(150) / 30.0
    x = np.stack([np.sin(2 * np.pi * 1.0 * t)] * 3, axis=1)
    lag_hi = np.abs(bf.one_euro(x, 30.0, 1.0, 5.0) - x)[30:].mean()
    lag_lo = np.abs(bf.one_euro(x, 30.0, 1.0, 0.0) - x)[30:].mean()
    assert lag_hi < lag_lo


def test_savgol_reproduces_a_quadratic_and_reduces_noise():
    t = np.arange(60) / 30.0
    x = np.stack([0.5 * t**2 - t, t * 0.3, np.ones_like(t)], axis=1)
    assert np.allclose(bf.savgol(x, window=9, order=2), x, atol=1e-9)
    rng = np.random.default_rng(1)
    noisy = x + rng.normal(0, 0.01, x.shape)
    assert np.abs(bf.savgol(noisy) - x).std() < np.abs(noisy - x).std() * 0.7


def test_filters_handle_nan_runs_and_short_runs():
    x = np.ones((40, 3)) * [1.0, 2.0, 3.0]
    x[15:18] = np.nan
    x[30:33] = np.nan  # leaves a run of 12, a run of 12 and one of 7 (shorter than the window)
    for fn in (bf.one_euro_runs, bf.savgol_runs):
        out = fn(x, 30.0)
        assert np.array_equal(np.isnan(out), np.isnan(x))
        assert np.allclose(out[np.isfinite(out)], x[np.isfinite(x)], atol=1e-9)


def test_smooth_pose_smooths_rotations_and_translation():
    rng = np.random.default_rng(2)
    T = 120
    rot = np.zeros((T, 55, 3))
    rot[:, 5, 2] = 0.4 + rng.normal(0, 0.03, T)
    transl = np.tile([0.0, 0.0, 3.0], (T, 1)) + rng.normal(0, 0.01, (T, 3))
    for method in ("one_euro", "savgol"):
        r, tr = bf.smooth_pose(rot, transl, 30.0, method)
        assert r.shape == rot.shape and tr.shape == transl.shape
        assert r[10:, 5, 2].std() < rot[10:, 5, 2].std()
        assert tr[10:].std(axis=0).sum() < transl[10:].std(axis=0).sum()


# ------------------------------------------------------------------ swing and twist


def test_clamp_swing_cuts_the_swing_to_the_limit():
    axis = np.array([0.0, 1.0, 0.0])
    r = _rot([1, 0, 0], 80)
    out, touched = bf.clamp_swing(r, axis, 45.0)
    assert touched
    assert np.isclose(np.degrees(out.magnitude()), 45.0, atol=1e-6)
    assert np.allclose(out.as_rotvec() / np.linalg.norm(out.as_rotvec()), [1, 0, 0], atol=1e-6)


def test_clamp_swing_keeps_twist_and_small_swings():
    axis = np.array([0.0, 1.0, 0.0])
    twist = _rot([0, 1, 0], 70)
    out, touched = bf.clamp_swing(twist, axis, 45.0)
    assert not touched and np.allclose(out.as_matrix(), twist.as_matrix(), atol=1e-9)
    small = _rot([1, 0, 0], 20) * twist
    out, touched = bf.clamp_swing(small, axis, 45.0)
    assert not touched and np.allclose(out.as_matrix(), small.as_matrix(), atol=1e-9)
    big = _rot([1, 0, 0], 90) * twist
    out, touched = bf.clamp_swing(big, axis, 45.0)
    assert touched
    # twist about the axis is preserved: the rotated axis stays within the cone of 45 deg
    tilt = np.degrees(np.arccos(np.clip((out.apply(axis) @ axis), -1, 1)))
    assert np.isclose(tilt, 45.0, atol=1e-6)


def test_clamp_swing_vectorised_over_frames():
    axis = np.array([0.0, 1.0, 0.0])
    rs = Rotation.from_rotvec(np.radians([[10, 0, 0], [60, 0, 0], [0, 0, 100]]))
    out, touched = bf.clamp_swing(rs, axis, 45.0)
    assert list(touched) == [False, True, True]


def test_clamp_head_limits_neck_and_head_cone():
    rest = np.zeros((55, 3))
    rest[12] = [0, 0.1, 0]
    rest[15] = [0, 0.3, 0]  # head 0.2 above the neck along +y
    T = 4
    rot = np.zeros((T, 55, 3))
    rot[1, 12] = np.radians(40) * np.array([1, 0, 0])
    rot[1, 15] = np.radians(40) * np.array([1, 0, 0])  # 80 deg together
    rot[2, 12] = np.radians(70) * np.array([1, 0, 0])  # neck beyond 45
    rot[3, 15] = np.radians(10) * np.array([0, 0, 1])  # fine
    out, touched = bf.clamp_head(rot, rest)
    assert list(touched) == [False, True, True, False]
    for t in range(T):
        neck = Rotation.from_rotvec(out[t, 12])
        total = neck * Rotation.from_rotvec(out[t, 15])
        assert np.degrees(neck.magnitude()) <= 45.0 + 1e-6
        assert np.degrees(total.magnitude()) <= 50.0 + 1e-6
    assert np.allclose(out[0], rot[0]) and np.allclose(out[3], rot[3])
    other = np.delete(np.arange(55), [12, 15])
    assert np.allclose(out[:, other], rot[:, other])


def test_clamp_head_leaves_nan_frames_alone():
    rest = np.zeros((55, 3))
    rest[15] = [0, 0.2, 0]
    rot = np.zeros((2, 55, 3))
    rot[1] = np.nan
    out, touched = bf.clamp_head(rot, rest)
    assert np.isnan(out[1]).all() and not touched.any()


# ------------------------------------------------------------------ kinematics


def _chain_parents():
    parents = np.full(55, -1)
    for j in range(1, 55):
        parents[j] = j - 1
    return parents


def test_joint_positions_chain_and_nan_frames():
    parents = _chain_parents()
    rest = np.zeros((55, 3))
    rest[:, 1] = np.arange(55) * 0.1  # straight up the y axis
    rot = np.zeros((2, 55, 3))
    rot[0, 0] = np.radians(90) * np.array([0, 0, 1])  # turn the whole chain about z
    rot[1] = np.nan
    pos, rotm = bf.forward_kinematics(rot, rest, parents, np.array([[1.0, 0, 0], [0, 0, 0]]))
    assert np.allclose(pos[0, 3], [1.0 - 0.3, 0, 0], atol=1e-9)  # up along y becomes -x
    assert np.isnan(pos[1]).all() and np.isnan(rotm[1]).all()


def test_head_above_is_positive_when_upright_and_negative_when_sunk():
    parents = _chain_parents()
    rest = np.zeros((55, 3))
    rest[:, 1] = np.arange(55) * 0.1
    rest[16] = rest[17] = [0.0, 0.85, 0.0]
    rest[15] = [0.0, 1.1, 0.0]
    rest[9] = [0.0, 0.8, 0.0]
    upright = np.zeros((1, 55, 3))
    pos, rotm = bf.forward_kinematics(upright, rest, parents, np.zeros((1, 3)))
    assert bf.head_above_shoulders(pos, rotm)[0] > 0.2
    sunk = pos.copy()
    sunk[0, 15] = [0.0, 0.7, 0.0]  # head joint below the shoulder midpoint along spine3 up
    assert bf.head_above_shoulders(sunk, rotm)[0] < 0


# ------------------------------------------------------------------ floor and stance


def test_fit_floor_recovers_a_slightly_tilted_plane_among_outliers():
    rng = np.random.default_rng(3)
    n_true = np.array([0.02, -1.0, 0.03])
    n_true /= np.linalg.norm(n_true)
    xz = rng.uniform(-1, 1, (150, 2))
    y = 2.0 + (0.02 * xz[:, 0] + 0.03 * xz[:, 1]) / 1.0  # plane y = 2 + 0.02x + 0.03z
    pts = np.stack([xz[:, 0], y + rng.normal(0, 0.003, 150), xz[:, 1]], axis=1)
    pts[:30, 1] -= rng.uniform(0.1, 0.5, 30)  # raised feet (outliers above the floor)
    n, d = bf.fit_floor(pts, seed=0)
    assert np.degrees(np.arccos(np.clip(n @ n_true, -1, 1))) < 1.5
    assert n @ np.array([0, -1.0, 0]) > 0  # normal points up
    h = bf.heights(pts, n, d)
    assert np.median(np.abs(h[30:])) < 0.01


def test_fit_floor_falls_back_to_a_horizontal_plane_for_a_degenerate_cluster():
    pts = np.tile([0.1, 1.9, 0.2], (50, 1)) + np.random.default_rng(4).normal(0, 1e-4, (50, 3))
    n, d = bf.fit_floor(pts, seed=0)
    assert np.allclose(n, [0, -1, 0], atol=1e-6)
    assert abs(bf.heights(pts, n, d)).max() < 0.01


def test_stance_mask_needs_low_slow_and_long_enough():
    T = 60
    fps = 30.0
    n, d = np.array([0.0, -1.0, 0.0]), -2.0  # floor at y = 2, height = 2 - y
    pos = np.tile([0.0, 2.0, 0.0], (T, 1))
    pos[20:40, 1] -= np.linspace(0.0, 0.3, 20)  # lifts 30 cm: not on the floor
    pos[40:, 0] += np.arange(T - 40) * 0.01  # 0.3 m/s sliding: too fast
    m = bf.stance_mask(pos, bf.heights(pos, n, d), fps)
    assert m[:15].all() and not m[28:60].any()
    short = pos.copy()
    short[:] = [0.0, 1.5, 0.0]  # off the floor throughout
    short[10:13, 1] = 2.0  # three-frame touch
    assert not bf.stance_mask(short, bf.heights(short, n, d), fps).any()


def test_foot_skate_and_penetration_metrics():
    T = 20
    pos = np.zeros((T, 2, 3))
    pos[:, :, 1] = 2.0
    pos[:, 0, 0] = np.arange(T) * 0.004  # left foot slides 4 mm/frame
    stance = np.ones((T, 2), bool)
    n, d = np.array([0.0, -1.0, 0.0]), -2.0
    assert np.isclose(bf.foot_skate_mm(pos, stance, n), 2.0, atol=1e-9)  # mean of 4 and 0
    sunk = np.zeros((T, 4, 3))
    sunk[:, :, 1] = 2.0
    sunk[:5, 1, 1] = 2.01  # 10 mm below the floor
    stats = bf.floor_penetration_mm(sunk, n, d)
    assert np.isclose(stats["max_mm"], 10.0) and stats["frames"] == 5
    assert np.isclose(stats["mean_mm"], 10.0 * 5 / T)


def test_jitter_is_zero_for_constant_velocity_and_scales_with_noise():
    t = np.arange(50) / 30.0
    lin = np.stack([t, 0 * t, 0 * t], axis=1)[:, None, :]
    assert bf.mean_acceleration(lin, 30.0) < 1e-9
    rng = np.random.default_rng(5)
    a = bf.mean_acceleration(lin + rng.normal(0, 0.001, lin.shape), 30.0)
    b = bf.mean_acceleration(lin + rng.normal(0, 0.002, lin.shape), 30.0)
    assert b > a > 0


def test_pin_feet_removes_stance_slide_and_ramps_out():
    T = 60
    transl = np.zeros((T, 3))
    n, d = np.array([0.0, -1.0, 0.0]), -2.0
    foot = np.zeros((T, 2, 3))
    foot[:, :, 1] = 1.97  # 3 cm above the floor
    foot[:, 1, 0] = 1.0
    foot[20:40, 0, 0] = np.linspace(0, 0.04, 20)  # left foot creeps 4 cm in stance
    stance = np.zeros((T, 2), bool)
    stance[20:40, 0] = True
    new = bf.pin_feet(transl, foot, stance, n, d, ramp=5)
    moved = foot[:, 0] + (new - transl)
    assert np.ptp(moved[20:40, 0]) < 1e-9  # pinned in x
    assert np.allclose(bf.heights(moved[20:40], n, d), 0.0, atol=1e-9)  # snapped to the floor
    assert np.allclose(new[:14], transl[:14]) and np.allclose(new[46:], transl[46:])
    assert np.abs(np.diff(new, axis=0)).max() < 0.03  # the ramps keep it continuous


def test_pin_feet_averages_over_both_feet_in_stance():
    T = 30
    transl = np.zeros((T, 3))
    n, d = np.array([0.0, -1.0, 0.0]), -2.0
    foot = np.zeros((T, 2, 3))
    foot[:, :, 1] = 2.0
    foot[:, 1, 0] = 1.0
    foot[:, 0, 0] = np.linspace(-0.01, 0.01, T)
    foot[:, 1, 0] += np.linspace(0.01, -0.01, T)
    stance = np.ones((T, 2), bool)
    new = bf.pin_feet(transl, foot, stance, n, d, ramp=3)
    # the two slides cancel in the average: the body holds still
    assert np.abs(new - transl).max() < 0.011
