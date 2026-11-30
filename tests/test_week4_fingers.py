"""Tests for handshape features, coupled finger noise and handshape jitter (week-4 fingers)."""

import json

import numpy as np
import pytest
from scipy.optimize import brentq

from kinetic_augment.augmentations.base import AugmentationRegistry
from kinetic_augment.augmentations.clip import ChainContext
from kinetic_augment.augmentations.fingers import FingerCoupledNoise, HandshapeJitter
from kinetic_augment.augmentations.handshape import (
    EXTENDED_MAX_DEG,
    FINGER_SLOTS,
    FINGERS,
    FLEXED_MIN_DEG,
    HAND_START,
    HandshapeFeatures,
    _classify,
    apply_finger_offsets,
    bend_margins,
    feature_signature,
    features_changed,
    handshape_preserved,
    flexion_axes,
    handshape_features,
    selected_fingers,
)
from kinetic_augment.augmentations.ranges import clip_rng
from tests.clip_fixtures import get_skeleton, synthetic_clip
from tests.hand_assets import requires_smplx

pytestmark = requires_smplx


def make_ctx():
    skeleton = get_skeleton()
    return ChainContext(skeleton=skeleton, parents=skeleton.parents, pivot=np.zeros(3))


def sample(aug, clip, seed):
    return aug.sample(clip_rng(seed, "clip", aug.key), clip, make_ctx())


def features(clip_or_rot, side):
    skeleton = get_skeleton()
    rot = getattr(clip_or_rot, "rotations", clip_or_rot)
    return handshape_features(rot, skeleton.rest_joints, skeleton.parents, side)


def zero_clip(frames=4):
    clip = synthetic_clip(frames=frames)
    return clip.replace(rotations=np.zeros_like(clip.rotations))


def fake(bend, spread=10.0, thumb=10.0, palm=-10.0, across=0.0):
    bend = np.broadcast_to(np.asarray(bend, dtype=float).reshape(1, -1), (1, 5)).copy()
    state = _classify(bend)
    return HandshapeFeatures(
        bend, state, np.array([spread]), np.array([thumb]), np.array([palm]), np.array([across])
    )


def test_registered():
    assert AugmentationRegistry.get("fingers.joint_coupled_noise") is FingerCoupledNoise
    assert AugmentationRegistry.get("fingers.handshape_jitter") is HandshapeJitter


def test_features_flat_hand_extended():
    for side in ("left", "right"):
        f = features(zero_clip(), side)
        assert f.bend_deg.shape == (4, 5)
        assert np.all(f.state == 0), f.bend_deg[0]


def test_features_fist_flexed():
    skeleton = get_skeleton()
    for side in ("left", "right"):
        rot = np.zeros((2, 55, 3))
        axes = flexion_axes(skeleton.rest_joints, side)
        for name in FINGERS[1:]:
            for slot in FINGER_SLOTS[name][:2]:
                rot[:, HAND_START[side] + slot] = np.radians(90.0) * axes[slot]
        f = features(rot, side)
        assert np.all(f.state[:, 1:] == 2), f.bend_deg[0]
        assert selected_fingers(f) == (True, False, False, False, False)


def test_flexion_is_the_same_sense_on_both_hands_and_mirrored():
    skeleton = get_skeleton()
    left = flexion_axes(skeleton.rest_joints, "left")
    right = flexion_axes(skeleton.rest_joints, "right")
    assert np.allclose(np.linalg.norm(left, axis=1), 1.0)
    # The hands are mirror images: the right axes are the left axes with (x, -y, -z).
    assert np.all(np.sum(left * right * np.array([1, -1, -1]), axis=1) > 0.98)
    base = features(zero_clip(), "left").bend_deg[0]
    for side in ("left", "right"):
        offsets = np.zeros((15, 3))
        offsets[0, 0] = 20.0  # +20 deg flexion of the index MCP
        rot = apply_finger_offsets(np.zeros((1, 55, 3)), skeleton.rest_joints, side, offsets)
        bend = features(rot, side).bend_deg[0]
        assert bend[1] - base[1] > 15.0, (side, bend, base)


def test_same_offsets_move_both_hands_as_mirror_images():
    skeleton = get_skeleton()
    offsets = np.random.default_rng(3).uniform(-15, 15, (15, 3))
    out = np.zeros((1, 55, 3))
    for side in ("left", "right"):
        out = apply_finger_offsets(out, skeleton.rest_joints, side, offsets)
    left, right = features(out, "left"), features(out, "right")
    rest = features(np.zeros((1, 55, 3)), "left"), features(np.zeros((1, 55, 3)), "right")
    # The rest hands differ by a few degrees, so compare the change from each hand's rest.
    assert np.allclose(
        left.bend_deg - rest[0].bend_deg, right.bend_deg - rest[1].bend_deg, atol=2.5
    )
    assert abs(left.spread_deg[0] - right.spread_deg[0]) < 1.5


def test_features_changed_margin():
    assert not features_changed(fake([0, 0, 0, 0, FLEXED_MIN_DEG - 2]), fake([0, 0, 0, 0, 114]))
    assert features_changed(fake([0, 0, 0, 0, FLEXED_MIN_DEG - 20]), fake([0, 0, 0, 0, 118]))
    assert features_changed(fake([0, 0, 0, 0, 10]), fake([0, 0, 0, 0, EXTENDED_MAX_DEG + 8]))
    assert not features_changed(fake([10] * 5), fake([10] * 5))
    # Spread and thumb classes, with their own thresholds.
    assert features_changed(fake([10] * 5, spread=10), fake([10] * 5, spread=40))
    assert features_changed(fake([10] * 5, thumb=20), fake([10] * 5, thumb=60))
    assert not features_changed(fake([10] * 5, spread=10), fake([10] * 5, spread=29))


def test_selected_fingers_defaults_to_index():
    f = fake([150] * 5)
    f.state[:] = 2
    assert selected_fingers(f) == (False, True, False, False, False)
    f.state[:, 3] = 1
    assert selected_fingers(f) == (False, False, False, True, False)


def test_finger_noise_identity_exact():
    clip = synthetic_clip(frames=8)
    clip.rotations[2] = np.nan
    aug = FingerCoupledNoise()
    out = aug.apply(clip, aug.identity_draw(), make_ctx())
    assert np.array_equal(out.rotations, clip.rotations, equal_nan=True)


def test_finger_noise_dip_follows_pip():
    skeleton = get_skeleton()
    clip = zero_clip(frames=3)
    aug = FingerCoupledNoise()
    out = aug.apply(clip, sample(aug, clip, 4), make_ctx())
    for side in ("left", "right"):
        axes = flexion_axes(skeleton.rest_joints, side)
        for name in FINGERS:
            s0, s1, s2 = FINGER_SLOTS[name]
            pip = out.rotations[0, HAND_START[side] + s1]
            dip = out.rotations[0, HAND_START[side] + s2]
            ratio = 0.57 if name == "pinky" else 0.75
            assert np.linalg.norm(dip) == pytest.approx(ratio * np.linalg.norm(pip), abs=1e-9)
            assert np.dot(dip, axes[s2]) == pytest.approx(ratio * np.dot(pip, axes[s1]), abs=1e-6)


def test_finger_noise_same_offsets_on_both_hands():
    clip = zero_clip(frames=2)
    aug = FingerCoupledNoise()
    out = aug.apply(clip, sample(aug, clip, 9), make_ctx())
    for slot in range(15):
        left = np.linalg.norm(out.rotations[0, 25 + slot])
        right = np.linalg.norm(out.rotations[0, 40 + slot])
        assert left == pytest.approx(right, abs=1e-12)


def test_finger_noise_limits():
    clip = synthetic_clip(frames=2)
    aug = FingerCoupledNoise()
    for seed in range(500):
        draw = sample(aug, clip, seed)
        values = np.concatenate([draw["mcp_deg"], draw["pip_deg"]])
        assert np.all(np.abs(values) <= 7.5 + 1e-9)
        assert np.all(np.abs(np.asarray(draw["pip_deg"]) * draw["dip_ratio"]) <= 7.5)
    json.dumps(draw)


def test_finger_noise_neighbour_coupling():
    clip = synthetic_clip(frames=2)
    aug = FingerCoupledNoise(ranges={"finger_coupling": 0.9, "truncate_deg": 100.0})
    draws = [sample(aug, clip, s) for s in range(400)]
    mcp = np.array([d["mcp_deg"] for d in draws])
    assert np.corrcoef(mcp[:, 1], mcp[:, 2])[0, 1] > 0.8  # index-middle
    assert abs(np.corrcoef(mcp[:, 0], mcp[:, 1])[0, 1]) < 0.2  # thumb is independent


def test_finger_noise_skips_nan_frames_and_missing_hand():
    clip = synthetic_clip(frames=4)
    clip.rotations[1] = np.nan
    hand_valid = clip.hand_valid.copy()
    hand_valid[:, 1] = False
    clip = clip.replace(hand_valid=hand_valid)
    aug = FingerCoupledNoise()
    out = aug.apply(clip, sample(aug, clip, 2), make_ctx())
    assert np.isnan(out.rotations[1]).all()
    assert np.array_equal(out.rotations[:, 40:55], clip.rotations[:, 40:55], equal_nan=True)
    assert not np.array_equal(out.rotations[0, 25:40], clip.rotations[0, 25:40])


def _near_threshold_clip(skeleton, frames=3, offset=2.0):
    """Index finger posed `offset` degrees short of the flexed threshold on both hands."""
    base = zero_clip(frames=frames)

    def posed(angle):
        rot = base.rotations.copy()
        for side, start in (("left", 25), ("right", 40)):
            axes = flexion_axes(skeleton.rest_joints, side)
            for slot in (0, 3, 6, 9):
                rot[:, start + slot] = np.radians(angle) * axes[slot]
        return rot

    angle = brentq(lambda a: features(posed(a), "left").bend_deg[0, 1] - FLEXED_MIN_DEG, 20, 170)
    return base.replace(rotations=posed(angle - offset))


def test_finger_noise_accepted_draws_preserve_handshape():
    clip = _near_threshold_clip(get_skeleton())
    aug = FingerCoupledNoise()
    redrawn = 0
    for seed in range(30):
        draw = sample(aug, clip, seed)
        json.dumps(draw)
        redrawn += draw["redraws"] > 0
        out = aug.apply(clip, dict(draw), make_ctx())
        for side in ("left", "right"):
            assert handshape_preserved(features(clip, side), features(out, side), 5.0)
    assert redrawn > 0


def test_finger_noise_fallback():
    clip = _near_threshold_clip(get_skeleton(), offset=0.5)
    aug = FingerCoupledNoise(ranges={"max_redraws": 0, "feature_margin_deg": 20.0})
    draw = sample(aug, clip, 0)
    assert draw["fallback"] == "no_valid_redraw"
    assert draw["mcp_deg"] == [0.0] * 5 and draw["pip_deg"] == [0.0] * 5
    out = aug.apply(clip, draw, make_ctx())
    assert np.array_equal(out.rotations, clip.rotations, equal_nan=True)


def test_finger_noise_old_draw_without_pinky_ratio():
    clip = zero_clip(frames=2)
    aug = FingerCoupledNoise()
    draw = sample(aug, clip, 3)
    old = {k: v for k, v in draw.items() if k != "dip_ratio_pinky"}
    a, b = aug.apply(clip, old, make_ctx()), aug.apply(clip, draw, make_ctx())
    assert np.array_equal(a.rotations, b.rotations)


def test_finger_noise_rejects_bad_ranges():
    with pytest.raises(ValueError, match="dip_ratio_pinky"):
        FingerCoupledNoise({"dip_ratio_pinky": -0.1})
    with pytest.raises(ValueError, match="max_redraws"):
        FingerCoupledNoise({"max_redraws": -1})


def test_handshape_jitter_identity_exact():
    clip = synthetic_clip(frames=6)
    aug = HandshapeJitter()
    out = aug.apply(clip, aug.identity_draw(), make_ctx())
    assert np.array_equal(out.rotations, clip.rotations, equal_nan=True)


def test_handshape_jitter_preserves_features():
    clip = synthetic_clip(frames=10)
    aug = HandshapeJitter()
    used = 0
    for seed in range(50):
        draw = sample(aug, clip, seed)
        json.dumps(draw)
        if draw.get("fallback"):
            assert draw["fallback"] == "no_valid_redraw"
            continue
        used += 1
        out = aug.apply(clip, dict(draw), make_ctx())
        for side in ("left", "right"):
            assert not features_changed(features(clip, side), features(out, side))
    assert used >= 25


def test_handshape_jitter_symmetric_when_hands_match():
    clip = synthetic_clip(frames=6)
    draw = sample(HandshapeJitter(), clip, 1)
    assert draw["symmetric"] is True
    assert draw["offsets_deg"]["left"] == draw["offsets_deg"]["right"]


def test_handshape_jitter_independent_when_hands_differ():
    clip = synthetic_clip(frames=6)
    rot = clip.rotations.copy()
    rot[:, 40 + 3, 2] = np.radians(100.0)  # right middle MCP strongly flexed
    clip = clip.replace(rotations=rot)
    draw = sample(HandshapeJitter(), clip, 1)
    assert draw["symmetric"] is False


def test_handshape_jitter_fallback():
    skeleton = get_skeleton()
    base = zero_clip(frames=3)

    def posed(angle):
        rot = base.rotations.copy()
        for side, start in (("left", 25), ("right", 40)):
            axes = flexion_axes(skeleton.rest_joints, side)
            for slot in (0, 3, 6, 9):
                rot[:, start + slot] = np.radians(angle) * axes[slot]
        return rot

    angle = brentq(lambda a: features(posed(a), "left").bend_deg[0, 1] - FLEXED_MIN_DEG, 20, 170)
    clip = base.replace(rotations=posed(angle))
    aug = HandshapeJitter(
        ranges={
            "thumb_open_sigma_deg": 300.0,
            "thumb_closed_sigma_deg": 300.0,
            "thumb_twist_sigma_deg": 300.0,
            "nonselected_abduction_sigma_deg": 300.0,
            "selected_abduction_sigma_deg": 300.0,
            "max_redraws": 0,
            "feature_margin_deg": 0.0,
        }
    )
    draw = sample(aug, clip, 0)
    assert draw["fallback"] == "no_valid_redraw"
    out = aug.apply(clip, draw, make_ctx())
    assert np.array_equal(out.rotations, clip.rotations, equal_nan=True)


def test_missing_hand_skipped():
    clip = synthetic_clip(frames=6)
    hand_valid = clip.hand_valid.copy()
    hand_valid[:, 1] = False
    clip = clip.replace(hand_valid=hand_valid)
    aug = HandshapeJitter()
    draw = sample(aug, clip, 5)
    assert not draw.get("fallback")
    out = aug.apply(clip, draw, make_ctx())
    assert np.array_equal(out.rotations[:, 40:55], clip.rotations[:, 40:55])
    assert not np.array_equal(out.rotations[:, 25:40], clip.rotations[:, 25:40])


def test_unknown_range_key_rejected():
    with pytest.raises(ValueError):
        FingerCoupledNoise(ranges={"nope": 1.0})
    with pytest.raises(ValueError):
        HandshapeJitter(ranges={"nope": 1.0})


def test_handshape_jitter_rejects_bad_ranges():
    with pytest.raises(ValueError, match="nonselected_cap_deg"):
        HandshapeJitter({"nonselected_cap_deg": -1.0})
    with pytest.raises(ValueError, match="drift_fraction"):
        HandshapeJitter({"drift_fraction": 1.5})
    HandshapeJitter({"selected_cap_deg": 0.0, "selected_flexion_sigma_deg": 3.0})


HINGE_SLOTS = [FINGER_SLOTS[name][1:] for name in FINGERS[1:]]  # PIP, DIP


def test_handshape_jitter_hinge_joints_have_no_twist_or_abduction():
    clip = synthetic_clip(frames=6)
    aug = HandshapeJitter()
    for seed in range(20):
        draw = sample(aug, clip, seed)
        for side in ("left", "right"):
            off = np.asarray(draw["offsets_deg"][side])
            for slots in HINGE_SLOTS:
                for slot in slots:
                    assert off[slot, 1] == 0.0 and off[slot, 2] == 0.0
            for name in FINGERS[1:]:
                assert off[FINGER_SLOTS[name][0], 1] == 0.0  # MCP twist
            assert off[13, 1] == off[13, 2] == off[14, 1] == off[14, 2] == 0.0  # thumb MCP, IP


def test_handshape_jitter_dip_follows_pip():
    clip = synthetic_clip(frames=6)
    aug = HandshapeJitter()
    res = 2.0 * aug.ranges["dip_residual_sigma_deg"]
    for seed in range(20):
        draw = sample(aug, clip, seed)
        if draw.get("fallback"):
            continue
        off = np.asarray(draw["offsets_deg"]["left"])
        for name in FINGERS[1:]:
            _, pip, dip = FINGER_SLOTS[name]
            ratio = 0.57 if name == "pinky" else 0.75
            assert abs(off[dip, 0] - ratio * off[pip, 0]) <= res * draw["scale"] + 1e-9


def pose_finger_bend(base, bend_target, side_starts=(("left", 25), ("right", 40))):
    skeleton = get_skeleton()

    def posed(angle):
        rot = base.rotations.copy()
        for side, start in side_starts:
            axes = flexion_axes(skeleton.rest_joints, side)
            for slot in (3, 4, 5):  # middle finger
                rot[:, start + slot] = np.radians(angle / 3.0) * axes[slot]
        return rot

    angle = brentq(lambda a: features(posed(a), "left").bend_deg[0, 2] - bend_target, 1, 300)
    return base.replace(rotations=posed(angle))


def test_handshape_jitter_finger_near_boundary_does_not_flex():
    clip = pose_finger_bend(zero_clip(frames=3), FLEXED_MIN_DEG + 4.0)
    assert bend_margins(features(clip, "left"))[2] < 10.0
    aug = HandshapeJitter()
    for seed in range(10):
        draw = sample(aug, clip, seed)
        off = np.asarray(draw["offsets_deg"]["left"])
        mid = FINGER_SLOTS["middle"]
        assert off[mid[0], 0] == 0.0 and off[mid[1], 0] == 0.0
        assert abs(off[mid[2], 0]) <= 2.0 * aug.ranges["dip_residual_sigma_deg"]


def test_handshape_jitter_drift():
    clip = synthetic_clip(frames=40)
    off = HandshapeJitter(ranges={"drift_fraction": 0.0})
    assert "drift_deg" not in sample(off, clip, 3)
    aug = HandshapeJitter(ranges={"drift_fraction": 1.0})
    draw = sample(aug, clip, 3)
    assert not draw.get("fallback")
    json.dumps(draw)
    assert np.asarray(draw["drift_deg"]["left"]).shape == (40, 5)
    out = aug.apply(clip, draw, make_ctx())
    for side in ("left", "right"):
        d = np.asarray(draw["drift_deg"][side])
        feats = features(clip, side)
        margins = bend_margins(feats)
        sel = selected_fingers(feats)
        r = aug.ranges
        for f, name in enumerate(FINGERS):
            if name == "thumb":
                key = (
                    "thumb_open_sigma_deg" if draw["thumb_open"][side] else "thumb_closed_sigma_deg"
                )
                cap = 2.0 * r[key] * draw["scale"]
            else:
                cap = r["selected_cap_deg" if sel[f] else "nonselected_cap_deg"]
                if np.isfinite(margins[f]):
                    cap = min(cap, max(0.0, margins[f] - r["boundary_margin_deg"]))
                cap *= draw["scale"]
            assert np.abs(d[:, f]).max() <= r["drift_fraction"] * cap + 1e-9, name
            if cap > 0:
                assert np.ptp(d[:, f]) > 0.0, name  # drifts over the frames
        assert not features_changed(features(clip, side), features(out, side))
    assert not np.array_equal(out.rotations, clip.rotations, equal_nan=True)


def test_handshape_jitter_accepted_draws_preserve_handshape():
    skeleton = get_skeleton()
    base = zero_clip(frames=8)
    rot = base.rotations.copy()
    for side, start in (("left", 25), ("right", 40)):
        axes = flexion_axes(skeleton.rest_joints, side)
        for slot in (3, 4, 5, 6, 7, 8, 9, 10, 11):  # middle, pinky, ring curled
            rot[:, start + slot] = np.radians(60.0) * axes[slot]
    clip = base.replace(rotations=rot)
    aug = HandshapeJitter(ranges={"drift_fraction": 0.5})
    used = 0
    for seed in range(15):
        draw = sample(aug, clip, seed)
        json.dumps(draw)
        if draw.get("fallback"):
            continue
        used += 1
        out = aug.apply(clip, draw, make_ctx())
        for side in ("left", "right"):
            assert handshape_preserved(features(clip, side), features(out, side), 5.0)
    assert used >= 8


def test_handshape_jitter_records_redraws_and_scale():
    draw = sample(HandshapeJitter(), synthetic_clip(frames=6), 2)
    assert draw["scale"] == 0.5 ** draw["redraws"]
    assert "thumb_open" in draw and set(draw["thumb_open"]) == {"left", "right"}


def thumb_rot(side, flex=0.0, across_deg=0.0):
    skeleton = get_skeleton()
    offsets = np.zeros((15, 3))
    offsets[12] = (flex, 0.0, across_deg)
    offsets[13, 0] = flex
    return apply_finger_offsets(np.zeros((1, 55, 3)), skeleton.rest_joints, side, offsets)


def test_thumb_flexed_toward_palm_raises_palm_distance():
    for side in ("left", "right"):
        rest = features(np.zeros((1, 55, 3)), side)
        flexed = features(thumb_rot(side, flex=60.0), side)
        assert flexed.thumb_palm_mm[0] > rest.thumb_palm_mm[0] + 5.0, side
        assert np.isfinite(flexed.thumb_across[0])


def test_thumb_across_class_flips_when_moved_over_the_palm():
    found = False
    for side in ("left", "right"):
        rest = features(np.zeros((1, 55, 3)), side)
        for sign in (1.0, -1.0):
            moved = features(thumb_rot(side, flex=60.0, across_deg=sign * 60.0), side)
            if abs(moved.thumb_across[0] - rest.thumb_across[0]) > 0.3:
                found = True
                assert feature_signature(rest)[4] != feature_signature(moved)[4]
    assert found


def test_signature_has_five_elements_and_tracks_thumb_class():
    a = fake(100.0, palm=-10.0, across=0.0)
    b = fake(100.0, palm=10.0, across=0.5)
    assert len(feature_signature(a)) == 5
    assert feature_signature(a)[3:] == (False, False)
    assert feature_signature(b)[3:] == (True, True)
    assert feature_signature(a) != feature_signature(b)


def test_handshape_preserved_catches_near_threshold_drift():
    before, after = fake(38.0), fake(44.0)
    assert not features_changed(before, after)  # within the per-frame margin
    assert not handshape_preserved(before, after)  # but the clip-level class moved
    assert handshape_preserved(before, fake(38.0))


def test_bend_margins():
    bend = np.array([20.0, 38.0, 75.0, 120.0, np.nan])
    margins = bend_margins(fake(bend))
    assert np.allclose(margins[:4], [20.0, 2.0, 35.0, 10.0])
    assert np.isnan(margins[4])


def test_lowpass_noise_rejects_low_fps_and_is_unit_scale():
    from kinetic_augment.augmentations.ranges import lowpass_noise

    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="fps"):
        lowpass_noise(rng, 10, 2, fps=4.0, cutoff_hz=2.0)
    noise = lowpass_noise(rng, 3000, 3, fps=30.0, cutoff_hz=1.0)
    assert noise.shape == (3000, 3)
    assert 0.5 < noise.std() < 1.5


def test_handshape_jitter_tiny_cap_is_fast():
    import time

    clip = pose_finger_bend(zero_clip(frames=3), FLEXED_MIN_DEG + 10.0 + 1e-6)
    aug = HandshapeJitter()
    started = time.time()
    for seed in range(5):
        draw = sample(aug, clip, seed)
        mid = FINGER_SLOTS["middle"]
        assert abs(draw["offsets_deg"]["left"][mid[0]][0]) < 1e-3
    assert time.time() - started < 30.0


def test_handshape_jitter_drift_with_unmeasured_valid_hand():
    clip = synthetic_clip(frames=6)
    rot = np.array(clip.rotations, dtype=np.float64, copy=True)
    rot[:, 25:40] = np.nan  # left hand is valid but has no finite rotations
    clip = clip.replace(rotations=rot)
    aug = HandshapeJitter(ranges={"drift_fraction": 1.0})
    draw = sample(aug, clip, 3)
    out = aug.apply(clip, draw, make_ctx())
    assert out.rotations.shape == clip.rotations.shape
    assert np.array_equal(out.rotations[:, 25:40], clip.rotations[:, 25:40], equal_nan=True)
