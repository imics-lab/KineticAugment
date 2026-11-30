"""Week-4 report measures: identity, a known wrist move, and the unaligned key set."""

import dataclasses

import numpy as np
import pytest

from kinetic_augment.augmentations import report
from kinetic_augment.augmentations.outputs import ClipOutputs, build_outputs
from kinetic_augment.augmentations.report import ALIGNED_ONLY, measure
from tests.clip_fixtures import get_skeleton, synthetic_clip
from tests.hand_assets import requires_smplx


def base_outputs():
    return build_outputs(synthetic_clip(frames=20), get_skeleton())


@requires_smplx
def test_measure_identity_zero():
    base = base_outputs()
    out = measure(base, base, aligned=True)
    assert out["wrist_moved_mm_max"] == 0.0
    assert out["bone_length_change_mm_max"] == 0.0
    assert out["face_rigidity_mm"] == 0.0
    assert out["jitter_ratio"] == pytest.approx(1.0)
    assert np.isfinite(out["hand_face_cm_min"])
    assert 0.0 <= out["in_frame_pct"] <= 100.0


@requires_smplx
def test_measure_detects_wrist_move():
    base = base_outputs()
    hands = base.hands_world.copy()
    hands[:, 0] += np.array([0.01, 0.0, 0.0])  # the left hand, 1 cm
    pose = base.pose_world.copy()
    pose[:, 15] += np.array([0.01, 0.0, 0.0])
    aug = dataclasses.replace(base, hands_world=hands, pose_world=pose)
    out = measure(base, aug, aligned=True)
    assert out["wrist_moved_mm_max"] == pytest.approx(10.0, abs=1e-6)
    assert out["bone_length_change_mm_max"] > 0.0  # the forearm bone 13-15 changed


@requires_smplx
def test_measure_unaligned_skips_frame_keys():
    base = base_outputs()
    out = measure(base, base, aligned=False)
    assert not set(ALIGNED_ONLY) & set(out)
    assert {"jitter_ratio", "face_rigidity_mm", "hand_face_cm_min", "in_frame_pct"} <= set(out)


@requires_smplx
def test_in_frame_pct_reads_x_and_y_only():
    base = base_outputs()

    def place(image, z):
        out = np.full(image.shape, np.nan)
        out[..., :2] = 0.5  # every point in the middle of the frame
        out[..., 2] = z  # depth far outside [0, 1] must not count against the frame check
        return np.where(np.isnan(image), np.nan, out)

    aug = dataclasses.replace(
        base,
        pose_image=place(base.pose_image, 7.0),
        hands_image=place(base.hands_image, -3.0),
        face_image=place(base.face_image, 5.0),
    )
    assert measure(base, aug, aligned=False)["in_frame_pct"] == 100.0


def synthetic_outputs(frames=4):
    """A small `ClipOutputs` built directly: every point in frame, all parts present."""
    nan_pose = np.full((frames, 33, 3), np.nan)
    pose_image = nan_pose.copy()
    pose_image[:, 11:17] = 0.5
    return ClipOutputs(
        pose_world=np.zeros((frames, 33, 3)),
        hands_world=np.zeros((frames, 2, 21, 3)),
        face_world=np.zeros((frames, 478, 3)),
        head_world=np.zeros((frames, 3)),
        blendshapes=np.zeros((frames, 52)),
        blendshape_names=tuple(f"b{i}" for i in range(52)),
        pose_image=pose_image,
        hands_image=np.full((frames, 2, 21, 3), 0.5),
        face_image=np.full((frames, 478, 3), 0.5),
        hand_valid=np.ones((frames, 2), dtype=bool),
        face_valid=np.ones(frames, dtype=bool),
        body_ok=np.ones(frames, dtype=bool),
        times_s=np.arange(frames) / 25.0,
        vertices=None,
    )


def test_nanmax_all_missing_is_nan():
    assert np.isnan(report._nanmax(np.array([np.nan, np.nan])))
    assert np.isnan(report._nanmax(np.array([])))
    assert report._nanmax(np.array([np.nan, 2.0])) == 2.0


def test_in_frame_by_part_hand_lost_hidden_by_face():
    o = synthetic_outputs()
    hands = o.hands_image.copy()
    hands[:, 1, :, 0] = 1.5  # the right hand is entirely outside the frame
    o = dataclasses.replace(o, hands_image=hands)
    parts = report.in_frame_by_part(o)
    assert parts["right_hand"] == 0.0
    assert parts["face"] == 100.0
    assert parts["left_hand"] == 100.0
    assert parts["arms"] == 100.0
    assert report.measure(o, o, aligned=False)["in_frame_pct_right_hand"] == 0.0


def test_in_frame_by_part_absent_hand():
    o = synthetic_outputs()
    valid = o.hand_valid.copy()
    valid[:, 0] = False
    o = dataclasses.replace(o, hand_valid=valid)
    parts = report.in_frame_by_part(o)
    assert parts["left_hand"] is None
    assert parts["right_hand"] == 100.0
    assert np.isnan(report.measure(o, o, aligned=False)["in_frame_pct_left_hand"])


def test_measure_all_missing_is_nan_not_zero():
    o = synthetic_outputs()
    pose = np.full_like(o.pose_world, np.nan)
    hands = np.full_like(o.hands_world, np.nan)
    aug = dataclasses.replace(o, pose_world=pose, hands_world=hands)
    out = report.measure(o, aug, aligned=True)
    assert np.isnan(out["wrist_moved_mm_max"])
    assert np.isnan(out["bone_length_change_mm_max"])


def test_measure_keeps_old_keys():
    o = synthetic_outputs()
    out = report.measure(o, o, aligned=True)
    old = {
        "wrist_moved_mm_max",
        "bone_length_change_mm_max",
        "jitter_ratio",
        "face_rigidity_mm",
        "hand_face_cm_min",
        "in_frame_pct",
    }
    assert old <= set(out)
    assert {f"in_frame_pct_{p}" for p in ("left_hand", "right_hand", "face", "arms")} <= set(out)


@requires_smplx
def test_jitter_unavailable_is_nan():
    base = base_outputs()
    nan_pose = dataclasses.replace(base, pose_world=np.full_like(base.pose_world, np.nan))
    assert np.isnan(report._wrist_jitter(nan_pose))
    assert np.isnan(measure(base, nan_pose, aligned=False)["jitter_ratio"])
    assert np.isnan(measure(nan_pose, base, aligned=False)["jitter_ratio"])
