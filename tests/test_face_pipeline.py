"""Tests for the clip pipeline: hand-near-face and a real pilot clip end to end."""

from pathlib import Path

import numpy as np
import pytest

from kinetic_augment.body_model.face_pipeline import hand_near_face
from tests.face_assets import MODEL_DIR, requires_face_assets

REPO = Path(__file__).resolve().parents[1]
CLIP = REPO / "data" / "test_output" / "01991"


def face_box(lo=100.0, hi=200.0):
    face = np.full((478, 3), np.nan)
    face[:4] = [[lo, lo, 0], [hi, lo, 0], [hi, hi, 0], [lo, hi, 0]]
    return face


def test_hand_near_face_detects_overlap_and_containment():
    square = lambda c, r: np.array([[c - r, c - r], [c + r, c - r], [c + r, c + r], [c - r, c + r]])
    face = face_box()
    assert hand_near_face(face, [square(150.0, 10.0)], pad=5.0)  # hand inside the face box
    assert hand_near_face(face, [square(150.0, 500.0)], pad=5.0)  # hand covers the whole face
    assert hand_near_face(face, [square(208.0, 4.0)], pad=5.0)  # within the padding
    assert not hand_near_face(face, [square(400.0, 10.0)], pad=5.0)
    assert not hand_near_face(face, [], pad=5.0)


@requires_face_assets
def test_run_clip_on_pilot_frames(tmp_path):
    hands_path, face_path = Path(f"{CLIP}_hands.npz"), Path(f"{CLIP}_face.npz")
    if not (hands_path.exists() and face_path.exists()):
        pytest.skip("pilot hand/face clips absent")
    from kinetic_augment.body_model.face_observations import load_face_clip
    from kinetic_augment.body_model.face_pipeline import (
        load_face_models,
        run_clip,
        save_face_features,
    )
    from kinetic_augment.body_model.face_stream import transform_points
    from kinetic_augment.body_model.hand_observations import load_hand_clip

    hands, face = load_hand_clip(hands_path), load_face_clip(face_path)
    models = load_face_models(MODEL_DIR)
    result = run_clip(hands, face, models, frames=np.arange(0, 20))
    unattached = run_clip(hands, face, models, frames=np.arange(0, 20), attach_face_stream=False)
    assert len(result.head_fits) == 20 and result.rotations.shape == (20, 55, 3)
    np.testing.assert_array_equal(result.rotations, unattached.rotations)
    np.testing.assert_array_equal(result.transl, unattached.transl)
    for attached_geometry, original_geometry in zip(result.geometry, unattached.geometry):
        if attached_geometry is None or original_geometry is None:
            assert attached_geometry is original_geometry
        else:
            np.testing.assert_allclose(
                attached_geometry.distance, original_geometry.distance, equal_nan=True
            )
            np.testing.assert_array_equal(attached_geometry.region, original_geometry.region)
    assert result.face_attachment_valid.any()
    for i in np.flatnonzero(result.face_attachment_valid):
        world = transform_points(result.face_stream_local[i], result.head_transform[i])
        pixels = transform_points(world, np.linalg.inv(result.face_pixel_to_world[i]))
        np.testing.assert_allclose(pixels, result.face_pixels[i], atol=1e-6, rtol=0.0)
    assert result.face_pixels.dtype == np.float64
    valid = [f for f in result.head_fits if f.valid]
    assert len(valid) >= 15
    assert np.median([f.rms_fraction for f in valid]) < 0.15
    save_face_features(tmp_path / "x_face_features.npz", result, face)
    data = np.load(tmp_path / "x_face_features.npz")
    assert data["distance"].shape == (20, 2, 7)
    assert data["blendshapes"].shape == (20, 52)
    for key in ("image_distance", "image_overlap", "image_region", "image_subregion", "image_near"):
        assert data[key].shape == (20, 2, 7), key
    for key in ("head_scale_px_per_m", "head_camera_rotation_deg"):
        assert data[key].shape == (20,), key
    on_valid = np.array([f.valid and (f.rigid_weights > 0).sum() >= 3 for f in result.head_fits])
    assert on_valid.sum() >= 15
    rotation = data["head_camera_rotation_deg"]
    assert np.isfinite(rotation[on_valid]).all()
    assert np.isfinite(data["head_scale_px_per_m"][on_valid]).all()
    absent = np.isnan(data["image_distance"])
    assert (data["image_region"][absent] == -1).all() and not data["image_overlap"][absent].any()
    print("median head_camera_rotation_deg:", np.median(rotation[on_valid]))


def test_geometry_mask_without_head_requirement():
    from kinetic_augment.body_model.face_pipeline import geometry_valid_mask

    args = (False, True, [True, True], [False, False], [False, False])
    assert geometry_valid_mask(*args, require_head=False).tolist() == [True, True]
    assert geometry_valid_mask(*args).tolist() == [False, False]


def _load_pilot():
    hands_path, face_path = Path(f"{CLIP}_hands.npz"), Path(f"{CLIP}_face.npz")
    if not (hands_path.exists() and face_path.exists()):
        pytest.skip("pilot hand/face clips absent")
    from kinetic_augment.body_model.face_observations import load_face_clip
    from kinetic_augment.body_model.face_pipeline import load_face_models
    from kinetic_augment.body_model.hand_observations import load_hand_clip

    return load_hand_clip(hands_path), load_face_clip(face_path), load_face_models(MODEL_DIR)


@requires_face_assets
def test_full_mode_on_sign_clip_falls_back_and_keeps_arms():
    from dataclasses import replace

    from kinetic_augment.body_model.face_pipeline import run_clip

    hands, face, models = _load_pilot()
    # The pilot clip's hips happen to be visible; sign video usually is not, so hide them.
    visibility = hands.pose_visibility.copy()
    visibility[:, [23, 24]] = 0.0
    hands = replace(hands, pose_visibility=visibility)
    span = np.arange(0, 20)
    arms = run_clip(hands, face, models, frames=span)
    full = run_clip(hands, face, models, frames=span, body_mode="full")
    assert full.body_mode == "full" and arms.body_mode == "arms" and arms.pose_placed is None
    # The hips are unreliable on every frame, so every frame falls back to the arms-mode fit and no
    # frame is pelvis-rooted.
    assert not full.pelvis_rooted.any()
    ok = full.body_ok
    assert ok.any() and np.array_equal(ok, arms.body_ok)
    arm_joints = list(range(16, 22))
    assert np.allclose(full.rotations[ok][:, arm_joints], arms.rotations[ok][:, arm_joints])
    assert np.allclose(full.transl[ok], arms.transl[ok])
    assert not full.pose_placed[ok][:, 23:].any()
    assert full.pose_coarse[ok][:, :11].any()


@requires_face_assets
def test_full_mode_keeps_hands_without_a_face():
    from dataclasses import replace

    from kinetic_augment.body_model.face_pipeline import run_clip

    hands, face, models = _load_pilot()
    faceless = replace(
        face,
        landmarks=np.full_like(face.landmarks, np.nan),
        valid=np.zeros_like(face.valid),
    )
    span = np.arange(0, 20)
    full = run_clip(hands, faceless, models, frames=span, body_mode="full")
    arms = run_clip(hands, faceless, models, frames=span)
    assert not arms.geometry_valid.any()
    present = hands.present[span]
    assert present.any() and full.geometry_valid[present].any()
    # With no face the body fit's coarse neck and head survive (arms mode zeroes them).
    coarse = full.pose_coarse[:, 0] & full.body_ok
    assert coarse.any() and np.abs(full.rotations[coarse][:, [12, 15]]).max() > 0
    assert not np.abs(arms.rotations[arms.body_ok][:, [12, 15]]).any()
    assert not np.abs(full.rotations[full.body_ok][:, 22]).any()  # jaw at rest


@requires_face_assets
def test_unknown_body_mode_raises():
    from kinetic_augment.body_model.face_pipeline import run_clip

    hands, face, models = _load_pilot()
    with pytest.raises(ValueError, match="body_mode"):
        run_clip(hands, face, models, frames=np.arange(0, 2), body_mode="legs")


@requires_face_assets
def test_full_mode_mixes_pelvis_rooted_and_fallback_frames(monkeypatch):
    from dataclasses import replace

    from kinetic_augment.body_model import face_pipeline
    from kinetic_augment.body_model.face_pipeline import run_clip

    # Full mode fits its own body shape (torso and legs too); record that it asks for it, then
    # fit both modes on the arms shape so fallback frames can be compared with arms mode exactly.
    modes = []
    arms_shape = face_pipeline.fit_shape

    def same_shape(pose, ok, skeleton, body="arms"):
        modes.append(body)
        return arms_shape(pose, ok, skeleton)

    monkeypatch.setattr(face_pipeline, "fit_shape", same_shape)
    hands, face, models = _load_pilot()
    span = np.arange(0, 21)
    hidden = span % 3 == 0  # hips unreliable on every third frame only
    visibility = hands.pose_visibility.copy()
    for t in span[hidden]:
        visibility[t, [23, 24]] = 0.0
    hands = replace(hands, pose_visibility=visibility)
    arms = run_clip(hands, face, models, frames=span)
    full = run_clip(hands, face, models, frames=span, body_mode="full")
    assert modes == ["arms", "full"]
    assert full.body_ok.all()
    np.testing.assert_array_equal(full.pelvis_rooted, ~hidden)
    arm_joints = list(range(16, 22))
    assert np.allclose(full.rotations[hidden][:, arm_joints], arms.rotations[hidden][:, arm_joints])
    assert np.allclose(full.transl[hidden], arms.transl[hidden])
    assert not full.pose_placed[hidden][:, 23:].any()
    # The pilot clip's legs are not visible, so only the hips are placed on pelvis-rooted frames.
    assert full.pose_placed[~hidden][:, [23, 24]].all()
