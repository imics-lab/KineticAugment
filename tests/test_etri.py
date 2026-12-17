"""ETRI loader, cache, per-group errors and report (synthetic data; one model-backed test)."""

import json
from pathlib import Path

import numpy as np
import pytest

from kinetic_augment.augmentations.clip import SceneTransform
from kinetic_augment.augmentations.contact import ContactWindow, build_track, contact_windows
from kinetic_augment.augmentations.etri import (
    ARM_BAR_M,
    DEFAULT_LANDMARKS,
    EtriInputs,
    arm_world_errors,
    build_etri_clip,
    etri_clip_ids,
    load_cache,
    load_etri_inputs,
    observed_frames,
    round_trip_errors,
    save_cache,
    write_report,
)
from kinetic_augment.augmentations.outputs import ClipOutputs, build_outputs
from kinetic_augment.augmentations.tier1 import WeakCamera
from kinetic_augment.body_model.face_observations import FaceClip, save_face_clip
from kinetic_augment.body_model.hand_observations import HandClip, save_hand_clip
from tests.hand_assets import MODEL_DIR, requires_mano, requires_smplx

T = 6
W, H = 200, 100


def _inputs(visibility=None, present=True):
    rng = np.random.default_rng(1)
    pose_world = rng.normal(0.0, 0.3, (T, 33, 3))
    pose_image = np.concatenate([rng.uniform(0.1, 0.9, (T, 33, 2)), np.zeros((T, 33, 1))], -1)
    hand_world = rng.normal(0.0, 0.05, (T, 2, 21, 3)) + np.array([0.3, 0.0, 0.0])
    hand_image = np.concatenate([rng.uniform(0.1, 0.9, (T, 2, 21, 2)), np.zeros((T, 2, 21, 1))], -1)
    hands = HandClip(
        world=hand_world.astype(np.float32),
        image=hand_image.astype(np.float32),
        present=np.full((T, 2), present),
        handedness_score=np.full((T, 2), 0.9, dtype=np.float32),
        label_agrees=np.ones((T, 2), bool),
        unassigned=np.zeros(T, dtype=np.int8),
        pose_world=pose_world,
        pose_image=pose_image,
        pose_visibility=np.ones((T, 33)) if visibility is None else visibility,
        timestamp_ms=np.arange(T) * 33.0,
        width=W,
        height=H,
        fps=30.0,
    )
    return EtriInputs("1", hands, None, None)


def _outputs(inputs, offset=None, observed=None, coarse=None, hands_offset=0.0):
    """Outputs equal to the inputs (world and image), plus ``offset`` (33, 3) metres."""
    h = inputs.hands
    world = np.array(h.pose_world, dtype=np.float64)
    image = np.array(h.pose_image, dtype=np.float64)[..., :2]
    if offset is not None:
        world = world + offset
    return ClipOutputs(
        pose_world=world,
        hands_world=np.array(h.world, dtype=np.float64) + hands_offset,
        face_world=np.zeros((T, 478, 3)),
        head_world=np.zeros((T, 3)),
        blendshapes=np.zeros((T, 52)),
        blendshape_names=(),
        pose_image=image,
        hands_image=np.array(h.image, dtype=np.float64)[..., :2],
        face_image=None,
        hand_valid=np.ones((T, 2), bool),
        face_valid=np.zeros(T, bool),
        body_ok=np.ones(T, bool),
        times_s=np.arange(T) / 30.0,
        vertices=None,
        pose_observed=np.ones((T, 33), bool) if observed is None else observed,
        pose_coarse=np.zeros((T, 33), bool) if coarse is None else coarse,
    )


FRAMES = np.arange(T)


def test_round_trip_errors_on_synthetic_outputs():
    inputs = _inputs()
    offset = np.zeros((33, 3))
    offset[25:33, 0] = 0.01  # legs
    errs = round_trip_errors(_outputs(inputs, offset), inputs, FRAMES, "full")
    assert np.isclose(errs["legs"].world_median_m, 0.01)
    assert errs["arms"].world_median_m == 0 and errs["torso"].world_median_m == 0
    assert errs["legs"].points == T * 8
    assert errs["arms"].image_median_px == 0


def test_hands_group_subtracts_each_wrist():
    inputs = _inputs()
    # A common shift moves both wrist and fingers: the wrist-relative error stays zero.
    errs = round_trip_errors(_outputs(inputs, hands_offset=0.5), inputs, FRAMES, "full")
    assert errs["hands"].world_median_m < 1e-6 and errs["hands"].points == T * 2 * 21


def test_errors_skip_unobserved_and_low_visibility_rows():
    visibility = np.ones((T, 33))
    visibility[:, 15] = 0.2  # left wrist not visible in the input
    inputs = _inputs(visibility)
    observed = np.ones((T, 33), bool)
    observed[:, 13] = False  # left elbow not placed by the readback
    offset = np.zeros((33, 3))
    offset[[13, 15]] = 1.0  # large error on exactly those two rows
    errs = round_trip_errors(_outputs(inputs, offset, observed), inputs, FRAMES, "full")
    assert errs["arms"].world_median_m == 0
    assert errs["arms"].points == T * 2  # rows 14 and 16 only


def test_head_is_reported_over_coarse_rows_and_dropped_when_none():
    inputs = _inputs()
    observed = np.ones((T, 33), bool)
    observed[:, :11] = False
    coarse = np.zeros((T, 33), bool)
    offset = np.zeros((33, 3))
    offset[:11, 1] = 0.05
    out = _outputs(inputs, offset, observed, coarse)
    assert "head" not in round_trip_errors(out, inputs, FRAMES, "full")
    coarse[:, :11] = True
    head = round_trip_errors(_outputs(inputs, offset, observed, coarse), inputs, FRAMES, "full")[
        "head"
    ]
    assert np.isclose(head.world_median_m, 0.05) and head.points == T * 11


def test_arm_world_errors_pools_the_arm_bar_rows():
    inputs = _inputs()
    offset = np.zeros((33, 3))
    offset[11:17, 2] = 0.02
    err = arm_world_errors(_outputs(inputs, offset), inputs, FRAMES)
    assert len(err) == T * 6 and np.allclose(err, 0.02)


def test_observed_frames_counts_limbs():
    inputs = _inputs()
    observed = np.ones((T, 33), bool)
    observed[:2, 27] = False  # left leg not observed on 2 frames
    observed[:, 16] = False  # right arm never
    observed[:3, 24] = False  # right hip missing on 3 frames: not pelvis rooted
    out = _outputs(inputs, observed=observed)
    out = ClipOutputs(**{**out.__dict__, "hand_valid": np.array([[True, False]] * T)})
    counts = observed_frames(out)
    assert counts["left arm"] == T and counts["right arm"] == 0
    assert counts["left leg"] == T - 2 and counts["right leg"] == T - 3
    assert counts["left hand"] == T and counts["right hand"] == 0
    assert counts["pelvis rooted"] == T - 3


def _windows():
    boxes = np.full((3, 4), np.nan)
    boxes[1] = [0.1, 0.2, 0.3, 0.4]
    return [
        ContactWindow("left", "object", 1, 3, 0.8, boxes),
        ContactWindow("right", "body", 2, 4, 0.5, np.full((3, 4), np.nan)),
    ]


def test_cache_round_trip(tmp_path):
    inputs = _inputs()
    outputs = _outputs(inputs)
    windows = _windows()
    track = build_track(None, inputs.hands.pose_image, inputs.hands.pose_visibility, W, H, T)
    track = type(track)(**{**track.__dict__, "windows": tuple(windows)})
    camera = WeakCamera((0.5, 0.5), np.full((T, 2), 0.1), 0.0, np.linspace(0.9, 1.1, T))

    class Clip:
        rotations = np.zeros((T, 55, 3))
        transl = np.zeros((T, 3))
        betas = np.zeros(300)
        rest_joints = np.zeros((55, 3))
        body_ok = np.ones(T, bool)
        hand_valid = np.ones((T, 2), bool)
        times_s = np.arange(T) / 30.0
        fps = 30.0
        contact = track

    Clip.camera = camera

    class Result:
        frames = FRAMES

    save_cache(tmp_path / "1_full.npz", Clip, outputs, Result)
    data = load_cache(tmp_path / "1_full.npz")
    assert np.array_equal(data["pose_observed"], outputs.pose_observed)
    assert np.array_equal(data["pose_world"], outputs.pose_world)
    assert np.array_equal(data["camera_frame_scale"], camera.frame_scale)
    assert np.array_equal(data["frames"], FRAMES)
    back = [ContactWindow.from_json(w) for w in json.loads(data["contact_windows_json"])]
    assert [w.to_json() for w in back] == [w.to_json() for w in windows]
    assert json.loads(data["contact_raw_json"]) == [None] * T


def _row(delta=0.0, contact=None):
    group = {"world_median_m": 0.02, "image_median_px": 3.0, "points": 10}
    return {
        "clip_id": "1",
        "full": {"arms": group},
        "arms": {"arms": group},
        "arm_bar_delta_m": delta,
        "observed_frames": {"left arm": 5},
        "contact_windows": 2,
        "contact": contact,
    }


def test_report_says_unverified_without_labels(tmp_path):
    md, js = write_report([_row(contact={"verified": False})], tmp_path)
    assert "contact: unverified (no labels)" in md.read_text()
    assert json.loads(js.read_text())["clips"][0]["clip_id"] == "1"


def test_report_flags_arm_bar_excess(tmp_path):
    md, js = write_report([_row(delta=0.015), _row(delta=0.004)], tmp_path)
    clips = json.loads(js.read_text())["clips"]
    assert [c["arm_bar"] for c in clips] == ["EXCEEDS", "PASS"]
    assert clips[0]["arm_bar_delta_m"] == 0.015 and 0.015 > ARM_BAR_M
    assert "EXCEEDS" in md.read_text()


def test_report_shows_verified_comparison(tmp_path):
    contact = {
        "verified": True, "labels": 3, "rule": 2, "matched": 1, "missed": 2,
        "false_contacts": 1, "kind_mismatch": 0, "start_error_s": [0.1], "end_error_s": [-0.2],
    }  # fmt: skip
    md, _ = write_report([_row(contact=contact)], tmp_path)
    text = md.read_text()
    assert "3 labels" in text and "2 missed" in text and "unverified" not in text


def _write_inputs(tmp_path):
    inputs = _inputs()
    save_hand_clip(tmp_path / "1_RGB_hands.npz", inputs.hands)
    face = FaceClip(
        landmarks=np.zeros((T, 478, 3), dtype=np.float32),
        blendshapes=np.zeros((T, 52), dtype=np.float32),
        head_matrix=np.tile(np.eye(4, dtype=np.float32), (T, 1, 1)),
        valid=np.zeros(T, bool),
        timestamp_ms=np.arange(T) * 33.0,
        width=W, height=H, fps=30.0,
    )  # fmt: skip
    save_face_clip(tmp_path / "1_RGB_face.npz", face)
    return inputs


def test_build_track_without_hands23_json(tmp_path):
    _write_inputs(tmp_path)
    loaded = load_etri_inputs("1", tmp_path, tmp_path / "missing")
    assert loaded.hands23 is None and etri_clip_ids(tmp_path) == ["1"]
    h = loaded.hands
    track = build_track(loaded.hands23, h.pose_image, h.pose_visibility, h.width, h.height, T)
    world = np.asarray(h.pose_world, dtype=np.float64)
    assert contact_windows(track, world[:, [15, 16]], world[:, 0], h.fps) == ()


def test_clip_ids_sort_by_length_then_text(tmp_path):
    for n in ("10", "2", "1", "29", "24"):
        (tmp_path / f"{n}_RGB_hands.npz").write_bytes(b"")
    assert etri_clip_ids(tmp_path) == ["1", "2", "10", "24", "29"]


@requires_smplx
@requires_mano
@pytest.mark.skipif(not (DEFAULT_LANDMARKS / "1_RGB_hands.npz").exists(), reason="ETRI clip absent")
def test_build_etri_clip_runs_full_mode_on_clip_1():
    from kinetic_augment.body_model.face_pipeline import load_face_models

    models = load_face_models(MODEL_DIR)
    clip, result = build_etri_clip(load_etri_inputs("1"), models, frames=np.arange(20))
    out = build_outputs(clip, models.skeleton)
    assert clip.body_mode == "full" and result.pelvis_rooted.all()
    assert np.isfinite(out.pose_world[clip.body_ok]).all() and out.pose_image is not None
    assert clip.contact is not None and len(clip.contact.raw) == 20
