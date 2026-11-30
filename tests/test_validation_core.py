"""Tests for the validation package's core types (results, fingerprint, part helpers)."""

import dataclasses
import json

import numpy as np
import pytest

from kinetic_augment.augmentations.clip import ClipData, SceneTransform
from kinetic_augment.augmentations.outputs import ClipOutputs
from kinetic_augment.validation.results import (
    CheckResult,
    Status,
    compare_draws,
    to_jsonable,
    worst,
)
from kinetic_augment.validation.snapshots import PARTS, fingerprint, part_points


def small_clip(frames=3):
    return ClipData(
        clip_id="c",
        rotations=np.zeros((frames, 55, 3)),
        transl=np.zeros((frames, 3)),
        betas=np.zeros(300),
        rest_joints=np.zeros((55, 3)),
        face_local=np.zeros((frames, 478, 3)),
        face_valid=np.ones(frames, dtype=bool),
        blendshapes=np.zeros((frames, 52)),
        blendshape_names=tuple(f"b{i}" for i in range(52)),
        body_ok=np.ones(frames, dtype=bool),
        hand_valid=np.ones((frames, 2), dtype=bool),
        times_s=np.arange(frames) / 30.0,
        fps=30.0,
        camera=None,
        scene=SceneTransform(),
    )


def small_outputs(frames=4, image=True):
    pose = np.full((frames, 33, 3), np.nan)
    pose[:, 11:17] = 0.1
    return ClipOutputs(
        pose_world=pose,
        hands_world=np.ones((frames, 2, 21, 3)),
        face_world=np.ones((frames, 478, 3)),
        head_world=np.zeros((frames, 3)),
        blendshapes=np.zeros((frames, 52)),
        blendshape_names=tuple(f"b{i}" for i in range(52)),
        pose_image=pose.copy() if image else None,
        hands_image=np.ones((frames, 2, 21, 3)) if image else None,
        face_image=np.ones((frames, 478, 3)) if image else None,
        hand_valid=np.ones((frames, 2), dtype=bool),
        face_valid=np.ones(frames, dtype=bool),
        body_ok=np.ones(frames, dtype=bool),
        times_s=np.arange(frames) / 25.0,
        vertices=None,
    )


def test_worst_ordering():
    S = Status
    assert worst([]) == S.PASS
    assert worst([S.PASS, S.NOT_EVALUATED]) == S.NOT_EVALUATED
    assert worst([S.NOT_EVALUATED, S.REVIEW, S.PASS]) == S.REVIEW
    assert worst([S.REVIEW, S.FAIL, S.NOT_EVALUATED]) == S.FAIL
    assert S.NOT_EVALUATED.value == "NOT EVALUATED"


def test_check_result_nan_serialises_as_null():
    result = CheckResult("x", Status.FAIL, value=float("nan"), frames=[1])
    text = json.dumps(result.to_dict(), allow_nan=False)
    data = json.loads(text)
    assert data["value"] is None and data["status"] == "FAIL" and data["frames"] == [1]


def test_check_result_missing_value_needs_reason():
    with pytest.raises(AssertionError):
        CheckResult("x", Status.NOT_EVALUATED)
    CheckResult("x", Status.NOT_EVALUATED, reason="no camera")


def test_to_jsonable():
    out = to_jsonable({1: np.array([1.0, np.nan]), "t": (np.int64(2), np.float64(np.inf))})
    assert out == {"1": [1.0, None], "t": [2, None]}


def test_compare_draws_equal_and_mismatches():
    a = {"a": np.float64(1.0), "b": (1, 2)}
    assert compare_draws(a, {"a": 1.0 + 1e-12, "b": [1, 2]}) == []
    assert compare_draws({"a": 1.0}, {"a": 1.001}) != []
    assert compare_draws({"a": "x"}, {"a": "y"}) != []
    assert compare_draws({"a": [1, 2]}, {"a": [1, 2, 3]}) != []
    assert compare_draws({"a": 1}, {"b": 1}) != []
    assert compare_draws({"a": True}, {"a": 1}) != []
    assert compare_draws({"a": 1}, {"a": 2})[0].startswith("a:")


def test_fingerprint_stable_and_sensitive():
    clip = small_clip()
    assert fingerprint(clip) == fingerprint(clip)
    assert fingerprint(clip) == fingerprint(clip.replace())
    rot = clip.rotations.copy()
    rot[1, 3, 2] = 1e-9
    assert fingerprint(clip.replace(rotations=rot)) != fingerprint(clip)
    assert fingerprint(clip.replace(gloss="x")) != fingerprint(clip)
    assert fingerprint(clip.replace(scene=SceneTransform(mirror=True))) != fingerprint(clip)
    assert fingerprint(small_outputs()) == fingerprint(small_outputs())
    assert fingerprint(small_outputs()) != fingerprint(small_outputs(image=False))


def test_fingerprint_includes_field_names():
    @dataclasses.dataclass
    class A:
        x: np.ndarray

    @dataclasses.dataclass
    class B:
        y: np.ndarray

    arr = np.zeros(3)
    assert fingerprint(A(arr)) != fingerprint(B(arr))
    assert fingerprint({"a": 1, "b": (1.0, None)}) == fingerprint({"b": (1.0, None), "a": 1})


def test_part_points_masks_invalid_hand():
    out = small_outputs()
    hand_valid = out.hand_valid.copy()
    hand_valid[2, 0] = False
    out = dataclasses.replace(out, hand_valid=hand_valid)
    points, valid = part_points(out, "left_hand", "world")
    assert points.shape == (4, 21, 3) and valid.shape == (4, 21)
    assert not valid[2].any() and valid[1].all()
    assert part_points(out, "right_hand", "world")[1].all()


def test_part_points_arms_face_and_nan():
    out = small_outputs()
    pts, valid = part_points(out, "arms", "world")
    assert pts.shape == (4, 6, 3) and valid.all()
    face, fvalid = part_points(out, "face", "image")
    assert face.shape == (4, 478, 3) and fvalid.all()
    hands = out.hands_world.copy()
    hands[0, 1, 5] = np.nan
    out = dataclasses.replace(out, hands_world=hands)
    assert not part_points(out, "right_hand", "world")[1][0, 5]
    assert set(PARTS) == {"left_hand", "right_hand", "face", "arms"}


def test_part_points_no_camera_and_bad_args():
    out = small_outputs(image=False)
    assert part_points(out, "face", "image") == (None, None)
    with pytest.raises(ValueError):
        part_points(out, "leg", "world")
    with pytest.raises(ValueError):
        part_points(out, "face", "pixels")
