"""Finger and face checks (validation task 9b): entries pass on the synthetic and pilot clips,
injected faults FAIL."""

import dataclasses

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from kinetic_augment.augmentations.face import BLENDSHAPE_GROUPS, GROUP_REGIONS
from kinetic_augment.augmentations.handshape import (
    FINGER_SLOTS,
    FINGERS,
    HAND_START,
    flexion_axes,
)
from kinetic_augment.augmentations.outputs import build_outputs
from kinetic_augment.body_model.face_correspondence import RIGID
from kinetic_augment.validation import Status, checks
from tests.clip_fixtures import real_clip, synthetic_clip
from tests.hand_assets import requires_smplx
from tests.validation_helpers import make_snapshot

pytestmark = requires_smplx

NAMES = ("fingers.joint_coupled_noise", "fingers.handshape_jitter", "face.expression_jitter")


def _check(snapshot, ctx):
    return {r.name.split(".", 2)[-1]: r for r in checks.CHECKS[snapshot.name].check(snapshot, ctx)}


def _statuses(results):
    return {n: r.status for n, r in results.items()}


def _after(snapshot, ctx, **fields):
    after = snapshot.after.replace(**fields)
    return dataclasses.replace(
        snapshot, after=after, after_outputs=build_outputs(after, ctx.skeleton)
    )


def _turn_joints(clip, side, slots, degrees, flexion=True):
    """`clip.rotations` with `degrees` of flexion added on a hand's `slots` (test-side maths)."""
    rotations = clip.rotations.copy()
    axes = flexion_axes(clip.rest_joints, side)
    for slot in slots:
        j = HAND_START[side] + slot
        turn = Rotation.from_rotvec(np.radians(degrees) * axes[slot])
        rotations[:, j] = (turn * Rotation.from_rotvec(rotations[:, j])).as_rotvec()
    return rotations


def _missing_hand_clip():
    clip = synthetic_clip()
    hand_valid = clip.hand_valid.copy()
    hand_valid[4:9, 0] = False
    rotations = clip.rotations.copy()
    rotations[4:9, 25:40] = np.nan
    return clip.replace(hand_valid=hand_valid, rotations=rotations)


@pytest.mark.parametrize("name", NAMES)
def test_entries_registered(name):
    assert name in checks.CHECKS


def test_untouched_parts_declared():
    assert checks.CHECKS["fingers.joint_coupled_noise"].untouched == ("arms", "face", "blendshapes")
    assert checks.CHECKS["fingers.handshape_jitter"].untouched == ("arms", "face", "blendshapes")
    assert checks.CHECKS["face.expression_jitter"].untouched == ("arms", "left_hand", "right_hand")


@pytest.mark.parametrize("name", NAMES)
def test_entries_pass(name):
    snapshot, ctx = make_snapshot(name)
    results = checks.run_step(snapshot, ctx)
    assert not [r for r in results if r.status == Status.FAIL], results
    own = checks.CHECKS[name].check(snapshot, ctx)
    assert own and all(r.status == Status.PASS for r in own), own


def test_finger_noise_actually_rotates():
    snapshot, _ = make_snapshot("fingers.joint_coupled_noise")
    assert np.abs(snapshot.after.rotations - snapshot.before.rotations).max() > 1e-3


def test_finger_noise_wrong_angle():
    snapshot, ctx = make_snapshot("fingers.joint_coupled_noise")
    slot = FINGER_SLOTS["index"][0]
    rotations = _turn_joints(snapshot.after, "left", [slot], 3.0)
    results = _check(
        dataclasses.replace(snapshot, after=snapshot.after.replace(rotations=rotations)), ctx
    )
    assert results["joint_angles"].status == Status.FAIL


def test_finger_noise_wrong_sign():
    snapshot, ctx = make_snapshot(
        "fingers.joint_coupled_noise", draw_overrides={"mcp_deg": [2.0] * 5, "pip_deg": [1.0] * 5}
    )
    # the right hand flexed the wrong way: undo the applied flexion and apply its opposite
    rotations = _turn_joints(snapshot.after, "right", [FINGER_SLOTS["middle"][0]], -4.0)
    bad = dataclasses.replace(snapshot, after=snapshot.after.replace(rotations=rotations))
    assert _check(bad, ctx)["joint_angles"].status == Status.FAIL


def test_finger_noise_twist_is_a_fault():
    snapshot, ctx = make_snapshot("fingers.joint_coupled_noise")
    j = HAND_START["right"] + FINGER_SLOTS["ring"][1]
    rotations = snapshot.after.rotations.copy()
    rotations[:, j] = (
        Rotation.from_rotvec([0.0, 0.05, 0.0]) * Rotation.from_rotvec(rotations[:, j])
    ).as_rotvec()
    bad = dataclasses.replace(snapshot, after=snapshot.after.replace(rotations=rotations))
    assert _check(bad, ctx)["joint_angles"].status == Status.FAIL


def test_finger_noise_moves_face():
    snapshot, ctx = make_snapshot("fingers.joint_coupled_noise")
    face_local = snapshot.after.face_local.copy()
    face_local[:, 10] += 0.01
    bad = _after(snapshot, ctx, face_local=face_local)
    results = checks.run_step(bad, ctx)
    failed = [r.name for r in results if r.status == Status.FAIL]
    assert "fingers.joint_coupled_noise.untouched_parts.face" in failed


def test_hand_bone_length_fault():
    snapshot, ctx = make_snapshot("fingers.joint_coupled_noise")
    out = snapshot.after_outputs
    hands = out.hands_world.copy()
    hands[:, 0, 7] = hands[:, 0, 6] + 1.05 * (hands[:, 0, 7] - hands[:, 0, 6])
    bad = dataclasses.replace(snapshot, after_outputs=dataclasses.replace(out, hands_world=hands))
    assert _check(bad, ctx)["hand_bone_lengths"].status == Status.FAIL


@pytest.mark.parametrize("name", NAMES[:2])
def test_finger_checks_ignore_missing_hand(name):
    snapshot, ctx = make_snapshot(name, clip=_missing_hand_clip())
    results = checks.CHECKS[name].check(snapshot, ctx)
    assert all(r.status in (Status.PASS, Status.NOT_EVALUATED) for r in results), results


def test_handshape_jitter_changes_feature():
    snapshot, ctx = make_snapshot("fingers.handshape_jitter")
    slots = [s for slots in FINGER_SLOTS.values() for s in slots]
    rotations = _turn_joints(snapshot.after, "left", slots, 80.0)
    bad = dataclasses.replace(snapshot, after=snapshot.after.replace(rotations=rotations))
    assert _check(bad, ctx)["features_unchanged"].status == Status.FAIL


def test_handshape_offsets_beyond_truncation():
    snapshot, ctx = make_snapshot("fingers.handshape_jitter")
    offsets = {k: np.array(v) for k, v in snapshot.draw["offsets_deg"].items()}
    offsets["left"][0, 0] = 90.0
    bad = dataclasses.replace(
        snapshot,
        draw={**snapshot.draw, "offsets_deg": {k: v.tolist() for k, v in offsets.items()}},
    )
    assert _check(bad, ctx)["offsets_within_truncation"].status == Status.FAIL
    results = checks.CHECKS[bad.name].bounds(bad.draw, ctx)
    assert any(not (lo <= v <= hi) for _, v, lo, hi in results)


def test_handshape_fallback_must_equal_input():
    snapshot, ctx = make_snapshot("fingers.handshape_jitter")
    snapshot = dataclasses.replace(
        snapshot, draw={**snapshot.draw, "fallback": "no_valid_redraw"}, fallback="no_valid_redraw"
    )
    results = _check(snapshot, ctx)
    assert results["fallback_identity"].status == Status.FAIL  # the after clip was jittered
    honest = dataclasses.replace(
        snapshot, after=snapshot.before, after_outputs=snapshot.before_outputs
    )
    assert _check(honest, ctx)["fallback_identity"].status == Status.PASS
    # rotations equal but the landmark outputs moved: still a fault
    moved = snapshot.before_outputs.hands_world.copy()
    moved[:, 0, 5] += 0.01
    outputs = dataclasses.replace(snapshot.before_outputs, hands_world=moved)
    bad = dataclasses.replace(honest, after_outputs=outputs)
    assert _check(bad, ctx)["fallback_identity"].status == Status.FAIL


def test_handshape_fallback_recorded_run():
    # no handshape-preserving draw: tiny margin forces the entry's own fallback on a real draw
    snapshot, ctx = make_snapshot(
        "fingers.handshape_jitter",
        ranges_overrides={
            "nonselected_sigma_deg": 60.0,
            "selected_sigma_deg": 60.0,
            "selected_flexion_sigma_deg": 60.0,
            "max_redraws": 0,
        },
    )
    if snapshot.draw.get("fallback") != "no_valid_redraw":
        pytest.skip("this draw happened to preserve the handshape")
    assert all(r.status == Status.PASS for r in checks.CHECKS[snapshot.name].check(snapshot, ctx))


def test_expression_pass_changes_blendshapes():
    snapshot, _ = make_snapshot("face.expression_jitter")
    assert np.abs(snapshot.after.blendshapes - snapshot.before.blendshapes).max() > 1e-3


def _mouth_index(snapshot):
    names = snapshot.before.blendshape_names
    return next(i for i, n in enumerate(names) if n.startswith("jaw"))


def test_expression_moves_mouth():
    snapshot, ctx = make_snapshot("face.expression_jitter")  # mouth_jaw disabled by default
    j = _mouth_index(snapshot)
    blendshapes = snapshot.after.blendshapes.copy()
    blendshapes[:, j] = np.clip(blendshapes[:, j] + 0.2, 0.0, 1.0)
    bad = dataclasses.replace(snapshot, after=snapshot.after.replace(blendshapes=blendshapes))
    assert _check(bad, ctx)["disabled_groups_unchanged"].status == Status.FAIL


def test_expression_wrong_offset():
    snapshot, ctx = make_snapshot("face.expression_jitter")
    names = snapshot.before.blendshape_names
    j = next(i for i, n in enumerate(names) if n.startswith("brow"))
    blendshapes = snapshot.after.blendshapes.copy()
    blendshapes[:, j] = np.clip(blendshapes[:, j] + 0.05, 0.0, 1.0)
    bad = dataclasses.replace(snapshot, after=snapshot.after.replace(blendshapes=blendshapes))
    assert _check(bad, ctx)["blendshape_offsets"].status == Status.FAIL


def test_expression_offset_beyond_truncation():
    snapshot, ctx = make_snapshot("face.expression_jitter")
    offsets = list(snapshot.draw["offsets"])
    offsets[0] = 0.5
    bad = dataclasses.replace(snapshot, draw={**snapshot.draw, "offsets": offsets})
    assert _check(bad, ctx)["offsets_within_truncation"].status == Status.FAIL


def test_expression_moves_rigid_point():
    snapshot, ctx = make_snapshot("face.expression_jitter")
    face_local = snapshot.after.face_local.copy()
    face_local[:, RIGID[0]] += 0.002
    bad = dataclasses.replace(snapshot, after=snapshot.after.replace(face_local=face_local))
    assert _check(bad, ctx)["rigid_points_unchanged"].status == Status.FAIL


def test_expression_moves_disabled_region_point():
    snapshot, ctx = make_snapshot("face.expression_jitter")
    inside = set()
    for g, region in GROUP_REGIONS.items():
        if ctx.ranges[g]["enabled"]:
            inside |= set(region)
    outside = next(i for i in GROUP_REGIONS["mouth_jaw"] if i not in inside and i not in RIGID)
    face_local = snapshot.after.face_local.copy()
    face_local[:, outside] += 0.002
    bad = dataclasses.replace(snapshot, after=snapshot.after.replace(face_local=face_local))
    assert _check(bad, ctx)["rigid_points_unchanged"].status == Status.FAIL


def test_expression_moves_hand():
    snapshot, ctx = make_snapshot("face.expression_jitter")
    rotations = snapshot.after.rotations.copy()
    rotations[:, 25] += 0.1
    bad = _after(snapshot, ctx, rotations=rotations)
    failed = [r.name for r in checks.run_step(bad, ctx) if r.status == Status.FAIL]
    assert "face.expression_jitter.untouched_parts.left_hand" in failed


def test_expression_too_few_frames_leaves_points():
    snapshot, ctx = make_snapshot(
        "face.expression_jitter", ranges_overrides={"min_face_frames": 99}
    )
    assert snapshot.draw["fallback"] == "too_few_face_frames"
    assert all(r.status == Status.PASS for r in checks.CHECKS[snapshot.name].check(snapshot, ctx))
    face_local = snapshot.after.face_local.copy()
    face_local[:, 40] += 0.003
    bad = dataclasses.replace(snapshot, after=snapshot.after.replace(face_local=face_local))
    assert _check(bad, ctx)["rigid_points_unchanged"].status == Status.FAIL


def test_expression_ignores_invalid_face_frames():
    clip = synthetic_clip(frames=40)
    face_valid = clip.face_valid.copy()
    face_valid[3:8] = False
    face_local = clip.face_local.copy()
    face_local[3:8] = np.nan
    clip = clip.replace(face_valid=face_valid, face_local=face_local)
    snapshot, ctx = make_snapshot("face.expression_jitter", clip=clip)
    results = checks.CHECKS[snapshot.name].check(snapshot, ctx)
    assert all(r.status in (Status.PASS, Status.NOT_EVALUATED) for r in results), results


def test_expression_with_frame_noise():
    snapshot, ctx = make_snapshot("face.expression_jitter", ranges_overrides={"frame_noise": 0.03})
    assert snapshot.draw["noise"] is not None
    assert all(r.status == Status.PASS for r in checks.CHECKS[snapshot.name].check(snapshot, ctx))


def test_groups_cover_names():
    assert set(BLENDSHAPE_GROUPS) == {"brows", "eyes", "cheeks_nose", "mouth_jaw"}


@pytest.mark.parametrize("name", NAMES)
def test_checks_on_real_clip(name):
    clip, _, _ = real_clip()
    snapshot, ctx = make_snapshot(name, clip=clip)
    results = checks.run_step(snapshot, ctx)
    assert not [r for r in results if r.status == Status.FAIL], results


def test_fingertip_length_fault():
    snapshot, ctx = make_snapshot("fingers.joint_coupled_noise")
    out = snapshot.after_outputs
    hands = out.hands_world.copy()
    hands[:, 1, 8] = hands[:, 1, 7] + 1.6 * (hands[:, 1, 8] - hands[:, 1, 7])
    bad = dataclasses.replace(snapshot, after_outputs=dataclasses.replace(out, hands_world=hands))
    assert _check(bad, ctx)["fingertip_lengths"].status == Status.FAIL


def test_derived_flexion_axes_match_handshape():
    from kinetic_augment.augmentations.handshape import flexion_axes
    from kinetic_augment.validation.checks import hands_face

    for clip in (synthetic_clip(), real_clip()[0]):
        for side in ("left", "right"):
            mine = hands_face._joint_bases(clip.rest_joints, side)[:, 0]
            theirs = flexion_axes(clip.rest_joints, side)
            assert np.abs(mine - theirs).max() < 1e-9, side


def test_finger_noise_dip_only_fault():
    snapshot, ctx = make_snapshot("fingers.joint_coupled_noise")
    rotations = _turn_joints(snapshot.after, "left", [FINGER_SLOTS["pinky"][2]], 2.0)
    bad = dataclasses.replace(snapshot, after=snapshot.after.replace(rotations=rotations))
    assert _check(bad, ctx)["joint_angles"].status == Status.FAIL


def test_finger_noise_wrong_dip_ratio():
    snapshot, ctx = make_snapshot("fingers.joint_coupled_noise")
    bad = dataclasses.replace(snapshot, draw={**snapshot.draw, "dip_ratio": 0.3})
    assert _check(bad, ctx)["joint_angles"].status == Status.FAIL


def test_handshape_applied_offsets_fault():
    snapshot, ctx = make_snapshot("fingers.handshape_jitter")
    assert _check(snapshot, ctx)["applied_offsets"].status == Status.PASS
    rotations = _turn_joints(snapshot.after, "right", [FINGER_SLOTS["ring"][1]], 1.0)
    bad = dataclasses.replace(snapshot, after=snapshot.after.replace(rotations=rotations))
    assert _check(bad, ctx)["applied_offsets"].status == Status.FAIL


def test_handshape_applied_offsets_wrong_recorded():
    snapshot, ctx = make_snapshot("fingers.handshape_jitter")
    offsets = {k: np.array(v) for k, v in snapshot.draw["offsets_deg"].items()}
    offsets["left"][2, 1] += 2.0  # twist on an index joint that was never applied
    bad = dataclasses.replace(
        snapshot,
        draw={**snapshot.draw, "offsets_deg": {k: v.tolist() for k, v in offsets.items()}},
    )
    assert _check(bad, ctx)["applied_offsets"].status == Status.FAIL


def test_expression_offset_count_mismatch():
    snapshot, ctx = make_snapshot("face.expression_jitter")
    bad = dataclasses.replace(
        snapshot, draw={**snapshot.draw, "offsets": snapshot.draw["offsets"][:-1]}
    )
    results = _check(bad, ctx)
    assert results["offsets_within_truncation"].status == Status.FAIL
    assert results["blendshape_offsets"].status == Status.FAIL


def test_one_nan_does_not_hide_blendshape_error():
    snapshot, ctx = make_snapshot("face.expression_jitter")
    j = 1 + next(
        i for i, n in enumerate(snapshot.before.blendshape_names[1:]) if n.startswith("brow")
    )
    blendshapes = snapshot.after.blendshapes.copy()
    blendshapes[2, j] += 0.05
    blendshapes[2, 5] = np.nan
    bad = dataclasses.replace(snapshot, after=snapshot.after.replace(blendshapes=blendshapes))
    assert _check(bad, ctx)["blendshape_offsets"].status == Status.FAIL


def test_fallback_identity_fails_on_rotation_change_without_outputs():
    snapshot, ctx = make_snapshot("fingers.handshape_jitter")
    snapshot = dataclasses.replace(
        snapshot,
        draw={**snapshot.draw, "fallback": "no_valid_redraw"},
        fallback="no_valid_redraw",
        after_outputs=None,
    )
    assert _check(snapshot, ctx)["fallback_identity"].status == Status.FAIL
