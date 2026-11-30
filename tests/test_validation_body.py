"""Body checks (validation task 9a): each entry passes on the synthetic clip, faults FAIL."""

import dataclasses

import numpy as np
import pytest

from kinetic_augment.validation import Status, checks
from tests.clip_fixtures import real_clip, synthetic_clip
from tests.hand_assets import requires_smplx
from tests.validation_helpers import make_snapshot

pytestmark = requires_smplx

BODY = (
    "body.tier1_arm_joints",
    "body.joint_coupled_noise",
    "body.limb_length_scaling",
    "body.movement_size",
    "body.location_jitter",
)
TIER1_JOINTS = [
    {"side": "left", "joint": "shoulder", "angle_deg": 3.0, "axis": [0.0, 0.0, 1.0]},
    {"side": "left", "joint": "elbow", "angle_deg": -2.0, "axis": [0.0, 0.0, 1.0]},
    {"side": "right", "joint": "wrist", "angle_deg": 4.0, "axis": [1.0, 0.0, 0.0]},
    {"side": "right", "joint": "elbow", "angle_deg": 3.0, "axis": [0.0, 0.0, 1.0]},
]
PASSING = [
    ("body.tier1_arm_joints", {"joints": TIER1_JOINTS}),
    ("body.joint_coupled_noise", {}),
    ("body.limb_length_scaling", {"factors": {"upper_arm": 1.05, "forearm": 1.04}}),
    ("body.movement_size", {"factor": 1.15}),
    ("body.movement_size", {"factor": 0.85}),
    ("body.location_jitter", {"offset_mm": [10.0, -5.0, 8.0]}),
]


def _check(snapshot, ctx):
    return {r.name.split(".", 2)[-1]: r for r in checks.CHECKS[snapshot.name].check(snapshot, ctx)}


def _after(snapshot, **fields):
    return dataclasses.replace(snapshot, after=snapshot.after.replace(**fields))


def _draw(snapshot, **fields):
    return dataclasses.replace(snapshot, draw={**snapshot.draw, **fields})


def _descendants(parents, joint):
    found = {int(joint)}
    for j in range(len(parents)):
        if int(parents[j]) in found:
            found.add(j)
    return sorted(found)


@pytest.mark.parametrize("name,draw", PASSING)
def test_body_entries_pass(name, draw):
    snapshot, ctx = make_snapshot(name, draw_overrides=draw)
    results = checks.run_step(snapshot, ctx)
    assert not [r for r in results if r.status == Status.FAIL], results
    own = checks.CHECKS[name].check(snapshot, ctx)
    # an arm that cannot reach a target is REVIEW on the recorded residual, nothing else
    assert own and all(
        r.status == Status.PASS or r.name.endswith("recorded_residual") for r in own
    ), own


def test_body_checks_registered():
    for name in BODY:
        assert name in checks.CHECKS


def test_arm_noise_actually_moves_wrists():
    snapshot, ctx = make_snapshot("body.joint_coupled_noise")
    assert snapshot.draw["wrist_moved_mm_max"] > 0.1


def test_arm_noise_stretches_bone():
    snapshot, ctx = make_snapshot("body.joint_coupled_noise")
    rest = snapshot.after.rest_joints.copy()
    rest[_descendants(ctx.parents, 20)] += 0.05 * (rest[20] - rest[18])  # forearm x 1.05
    assert _check(_after(snapshot, rest_joints=rest), ctx)["arm_bone_lengths"].status == Status.FAIL


def test_arm_noise_moves_fingers():
    snapshot, ctx = make_snapshot("body.joint_coupled_noise")
    rot = snapshot.after.rotations.copy()
    rot[:, 26] += 0.2  # a left-hand finger joint, local rotation
    results = _check(_after(snapshot, rotations=rot), ctx)
    assert results["hand_rigid"].status == Status.FAIL
    assert results["only_arm_joints_rotated"].status == Status.FAIL


def test_arm_noise_deforms_hand_without_finger_rotation():
    snapshot, ctx = make_snapshot("body.joint_coupled_noise")
    rest = snapshot.after.rest_joints.copy()
    rest[25] += 0.01  # one finger joint's rest offset: hand no longer rigid
    assert _check(_after(snapshot, rest_joints=rest), ctx)["hand_rigid"].status == Status.FAIL


def test_arm_noise_wrist_moved_mismatch():
    snapshot, ctx = make_snapshot("body.joint_coupled_noise")
    bad = _draw(snapshot, wrist_moved_mm_max=snapshot.draw["wrist_moved_mm_max"] + 1e-3)
    assert _check(bad, ctx)["wrist_moved_mm_max"].status == Status.FAIL


def test_arm_noise_angle_over_truncation():
    snapshot, ctx = make_snapshot("body.joint_coupled_noise")
    rot = snapshot.after.rotations.copy()
    rot[:, 16] = rot[:, 16] + np.array([0.0, 0.0, np.radians(30.0)])
    results = _check(_after(snapshot, rotations=rot), ctx)
    assert results["joint_angles"].status == Status.FAIL


def test_tier1_angle_over_limit():
    snapshot, ctx = make_snapshot("body.tier1_arm_joints", draw_overrides={"joints": TIER1_JOINTS})
    rot = snapshot.after.rotations.copy()
    rot[:, 21] = rot[:, 21] + np.array([np.radians(20.0), 0.0, 0.0])
    assert _check(_after(snapshot, rotations=rot), ctx)["joint_angles"].status == Status.FAIL


def test_draw_out_of_range_fails_universal():
    snapshot, ctx = make_snapshot("body.movement_size", draw_overrides={"factor": 1.5})
    names = {r.name: r.status for r in checks.run_step(snapshot, ctx)}
    assert names["body.movement_size.draw_in_range"] == Status.FAIL


def test_limb_length_wrong_factor():
    snapshot, ctx = make_snapshot(
        "body.limb_length_scaling", draw_overrides={"factors": {"upper_arm": 1.05, "forearm": 1.04}}
    )
    assert "fallback" not in snapshot.draw
    bad = _draw(snapshot, factors={"upper_arm": 1.05, "forearm": 1.10})
    assert _check(bad, ctx)["bone_ratios"].status == Status.FAIL


def test_limb_length_wrists_move():
    snapshot, ctx = make_snapshot(
        "body.limb_length_scaling", draw_overrides={"factors": {"upper_arm": 1.05, "forearm": 1.04}}
    )
    assert "fallback" not in snapshot.draw
    rot = snapshot.after.rotations.copy()
    rot[:, 16] += np.array([0.0, 0.0, 0.1])  # swings the whole left arm
    assert _check(_after(snapshot, rotations=rot), ctx)["wrists_stay"].status == Status.FAIL


def test_limb_length_hand_bone():
    snapshot, ctx = make_snapshot(
        "body.limb_length_scaling",
        ranges_overrides={"bones": ["upper_arm", "forearm", "hand"]},
        draw_overrides={"factors": {"upper_arm": 1.03, "forearm": 1.03, "hand": 1.1}},
    )
    results = _check(snapshot, ctx)
    assert results["bone_ratios"].status == Status.PASS
    assert (
        _check(_draw(snapshot, factors={**snapshot.draw["factors"], "hand": 1.2}), ctx)[
            "bone_ratios"
        ].status
        == Status.FAIL
    )


def test_limb_length_without_retarget_leaves_rotations():
    snapshot, ctx = make_snapshot(
        "body.limb_length_scaling",
        ranges_overrides={"retarget": False},
        draw_overrides={"factors": {"upper_arm": 0.95, "forearm": 0.95}},
    )
    own = checks.CHECKS[snapshot.name].check(snapshot, ctx)
    assert all(r.status == Status.PASS for r in own), own
    rot = snapshot.after.rotations.copy()
    rot[:, 16] += 0.05
    assert _check(_after(snapshot, rotations=rot), ctx)["rotations"].status == Status.FAIL


def test_limb_length_fallback_must_leave_clip_unchanged():
    snapshot, ctx = make_snapshot(
        "body.limb_length_scaling",
        ranges_overrides={"max_residual_mm": 1e-6},
        draw_overrides={"factors": {"upper_arm": 0.9, "forearm": 0.9}},
    )
    assert snapshot.draw.get("fallback") == "residual_over_limit"
    own = checks.CHECKS[snapshot.name].check(snapshot, ctx)
    assert all(r.status == Status.PASS for r in own), own
    rest = snapshot.after.rest_joints.copy()
    rest[20] += 0.01
    assert _check(_after(snapshot, rest_joints=rest), ctx)["bone_ratios"].status == Status.FAIL


def test_movement_size_wrong_factor():
    snapshot, ctx = make_snapshot("body.movement_size", draw_overrides={"factor": 1.15})
    bad = _draw(snapshot, factor=1.15 * 1.1)
    assert _check(bad, ctx)["torso_path_scaling"].status == Status.FAIL


def test_movement_size_inflated_residual_hides_nothing():
    snapshot, ctx = make_snapshot("body.movement_size", draw_overrides={"factor": 1.15})
    bad = _draw(snapshot, factor=1.15 * 1.6, residual_m=0.05)
    results = _check(bad, ctx)
    # the recomputed miss against the wrong target is itself large, so the residual is
    # "accounted for"; the path check is what fails
    assert results["torso_path_scaling"].status == Status.FAIL


def test_location_jitter_inflated_residual_hides_nothing():
    snapshot, ctx = make_snapshot(
        "body.location_jitter", draw_overrides={"offset_mm": [10.0, -5.0, 8.0]}
    )
    bad = _draw(snapshot, offset_mm=[10.0, -5.0, 30.0], residual_m=0.05)
    results = _check(bad, ctx)
    assert results["torso_offset"].status == Status.FAIL
    assert results["recorded_residual"].status == Status.FAIL


def test_small_error_with_inflated_residual_on_reachable_frames():
    # a straight-arm-free clip: shoulders and elbows leave every target well inside reach
    clip = synthetic_clip()
    rotations = clip.rotations.copy()
    rotations[:, 18, 1] = np.radians(60.0)
    rotations[:, 19, 1] = -np.radians(60.0)
    snapshot, ctx = make_snapshot(
        "body.location_jitter", clip=clip.replace(rotations=rotations),
        draw_overrides={"offset_mm": [10.0, -5.0, 8.0]},
    )  # fmt: skip
    results = _check(snapshot, ctx)
    assert results["torso_offset"].status == Status.PASS, results["torso_offset"]
    assert snapshot.draw["residual_m"] < 1e-9  # every frame is reachable
    bad = _draw(snapshot, offset_mm=[10.0, -5.0, 13.0], residual_m=0.015)  # 5 mm off, 15 mm claimed
    results = _check(bad, ctx)
    assert results["torso_offset"].status == Status.FAIL
    assert results["recorded_residual"].status == Status.FAIL


def test_residual_absent_not_evaluated_unless_identity():
    snapshot, ctx = make_snapshot(
        "body.location_jitter", draw_overrides={"offset_mm": [10.0, -5.0, 8.0]}
    )
    bad = dataclasses.replace(
        snapshot, draw={k: v for k, v in snapshot.draw.items() if k != "residual_m"}
    )
    assert _check(bad, ctx)["recorded_residual"].status == Status.NOT_EVALUATED


def test_movement_size_torso_rotation_not_absorbed():
    snapshot, ctx = make_snapshot("body.movement_size", draw_overrides={"factor": 1.15})
    rot = snapshot.after.rotations.copy()
    rot[:, 9] += np.array([0.0, 0.1, 0.0])  # spine3 twists the whole upper body
    assert _check(_after(snapshot, rotations=rot), ctx)["torso_path_scaling"].status == Status.FAIL


def test_recorded_residual_review_when_arm_cannot_reach():
    snapshot, ctx = make_snapshot(
        "body.location_jitter", draw_overrides={"offset_mm": [10.0, -5.0, 8.0]}
    )
    assert snapshot.draw["residual_m"] > 0.010  # the synthetic arms straighten at the ends
    assert _check(snapshot, ctx)["recorded_residual"].status == Status.REVIEW


def test_wrist_moved_not_evaluated_without_fitted_frames():
    clip = synthetic_clip()
    clip = clip.replace(body_ok=np.zeros_like(clip.body_ok))
    snapshot, ctx = make_snapshot("body.joint_coupled_noise", clip=clip)
    assert _check(snapshot, ctx)["wrist_moved_mm_max"].status == Status.NOT_EVALUATED


def test_limb_length_missing_residual_not_evaluated():
    snapshot, ctx = make_snapshot(
        "body.limb_length_scaling", draw_overrides={"factors": {"upper_arm": 1.05, "forearm": 1.04}}
    )
    draw = {k: v for k, v in snapshot.draw.items() if k != "residual_m"}
    bad = dataclasses.replace(snapshot, draw=draw)
    assert _check(bad, ctx)["recorded_residual"].status == Status.NOT_EVALUATED


def test_movement_size_stretches_bone():
    snapshot, ctx = make_snapshot("body.movement_size", draw_overrides={"factor": 1.15})
    rest = snapshot.after.rest_joints.copy()
    rest[_descendants(ctx.parents, 21)] += 0.05 * (rest[21] - rest[19])
    assert _check(_after(snapshot, rest_joints=rest), ctx)["arm_bone_lengths"].status == Status.FAIL


def test_location_jitter_nonconstant_offset():
    snapshot, ctx = make_snapshot(
        "body.location_jitter", draw_overrides={"offset_mm": [10.0, -5.0, 8.0]}
    )
    rot = snapshot.after.rotations.copy()
    rot[15:, 16] += np.array([0.0, 0.0, 0.05])  # from frame 15 on, the left wrist shifts further
    assert _check(_after(snapshot, rotations=rot), ctx)["torso_offset"].status == Status.FAIL


def test_location_jitter_wrong_offset():
    snapshot, ctx = make_snapshot(
        "body.location_jitter", draw_overrides={"offset_mm": [10.0, -5.0, 8.0]}
    )
    assert (
        _check(_draw(snapshot, offset_mm=[10.0, -5.0, 12.0]), ctx)["torso_offset"].status
        == Status.FAIL
    )


@pytest.mark.parametrize("name", BODY)
def test_body_checks_ignore_unfitted_frames(name):
    clip = synthetic_clip()
    body_ok = clip.body_ok.copy()
    body_ok[5:9] = False
    rotations = clip.rotations.copy()
    rotations[5:9] = np.nan
    clip = clip.replace(body_ok=body_ok, rotations=rotations)
    overrides = dict(PASSING)[name] if name in dict(PASSING) else {}
    snapshot, ctx = make_snapshot(name, clip=clip, draw_overrides=overrides)
    results = checks.CHECKS[name].check(snapshot, ctx)
    assert all(
        r.status in (Status.PASS, Status.NOT_EVALUATED)
        or (r.status == Status.REVIEW and r.name.endswith("recorded_residual"))
        for r in results
    ), results


@pytest.mark.parametrize("name", BODY)
def test_body_checks_on_real_clip(name):
    clip, _, _ = real_clip()
    overrides = {"joints": TIER1_JOINTS} if name == "body.tier1_arm_joints" else {}
    snapshot, ctx = make_snapshot(name, clip=clip, draw_overrides=overrides)
    results = checks.run_step(snapshot, ctx)
    assert not [r for r in results if r.status == Status.FAIL], results


def test_limb_length_nan_rest_joints_fail():
    snapshot, ctx = make_snapshot(
        "body.limb_length_scaling", draw_overrides={"factors": {"upper_arm": 1.05, "forearm": 1.04}}
    )
    rest = snapshot.after.rest_joints.copy()
    rest[:] = np.nan
    assert _check(_after(snapshot, rest_joints=rest), ctx)["bone_ratios"].status != Status.PASS
