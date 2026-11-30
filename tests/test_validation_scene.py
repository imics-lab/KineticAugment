"""Scene checks (validation task 8): each entry passes on the synthetic clip, faults FAIL."""

import dataclasses

import numpy as np
import pytest

from kinetic_augment.validation import Status, checks
from tests.clip_fixtures import synthetic_clip
from tests.hand_assets import requires_smplx
from tests.validation_helpers import make_snapshot

pytestmark = requires_smplx

PASSING = [
    ("scene.mirror", {"mirror": True}),
    ("scene.mirror", {"mirror": False}),
    ("scene.view", {"yaw_deg": 17.0, "pitch_deg": -4.0}),
    ("scene.scale", {"factor": 1.2}),
    ("scene.uncentre", {"u": [0.9, 0.1]}),
]


def _check(snapshot, ctx):
    return {r.name.split(".", 2)[-1]: r for r in checks.CHECKS[snapshot.name].check(snapshot, ctx)}


def _corrupt(snapshot, **fields):
    return dataclasses.replace(
        snapshot, after_outputs=dataclasses.replace(snapshot.after_outputs, **fields)
    )


def _rotate_y(points, degrees, pivot):
    a = np.radians(degrees)
    rot = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    return (points - pivot) @ rot.T + pivot


@pytest.mark.parametrize("name,draw", PASSING)
def test_scene_entries_pass(name, draw):
    clip = synthetic_clip().replace(gloss="book")  # a known gloss that is not blacklisted
    snapshot, ctx = make_snapshot(name, clip=clip, draw_overrides=draw)
    results = checks.run_step(snapshot, ctx)
    assert not [r for r in results if r.status == Status.FAIL], results
    own = checks.CHECKS[name].check(snapshot, ctx)
    assert own and all(r.status == Status.PASS for r in own), own


def test_scene_checks_registered():
    for name in ("scene.mirror", "scene.view", "scene.scale", "scene.uncentre"):
        assert name in checks.CHECKS


def test_mirror_actually_mirrors():
    snapshot, ctx = make_snapshot("scene.mirror", draw_overrides={"mirror": True})
    before, after = snapshot.before_outputs, snapshot.after_outputs
    assert not np.allclose(before.hands_world, after.hands_world)


def test_mirror_without_side_swap():
    snapshot, ctx = make_snapshot("scene.mirror", draw_overrides={"mirror": True})
    after = snapshot.after_outputs
    bad = _corrupt(
        snapshot,
        hands_world=after.hands_world[:, ::-1].copy(),
        hands_image=after.hands_image[:, ::-1].copy(),
        hand_valid=after.hand_valid[:, ::-1].copy(),
    )
    assert _check(bad, ctx)["reflection"].status == Status.FAIL


def test_mirror_pose_not_swapped():
    snapshot, ctx = make_snapshot("scene.mirror", draw_overrides={"mirror": True})
    after = snapshot.after_outputs
    bad = _corrupt(snapshot, pose_world=after.pose_world[:, np.arange(33)[::-1]].copy())
    assert _check(bad, ctx)["reflection"].status == Status.FAIL


def test_mirror_blendshapes_not_swapped():
    snapshot, ctx = make_snapshot("scene.mirror", draw_overrides={"mirror": True})
    bad = _corrupt(snapshot, blendshapes=snapshot.before_outputs.blendshapes.copy())
    assert _check(bad, ctx)["reflection"].status == Status.FAIL


def test_view_wrong_yaw():
    snapshot, ctx = make_snapshot("scene.view", draw_overrides={"yaw_deg": 17.0, "pitch_deg": -4.0})
    after = snapshot.after_outputs
    pivot = np.asarray(ctx.pivot)
    bad = _corrupt(
        snapshot,
        pose_world=_rotate_y(after.pose_world, 1.0, pivot),
        hands_world=_rotate_y(after.hands_world, 1.0, pivot),
        face_world=_rotate_y(after.face_world, 1.0, pivot),
    )
    results = _check(bad, ctx)
    assert results["rotation"].status == Status.FAIL
    assert results["distances_3d"].status == Status.PASS  # a rigid error: only the angle is off


def test_view_distortion_fails_distances():
    snapshot, ctx = make_snapshot("scene.view", draw_overrides={"yaw_deg": 10.0})
    bad = _corrupt(snapshot, hands_world=snapshot.after_outputs.hands_world * 1.01)
    assert _check(bad, ctx)["distances_3d"].status == Status.FAIL


def test_scale_body_not_hands():
    snapshot, ctx = make_snapshot("scene.scale", draw_overrides={"factor": 1.2})
    before = snapshot.before_outputs
    bad = _corrupt(snapshot, hands_world=before.hands_world, hands_image=before.hands_image)
    results = _check(bad, ctx)
    assert results["distances_3d"].status == Status.FAIL
    assert results["image_differences"].status == Status.FAIL


def test_scale_with_missing_hand():
    snapshot, ctx = make_snapshot("scene.scale", draw_overrides={"factor": 1.2})
    outs = []
    for out in (snapshot.before_outputs, snapshot.after_outputs):
        valid = out.hand_valid.copy()
        valid[::2, 0] = False
        hands_world, hands_image = out.hands_world.copy(), out.hands_image.copy()
        hands_world[::2, 0], hands_image[::2, 0] = np.nan, np.nan
        outs.append(
            dataclasses.replace(
                out, hand_valid=valid, hands_world=hands_world, hands_image=hands_image
            )
        )
    snapshot = dataclasses.replace(snapshot, before_outputs=outs[0], after_outputs=outs[1])
    results = _check(snapshot, ctx)
    assert results["distances_3d"].status == Status.PASS
    assert results["image_differences"].status == Status.PASS
    # also when the invalid frames keep finite junk values
    junk = dataclasses.replace(
        snapshot.after_outputs, hands_world=snapshot.after_outputs.hands_world.copy()
    )
    junk.hands_world[::2, 0] = 123.0
    again = dataclasses.replace(snapshot, after_outputs=junk)
    assert _check(again, ctx)["distances_3d"].status == Status.PASS


def test_scale_no_camera():
    clip = synthetic_clip().replace(camera=None)
    snapshot, ctx = make_snapshot("scene.scale", clip=clip, draw_overrides={"factor": 1.2})
    results = _check(snapshot, ctx)
    assert results["distances_3d"].status == Status.PASS
    assert results["image_differences"].status == Status.NOT_EVALUATED
    assert results["image_differences"].reason == "no camera"


def test_uncentre_pixel_offsets():
    snapshot, ctx = make_snapshot("scene.uncentre", draw_overrides={"u": [0.9, 0.1]})
    shift = np.asarray(snapshot.draw["image_shift"])
    assert np.abs(shift).max() > 1e-3  # a real shift, or the fault below would be a no-op
    after = snapshot.after_outputs
    offset = np.array([shift[0] * 1920.0 - shift[0], shift[1] * 1920.0 - shift[1], 0.0])
    bad = _corrupt(
        snapshot,
        pose_image=after.pose_image + offset,
        hands_image=after.hands_image + offset,
        face_image=after.face_image + offset,
    )
    assert _check(bad, ctx)["image_shift"].status == Status.FAIL


def test_uncentre_recorded_shift_mismatch():
    snapshot, ctx = make_snapshot("scene.uncentre", draw_overrides={"u": [0.9, 0.1]})
    draw = dict(snapshot.draw)
    draw["image_shift"] = [draw["image_shift"][0] + 0.01, draw["image_shift"][1]]
    bad = dataclasses.replace(snapshot, draw=draw)
    assert _check(bad, ctx)["image_shift"].status == Status.FAIL


def test_uncentre_hand_leaves_frame():
    snapshot, ctx = make_snapshot("scene.uncentre", draw_overrides={"u": [0.9, 0.1]})
    after = snapshot.after_outputs
    hands = after.hands_image.copy()
    hands[3, 1, 5, 0] = 1.2
    bad = _corrupt(snapshot, hands_image=hands)
    assert _check(bad, ctx)["hands_in_frame"].status == Status.FAIL


def test_uncentre_world_distortion_fails():
    snapshot, ctx = make_snapshot("scene.uncentre", draw_overrides={"u": [0.9, 0.1]})
    bad = _corrupt(snapshot, face_world=snapshot.after_outputs.face_world * 1.01)
    assert _check(bad, ctx)["distances_3d"].status == Status.FAIL


def test_run_step_tolerates_diagnostic_draw_keys():
    snapshot, ctx = make_snapshot("scene.uncentre")
    assert "image_shift" in snapshot.draw
    assert checks.CHECKS["scene.uncentre"].bounds(snapshot.draw, ctx)


def test_uncentre_missing_image_shift_fails():
    snapshot, ctx = make_snapshot("scene.uncentre", draw_overrides={"u": [0.9, 0.1]})
    draw = {k: v for k, v in snapshot.draw.items() if k != "image_shift"}
    bad = dataclasses.replace(snapshot, draw=draw)
    result = _check(bad, ctx)["image_shift"]
    assert result.status == Status.FAIL
    assert "no image_shift recorded" in result.reason


# --------------------------------------------------------------------------- mirror blacklist


def _blacklist(snapshot, ctx):
    return _check(snapshot, ctx)["blacklist"]


def test_mirror_blacklisted_gloss_is_blocked():
    snapshot, ctx = make_snapshot("scene.mirror", clip=synthetic_clip().replace(gloss="Left"))
    assert snapshot.draw["mirror"] is False
    result = _blacklist(snapshot, ctx)
    assert result.status == Status.PASS, result


def test_mirror_blacklisted_gloss_mirrored_fails():
    clip = synthetic_clip().replace(gloss="left")
    snapshot, ctx = make_snapshot("scene.mirror", clip=clip, draw_overrides={"mirror": True})
    result = _blacklist(snapshot, ctx)
    assert result.status == Status.FAIL
    assert "left" in result.reason and "absolute_side" in result.reason


def test_mirror_blacklisted_gloss_wrong_category_fails():
    snapshot, ctx = make_snapshot("scene.mirror", clip=synthetic_clip().replace(gloss="heart"))
    wrong = {**snapshot.draw, "blocked": "blacklist:absolute_side"}
    bad = dataclasses.replace(snapshot, draw=wrong)
    assert _blacklist(bad, ctx).status == Status.FAIL


def test_mirror_allowed_gloss_blocked_fails():
    snapshot, ctx = make_snapshot("scene.mirror", clip=synthetic_clip().replace(gloss="book"))
    bad = dataclasses.replace(
        snapshot, draw={**snapshot.draw, "mirror": False, "blocked": "blacklist:caution"}
    )
    assert _blacklist(bad, ctx).status == Status.FAIL


def test_mirror_allowed_gloss_passes():
    clip = synthetic_clip().replace(gloss="book")
    snapshot, ctx = make_snapshot("scene.mirror", clip=clip, draw_overrides={"mirror": True})
    assert _blacklist(snapshot, ctx).status == Status.PASS


def test_mirror_unknown_gloss_is_review():
    snapshot, ctx = make_snapshot("scene.mirror", draw_overrides={"mirror": True})
    assert snapshot.before.gloss is None
    result = _blacklist(snapshot, ctx)
    assert result.status == Status.REVIEW
    assert "gloss" in result.reason


def test_mirror_blacklist_off_is_not_evaluated():
    snapshot, ctx = make_snapshot(
        "scene.mirror",
        clip=synthetic_clip().replace(gloss="left"),
        ranges_overrides={"blacklist": None},
    )
    result = _blacklist(snapshot, ctx)
    assert result.status == Status.NOT_EVALUATED
    assert result.reason


def test_mirror_blacklist_checked_without_outputs():
    clip = synthetic_clip().replace(gloss="left")
    snapshot, ctx = make_snapshot("scene.mirror", clip=clip, draw_overrides={"mirror": True})
    bare = dataclasses.replace(snapshot, before_outputs=None, after_outputs=None)
    assert _blacklist(bare, ctx).status == Status.FAIL


def test_mirror_universal_checks_follow_the_side_swap():
    """A mirror relabels the hands: one absent hand must not read as gained or lost validity."""
    clip = synthetic_clip().replace(gloss="book")
    hand_valid = clip.hand_valid.copy()
    hand_valid[:, 0] = False  # the left hand is never detected
    clip = clip.replace(hand_valid=hand_valid)
    snapshot, ctx = make_snapshot("scene.mirror", clip=clip, draw_overrides={"mirror": True})
    results = {r.name: r for r in checks.run_step(snapshot, ctx)}
    assert results["scene.mirror.missingness"].status == Status.PASS, results
    left = results["scene.mirror.coverage.left_hand"]
    assert left.status in (Status.PASS, Status.REVIEW), left
    right = results["scene.mirror.coverage.right_hand"]
    assert right.status == Status.NOT_EVALUATED and right.reason == "part absent in source"
