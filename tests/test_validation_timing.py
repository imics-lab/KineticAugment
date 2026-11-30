"""Temporal checks (validation task 10): each entry passes, faults FAIL, the registry is complete."""

import dataclasses

import numpy as np
import pytest

from kinetic_augment.augmentations import chain
from kinetic_augment.validation import Status, checks
from tests.hand_assets import requires_smplx
from tests.validation_helpers import make_snapshot


def _modes(**weights):
    return {"mode_weights": {"none": 0, "varied": 0, "segment": 0, **weights}}


TIME_WARPS = [
    ({**_modes(none=1)}, {}),
    ({**_modes(varied=1)}, {}),
    ({**_modes(segment=1)}, {"factor": 1.6, "start_frac": 0.2, "width_frac": 0.4}),
]
FRAME_DROPS = [
    {"mode_weights": {"rate": 0, "random": 1}, "p": [0.4, 0.4], "fill": "none"},
    {"mode_weights": {"rate": 0, "random": 1}, "p": [0.4, 0.4], "fill": "hold"},
    {"mode_weights": {"rate": 0, "random": 1}, "p": [0.4, 0.4], "fill": "interpolate"},
    {"mode_weights": {"rate": 1, "random": 0}, "target_fps": [12, 12], "fill": "none"},
]


def _by_name(results):
    return {r.name.split(".", 2)[-1]: r for r in results}


def _own(snapshot, ctx):
    return _by_name(checks.CHECKS[snapshot.name].check(snapshot, ctx))


def _with_draw(snapshot, **fields):
    return dataclasses.replace(snapshot, draw={**snapshot.draw, **fields})


def test_every_order_entry_registered():
    import kinetic_augment.validation.checks  # noqa: F401

    assert set(chain.ORDER) <= set(checks.CHECKS)


@requires_smplx
@pytest.mark.parametrize("ranges,draw", TIME_WARPS)
def test_time_warp_passes(ranges, draw):
    snapshot, ctx = make_snapshot(
        "temporal.time_warp", ranges_overrides=ranges, draw_overrides=draw
    )
    results = checks.run_step(snapshot, ctx)
    assert not [r for r in results if r.status == Status.FAIL], results
    own = checks.CHECKS[snapshot.name].check(snapshot, ctx)
    assert own and all(r.status == Status.PASS for r in own), own


@requires_smplx
def test_time_warp_wrong_duration():
    snapshot, ctx = make_snapshot(
        "temporal.time_warp", ranges_overrides=_modes(none=1), draw_overrides={}
    )
    times = snapshot.after_outputs.times_s
    bad = dataclasses.replace(
        snapshot, after_outputs=dataclasses.replace(snapshot.after_outputs, times_s=times[:-3])
    )
    assert _own(bad, ctx)["length"].status == Status.FAIL
    # a recorded duration that is not the shared Tier 1 one
    wrong = _with_draw(snapshot, duration=float(ctx.tier1_draw.duration) * 1.1)
    assert _own(wrong, ctx)["shared_duration"].status == Status.FAIL


@requires_smplx
@pytest.mark.parametrize("ranges", FRAME_DROPS)
def test_frame_drop_passes(ranges):
    snapshot, ctx = make_snapshot("temporal.frame_drop", ranges_overrides=ranges)
    assert len(snapshot.draw["keep"]) < snapshot.before.frames
    results = checks.run_step(snapshot, ctx)
    assert not [r for r in results if r.status == Status.FAIL], results
    own = checks.CHECKS[snapshot.name].check(snapshot, ctx)
    assert own and all(r.status == Status.PASS for r in own), own


@requires_smplx
def test_frame_drop_300ms_gap():
    snapshot, ctx = make_snapshot("temporal.frame_drop", ranges_overrides=FRAME_DROPS[0])
    last = snapshot.before.frames - 1
    bad = _with_draw(snapshot, keep=[0, 10] + list(range(11, last + 1)))  # 333 ms at 30 fps
    assert _own(bad, ctx)["max_gap"].status == Status.FAIL


@requires_smplx
def test_frame_drop_unsorted_keep():
    snapshot, ctx = make_snapshot("temporal.frame_drop", ranges_overrides=FRAME_DROPS[0])
    keep = list(snapshot.draw["keep"])
    keep[1], keep[2] = keep[2], keep[1]
    assert _own(_with_draw(snapshot, keep=keep), ctx)["keep"].status == Status.FAIL


@requires_smplx
def test_frame_drop_wrong_frames():
    snapshot, ctx = make_snapshot("temporal.frame_drop", ranges_overrides=FRAME_DROPS[0])
    pose = snapshot.after_outputs.pose_world.copy()
    pose[1] += 0.01
    bad = dataclasses.replace(
        snapshot, after_outputs=dataclasses.replace(snapshot.after_outputs, pose_world=pose)
    )
    assert _own(bad, ctx)["frames"].status == Status.FAIL


DROPOUT = {"start_rate": [0.3, 0.3]}


@requires_smplx
def test_hand_dropout_passes():
    snapshot, ctx = make_snapshot("temporal.hand_dropout", ranges_overrides=DROPOUT)
    assert snapshot.draw["runs"]
    results = checks.run_step(snapshot, ctx)
    assert not [r for r in results if r.status == Status.FAIL], results
    own = checks.CHECKS[snapshot.name].check(snapshot, ctx)
    assert own and all(r.status == Status.PASS for r in own), own


@requires_smplx
def test_hand_dropout_on_undetected_frame():
    snapshot, ctx = make_snapshot("temporal.hand_dropout", ranges_overrides=DROPOUT)
    hand, start, _ = snapshot.draw["runs"][0]
    valid = snapshot.before_outputs.hand_valid.copy()
    valid[start, hand] = False
    bad = dataclasses.replace(
        snapshot, before_outputs=dataclasses.replace(snapshot.before_outputs, hand_valid=valid)
    )
    assert _own(bad, ctx)["runs"].status == Status.FAIL


@requires_smplx
def test_hand_dropout_run_too_long():
    snapshot, ctx = make_snapshot(
        "temporal.hand_dropout", ranges_overrides={**DROPOUT, "max_run_frames": 2}
    )
    bad = _with_draw(snapshot, runs=[[0, 2, 5]])
    assert _own(bad, ctx)["runs"].status == Status.FAIL


@requires_smplx
def test_hand_dropout_unmasked_run():
    """A recorded run the outputs do not show (the hand stays valid there) FAILs."""
    snapshot, ctx = make_snapshot("temporal.hand_dropout", ranges_overrides=DROPOUT)
    after_valid = snapshot.after_outputs.hand_valid
    free = np.argwhere(after_valid & snapshot.before_outputs.hand_valid)
    frame, hand = (int(v) for v in free[0])
    extra = _with_draw(snapshot, runs=snapshot.draw["runs"] + [[hand, frame, 1]])
    assert _own(extra, ctx)["masked"].status == Status.FAIL


@requires_smplx
def test_hand_dropout_after_frame_drop():
    """Review Focus 5: runs index the frames the dropout saw, not the original clip."""
    snapshot, ctx = make_snapshot(
        "temporal.hand_dropout",
        ranges_overrides=DROPOUT,
        preceding=["temporal.frame_drop"],
        preceding_ranges={"temporal.frame_drop": FRAME_DROPS[0]},
    )
    frames = len(snapshot.before.times_s)
    assert frames < 30 and snapshot.draw["runs"]
    assert max(s + n for _, s, n in snapshot.draw["runs"]) <= frames
    results = checks.run_step(snapshot, ctx)
    assert not [r for r in results if r.status == Status.FAIL], results
    own = checks.CHECKS[snapshot.name].check(snapshot, ctx)
    assert own and all(r.status == Status.PASS for r in own), own
    # a run addressed by original-clip frame numbers runs past the shorter clip
    bad = _with_draw(snapshot, runs=[[0, frames, 1]])
    assert _own(bad, ctx)["runs"].status == Status.FAIL


# ----------------------------------------------------------------------- fix round 1

VARIED = {"knot_rates": [0.7, 1.2, 0.8, 1.4]}


@requires_smplx
def test_time_warp_varied_wrong_rates():
    """Length is right (the rates are normalised away) but the mapping is not."""
    snapshot, ctx = make_snapshot(
        "temporal.time_warp", ranges_overrides=_modes(varied=1), draw_overrides=VARIED
    )
    own = checks.CHECKS[snapshot.name].check(snapshot, ctx)
    assert all(r.status == Status.PASS for r in own), own
    bad = _with_draw(snapshot, knot_rates=VARIED["knot_rates"][::-1])
    own = _own(bad, ctx)
    assert own["length"].status == Status.PASS
    assert own["mapping"].status == Status.FAIL


@requires_smplx
def test_time_warp_segment_wrong_factor():
    draw = {"factor": 1.6, "start_frac": 0.2, "width_frac": 0.4}
    snapshot, ctx = make_snapshot(
        "temporal.time_warp", ranges_overrides=_modes(segment=1), draw_overrides=draw
    )
    own = _own(_with_draw(snapshot, factor=0.7), ctx)  # a different total: the length is off
    assert own["length"].status == Status.FAIL
    own = _own(_with_draw(snapshot, start_frac=0.5), ctx)  # same total, window elsewhere
    assert own["length"].status == Status.PASS
    assert own["mapping"].status == Status.FAIL


@requires_smplx
def test_time_warp_right_length_wrong_mapping():
    snapshot, ctx = make_snapshot(
        "temporal.time_warp", ranges_overrides=_modes(varied=1), draw_overrides=VARIED
    )
    rotations = snapshot.after.rotations.copy()
    rotations[1:-1] = rotations[1:-1][::-1]
    bad = dataclasses.replace(snapshot, after=snapshot.after.replace(rotations=rotations))
    own = _own(bad, ctx)
    assert own["length"].status == Status.PASS
    assert own["mapping"].status == Status.FAIL


@requires_smplx
def test_frame_drop_min_fps():
    snapshot, ctx = make_snapshot("temporal.frame_drop", ranges_overrides=FRAME_DROPS[3])
    assert _own(snapshot, ctx)["min_fps"].status == Status.PASS
    bad = _with_draw(snapshot, keep=[0, snapshot.before.frames - 1])  # 2 frames in a second
    assert _own(bad, ctx)["min_fps"].status == Status.FAIL


@requires_smplx
def test_frame_drop_min_fps_single_frame():
    from kinetic_augment.validation.checks import timing

    ctx = make_snapshot("temporal.frame_drop", ranges_overrides=FRAME_DROPS[3])[1]
    result = timing._min_fps_result("x", np.array([0.0]), np.array([0]), ctx)
    assert result.status == Status.NOT_EVALUATED


def _filled(snapshot):
    keep = set(snapshot.draw["keep"])
    return next(i for i in range(len(snapshot.after_outputs.times_s)) if i not in keep)


@requires_smplx
def test_frame_drop_interpolate_bad_filler():
    snapshot, ctx = make_snapshot("temporal.frame_drop", ranges_overrides=FRAME_DROPS[2])
    assert _own(snapshot, ctx)["fill_between"].status == Status.PASS
    rotations = snapshot.after.rotations.copy()
    rotations[_filled(snapshot), 18] += 0.05  # an arm joint turned off the slerp
    bad = dataclasses.replace(snapshot, after=snapshot.after.replace(rotations=rotations))
    assert _own(bad, ctx)["fill_between"].status == Status.FAIL


@requires_smplx
def test_frame_drop_hold_bad_filler():
    snapshot, ctx = make_snapshot("temporal.frame_drop", ranges_overrides=FRAME_DROPS[1])
    pose = snapshot.after_outputs.pose_world.copy()
    pose[_filled(snapshot)] += 0.01
    bad = dataclasses.replace(
        snapshot, after_outputs=dataclasses.replace(snapshot.after_outputs, pose_world=pose)
    )
    assert _own(bad, ctx)["frames"].status == Status.FAIL


@requires_smplx
def test_hand_dropout_nan_outside_runs():
    snapshot, ctx = make_snapshot("temporal.hand_dropout", ranges_overrides=DROPOUT)
    covered = np.zeros_like(snapshot.after_outputs.hand_valid)
    for hand, start, length in snapshot.draw["runs"]:
        covered[start : start + length, hand] = True
    frame, hand = (int(v) for v in np.argwhere(snapshot.after_outputs.hand_valid & ~covered)[0])
    world = snapshot.after_outputs.hands_world.copy()
    world[frame, hand, 3] = np.nan  # hand_valid stays true
    bad = dataclasses.replace(
        snapshot, after_outputs=dataclasses.replace(snapshot.after_outputs, hands_world=world)
    )
    assert _own(bad, ctx)["outside"].status == Status.FAIL


@requires_smplx
def test_frame_drop_interpolate_bad_translation():
    snapshot, ctx = make_snapshot("temporal.frame_drop", ranges_overrides=FRAME_DROPS[2])
    transl = snapshot.after.transl.copy()
    transl[_filled(snapshot)] += 0.01
    bad = dataclasses.replace(snapshot, after=snapshot.after.replace(transl=transl))
    assert _own(bad, ctx)["fill_between"].status == Status.FAIL


def _warp_snapshot():
    return make_snapshot(
        "temporal.time_warp", ranges_overrides=_modes(varied=1), draw_overrides=VARIED
    )


@requires_smplx
def test_time_warp_unfitted_clip_not_evaluated():
    """Rotations non-finite in every source frame: nothing to compare, so not a PASS."""
    snapshot, ctx = _warp_snapshot()
    before = snapshot.before.replace(
        rotations=np.full_like(snapshot.before.rotations, np.nan),
        transl=np.full_like(snapshot.before.transl, np.nan),
    )
    after = snapshot.after.replace(
        rotations=np.full_like(snapshot.after.rotations, np.nan),
        transl=np.full_like(snapshot.after.transl, np.nan),
    )
    result = _own(dataclasses.replace(snapshot, before=before, after=after), ctx)["mapping"]
    assert result.status == Status.NOT_EVALUATED, result


@requires_smplx
def test_time_warp_nan_translation_fails():
    snapshot, ctx = _warp_snapshot()
    transl = snapshot.after.transl.copy()
    transl[1:-1] = np.nan
    bad = dataclasses.replace(snapshot, after=snapshot.after.replace(transl=transl))
    assert _own(bad, ctx)["mapping"].status == Status.FAIL


@requires_smplx
def test_time_warp_invented_value_fails():
    snapshot, ctx = _warp_snapshot()
    rotations = snapshot.before.rotations.copy()
    rotations[:, 20] = np.nan  # joint 20 is missing in every source frame
    before = snapshot.before.replace(rotations=rotations)
    after_rot = snapshot.after.rotations.copy()
    after_rot[:, 20] = np.nan
    good = dataclasses.replace(
        snapshot, before=before, after=snapshot.after.replace(rotations=after_rot)
    )
    assert _own(good, ctx)["mapping"].status == Status.PASS
    after_rot[1:-1, 20] = 0.3  # a finite value from nothing
    bad = dataclasses.replace(good, after=snapshot.after.replace(rotations=after_rot))
    assert _own(bad, ctx)["mapping"].status == Status.FAIL


@requires_smplx
def test_time_warp_invented_with_nothing_comparable_fails():
    """Sources non-finite everywhere but the output is finite: invented, not NOT EVALUATED."""
    snapshot, ctx = _warp_snapshot()
    before = snapshot.before.replace(
        rotations=np.full_like(snapshot.before.rotations, np.nan),
        transl=np.full_like(snapshot.before.transl, np.nan),
    )
    after = snapshot.after.replace(
        rotations=np.zeros_like(snapshot.after.rotations),
        transl=np.zeros_like(snapshot.after.transl),
    )
    result = _own(dataclasses.replace(snapshot, before=before, after=after), ctx)["mapping"]
    assert result.status == Status.FAIL, result
