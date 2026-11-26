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
