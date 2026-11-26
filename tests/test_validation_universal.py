"""Tests for the check registry and the universal checks, on hand-built outputs (no assets)."""

import dataclasses

import numpy as np
import pytest

from kinetic_augment.augmentations.outputs import ClipOutputs
from kinetic_augment.validation import CheckContext, Status, StepSnapshot, checks
from kinetic_augment.validation.checks import universal

T = 8
NAME = "fake.entry"


def make_outputs(frames=T, camera=True, seed=0):
    rng = np.random.default_rng(seed)

    def image(*shape):
        return rng.uniform(0.2, 0.8, size=shape) if camera else None

    return ClipOutputs(
        pose_world=rng.normal(size=(frames, 33, 3)),
        hands_world=rng.normal(size=(frames, 2, 21, 3)),
        face_world=rng.normal(size=(frames, 478, 3)),
        head_world=rng.normal(size=(frames, 3)),
        blendshapes=rng.uniform(size=(frames, 52)),
        blendshape_names=tuple(f"b{i}" for i in range(52)),
        pose_image=image(frames, 33, 3),
        hands_image=image(frames, 2, 21, 3),
        face_image=image(frames, 478, 3),
        hand_valid=np.ones((frames, 2), dtype=bool),
        face_valid=np.ones(frames, dtype=bool),
        body_ok=np.ones(frames, dtype=bool),
        times_s=np.arange(frames) / 30.0,
        vertices=None,
    )


def snap(before, after, **kw):
    fields = dict(
        name=NAME,
        stage="clip",
        before=None,
        after=None,
        draw={"x": 1.0},
        gated=False,
        fallback=None,
        before_outputs=before,
        after_outputs=after,
    )
    fields.update(kw)
    return StepSnapshot(**fields)


def ctx():
    return CheckContext({}, np.zeros(3), None, np.zeros(1), None, None, None)


def statuses(results):
    return {r.name: r.status for r in results}


def test_no_mutation_flags():
    out = make_outputs()
    assert universal.no_mutation(snap(out, out, mutated=True), ctx())[0].status == Status.FAIL
    assert universal.no_mutation(snap(out, out), ctx())[0].status == Status.PASS


def test_draw_in_range_flags_outside():
    out = make_outputs()
    bounds = [("a", 0.5, 0.0, 1.0), ("b", 1.5, 0.0, 1.0), ("c", 1.0 + 1e-10, 0.0, 1.0)]
    result = universal.draw_in_range(snap(out, out), bounds)[0]
    assert result.status == Status.FAIL
    assert "b" in result.reason and "a" not in result.reason and "c" not in result.reason
    ok = universal.draw_in_range(snap(out, out), bounds[:1])[0]
    assert ok.status == Status.PASS


def test_missingness_gain_fails():
    before = make_outputs()
    before.hand_valid[2, 0] = False
    after = make_outputs()
    result = universal.missingness(snap(before, after), ())[0]
    assert result.status == Status.FAIL
    assert "hand_valid" in result.reason


def test_missingness_allowed_loss():
    before = make_outputs()
    after = make_outputs()
    after.hand_valid[2, 0] = False
    assert universal.missingness(snap(before, after), ())[0].status == Status.FAIL
    assert universal.missingness(snap(before, after), ("hand_valid",))[0].status == Status.PASS


def test_missingness_valid_point_not_finite_fails():
    before = make_outputs()
    after = make_outputs()
    after.hands_world[1, 1, 3] = np.nan
    assert universal.missingness(snap(before, after), ())[0].status == Status.FAIL


def _coverage(before, after):
    return {r.name: r for r in universal.coverage(snap(before, after), ctx())}


def test_coverage_newly_out_is_review():
    before = make_outputs()
    after = make_outputs()
    after.hands_image[3:6, 1, 5, 0] = 1.2
    results = _coverage(before, after)
    right = results[f"{NAME}.coverage.right_hand"]
    assert right.status == Status.REVIEW
    assert right.frames == [3, 4, 5]
    assert "longest run 3" in right.reason
    assert results[f"{NAME}.coverage.left_hand"].status == Status.PASS
    assert right.numerator == right.denominator - 3


def test_coverage_no_camera():
    out = make_outputs(camera=False)
    for r in _coverage(out, out).values():
        assert r.status == Status.NOT_EVALUATED
        assert r.value is None
        assert r.reason == "no camera"


def test_coverage_already_out_source():
    before = make_outputs()
    before.hands_image[:, 1, 5, 0] = 1.2
    after = make_outputs()
    after.hands_image[:, 1, 5, 0] = 1.3
    right = _coverage(before, after)[f"{NAME}.coverage.right_hand"]
    assert right.status == Status.PASS
    assert right.frames == []
    assert right.value < 100.0


def test_coverage_single_frame():
    before = make_outputs(frames=1)
    after = make_outputs(frames=1)
    after.hands_image[0, 0, 0, 1] = -0.1
    left = _coverage(before, after)[f"{NAME}.coverage.left_hand"]
    assert left.status == Status.REVIEW
    assert left.frames == [0]
    assert "longest run 1" in left.reason


def test_untouched_parts_detects_move():
    before = make_outputs()
    after = make_outputs()
    after.hands_world[4, 0, 2, 1] += 0.01
    results = {
        r.name: r for r in universal.untouched_parts(snap(before, after), ("left_hand", "face"))
    }
    assert results[f"{NAME}.untouched_parts.left_hand"].status == Status.FAIL
    assert results[f"{NAME}.untouched_parts.left_hand"].frames == [4]
    assert results[f"{NAME}.untouched_parts.face"].status == Status.PASS


def test_untouched_ignores_missing_hand():
    before = make_outputs()
    before.hand_valid[2:5, 0] = False
    before.hands_world[2:5, 0] = np.nan
    after = dataclasses.replace(
        before,
        hands_world=before.hands_world.copy(),
        hand_valid=before.hand_valid.copy(),
    )
    after.hands_world[2:5, 0] = 7.0  # invalid slots may hold anything
    result = universal.untouched_parts(snap(before, after), ("left_hand",))[0]
    assert result.status == Status.PASS


def test_untouched_blendshapes_and_frame_count():
    before = make_outputs()
    after = make_outputs()
    after.blendshapes[1, 3] += 0.1
    result = universal.untouched_parts(snap(before, after), ("blendshapes",))[0]
    assert result.status == Status.FAIL
    short = make_outputs(frames=T - 1)
    result = universal.untouched_parts(snap(before, short), ("arms",))[0]
    assert result.status == Status.NOT_EVALUATED and result.reason


def test_outputs_stage_reads_before_after():
    before = make_outputs()
    after = make_outputs()
    s = StepSnapshot(NAME, "outputs", before, after, {"x": 1.0}, False, None)
    assert universal.untouched_parts(s, ("face",))[0].status == Status.PASS


@pytest.fixture
def registered():
    calls = []

    def entry_check(snapshot, context):
        calls.append(snapshot.name)
        return []

    checks.register(NAME, entry_check, lambda draw, c: [("x", draw["x"], 0.0, 2.0)])
    yield calls
    checks.CHECKS.pop(NAME)


def test_gated_step_runs_only_no_mutation(registered):
    out = make_outputs()
    results = checks.run_step(snap(out, out, gated=True), ctx())
    assert [r.name for r in results] == [f"{NAME}.no_mutation"]
    skip = checks.run_step(snap(out, out, draw=None), ctx())
    assert [r.name for r in skip] == [f"{NAME}.no_mutation"]
    assert registered == []


def test_run_step_full_and_fallback_runs_all(registered):
    out = make_outputs()
    results = checks.run_step(snap(out, out, fallback="no_valid_redraw"), ctx())
    names = {r.name for r in results}
    assert f"{NAME}.draw_in_range" in names and f"{NAME}.missingness" in names
    assert f"{NAME}.coverage.left_hand" in names
    assert registered == [NAME]
    assert all(r.status == Status.PASS for r in results)


def test_unregistered_name_fails():
    out = make_outputs()
    results = checks.run_step(snap(out, out, name="nobody.home"), ctx())
    assert len(results) == 1
    assert results[0].name == "nobody.home.registered"
    assert results[0].status == Status.FAIL
    assert results[0].reason == "no check registered"


def test_coverage_part_absent_in_source():
    before = make_outputs()
    before.hand_valid[:, 1] = False
    after = make_outputs()
    after.hand_valid[:, 1] = False
    right = _coverage(before, after)[f"{NAME}.coverage.right_hand"]
    assert right.status == Status.NOT_EVALUATED
    assert right.reason == "part absent in source"
    only_after = make_outputs()
    only_after.hand_valid[:, 1] = False
    left_gone = _coverage(make_outputs(), only_after)[f"{NAME}.coverage.right_hand"]
    assert left_gone.reason == "no valid points"
