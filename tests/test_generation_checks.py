"""Tests for the generation limits and per-frame checks (no model files needed)."""

from pathlib import Path

import numpy as np

from kinetic_augment.generation.angles import bone_axes
from kinetic_augment.generation.checks import (
    Limits,
    Violation,
    check_frame,
    joint_part,
    load_limits,
    save_limits,
)
from kinetic_augment.generation.fitting import FrameFit

BODY = (16, 17, 18, 19)
BEND_JOINTS = (20, 21) + tuple(range(25, 55))


def _axes():
    parents = np.arange(55) - 1
    parents[0] = -1
    rest = np.zeros((55, 3))
    rest[:, 1] = np.arange(55) * 0.1
    rest[:, 0] = np.sin(np.arange(55))  # keep axes distinct
    return bone_axes(rest, parents)


def _limits():
    angle = {j: {a: (-1.0, 1.0) for a in ("twist", "swing_u", "swing_v")} for j in (0,) + BODY}
    angle.update({j: {"bend": (0.0, 1.0)} for j in BEND_JOINTS})
    joints = (0,) + BODY + BEND_JOINTS
    return Limits(
        angle=angle,
        speed={j: 10.0 for j in joints},
        accel={j: 500.0 for j in joints},
        residual_body_m=0.02,
        residual_hand_mm=8.0,
        axes=_axes(),
        meta={"version": 1, "seed": 0},
    )


def _fit(rot=None, body_ok=True, hand_ok=(True, True)):
    rotations = np.zeros((55, 3))
    for j, v in (rot or {}).items():
        rotations[j] = v
    return FrameFit(
        body_ok=body_ok,
        body_fit=None,
        rotations=rotations,
        hand_ok=np.array(hand_ok),
        hand_fits={},
        body_recon=np.full((33, 3), np.nan),
        hand_recon=np.zeros((2, 21, 3)),
        body_residual=np.zeros(6),
        hand_rms_mm=np.zeros(2),
    )


def _perp(axis):
    p = np.cross(axis, [1.0, 0.0, 0.0])
    if np.linalg.norm(p) < 1e-6:
        p = np.cross(axis, [0.0, 1.0, 0.0])
    return p / np.linalg.norm(p)


def test_clean_frame_no_violations():
    assert check_frame(_fit(), [_fit(), _fit()], 1 / 30, _limits()) == []


def test_angle_violation_reported():
    lim = _limits()
    out = check_frame(_fit({18: 1.3 * lim.axes[18]}), [], 1 / 30, lim)
    assert len(out) == 1
    v = out[0]
    assert (v.kind, v.part, v.joint, v.axis) == ("angle", "body", 18, "twist")
    assert abs(v.value - 1.3) < 1e-6 and v.limit == 1.0


def test_hand_bend_violation():
    lim = _limits()
    out = check_frame(_fit({30: 1.3 * _perp(lim.axes[30])}), [], 1 / 30, lim)
    assert len(out) == 1
    assert (out[0].kind, out[0].part, out[0].joint, out[0].axis) == ("angle", "left", 30, "bend")
    assert abs(out[0].value - 1.3) < 1e-6


def test_hand_twist_ignored():
    lim = _limits()
    twisted = _fit({30: 2.0 * lim.axes[30]})
    assert check_frame(twisted, [_fit()], 1 / 30, lim) == []
    assert check_frame(twisted, [_fit(), _fit()], 1 / 30, lim) == []


def test_speed_violation():
    lim = _limits()
    cur = _fit({18: 0.5 * lim.axes[18]})
    out = check_frame(cur, [_fit()], 1 / 30, lim)
    assert [(v.kind, v.joint) for v in out] == [("speed", 18)]
    assert abs(out[0].value - 15.0) < 1e-6
    assert check_frame(cur, [_fit()], 1 / 10, lim) == []


def test_accel_needs_two_history():
    lim = _limits()
    cur = _fit({18: 0.9 * lim.axes[18]})
    assert not [v for v in check_frame(cur, [_fit()], 1 / 30, lim) if v.kind == "accel"]
    assert [v for v in check_frame(cur, [_fit(), _fit()], 1 / 30, lim) if v.kind == "accel"]


def test_missing_hand_skips_and_restarts_history():
    lim = _limits()
    big = {j: 0.9 * _perp(lim.axes[j]) for j in range(25, 40)}
    cur = _fit(big)
    prev = _fit(hand_ok=(False, True))
    out = check_frame(cur, [_fit(), prev], 1 / 30, lim)
    assert not [v for v in out if v.part == "left" and v.kind in ("speed", "accel")]
    # the same frame with a good history does report left speed
    out = check_frame(cur, [_fit(), _fit()], 1 / 30, lim)
    assert [v for v in out if v.part == "left" and v.kind == "speed"]
    # current-frame angle violations are still reported when the hand is ok now
    bad = _fit({30: 1.3 * _perp(lim.axes[30])})
    out = check_frame(bad, [prev], 1 / 30, lim)
    assert [v for v in out if v.kind == "angle" and v.part == "left"]


def test_residual_violations():
    lim = _limits()
    f = _fit()
    f.body_residual[2] = 0.05
    f.hand_rms_mm[1] = 20.0
    out = check_frame(f, [], 1 / 30, lim)
    assert Violation("residual", "body", 13, None, 0.05, 0.02) in out
    assert Violation("residual", "right", -1, None, 20.0, 8.0) in out


def test_joint_part():
    assert [joint_part(j) for j in (0, 16, 19, 20, 25, 39, 21, 40, 54)] == (
        ["body"] * 3 + ["left"] * 3 + ["right"] * 3
    )


def test_limits_yaml_round_trip(tmp_path):
    lim = _limits()
    lim.meta = {"seed": np.int64(0), "held_out_signers": ["a", "b"], "fp_rate": np.float64(0.005)}
    path = tmp_path / "limits.yaml"
    save_limits(lim, path)
    back = load_limits(path)
    assert back.angle == lim.angle
    assert back.speed == lim.speed and back.accel == lim.accel
    assert np.array_equal(back.axes, lim.axes)
    assert back.meta == {"seed": 0, "held_out_signers": ["a", "b"], "fp_rate": 0.005}
    assert back == load_limits(path)


def test_accel_gated_on_oldest_history_frame():
    lim = _limits()
    big = {j: 0.9 * _perp(lim.axes[j]) for j in range(25, 40)}
    big[18] = 0.9 * lim.axes[18]
    cur = _fit(big)
    old_bad = _fit(hand_ok=(False, True), body_ok=False)
    out = check_frame(cur, [old_bad, _fit()], 1 / 30, lim)
    assert not [v for v in out if v.kind == "accel" and v.part in ("left", "body")]
    # control: with a fully ok oldest frame the accel is reported
    out = check_frame(cur, [_fit(), _fit()], 1 / 30, lim)
    assert [v for v in out if v.kind == "accel" and v.part == "left"]
    assert [v for v in out if v.kind == "accel" and v.part == "body"]


def test_wrists_need_body_and_hand():
    lim = _limits()
    f = _fit({20: 1.3 * _perp(lim.axes[20])}, body_ok=False)
    assert check_frame(f, [], 1 / 30, lim) == []
    f = _fit({20: 1.3 * _perp(lim.axes[20])})
    assert [v.joint for v in check_frame(f, [], 1 / 30, lim)] == [20]


def test_limits_normalised_so_round_trip_is_equal(tmp_path):
    lim = _limits()
    lim.angle = {18: {"twist": [-1.0, 1.0]}, 30: {"bend": [0.0, 1.0]}}
    lim.speed = {18: 10.0}
    lim.accel = {18: 500.0}
    lim.meta = {"pair": (1, 2), "items": [1.5, (3, 4)]}
    lim.__post_init__()
    path = tmp_path / "limits.yaml"
    save_limits(lim, path)
    back = load_limits(path)
    assert back == lim
    assert lim.angle[18]["twist"] == (-1.0, 1.0)
    assert lim.meta == {"pair": [1, 2], "items": [1.5, [3, 4]]}
    # constructing directly with list ranges also normalises
    direct = Limits(
        angle={18: {"twist": [-1, 1]}},
        speed={},
        accel={},
        residual_body_m=0.02,
        residual_hand_mm=8.0,
        axes=lim.axes,
        meta={"t": (1, 2)},
    )
    assert direct.angle[18]["twist"] == (-1.0, 1.0) and direct.meta == {"t": [1, 2]}


# ---- version 2 checks: bone length, joint jump, presence flicker ----

from kinetic_augment.generation.checks import ARM_BONES, SeedContext  # noqa: E402
from kinetic_augment.generation.frames import Frame  # noqa: E402

DT = 1 / 30


def _frame(body=None, hands_on=(True, True), hand_shift=None):
    pts = np.zeros((33, 3))
    # shoulders 11/12, elbows 13/14, wrists 15/16; every arm bone is 0.3 m, straight down
    for i, (sh, el, wr) in enumerate(((11, 13, 15), (12, 14, 16))):
        x = 0.2 * (1 if i == 0 else -1)
        pts[sh], pts[el], pts[wr] = (x, 0, 0), (x, -0.3, 0), (x, -0.6, 0)
    for k, v in (body or {}).items():
        pts[k] = v
    hands = np.zeros((2, 21, 3))
    hands[:] = np.linspace(0, 0.1, 21)[None, :, None]
    if hand_shift is not None:
        hands[0, 5] += hand_shift
    return Frame(pts, np.ones(33, bool), hands, np.array(hands_on))


def _fit_of(frame):
    fit = _fit(hand_ok=frame.hand_valid)
    fit.frame = frame
    return fit


def _limits_v2(**kw):
    lim = _limits()
    for k, v in kw.items():
        setattr(lim, k, v)
    return lim


def test_bone_violation_on_stretched_forearm():
    seed = SeedContext.from_frames([_frame(), _frame()])
    np.testing.assert_allclose(seed.arm_lengths, 0.3)
    stretched = _frame({15: (0.2, -0.3 - 0.3 * 1.3, 0)})  # forearm 0.39 m
    out = check_frame(_fit_of(stretched), [], DT, _limits_v2(bone=(0.9, 1.1)), seed)
    assert len(out) == 1
    v = out[0]
    assert (v.kind, v.part, v.joint) == ("bone", "body", 15)
    assert abs(v.value - 1.3) < 1e-6 and v.limit == 1.1
    assert check_frame(_fit_of(_frame()), [], DT, _limits_v2(bone=(0.9, 1.1)), seed) == []
    assert check_frame(_fit_of(stretched), [], DT, _limits_v2(bone=(0.9, 1.1)), None) == []
    assert ARM_BONES[1] == (13, 15)


def test_seed_context_ignores_invalid_landmarks():
    bad = _frame({15: (0.2, -5.0, 0)})
    bad.body_valid[15] = False
    seed = SeedContext.from_frames([bad, _frame(), _frame()])
    np.testing.assert_allclose(seed.arm_lengths, 0.3)
    only_bad = SeedContext.from_frames([bad])
    assert np.isnan(only_bad.arm_lengths[1]) and not np.isnan(only_bad.arm_lengths[0])


def test_jump_violation():
    prev = _fit_of(_frame())
    cur = _fit_of(_frame({15: (0.2, -0.6, 0.1)}))  # wrist moved 0.1 m in 1/30 s = 3 m/s
    out = check_frame(cur, [prev], DT, _limits_v2(jump_body_mps=1.0))
    assert [(v.kind, v.part, v.joint) for v in out] == [("jump", "body", 15)]
    assert abs(out[0].value - 3.0) < 1e-6
    assert check_frame(cur, [prev], DT, _limits_v2(jump_body_mps=5.0)) == []
    assert check_frame(cur, [], DT, _limits_v2(jump_body_mps=1.0)) == []


def test_hand_jump_uses_hand_local_landmarks():
    prev = _fit_of(_frame())
    moved_hand = _fit_of(_frame(hand_shift=(0.05, 0, 0)))  # one fingertip moved 0.05 m
    out = check_frame(moved_hand, [prev], DT, _limits_v2(jump_hand_mps=1.0))
    assert [(v.kind, v.part) for v in out] == [("jump", "left")]
    assert abs(out[0].value - 1.5) < 1e-6
    # a wrist move changes no hand-local landmark: not a hand jump
    wrist = _fit_of(_frame({15: (0.2, -0.6, 0.1)}))
    assert check_frame(wrist, [prev], DT, _limits_v2(jump_hand_mps=1.0)) == []
    # hand absent in the previous frame: nothing to compare
    gone = _fit_of(_frame(hands_on=(False, True)))
    assert check_frame(moved_hand, [gone], DT, _limits_v2(jump_hand_mps=1.0)) == []


def test_flicker():
    lim = _limits_v2(flicker_min_run=3)
    on, off = _fit_of(_frame()), _fit_of(_frame(hands_on=(False, True)))
    assert check_frame(off, [on], DT, lim) == []  # first change seen: run start unknown
    out = check_frame(on, [on, off], DT, lim)
    assert [(v.kind, v.part, v.value, v.limit) for v in out] == [("flicker", "left", 1.0, 3.0)]
    # the same off-on pair after a long on run is fine
    assert check_frame(on, [off, on, on, on, on, off], DT, lim) != []  # run of 1 again
    assert check_frame(on, [on, off, off, off], DT, lim) == []  # off for 3 frames
    assert check_frame(on, [on, on], DT, lim) == []  # no change


def test_v1_limits_still_load():
    path = Path(__file__).resolve().parents[1] / "configs" / "generation_limits.yaml"
    lim = load_limits(path)
    assert lim.bone is None and lim.jump_body_mps is None
    assert lim.jump_hand_mps is None and lim.flicker_min_run is None
    prev, cur = _fit_of(_frame()), _fit_of(_frame({15: (0.2, -0.6, 5.0)}))
    seed = SeedContext(np.full(4, 0.3))
    # a stretched, jumping, flickering frame: v1 limits flag nothing new, with or without a seed
    assert check_frame(cur, [prev, prev], DT, lim, seed) == check_frame(cur, [prev, prev], DT, lim)
    assert check_frame(cur, [prev, prev], DT, lim) == check_frame(_fit(), [_fit(), _fit()], DT, lim)


def test_limits_v2_round_trip(tmp_path):
    lim = _limits_v2(bone=(0.85, 1.2), jump_body_mps=4.5, jump_hand_mps=9.0, flicker_min_run=4)
    path = tmp_path / "limits.yaml"
    save_limits(lim, path)
    back = load_limits(path)
    assert back == lim
    assert back.bone == (0.85, 1.2) and back.flicker_min_run == 4
