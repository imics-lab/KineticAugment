"""Tests for the fixers (need SMPL-X and the cached clip)."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from tests.hand_assets import MODEL_DIR, requires_smplx

CLIP = Path(__file__).resolve().parents[1] / "data" / "test_output" / "01988_hands.npz"
needs_clip = pytest.mark.skipif(not CLIP.exists(), reason="cached test clip absent")
DT = 1.0 / 30.0
_cache = {}


def _setup():
    if not _cache:
        from kinetic_augment.body_model.hand_observations import load_hand_clip
        from kinetic_augment.generation.angles import bone_axes
        from kinetic_augment.generation.calibration import calibrate
        from kinetic_augment.generation.fitting import FrameFitter
        from kinetic_augment.generation.frames import frames_from_hand_clip

        frames = frames_from_hand_clip(load_hand_clip(CLIP))[36:128]
        fitter = FrameFitter.for_frames(frames, model_dir=MODEL_DIR)
        fits = fitter.fit_clip(frames)
        axes = bone_axes(fitter.skeleton.rest_joints, fitter.skeleton.parents)
        limits = calibrate([fits], [30.0], axes, min_samples=20)
        _cache.update(frames=frames, fitter=fitter, fits=fits, limits=limits)
    return _cache["frames"], _cache["fitter"], _cache["fits"], _cache["limits"]


def _points(frame, ref):
    """Body fitted landmarks and hand landmarks that are valid in `ref`."""
    from kinetic_augment.generation.fitting import BODY_FITTED_MP

    idx = list(BODY_FITTED_MP)
    pts = [frame.body[idx][ref.body_valid[idx]]]
    for s in range(2):
        if ref.hand_valid[s]:
            pts.append(frame.hands[s])
    return np.concatenate(pts)


def _mpjpe(frame, clean):
    return float(np.linalg.norm(_points(frame, clean) - _points(clean, clean), axis=-1).mean())


@requires_smplx
@needs_clip
def test_fix_clears_angle_violation():
    from kinetic_augment.generation.checks import check_frame
    from kinetic_augment.generation.fixers import ProjectClampFixer
    from kinetic_augment.generation.standin import Damage, apply_damage

    frames, fitter, fits, limits = _setup()
    t = 10
    fixer = ProjectClampFixer(fitter, limits)
    cases = [
        (16, "swing_u", 1.0),
        (17, "swing_v", -1.0),
        (18, "swing_u", 1.0),
        (19, "swing_v", 1.0),
    ]
    damaged, fixed_frames = [], []
    for joint, axis, sign in cases:
        d = Damage("angle_violation", "body", joint, 0.6, sign=sign, axis=axis)
        bad = apply_damage(frames[t], fits[t], d, fitter, limits)
        fit_bad = fitter.fit(bad)
        viol = check_frame(fit_bad, [], DT, limits)
        assert any(v.kind == "angle" and v.joint == joint for v in viol)
        damaged.append(bad)
        fixed_frames.append(fixer.fix(bad, fit_bad, viol, [], DT))
    refits = fitter.fit_clip(fixed_frames)
    for (joint, axis, _), refit in zip(cases, refits):
        viol = check_frame(refit, [], DT, limits)
        left = [(v.axis, v.value - v.limit) for v in viol if v.kind == "angle" and v.joint == joint]
        assert not [x for x in left if x[0] == axis], left  # the clamped axis is clear
        # Known refit limitation: the refit can push a little of the correction into an untouched
        # axis (measured: shoulder twist, a few 1e-4 to 1e-3 rad past its limit). Bounded here.
        assert all(abs(excess) < 5e-3 for _, excess in left), left


@requires_smplx
@needs_clip
def test_fix_reduces_error_to_clean():
    from kinetic_augment.generation.checks import check_frame
    from kinetic_augment.generation.fixers import ProjectClampFixer
    from kinetic_augment.generation.standin import (
        DAMAGE_TYPES,
        MAGNITUDES,
        StandInGenerator,
        apply_damage,
    )

    frames, fitter, fits, limits = _setup()
    gen = StandInGenerator(frames, fits, fitter, limits, seed=0)
    fixer = ProjectClampFixer(fitter, limits)
    n = len(frames)
    for kind in DAMAGE_TYPES:
        bad_frames, clean = [], []
        while len(bad_frames) < 20:
            t = int(gen.rng.integers(n))
            d = gen._draw(kind, t)
            if d is None:
                continue
            d = dataclasses.replace(d, magnitude=MAGNITUDES[kind][-1])
            bad_frames.append(apply_damage(frames[t], fits[t], d, fitter, limits))
            clean.append(frames[t])
        bad_fits = fitter.fit_clip(bad_frames)
        before, after = [], []
        for bad, fit, ref in zip(bad_frames, bad_fits, clean):
            fixed = fixer.fix(bad, fit, check_frame(fit, [], DT, limits), [], DT)
            before.append(_mpjpe(bad, ref))
            after.append(_mpjpe(fixed, ref))
        assert np.mean(after) < np.mean(before), (kind, np.mean(before), np.mean(after))


@requires_smplx
@needs_clip
def test_fix_leaves_clean_frame_nearly_unchanged():
    import copy

    from kinetic_augment.generation.fitting import BODY_FITTED_MP
    from kinetic_augment.generation.fixers import ProjectClampFixer

    frames, fitter, fits, limits = _setup()
    fixer = ProjectClampFixer(fitter, limits)
    idx = list(BODY_FITTED_MP)
    moves = []
    for t in range(5, 85, 10):
        frame = copy.deepcopy(frames[t])
        fixed = fixer.fix(frame, fits[t], [], [], DT)
        np.testing.assert_array_equal(frame.body, frames[t].body)
        np.testing.assert_array_equal(frame.hands, frames[t].hands)
        moves.append(np.linalg.norm(fixed.body[idx] - frames[t].body[idx], axis=-1))
    assert np.median(np.concatenate(moves)) < 0.01


@requires_smplx
@needs_clip
def test_speed_cap():
    from scipy.spatial.transform import Rotation

    from kinetic_augment.generation.angles import relative_angle
    from kinetic_augment.generation.fixers import ProjectClampFixer

    _, fitter, fits, limits = _setup()
    fit = fits[10]
    elbow = 18
    capped = dataclasses.replace(limits, angle={}, speed={elbow: 10.0})
    fixer = ProjectClampFixer(fitter, capped)
    rot = fit.rotations.copy()
    axis = limits.axes[elbow]
    rot[elbow] = (Rotation.from_rotvec(axis * 1.0) * Rotation.from_rotvec(rot[elbow])).as_rotvec()
    cur = dataclasses.replace(fit, rotations=rot)
    assert relative_angle(fit.rotations[elbow][None], rot[elbow][None])[0] == pytest.approx(1.0)
    new = fixer.fix_rotations(cur, [fit], DT)
    got = relative_angle(fit.rotations[elbow][None], new[elbow][None])[0]
    assert abs(got - 10.0 / 30.0) < 1e-6
    others = np.delete(np.arange(55), elbow)
    np.testing.assert_array_equal(new[others], rot[others])


def test_stubs_raise():
    from kinetic_augment.generation.fixers import GuidedFixer, ResampleFixer

    with pytest.raises(NotImplementedError, match="trained generator"):
        ResampleFixer().fix(None, None, [], [], DT)
    with pytest.raises(NotImplementedError, match="differentiable"):
        GuidedFixer().fix(None, None, [], [], DT)


def _bend(rot, axis):
    from kinetic_augment.generation.angles import swing_twist

    return float(np.hypot(*swing_twist(rot[None], axis)[0][1:]))


@requires_smplx
@needs_clip
def test_elbow_clamp_keeps_wrist_global_and_hand():
    from kinetic_augment.body_model.assembly import global_rotations
    from kinetic_augment.generation.angles import swing_twist
    from kinetic_augment.generation.fixers import ProjectClampFixer

    frames, fitter, fits, limits = _setup()
    fit, frame = fits[10], frames[10]
    par = fitter.skeleton.parents
    st = swing_twist(fit.rotations[18][None], limits.axes[18])[0]
    ang = dict(limits.angle)
    ang[18] = {"swing_u": (st[1] - 9, st[1] - 0.4)}  # forces a 0.4 rad elbow clamp
    fixer = ProjectClampFixer(fitter, dataclasses.replace(limits, angle=ang))
    new = fixer.fix_rotations(fit, [], DT)
    assert np.linalg.norm(new[18] - fit.rotations[18]) > 0.3
    g_new, g_old = global_rotations(new, par), global_rotations(fit.rotations, par)
    assert np.abs(g_new[20] - g_old[20]).max() <= 1e-9
    out = fixer.fix(frame, fit, [], [], DT)
    np.testing.assert_array_equal(out.hands[0], frame.hands[0])


@requires_smplx
@needs_clip
def test_wrist_bend_clamp_turns_hand():
    from kinetic_augment.generation.fixers import ProjectClampFixer

    frames, fitter, fits, limits = _setup()
    fit, frame = fits[10], frames[10]
    b0 = _bend(fit.rotations[20], limits.axes[20])
    hi = b0 * 0.5
    ang = dict(limits.angle)
    ang[20] = {"bend": (0.0, hi)}
    fixer = ProjectClampFixer(fitter, dataclasses.replace(limits, angle=ang))
    out = fixer.fix(frame, fit, [], [], DT)
    assert np.abs(out.hands[0] - frame.hands[0]).max() > 1e-3  # the hand turned
    refit = fitter.fit(out)
    assert abs(_bend(refit.rotations[20], limits.axes[20]) - hi) < 0.05


@requires_smplx
@needs_clip
def test_bend_speed_cap():
    from kinetic_augment.generation.angles import with_bend as _with_bend
    from kinetic_augment.generation.fixers import ProjectClampFixer

    _, fitter, fits, limits = _setup()
    fit, j = fits[10], 26
    bp = _bend(fit.rotations[j], limits.axes[j])
    for sign in (1.0, -1.0):
        cur = fit.rotations.copy()
        cur[j] = _with_bend(cur[j], limits.axes[j], max(bp + sign * 0.5, 0.0))
        fixer = ProjectClampFixer(fitter, dataclasses.replace(limits, angle={}, speed={j: 1.0}))
        new = fixer.fix_rotations(dataclasses.replace(fit, rotations=cur), [fit], DT)
        target = bp + sign * 1.0 * DT
        assert abs(_bend(new[j], limits.axes[j]) - max(target, 0.0)) < 1e-9


@requires_smplx
@needs_clip
def test_body_not_ok_changes_only_hands():
    from kinetic_augment.generation.fixers import ProjectClampFixer

    frames, fitter, fits, limits = _setup()
    fit, frame = fits[10], frames[10]
    b0 = _bend(fit.rotations[27], limits.axes[27])
    ang = {27: {"bend": (0.0, b0 * 0.5)}}
    fixer = ProjectClampFixer(fitter, dataclasses.replace(limits, angle=ang, speed={}))
    no_body = dataclasses.replace(fit, body_ok=False)
    out = fixer.fix(frame, no_body, [], [], DT)
    np.testing.assert_array_equal(out.body, frame.body)
    assert np.abs(out.hands[0] - frame.hands[0]).max() > 1e-4


@requires_smplx
@needs_clip
def test_propagated_shift_is_projection_difference():
    from kinetic_augment.generation.angles import swing_twist
    from kinetic_augment.generation.fitting import BODY_FITTED_MP
    from kinetic_augment.generation.fixers import ProjectClampFixer

    frames, fitter, fits, limits = _setup()
    fit, frame = fits[10], frames[10]
    st = swing_twist(fit.rotations[18][None], limits.axes[18])[0]
    ang = {18: {"swing_u": (st[1] - 9, st[1] - 0.4)}}
    lim = dataclasses.replace(
        limits, angle=ang, speed={}, accel={}, residual_body_m=10.0, residual_hand_mm=1e9
    )
    fixer = ProjectClampFixer(fitter, lim)
    new = fixer.fix_rotations(fit, [], DT)
    idx = list(BODY_FITTED_MP)
    expect = (
        frame.body[idx]
        + fitter.body_from_rotations(fit, new)[idx]
        - fitter.body_from_rotations(fit, fit.rotations)[idx]
    )
    out = fixer.fix(frame, fit, [], [], DT)
    np.testing.assert_allclose(out.body[idx], expect, atol=1e-12)
    assert np.abs(out.body[idx] - frame.body[idx]).max() > 1e-2
