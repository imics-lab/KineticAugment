"""Tests for the stand-in generator (need SMPL-X and the cached clip)."""

from pathlib import Path

import numpy as np
import pytest

from tests.hand_assets import MODEL_DIR, requires_smplx

CLIP = Path(__file__).resolve().parents[1] / "data" / "test_output" / "01988_hands.npz"
needs_clip = pytest.mark.skipif(not CLIP.exists(), reason="cached test clip absent")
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


def _gen(seed=0, p=0.2):
    from kinetic_augment.generation.standin import StandInGenerator

    frames, fitter, fits, limits = _setup()
    return StandInGenerator(frames, fits, fitter, limits, seed=seed, p=p)


@requires_smplx
@needs_clip
def test_no_damage_returns_clean_frame():
    frames = _setup()[0]
    gen = _gen(p=0.0)
    for t in range(10):
        prop = gen.propose([], t)
        assert prop.damage is None
        np.testing.assert_array_equal(prop.frame.body, frames[t].body)


@requires_smplx
@needs_clip
def test_damage_rate():
    gen = _gen(p=0.2)
    n = len(_setup()[0])
    hit = sum(gen.propose([], t % n).damage is not None for t in range(500))
    assert 0.15 <= hit / 500 <= 0.25


@requires_smplx
@needs_clip
def test_angle_violation_is_detected():
    from kinetic_augment.generation.checks import check_frame
    from kinetic_augment.generation.standin import (
        DETECTABLE_BODY_AXES,
        MAGNITUDES,
        Damage,
        apply_damage,
    )

    frames, fitter, fits, limits = _setup()
    t = 10
    found = {}
    for mag in MAGNITUDES["angle_violation"]:
        for joint in (16, 17, 18, 19):
            for i, axis in enumerate(
                a for a in DETECTABLE_BODY_AXES if a in limits.angle.get(joint, {})
            ):
                for sign in ((1.0, -1.0)[(i + joint) % 2],):
                    d = Damage("angle_violation", "body", joint, mag, sign=sign, axis=axis)
                    damaged = apply_damage(frames[t], fits[t], d, fitter, limits)
                    viol = check_frame(fitter.fit(damaged), [], 1 / 30, limits)
                    found[(mag, joint, axis, sign)] = any(
                        v.kind == "angle" and v.joint == joint for v in viol
                    )
    assert found and all(found.values()), [k for k, v in found.items() if not v]


@requires_smplx
@needs_clip
def test_bone_stretch_changes_length():
    from kinetic_augment.generation.standin import MAGNITUDES, Damage, apply_damage

    frames, fitter, fits, limits = _setup()
    f = frames[10]
    for mp, parent in ((13, 11), (14, 12), (15, 13), (16, 14)):
        for mag in MAGNITUDES["bone_stretch"]:
            d = Damage("bone_stretch", "body", mp, mag)
            out = apply_damage(f, fits[10], d, fitter, limits)
            clean = np.linalg.norm(f.body[mp] - f.body[parent])
            new = np.linalg.norm(out.body[mp] - out.body[parent])
            np.testing.assert_allclose(abs(new - clean), mag * clean, rtol=1e-6)
            if mp in (13, 14):  # the wrist rides along with its elbow
                np.testing.assert_allclose(
                    out.body[mp + 2] - f.body[mp + 2], out.body[mp] - f.body[mp], atol=1e-12
                )
            np.testing.assert_array_equal(out.hands, f.hands)


@requires_smplx
@needs_clip
def test_joint_jump_and_finger_violation():
    from kinetic_augment.generation.standin import Damage, apply_damage

    frames, fitter, fits, limits = _setup()
    out = apply_damage(
        frames[10],
        fits[10],
        Damage("joint_jump", "body", 14, 0.06, direction=(0.0, 0.6, 0.8)),
        fitter,
        limits,
    )
    np.testing.assert_allclose(np.linalg.norm(out.body[14] - frames[10].body[14]), 0.06, rtol=1e-6)
    changed = np.nonzero(np.any(out.body != frames[10].body, axis=1))[0]
    assert list(changed) == [14]

    j = next(k for k in sorted(limits.angle) if 25 <= k <= 39)
    out = apply_damage(
        frames[10], fits[10], Damage("finger_violation", "left", j, 0.3), fitter, limits
    )
    assert not np.allclose(out.hands[0], frames[10].hands[0])
    np.testing.assert_array_equal(out.hands[1], frames[10].hands[1])


@requires_smplx
@needs_clip
def test_seed_reproducible():
    a, b = _gen(seed=3), _gen(seed=3)
    n = len(_setup()[0])
    for t in range(60):
        da = a.propose([], t % n).damage
        db = b.propose([], t % n).damage
        assert da == db
