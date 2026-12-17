"""Tests for SMPL-X joint noise on generated frames (need SMPL-X and the cached clip)."""

from pathlib import Path

import numpy as np
import pytest

from kinetic_augment.augmentations.profile import load_profile
from tests.hand_assets import MODEL_DIR, requires_smplx

ROOT = Path(__file__).resolve().parents[1]
CLIP = ROOT / "data" / "test_output" / "01988_hands.npz"
PROFILE = ROOT / "configs" / "slr_week4_default.yaml"
_cache = {}

needs_clip = pytest.mark.skipif(not CLIP.exists(), reason="cached test clip absent")


def _setup():
    if not _cache:
        from kinetic_augment.body_model.hand_observations import load_hand_clip
        from kinetic_augment.generation.fitting import FrameFitter
        from kinetic_augment.generation.frames import frames_from_hand_clip

        frames = frames_from_hand_clip(load_hand_clip(CLIP))[36:60]
        fitter = FrameFitter.for_frames(frames, model_dir=MODEL_DIR)
        _cache.update(frames=frames, fitter=fitter, fits=fitter.fit_clip(frames))
    return _cache["frames"], _cache["fitter"], _cache["fits"]


def test_joint_profile_keeps_only_body_and_finger_entries():
    from kinetic_augment.generation.smplx_noise import joint_profile

    profile = load_profile(PROFILE)
    joint = joint_profile(profile, seed=7)
    on = {e.name for e in joint.entries if e.enabled}
    assert on == {"body.joint_coupled_noise", "fingers.joint_coupled_noise"}
    assert joint.seed == 7
    assert profile.entry("scene.mirror").enabled  # the input profile is not changed


@requires_smplx
@needs_clip
def test_zero_noise_delta_returns_the_frames():
    from kinetic_augment.generation.smplx_noise import smplx_noise

    frames, fitter, fits = _setup()
    profile = load_profile(PROFILE)
    for e in profile.entries:
        if e.name.endswith("joint_coupled_noise"):
            e.ranges = {**e.ranges, "sigma_deg": 0.0, "truncate_deg": 0.0}
            if e.region == "body":
                e.ranges.update(elbow_sigma_deg=0.0, elbow_truncate_deg=0.0)
    out = smplx_noise(frames, profile, fitter, seed=1, mode="delta", fits=fits)
    for a, b in zip(frames, out):
        assert np.allclose(np.nan_to_num(a.body), np.nan_to_num(b.body), atol=1e-9)
        assert np.allclose(np.nan_to_num(a.hands), np.nan_to_num(b.hands), atol=1e-9)


@requires_smplx
@needs_clip
def test_noise_moves_arms_and_fingers_and_depends_on_seed():
    from kinetic_augment.generation.smplx_noise import smplx_noise

    frames, fitter, fits = _setup()
    profile = load_profile(PROFILE)
    one = smplx_noise(frames, profile, fitter, seed=1, fits=fits)
    two = smplx_noise(frames, profile, fitter, seed=2, fits=fits)
    again = smplx_noise(frames, profile, fitter, seed=1, fits=fits)
    arms = np.stack([f.body[11:17] for f in frames])
    moved = np.nanmax(np.abs(np.stack([f.body[11:17] for f in one]) - arms))
    assert 1e-3 < moved < 0.2  # metres
    hands = np.stack([f.hands for f in frames])
    assert np.nanmax(np.abs(np.stack([f.hands for f in one]) - hands)) > 1e-3
    assert not np.allclose(np.stack([f.hands for f in one]), np.stack([f.hands for f in two]))
    assert np.array_equal(np.stack([f.hands for f in one]), np.stack([f.hands for f in again]))
    # Rows other than the arms are untouched.
    assert np.array_equal(
        np.stack([f.body[:11] for f in one]),
        np.stack([f.body[:11] for f in frames]),
        equal_nan=True,
    )


@requires_smplx
@needs_clip
def test_replace_mode_puts_hands_on_the_generated_wrist():
    from kinetic_augment.generation.smplx_noise import smplx_noise

    frames, fitter, fits = _setup()
    out = smplx_noise(frames, load_profile(PROFILE), fitter, seed=3, mode="replace", fits=fits)
    for t, (a, b) in enumerate(zip(frames, out)):
        for s in range(2):
            if fits[t].hand_ok[s]:
                assert np.allclose(a.hands[s][0], b.hands[s][0])


def test_unknown_mode_is_refused():
    from kinetic_augment.generation.smplx_noise import smplx_noise

    with pytest.raises(ValueError, match="mode"):
        smplx_noise([], load_profile(PROFILE), fitter=None, mode="blend")


def _finger_steps(rotations, side_joints):
    from scipy.spatial.transform import Rotation

    r = rotations[:, side_joints]
    ok = np.isfinite(r).all(axis=(1, 2))
    r = r[ok]
    a = Rotation.from_rotvec(r[:-1].reshape(-1, 3))
    b = Rotation.from_rotvec(r[1:].reshape(-1, 3))
    return float(np.mean((a.inv() * b).magnitude()))


@requires_smplx
@needs_clip
def test_smooth_fingers_reduces_finger_motion_and_leaves_the_body():
    from kinetic_augment.generation.smplx_noise import HAND_JOINTS, clip_from_fits, smooth_fingers

    _, fitter, fits = _setup()
    clip = clip_from_fits(fits, fitter, 30.0)
    assert smooth_fingers(clip, 0.0) is clip
    smooth = smooth_fingers(clip, 2.0)
    assert np.array_equal(smooth.rotations[:, :25], clip.rotations[:, :25], equal_nan=True)
    for joints in HAND_JOINTS.values():
        assert _finger_steps(smooth.rotations, joints) < 0.7 * _finger_steps(clip.rotations, joints)


@requires_smplx
@needs_clip
def test_smooth_fingers_keeps_a_constant_pose():
    from kinetic_augment.generation.smplx_noise import clip_from_fits, smooth_fingers

    _, fitter, fits = _setup()
    clip = clip_from_fits(fits, fitter, 30.0)
    still = clip.rotations.copy()
    still[:, 25:] = still[0, 25:]
    clip = clip.replace(rotations=still)
    from scipy.spatial.transform import Rotation

    out = smooth_fingers(clip, 2.0).rotations
    ok = np.isfinite(still).all(axis=(1, 2))
    gap = Rotation.from_rotvec(out[ok].reshape(-1, 3)).inv() * Rotation.from_rotvec(
        still[ok].reshape(-1, 3)
    )
    assert gap.magnitude().max() < 1e-6


@requires_smplx
@needs_clip
def test_smoothing_with_parents_steadies_the_hand_direction_only():
    from scipy.spatial.transform import Rotation

    from kinetic_augment.body_model.assembly import global_rotations
    from kinetic_augment.generation.smplx_noise import WRISTS, clip_from_fits, smooth_fingers

    _, fitter, fits = _setup()
    clip = clip_from_fits(fits, fitter, 30.0)
    parents = np.asarray(fitter.skeleton.parents)
    smooth = smooth_fingers(clip, 2.0, parents)
    changed = ~np.isclose(smooth.rotations, clip.rotations, equal_nan=True).all(axis=(0, 2))
    assert set(np.flatnonzero(changed[:25])) <= set(WRISTS.values())

    def turn(c, joint):
        ok = np.flatnonzero(c.body_ok)
        g = Rotation.from_matrix(
            np.stack([global_rotations(c.rotations[t], parents)[joint] for t in ok])
        )
        return float(np.mean((g[:-1].inv() * g[1:]).magnitude()))

    for wrist in WRISTS.values():
        assert turn(smooth, wrist) < turn(clip, wrist)
