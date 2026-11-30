"""Tests for the per-frame fitter of the generation loop (need SMPL-X and the cached clip)."""

from pathlib import Path

import numpy as np
import pytest

from kinetic_augment.generation.angles import bone_axes
from tests.hand_assets import MODEL_DIR, requires_smplx

CLIP = Path(__file__).resolve().parents[1] / "data" / "test_output" / "01988_hands.npz"
_cache = {}


def _setup():
    if not _cache:
        from kinetic_augment.body_model.hand_observations import load_hand_clip
        from kinetic_augment.generation.fitting import FrameFitter
        from kinetic_augment.generation.frames import frames_from_hand_clip

        frames = frames_from_hand_clip(load_hand_clip(CLIP))[36:128]  # frames with both hands
        fitter = FrameFitter.for_frames(frames, model_dir=MODEL_DIR)
        _cache["frames"], _cache["fitter"] = frames, fitter
        _cache["fits"] = fitter.fit_clip(frames)
    return _cache["frames"], _cache["fitter"], _cache["fits"]


needs_clip = pytest.mark.skipif(not CLIP.exists(), reason="cached test clip absent")


@requires_smplx
@needs_clip
def test_fit_reproduces_clip():
    _, _, fits = _setup()
    assert np.nanmedian(np.concatenate([f.body_residual for f in fits])) < 0.03
    assert np.nanmedian(np.concatenate([f.hand_rms_mm for f in fits])) < 10


@requires_smplx
@needs_clip
def test_fit_clip_matches_fit():
    frames, fitter, fits = _setup()
    # Finger rotations are not unique: twists the 21 landmarks cannot see move by radians
    # between a batched and a single fit while the landmarks move by about a millimetre. So the
    # body rotations (joints 0-24) and the reconstructed landmarks are compared instead.
    for t in range(5):
        single = fitter.fit(frames[t])
        assert np.abs(fits[t].rotations[:25] - single.rotations[:25]).max() < 1e-2
        assert np.abs(fits[t].hand_recon - single.hand_recon).max() < 3e-3


@requires_smplx
@needs_clip
def test_missing_shoulder_marks_body_not_ok():
    frames, fitter, _ = _setup()
    import copy

    frame = copy.deepcopy(frames[0])
    frame.body_valid[11] = False
    fit = fitter.fit(frame)
    assert fit.body_ok is False
    assert np.all(fit.rotations[16:22] == 0)
    assert fit.hand_ok.any()


@requires_smplx
@needs_clip
def test_body_from_rotations_identity():
    _, fitter, fits = _setup()
    fit = fits[0]
    assert fit.body_ok
    out = fitter.body_from_rotations(fit, fit.rotations)
    from kinetic_augment.generation.fitting import BODY_FITTED_MP

    idx = list(BODY_FITTED_MP)
    np.testing.assert_allclose(out[idx], fit.body_recon[idx], atol=1e-9)


@requires_smplx
def test_bone_axes_smplx():
    from tests.clip_fixtures import get_skeleton

    sk = get_skeleton()
    axes = bone_axes(sk.rest_joints, sk.parents)
    assert np.isfinite(axes).all()
    np.testing.assert_allclose(np.linalg.norm(axes, axis=1), 1.0, atol=1e-9)
    for j, c in ((20, 28), (21, 43)):
        d = sk.rest_joints[c] - sk.rest_joints[j]
        np.testing.assert_allclose(axes[j], d / np.linalg.norm(d), atol=1e-9)


@requires_smplx
@needs_clip
def test_fit_window_matches_fit_clip_last():
    frames, fitter, _ = _setup()
    for t in (10, 40):
        win = fitter.fit_window(frames[: t + 1], window=8)
        last = fitter.fit_clip(frames[t - 7 : t + 1])[-1]
        assert win.frame is frames[t]
        assert win.body_ok == last.body_ok
        np.testing.assert_allclose(win.rotations, last.rotations, atol=1e-6)
        np.testing.assert_allclose(win.hand_recon, last.hand_recon, atol=1e-6, equal_nan=True)
    short = fitter.fit_window(frames[:3], window=8)  # fewer frames than the window
    assert short.frame is frames[2]
