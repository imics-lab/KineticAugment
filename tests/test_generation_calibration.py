"""Tests for calibration of the generation limits (synthetic fits, no model files needed)."""

import numpy as np

from kinetic_augment.generation.angles import bone_axes
from kinetic_augment.generation.calibration import calibrate, false_positive_rate
from kinetic_augment.generation.fitting import FrameFit

FPS = 30.0


def _axes():
    parents = np.arange(55) - 1
    parents[0] = -1
    rest = np.zeros((55, 3))
    rest[:, 1] = np.arange(55) * 0.1
    rest[:, 0] = np.sin(np.arange(55))
    return bone_axes(rest, parents)


def _fit(rot, hand_ok=(True, True), body_ok=True):
    return FrameFit(
        body_ok=body_ok,
        body_fit=None,
        rotations=rot,
        hand_ok=np.array(hand_ok, dtype=bool),
        hand_fits={},
        body_recon=np.full((33, 3), np.nan),
        hand_recon=np.full((2, 21, 3), np.nan),
        body_residual=np.full(6, 0.005),
        hand_rms_mm=np.full(2, 3.0),
    )


def _random_clip(rng, axes, n, scale=0.05, hands=True):
    # One shared driver moves every joint along its own fixed direction, so the checks flag
    # together instead of independently.
    dirs = np.random.default_rng(99).normal(0, 1, (55, 3))
    fits = []
    for _ in range(n):
        rot = rng.normal(0, scale) * dirs
        fits.append(_fit(rot, hand_ok=(hands, hands)))
    return fits


def test_calibrate_band_and_margin():
    axes = _axes()
    rng = np.random.default_rng(0)
    twists = rng.uniform(-0.5, 0.5, 10000)
    fits = []
    for t in twists:
        rot = np.zeros((55, 3))
        rot[18] = t * axes[18]
        fits.append(_fit(rot, hand_ok=(False, False)))
    lim = calibrate([fits], [FPS], axes)
    lo, hi = lim.angle[18]["twist"]
    assert abs(lo + 0.6) < 1e-2 and abs(hi - 0.6) < 1e-2


def test_calibrated_limits_pass_their_own_data():
    axes = _axes()
    rng = np.random.default_rng(1)
    clips = [_random_clip(rng, axes, 150) for _ in range(3)]
    lim = calibrate(clips, [FPS] * 3, axes)
    assert false_positive_rate(clips, [FPS] * 3, lim)["rate"] < 0.02
    assert 0 not in lim.angle and 0 in lim.speed
    assert lim.angle[25]["bend"][0] == 0.0


def test_short_clips_skipped():
    axes = _axes()
    rng = np.random.default_rng(2)
    good = _random_clip(rng, axes, 300)
    short = [_fit(np.full((55, 3), 1.0)) for _ in range(2)]
    base = calibrate([good], [FPS], axes)
    both = calibrate([good, short], [FPS, FPS], axes)
    assert both.meta["skipped"] == [{"clip": 1, "reason": "fewer than 3 frames"}]
    assert both.angle == base.angle and both.speed == base.speed


def test_clip_without_body_skipped():
    axes = _axes()
    rng = np.random.default_rng(3)
    good = _random_clip(rng, axes, 100)
    nobody = [_fit(np.zeros((55, 3)), body_ok=False) for _ in range(5)]
    lim = calibrate([good, nobody], [FPS, FPS], axes)
    assert lim.meta["skipped"][0]["clip"] == 1


def test_sparse_joint_uncalibrated():
    axes = _axes()
    rng = np.random.default_rng(4)
    fits = _random_clip(rng, axes, 300, hands=False)
    for f in fits[:10]:
        f.hand_ok[0] = True
    lim = calibrate([fits], [FPS], axes)
    assert 30 not in lim.angle and 30 in lim.meta["uncalibrated"]
    assert 30 not in lim.speed
    assert 18 in lim.angle
