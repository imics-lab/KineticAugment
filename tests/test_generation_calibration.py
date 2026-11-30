"""Tests for calibration of the generation limits (synthetic fits, no model files needed)."""

import numpy as np
import pytest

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


# ---- version 2: frame-level budget ----

from kinetic_augment.generation.calibration import calibrate_budget  # noqa: E402
from kinetic_augment.generation.checks import SeedContext  # noqa: E402
from kinetic_augment.generation.frames import Frame  # noqa: E402


def _body_frame(rng, jitter):
    pts = np.zeros((33, 3))
    for i, (sh, el, wr) in enumerate(((11, 13, 15), (12, 14, 16))):
        x = 0.2 * (1 if i == 0 else -1)
        pts[sh], pts[el], pts[wr] = (x, 0, 0), (x, -0.3, 0), (x, -0.6, 0)
    pts += rng.normal(0, jitter, pts.shape)
    hands = rng.normal(0, 0.002, (2, 21, 3)) + np.linspace(0, 0.1, 21)[None, :, None]
    return Frame(pts, np.ones(33, bool), hands, np.array([True, True]))


def _independent_clip(rng, n):
    """Every joint moves independently, so per-joint tails add up in the union."""
    fits = []
    for _ in range(n):
        f = _fit(rng.normal(0, 0.1, (55, 3)))
        f.frame = _body_frame(rng, 0.003)
        fits.append(f)
    return fits


def _budget_setup(n_clips=3, n=200):
    rng = np.random.default_rng(7)
    axes = _axes()
    clips = [_independent_clip(rng, n) for _ in range(n_clips)]
    seeds = [SeedContext.from_frames([f.frame for f in c[:16]]) for c in clips]
    return axes, clips, seeds


def test_calibrate_budget_hits_budget():
    axes, clips, seeds = _budget_setup()
    fps = [FPS] * len(clips)
    v1 = calibrate(clips, fps, axes)
    assert false_positive_rate(clips, fps, v1)["rate"] > 0.05  # the problem: tails add up
    lim = calibrate_budget(clips, fps, axes, seeds, budget=0.01, window=8)
    assert lim.meta["version"] == 2 and lim.meta["budget"] == 0.01 and lim.meta["window"] == 8
    achieved = lim.meta["achieved_rate"]
    assert 0.0 < achieved <= 0.01 + 0.001
    assert 0 < lim.meta["p"] <= 0.01
    # the reported rate is what check_frame really flags
    fp = false_positive_rate(clips, fps, lim, seeds)
    assert fp["rate"] == pytest.approx(achieved)
    assert lim.bone is not None and lim.jump_body_mps is not None and lim.jump_hand_mps is not None


def test_calibrate_budget_flicker_min_run():
    axes, clips, seeds = _budget_setup(n_clips=2, n=300)
    for c in clips:  # left hand present for runs of 20, absent for runs of 20, plus one glitch
        for t, f in enumerate(c):
            f.frame.hand_valid[0] = (t // 20) % 2 == 0
            f.hand_ok = np.array([f.frame.hand_valid[0], True])
        c[150].frame.hand_valid[0] = not c[150].frame.hand_valid[0]
    lim = calibrate_budget(clips, [FPS] * 2, axes, seeds, budget=0.05)
    assert lim.flicker_min_run is not None and 1 <= lim.flicker_min_run <= 21


def test_calibrate_budget_terminates_when_unreachable(monkeypatch):
    from kinetic_augment.generation import calibration

    axes, clips, seeds = _budget_setup(n_clips=1, n=100)
    calls = []

    def rate(self, limits):
        calls.append(1)
        return 0.5

    monkeypatch.setattr(calibration._BudgetFit, "rate", rate)
    lim = calibrate_budget(clips, [FPS], axes, seeds, budget=0.01, max_iter=30)
    assert lim.meta["achieved_rate"] == 0.5 and len(calls) <= 3
    assert lim.meta["p"] == pytest.approx(1e-7)


def test_calibrate_budget_tiny_set_reports_rate():
    axes, clips, seeds = _budget_setup(n_clips=1, n=2)
    lim = calibrate_budget(clips, [FPS], axes, seeds, budget=0.01)
    assert lim.meta["skipped"] and lim.meta["achieved_rate"] == 0.0
