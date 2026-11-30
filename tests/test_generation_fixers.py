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


# ------------------------------------------------------------------ A+, B, C


def _synth_frame(tag=0.0, arm_scale=1.0):
    from kinetic_augment.generation.frames import Frame

    body = np.zeros((33, 3))
    body[:, 2] = tag  # tag lets fakes tell frames apart
    body[11], body[12] = [0.18, -0.5, tag], [-0.18, -0.5, tag]
    body[13] = body[11] + arm_scale * np.array([0.02, 0.28, 0.0])
    body[14] = body[12] + arm_scale * np.array([-0.02, 0.28, 0.0])
    body[15] = body[13] + arm_scale * np.array([0.0, 0.1, -0.24])
    body[16] = body[14] + arm_scale * np.array([0.0, 0.1, -0.24])
    for h, w in ((17, 15), (19, 15), (21, 15), (18, 16), (20, 16), (22, 16)):
        body[h] = body[w] + np.array([0.0, 0.05, 0.0])
    return Frame(body, np.ones(33, bool), np.zeros((2, 21, 3)), np.zeros(2, bool))


class _FakeFitter:
    """fit_window returns a namespace carrying the last frame's tag."""

    def __init__(self):
        self.calls = 0

    def fit_window(self, frames, window=8):
        from types import SimpleNamespace

        self.calls += 1
        f = frames[-1]
        return SimpleNamespace(
            body_ok=True, hand_ok=np.zeros(2, bool), frame=f, tag=float(f.body[0, 2])
        )


class _ScriptGen:
    """Returns scripted frames in order; counts calls."""

    def __init__(self, frames):
        self.frames = list(frames)
        self.calls = 0
        self.guided = []

    def propose(self, history, t):
        from kinetic_augment.generation.standin import Proposal

        self.calls += 1
        return Proposal(self.frames.pop(0), None)

    def propose_guided(self, history, t, energy_fn, guide_scale):
        self.guided.append((len(history), t, energy_fn, guide_scale))
        return self.propose(history, t)


class _RecordFixer:
    def __init__(self):
        self.got = None

    def fix(self, frame, fit, violations, history, dt, *, frames=None, t=None):
        self.got = (frame, violations, frames, t)
        return frame


def _patch_check(monkeypatch, bad):
    """check_frame flags tags in ``bad`` (tag -> excess) and passes everything else."""
    from types import SimpleNamespace

    from kinetic_augment.generation import fixers as fx

    def check(fit, history, dt, limits, seed=None):
        if fit.tag in bad:
            return [SimpleNamespace(kind="x", value=1.0 + bad[fit.tag], limit=1.0)]
        return []

    monkeypatch.setattr(fx, "check_frame", check)


def test_resample_returns_first_passing_and_stops(monkeypatch):
    from kinetic_augment.generation.fixers import ResampleFixer

    _patch_check(monkeypatch, {1.0: 0.5, 2.0: 0.5})
    gen = _ScriptGen([_synth_frame(1.0), _synth_frame(2.0), _synth_frame(3.0), _synth_frame(4.0)])
    fb = _RecordFixer()
    fixer = ResampleFixer(gen, _FakeFitter(), None, fb, n=4)
    hist = [_synth_frame(0.0)] * 8
    out = fixer.fix(_synth_frame(9.0), None, [], [], DT, frames=hist, t=8)
    assert out.body[0, 2] == 3.0
    assert gen.calls == 3 and fixer.last_tries == 3
    assert fb.got is None and not fixer.last_used_fallback


def test_resample_falls_back_with_smallest_excess(monkeypatch):
    from types import SimpleNamespace

    from kinetic_augment.generation.fixers import ResampleFixer

    _patch_check(monkeypatch, {1.0: 0.9, 2.0: 0.1, 3.0: 0.5, 4.0: 0.7})
    gen = _ScriptGen([_synth_frame(x) for x in (1.0, 2.0, 3.0, 4.0, 5.0)])
    fb = _RecordFixer()
    fixer = ResampleFixer(gen, _FakeFitter(), None, fb, n=4)
    hist = [_synth_frame(0.0)] * 8
    orig_viol = [SimpleNamespace(kind="x", value=2.0, limit=1.0)]  # excess 1.0
    fixer.fix(_synth_frame(9.0), None, orig_viol, [], DT, frames=hist, t=8)
    assert gen.calls == 4 and fixer.last_tries == 4 and fixer.last_used_fallback
    frame, viol, frames, t = fb.got
    assert frame.body[0, 2] == 2.0 and viol[0].value == pytest.approx(1.1)
    assert frames is hist and t == 8


def test_resample_needs_frames():
    from kinetic_augment.generation.fixers import ResampleFixer

    fixer = ResampleFixer(_ScriptGen([]), _FakeFitter(), None, _RecordFixer())
    with pytest.raises(ValueError, match="frames"):
        fixer.fix(_synth_frame(), None, [], [], DT)


def test_guided_calls_propose_guided_and_falls_back(monkeypatch):
    from kinetic_augment.generation.fixers import GuidedFixer

    _patch_check(monkeypatch, {1.0: 0.5})
    hist = [_synth_frame(0.0)] * 8
    gen = _ScriptGen([_synth_frame(2.0), _synth_frame(1.0)])
    fb = _RecordFixer()
    fixer = GuidedFixer(gen, _FakeFitter(), None, None, fb, guide_scale=0.3)
    out = fixer.fix(_synth_frame(9.0), None, [], [], DT, frames=hist, t=8)
    assert out.body[0, 2] == 2.0 and not fixer.last_used_fallback and fb.got is None
    n_hist, t, fn, scale = gen.guided[0]
    assert (n_hist, t, scale) == (8, 8, 0.3) and callable(fn)
    fixer.fix(_synth_frame(9.0), None, [], [], DT, frames=hist, t=9)
    assert fixer.last_used_fallback and fb.got[0].body[0, 2] == 1.0 and fb.got[3] == 9
    assert len(gen.guided) == 2 and gen.calls == 2


def test_guided_energy_fn_decodes_and_is_differentiable():
    torch = pytest.importorskip("torch")
    from kinetic_augment.generation.fixers import GuidedFixer
    from kinetic_augment.generation.plausibility import calibrate_plausibility

    hist = [_synth_frame(0.001 * i) for i in range(8)]
    plaus = calibrate_plausibility([hist], [30.0], percentile=100.0)

    class Dec:
        def decode_torch(self, x0, history):
            b, h = x0.shape[:2]
            base = torch.as_tensor(history[-1].body, dtype=x0.dtype)
            body = base.expand(b, h, 33, 3) + x0[..., :1, None] * 0.0
            body = body.clone()
            body[..., 15, :] = body[..., 15, :] + x0[..., :3]
            hands = torch.zeros(b, h, 2, 21, 3, dtype=x0.dtype)
            return body, hands

    fixer = GuidedFixer(Dec(), None, None, plaus, _RecordFixer())
    fn = fixer.energy_fn(hist, DT)
    x0 = torch.zeros(2, 4, 3, dtype=torch.float64)
    x0[1, 0] = 0.3  # wrist jump in the second sample
    x0.requires_grad_(True)
    e = fn(x0)
    assert e.shape == (2,)
    ev = e.detach()
    assert float(ev[0]) == pytest.approx(0.0, abs=1e-9) and float(ev[1]) > 0
    (g,) = torch.autograd.grad(e.sum(), x0)
    assert torch.isfinite(g).all() and g[1].abs().sum() > 0


def test_project_arms_sets_seed_lengths():
    from kinetic_augment.generation.checks import SeedContext, arm_lengths
    from kinetic_augment.generation.fixers import SmoothProjectClampFixer

    seed = SeedContext.from_frames([_synth_frame()])
    fixer = SmoothProjectClampFixer(None, None, seed)
    stretched = _synth_frame(arm_scale=1.3)
    out = fixer.project_arms(stretched)
    np.testing.assert_allclose(arm_lengths(out), seed.arm_lengths, atol=1e-12)
    for s, e in ((11, 13), (13, 15), (12, 14), (14, 16)):  # directions kept
        d_in = stretched.body[e] - stretched.body[s]
        d_out = out.body[e] - out.body[s]
        np.testing.assert_allclose(
            d_out / np.linalg.norm(d_out), d_in / np.linalg.norm(d_in), atol=1e-12
        )
    np.testing.assert_array_equal(out.body[11], stretched.body[11])
    # pose hand points move with their wrist
    np.testing.assert_allclose(out.body[19] - out.body[15], stretched.body[19] - stretched.body[15])
    assert np.abs(stretched.body[13] - _synth_frame(arm_scale=1.3).body[13]).max() == 0


def test_project_arms_skips_unknown_seed_and_invalid_points():
    from kinetic_augment.generation.checks import SeedContext
    from kinetic_augment.generation.fixers import SmoothProjectClampFixer

    seed = SeedContext(arm_lengths=np.array([np.nan, np.nan, 0.2, 0.2]))
    frame = _synth_frame(arm_scale=1.3)
    frame.body_valid[16] = False
    out = SmoothProjectClampFixer(None, None, seed).project_arms(frame)
    np.testing.assert_array_equal(out.body[[13, 15]], frame.body[[13, 15]])  # no seed: unchanged
    assert np.linalg.norm(out.body[14] - out.body[12]) == pytest.approx(0.2)
    np.testing.assert_array_equal(out.body[16], frame.body[16])  # invalid wrist untouched


def test_project_clamp_accepts_new_kwargs():
    from types import SimpleNamespace

    from kinetic_augment.generation.fixers import ProjectClampFixer

    fit = SimpleNamespace(body_ok=False, hand_ok=np.zeros(2, bool))
    frame = _synth_frame()
    out = ProjectClampFixer(None, None).fix(frame, fit, [], [], DT, frames=[frame], t=3)
    np.testing.assert_array_equal(out.body, frame.body)


@requires_smplx
@needs_clip
def test_smooth_accel_cap_rotations():
    from scipy.spatial.transform import Rotation

    from kinetic_augment.generation.checks import SeedContext, joint_accel
    from kinetic_augment.generation.fixers import SmoothProjectClampFixer

    frames, fitter, fits, limits = _setup()
    t, elbow = 12, 18
    lim = dataclasses.replace(limits, angle={}, speed={}, accel={elbow: 20.0})
    fixer = SmoothProjectClampFixer(fitter, lim, SeedContext.from_frames(frames[:8]))
    rot = fits[t].rotations.copy()
    axis = limits.axes[elbow]
    rot[elbow] = (Rotation.from_rotvec(axis * 0.5) * Rotation.from_rotvec(rot[elbow])).as_rotvec()
    cur = dataclasses.replace(fits[t], rotations=rot)
    hist = [fits[t - 2], fits[t - 1]]
    assert joint_accel(elbow, cur, *hist[::-1], lim.axes, DT) > 20.0
    new = fixer.fix_rotations(cur, hist, DT)
    got = joint_accel(elbow, dataclasses.replace(cur, rotations=new), *hist[::-1], lim.axes, DT)
    assert got == pytest.approx(20.0 * 0.99, rel=1e-6)
    others = np.delete(np.arange(55), elbow)
    np.testing.assert_array_equal(new[others], rot[others])


@requires_smplx
@needs_clip
def test_smooth_fixer_lower_accel_than_a_and_seed_lengths():
    from kinetic_augment.generation.checks import SeedContext, arm_lengths, check_frame, joint_accel
    from kinetic_augment.generation.fixers import ProjectClampFixer, SmoothProjectClampFixer
    from kinetic_augment.generation.standin import Damage, apply_damage

    frames, fitter, fits, limits = _setup()
    seed = SeedContext.from_frames(frames[:8])
    a = ProjectClampFixer(fitter, limits)
    ap = SmoothProjectClampFixer(fitter, limits, seed)
    worse = 0
    for t in (12, 30, 50):
        d = Damage("joint_jump", "body", 15, 0.12, direction=(0.0, 0.0, 1.0))
        bad = apply_damage(frames[t], fits[t], d, fitter, limits)
        hist = fits[t - 2 : t]
        fit_bad = fitter.fit_window(frames[t - 7 : t] + [bad], 8)
        viol = check_frame(fit_bad, hist, DT, limits, seed)
        out_a = a.fix(bad, fit_bad, viol, hist, DT)
        out_p = ap.fix(bad, fit_bad, viol, hist, DT, frames=frames[:t], t=t)
        np.testing.assert_allclose(arm_lengths(out_p), seed.arm_lengths, atol=1e-9)
        acc = []
        for out in (out_a, out_p):
            refit = fitter.fit_window(frames[t - 7 : t] + [out], 8)
            vals = [joint_accel(j, refit, hist[1], hist[0], limits.axes, DT) for j in (16, 18)]
            acc.append(sum(v for v in vals if v is not None))
        worse += acc[1] >= acc[0]
    assert worse == 0
