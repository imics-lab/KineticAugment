"""Tests for the face expression jitter (millimetre landmark edits, scores, draws, fallbacks)."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from kinetic_augment.augmentations.face import (
    BLENDSHAPE_GROUPS,
    SIDES,
    BlinkInsertion,
    ExpressionJitter,
    HeadPose,
    face_geometry,
)
from kinetic_augment.augmentations.clip import ClipData
from kinetic_augment.body_model.face_correspondence import (
    INNER_LIP,
    LEFT_EYE,
    LEFT_EYEBROW,
    OUTER_LIP,
    RIGHT_EYE,
    RIGHT_EYEBROW,
    RIGID,
)
from kinetic_augment.body_model.assembly import HEAD, global_rotations
from tests.clip_fixtures import synthetic_clip
from tests.hand_assets import requires_smplx

NAMES = (
    "_neutral", "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft",
    "browOuterUpRight", "cheekPuff", "cheekSquintLeft", "cheekSquintRight", "eyeBlinkLeft",
    "eyeBlinkRight", "eyeLookDownLeft", "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight",
    "eyeLookOutLeft", "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight", "eyeSquintLeft",
    "eyeSquintRight", "eyeWideLeft", "eyeWideRight", "jawForward", "jawLeft", "jawOpen",
    "jawRight", "mouthClose", "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft",
    "mouthFrownRight", "mouthFunnel", "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthPressLeft", "mouthPressRight", "mouthPucker", "mouthRight", "mouthRollLower",
    "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper", "mouthSmileLeft", "mouthSmileRight",
    "mouthStretchLeft", "mouthStretchRight", "mouthUpperUpLeft", "mouthUpperUpRight",
    "noseSneerLeft", "noseSneerRight",
)  # fmt: skip


class _Clip:
    """Minimal ClipData stand-in with the face fields."""

    def __init__(self, face_local, face_valid, blendshapes, fps=30.0):
        self.face_local = face_local
        self.face_valid = face_valid
        self.blendshapes = blendshapes
        self.blendshape_names = NAMES
        self.fps = fps

    def replace(self, **changes):
        out = _Clip(self.face_local, self.face_valid, self.blendshapes, self.fps)
        for k, v in changes.items():
            setattr(out, k, v)
        return out


def _median_face(lid_half_height=0.004, seed=0):
    """A (478, 3) face with a readable layout (metres): eyes at +-x, brows above, nose out."""
    rng = np.random.default_rng(seed)
    m = rng.uniform(-0.08, 0.08, (478, 3))
    for eye, cx in ((RIGHT_EYE, -0.03), (LEFT_EYE, 0.03)):
        for i, p in enumerate(eye):
            a = 2 * np.pi * i / len(eye)
            m[p] = (cx + 0.012 * np.cos(a), 0.03 + lid_half_height * np.sin(a), 0.0)
    m[33], m[133], m[263], m[362] = (-0.042, 0.03, 0), (-0.018, 0.03, 0), (0.042, 0.03, 0), (
        0.018,
        0.03,
        0,
    )  # fmt: skip
    for brow, cx in ((RIGHT_EYEBROW, -0.03), (LEFT_EYEBROW, 0.03)):
        for i, p in enumerate(brow):
            m[p] = (cx + 0.004 * (i - 4.5), 0.05 + 0.002 * (i % 3), 0.0)
    for i, p in enumerate(range(468, 473)):
        m[p] = (-0.03 + 0.003 * np.cos(i), 0.03 + 0.003 * np.sin(i), 0.005)
    for i, p in enumerate(range(473, 478)):
        m[p] = (0.03 + 0.003 * np.cos(i), 0.03 + 0.003 * np.sin(i), 0.005)
    m[4] = (0.0, 0.0, 0.03)
    m[50], m[280] = (-0.035, -0.01, 0.0), (0.035, -0.01, 0.0)
    return m


def _clip(frames=60, seed=0, valid=None, median=None):
    rng = np.random.default_rng(seed)
    base = _median_face() if median is None else median
    face = np.tile(base, (frames, 1, 1)) + rng.normal(scale=1e-5, size=(frames, 478, 3))
    scores = rng.uniform(0.2, 0.8, size=(frames, 52))
    ok = np.ones(frames, dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    face[~ok] = np.nan
    scores[~ok] = np.nan
    return _Clip(face, ok, scores)


def _same(a, b):
    return np.array_equal(a, b, equal_nan=True)


def _draw(aug, brows=(0, 0), eyes=(0, 0), cheeks=(0, 0), yaw=0.0, pitch=0.0, scale=1.0):
    d = aug.identity_draw()
    d["brows_mm"] = dict(zip(SIDES, map(float, brows)))
    d["eyes_mm"] = dict(zip(SIDES, map(float, eyes)))
    d["cheeks_mm"] = dict(zip(SIDES, map(float, cheeks)))
    d["gaze_deg"] = {"yaw": yaw, "pitch": pitch}
    d["mouth_scale"] = scale
    return d


def test_groups_partition_names():
    for name in NAMES[1:]:
        hits = [g for g, member in BLENDSHAPE_GROUPS.items() if member(name)]
        assert len(hits) == 1, (name, hits)
    assert not any(member("_neutral") for member in BLENDSHAPE_GROUPS.values())
    assert BLENDSHAPE_GROUPS["brows"]("browInnerUp")


def test_geometry_axes_and_sets():
    clip = _clip()
    geo = face_geometry(clip.face_local, clip.face_valid)
    assert geo.x @ np.array([1.0, 0, 0]) > 0.99 and geo.y @ np.array([0, 1.0, 0]) > 0.99
    assert geo.z @ np.array([0, 0, 1.0]) > 0.99
    assert abs(geo.x @ geo.y) < 1e-9
    assert len(geo.brows) == 20
    assert set(geo.iris[0]) == set(range(468, 473)) and set(geo.iris[1]) == set(range(473, 478))
    assert list(geo.cheek_anchor[0]) == [50] and list(geo.cheek_anchor[1]) == [280]
    assert all(len(u) and len(lo) for u, lo in zip(geo.upper_lid, geo.lower_lid))
    assert set(geo.lips) == set(OUTER_LIP) | set(INNER_LIP)
    f = geo.field(geo.brows, 0.008)
    assert f.shape == (478,) and np.all((0 <= f) & (f <= 1))
    assert all(f[p] == 1.0 for p in geo.brows if p not in RIGID)
    assert not f[list(RIGID)].any() and not f[geo.lips].any() and not f[468:478].any()


def test_identity_exact():
    aug = ExpressionJitter()
    clip = _clip()
    out = aug.apply(clip, aug.identity_draw(), None)
    assert _same(out.face_local, clip.face_local)
    assert _same(out.blendshapes, clip.blendshapes)


def test_default_draw_leaves_mouth_rigid_and_lips_alone():
    aug = ExpressionJitter()
    clip = _clip()
    geo = face_geometry(clip.face_local, clip.face_valid)
    for seed in range(5):
        draw = aug.sample(np.random.default_rng(seed), clip, None)
        assert draw["mouth_scale"] == 1.0
        out = aug.apply(clip, draw, None)
        for idx in (list(RIGID), list(geo.lips)):
            assert _same(out.face_local[:, idx], clip.face_local[:, idx])
        mouth = [i for i, n in enumerate(NAMES) if BLENDSHAPE_GROUPS["mouth_jaw"](n)]
        assert _same(out.blendshapes[:, mouth], clip.blendshapes[:, mouth])
    assert not _same(out.face_local, clip.face_local)


def test_brow_draw_moves_every_brow_point_exactly_along_y():
    aug = ExpressionJitter()
    clip = _clip()
    geo = face_geometry(clip.face_local, clip.face_valid)
    out = aug.apply(clip, _draw(aug, brows=(2.0, 2.0)), None)
    shift = out.face_local - clip.face_local
    for p in geo.brows:
        assert np.allclose(shift[:, p], 0.002 * geo.y, atol=1e-6), p
    assert not shift[:, list(RIGID)].any()
    # a brow draw never touches the iris or lips
    assert not shift[:, 468:478].any() and not shift[:, geo.lips].any()


def test_brow_sides_move_independently():
    aug = ExpressionJitter()
    clip = _clip()
    geo = face_geometry(clip.face_local, clip.face_valid)
    out = aug.apply(clip, _draw(aug, brows=(2.0, -1.0)), None)
    shift = (out.face_local - clip.face_local)[0] @ geo.y
    neg = [p for p in geo.brows if geo.side[p] == 0]
    pos = [p for p in geo.brows if geo.side[p] == 1]
    assert np.allclose(shift[neg], 0.002, atol=1e-6) and np.allclose(shift[pos], -0.001, atol=1e-6)


def test_brow_scores_follow_the_landmarks():
    aug = ExpressionJitter()
    clip = _clip()
    clip.blendshapes[:] = 0.5
    out = aug.apply(clip, _draw(aug, brows=(2.0, 2.0)), None)
    for j, n in enumerate(NAMES):
        if n in ("browInnerUp", "browOuterUpLeft", "browOuterUpRight"):
            assert np.allclose(out.blendshapes[:, j], 0.75)
        elif n.startswith("browDown"):
            assert np.allclose(out.blendshapes[:, j], 0.25)
        else:
            assert np.allclose(out.blendshapes[:, j], 0.5)


def test_eye_widening_moves_upper_lids_only():
    aug = ExpressionJitter()
    clip = _clip()
    geo = face_geometry(clip.face_local, clip.face_valid)
    out = aug.apply(clip, _draw(aug, eyes=(1.0, 1.0)), None)
    shift = (out.face_local - clip.face_local)[0] @ geo.y
    for s in range(2):
        up = [p for p in geo.upper_lid[s] if p not in RIGID]
        assert np.allclose(shift[up], 0.001, atol=1e-6)
        assert not shift[geo.lower_lid[s]].any()
    assert (
        out.blendshapes[0, NAMES.index("eyeWideLeft")]
        > clip.blendshapes[0, NAMES.index("eyeWideLeft")]
    )


def test_eye_clamp_keeps_lids_from_crossing():
    aug = ExpressionJitter()
    clip = _clip(median=_median_face(lid_half_height=0.0005))
    geo = face_geometry(clip.face_local, clip.face_valid)

    def gaps(face):
        return [
            (face[:, geo.upper_lid[s]].mean(1) - face[:, geo.lower_lid[s]].mean(1)) @ geo.y
            for s in range(2)
        ]

    before = gaps(clip.face_local)
    assert all(b.max() < 0.002 for b in before)
    out = aug.apply(clip, _draw(aug, eyes=(-2.0, -2.0)), None)
    for b, a in zip(before, gaps(out.face_local)):
        assert np.all(a >= 0.0005 - 1e-9)
        assert np.all(a <= b + 1e-9)


def test_cheek_draw_moves_cheek_side_only():
    aug = ExpressionJitter()
    clip = _clip()
    geo = face_geometry(clip.face_local, clip.face_valid)
    out = aug.apply(clip, _draw(aug, cheeks=(2.0, 0.0)), None)
    shift = (out.face_local - clip.face_local)[0] @ geo.y
    assert np.isclose(shift[50], 0.002, atol=1e-6)
    assert shift[280] == 0.0
    assert not (shift[geo.side == 1]).any()


def test_gaze_rotates_only_iris_and_keeps_eyeball_distance():
    aug = ExpressionJitter()
    clip = _clip()
    geo = face_geometry(clip.face_local, clip.face_valid)
    out = aug.apply(clip, _draw(aug, yaw=6.0, pitch=-4.0), None)
    others = np.setdiff1d(np.arange(478), np.arange(468, 478))
    assert _same(out.face_local[:, others], clip.face_local[:, others])
    assert not np.allclose(out.face_local[:, 468:478], clip.face_local[:, 468:478])
    for s in range(2):
        idx = geo.iris[s]
        old, new = clip.face_local[:, idx], out.face_local[:, idx]
        centre = old.mean(axis=1) - 0.012 * geo.z
        d_old = np.linalg.norm(old - centre[:, None], axis=2)
        d_new = np.linalg.norm(new - centre[:, None], axis=2)
        assert np.allclose(d_old, d_new, atol=1e-9)


def test_gaze_direction_matches_scores():
    aug = ExpressionJitter()
    clip = _clip()
    geo = face_geometry(clip.face_local, clip.face_valid)

    def move(**kw):
        out = aug.apply(clip, _draw(aug, **kw), None)
        shift = out.face_local[0, 468:473].mean(0) - clip.face_local[0, 468:473].mean(0)
        return shift

    up = move(pitch=5.0)
    assert up @ geo.y > 0 and abs(up @ geo.y) > 5 * abs(up @ geo.x)
    assert move(pitch=-5.0) @ geo.y < 0
    right = move(yaw=5.0)
    assert right @ geo.x > 0 and abs(right @ geo.x) > 5 * abs(right @ geo.y)
    assert move(yaw=-5.0) @ geo.x < 0


def test_gaze_scores():
    aug = ExpressionJitter()
    clip = _clip()
    clip.blendshapes[:] = 0.5
    out = aug.apply(clip, _draw(aug, yaw=3.0, pitch=6.0), None)
    col = {n: out.blendshapes[0, j] for j, n in enumerate(NAMES)}
    assert np.isclose(col["eyeLookUpLeft"], 0.7) and np.isclose(col["eyeLookDownRight"], 0.3)
    assert np.isclose(col["eyeLookOutLeft"], 0.6) and np.isclose(col["eyeLookInRight"], 0.6)
    assert np.isclose(col["eyeLookInLeft"], 0.4) and np.isclose(col["eyeLookOutRight"], 0.4)


def test_mouth_scale_about_clip_median_when_enabled():
    aug = ExpressionJitter(ranges={"mouth_jaw": {"enabled": True, "scale": [1.5, 1.5]}})
    clip = _clip()
    geo = face_geometry(clip.face_local, clip.face_valid)
    draw = aug.sample(np.random.default_rng(0), clip, None)
    assert np.isclose(draw["mouth_scale"], 1.5)
    out = aug.apply(clip, draw, None)
    lips = clip.face_local[:, geo.lips]
    med = np.median(lips, axis=0)
    assert np.allclose(out.face_local[:, geo.lips], med + 1.5 * (lips - med))
    assert _same(out.face_local[:, list(RIGID)], clip.face_local[:, list(RIGID)])


def test_scores_stay_in_unit_interval_with_noise():
    aug = ExpressionJitter(ranges={"frame_noise_mm": 1.0, "gaze": {"sigma_deg": 8.0}})
    clip = _clip(frames=40)
    clip.blendshapes[:5] = 0.0
    clip.blendshapes[5:10] = 1.0
    for seed in range(100):
        draw = aug.sample(np.random.default_rng(seed), clip, None)
        out = aug.apply(clip, draw, None)
        assert out.blendshapes.min() >= 0.0 and out.blendshapes.max() <= 1.0


def test_side_coupling_extremes():
    clip = _clip()
    same = ExpressionJitter(ranges={"side_coupling": 1.0})
    for seed in range(5):
        d = same.sample(np.random.default_rng(seed), clip, None)["brows_mm"]
        assert d["x_neg"] == d["x_pos"]
    indep = ExpressionJitter(ranges={"side_coupling": 0.0})
    d = indep.sample(np.random.default_rng(0), clip, None)["brows_mm"]
    assert d["x_neg"] != d["x_pos"]


def test_draw_is_truncated_and_disabled_groups_are_zero():
    aug = ExpressionJitter(ranges={"eyes": {"enabled": False}, "gaze": {"enabled": False}})
    clip = _clip()
    for seed in range(100):
        draw = aug.sample(np.random.default_rng(seed), clip, None)
        assert all(abs(v) <= 3.0 for v in draw["brows_mm"].values())
        assert all(v == 0.0 for v in draw["eyes_mm"].values())
        assert draw["gaze_deg"] == {"yaw": 0.0, "pitch": 0.0}
        assert draw["noise_mm"] is None and draw["mouth_scale"] == 1.0


def test_apply_with_a_disabled_group():
    aug = ExpressionJitter(ranges={"eyes": {"enabled": False}, "gaze": {"enabled": False}})
    clip = _clip(valid=[True] * 30 + [False] * 30)
    draw = aug.sample(np.random.default_rng(1), clip, None)
    out = aug.apply(clip, draw, None)
    assert not _same(out.face_local, clip.face_local)


def test_no_face_fallback():
    aug = ExpressionJitter()
    clip = _clip(frames=40, valid=[False] * 40)
    draw = aug.sample(np.random.default_rng(0), clip, None)
    out = aug.apply(clip, draw, None)
    assert draw["fallback"] == "no_face_frames"
    assert _same(out.face_local, clip.face_local)
    assert _same(out.blendshapes, clip.blendshapes)


def test_invalid_frames_untouched():
    aug = ExpressionJitter()
    clip = _clip(frames=60, valid=[True] * 40 + [False] * 20)
    draw = aug.sample(np.random.default_rng(0), clip, None)
    out = aug.apply(clip, draw, None)
    assert "fallback" not in draw
    assert np.isnan(out.face_local[40:]).all()
    assert np.isnan(out.blendshapes[40:]).all()
    assert not _same(out.face_local[:40], clip.face_local[:40])


def test_few_valid_frames_still_edit():
    aug = ExpressionJitter()
    clip = _clip(frames=40, valid=[True] * 3 + [False] * 37)
    draw = aug.sample(np.random.default_rng(0), clip, None)
    out = aug.apply(clip, draw, None)
    assert "fallback" not in draw
    assert not _same(out.face_local[:3], clip.face_local[:3])


def test_frame_noise_varies_over_time_and_is_shared_by_sides():
    aug = ExpressionJitter(ranges={"frame_noise_mm": 0.5})
    clip = _clip(frames=60)
    draw = aug.sample(np.random.default_rng(0), clip, None)
    noise = np.asarray(draw["noise_mm"])
    assert noise.shape == (60, 3) and noise.std(axis=0).min() > 0
    geo = face_geometry(clip.face_local, clip.face_valid)
    out = aug.apply(clip, _draw(aug) | {"noise_mm": draw["noise_mm"]}, None)
    shift = (out.face_local - clip.face_local) @ geo.y
    brow_shift = shift[:, geo.brows]
    assert np.allclose(brow_shift, noise[:, :1] * 1e-3, atol=1e-6)


def test_frame_noise_fps_guard():
    aug = ExpressionJitter(ranges={"frame_noise_mm": 0.5})
    clip = _clip(frames=40)
    clip.fps = 4.0
    with pytest.raises(ValueError, match="fps"):
        aug.sample(np.random.default_rng(0), clip, None)


def test_noise_frame_count_mismatch_raises():
    aug = ExpressionJitter(ranges={"frame_noise_mm": 0.5})
    clip = _clip(frames=60)
    draw = aug.sample(np.random.default_rng(0), clip, None)
    with pytest.raises(ValueError, match="frames"):
        aug.apply(_clip(frames=50), draw, None)


def test_input_not_mutated():
    aug = ExpressionJitter()
    clip = _clip()
    before = (clip.face_local.copy(), clip.blendshapes.copy())
    aug.apply(clip, aug.sample(np.random.default_rng(2), clip, None), None)
    assert _same(clip.face_local, before[0]) and _same(clip.blendshapes, before[1])


@requires_smplx
def test_real_clip_smoke():
    aug = ExpressionJitter()
    clip = synthetic_clip(frames=40)
    before = (clip.face_local.copy(), clip.blendshapes.copy(), clip.face_valid.copy())
    out = aug.apply(clip, _draw(aug, brows=(2.0, 2.0)), None)
    assert isinstance(out, ClipData)
    assert _same(clip.face_local, before[0]) and _same(clip.blendshapes, before[1])
    assert _same(clip.face_valid, before[2])
    assert out.face_local.shape == clip.face_local.shape
    shift = np.linalg.norm(out.face_local - clip.face_local, axis=2)
    assert not shift[:, list(RIGID)].any()
    moved = shift[shift > 0]
    assert moved.size and moved.mean() > 0.0005
    same = aug.apply(clip, aug.identity_draw(), None)
    assert _same(same.face_local, clip.face_local) and _same(same.blendshapes, clip.blendshapes)


def test_unknown_group_keys_raise():
    with pytest.raises(ValueError):
        ExpressionJitter(ranges={"nose": {"enabled": True}})
    with pytest.raises(ValueError):
        ExpressionJitter(ranges={"brows": {"scale": 1.0}})
    with pytest.raises(ValueError):
        ExpressionJitter(ranges={"brows": {"sigma": 0.06}})  # the old key
    with pytest.raises(ValueError):
        ExpressionJitter(ranges={"gaze": {"sigma_mm": 1.0}})
    with pytest.raises(ValueError):
        ExpressionJitter(ranges={"min_face_frames": 30})


def test_range_validation():
    with pytest.raises(ValueError, match="brows"):
        ExpressionJitter({"brows": {"truncate_mm": 0.0}})
    with pytest.raises(ValueError):
        ExpressionJitter({"eyes": {"sigma_mm": -0.1}})
    with pytest.raises(ValueError, match="gaze"):
        ExpressionJitter({"gaze": {"truncate_deg": 0.0}})
    with pytest.raises(ValueError):
        ExpressionJitter({"side_coupling": 1.5})
    with pytest.raises(ValueError):
        ExpressionJitter({"side_coupling": -0.1})
    with pytest.raises(ValueError):
        ExpressionJitter({"frame_noise_mm": -1.0})
    with pytest.raises(ValueError):
        ExpressionJitter({"mouth_jaw": {"scale": [0.0, 1.2]}})
    with pytest.raises(ValueError):
        ExpressionJitter({"mouth_jaw": {"scale": [1.2, 0.8]}})
    ExpressionJitter({"brows": {"sigma_mm": 0.0, "truncate_mm": 0.0}})


def _blink_apply(aug, clip, blinks):
    return aug.apply(clip, {"blinks": blinks}, None)


def test_blink_midpoint_closes_upper_lid_onto_lower_lid_curve():
    aug = BlinkInsertion()
    clip = _clip(frames=40)
    geo = face_geometry(clip.face_local, clip.face_valid)
    out = _blink_apply(aug, clip, [[10, 7]])  # odd length: t = 3 is the exact midpoint
    for s in range(2):
        lo = geo.lower_lid[s]
        up = [p for p in geo.upper_lid[s] if p not in set(RIGID)]
        assert len(up) > 0

        def curve(frame_pts, pts):
            lx, ly = frame_pts[lo] @ geo.x, frame_pts[lo] @ geo.y
            o = np.argsort(lx)
            return pts @ geo.y - np.interp(pts @ geo.x, lx[o], ly[o])

        before = curve(clip.face_local[13], clip.face_local[13][up])
        after = curve(out.face_local[13], out.face_local[13][up])
        assert before.max() > 1e-3
        assert np.all(np.abs(after) < 2e-4)
        assert np.all(after > -1e-9)
        assert np.allclose(out.face_local[13, lo], clip.face_local[13, lo])
    assert out.blendshapes[13, NAMES.index("eyeBlinkLeft")] == pytest.approx(1.0)
    assert out.blendshapes[13, NAMES.index("eyeBlinkRight")] == pytest.approx(1.0)


def test_blink_near_lid_skin_moves_down_only_above_lower_lid():
    aug = BlinkInsertion()
    clip = _clip(frames=40)
    geo = face_geometry(clip.face_local, clip.face_valid)
    out = _blink_apply(aug, clip, [[10, 7]])
    before, after = clip.face_local[13], out.face_local[13]
    d = (after - before) @ geo.y
    for s in range(2):
        lo = geo.lower_lid[s]
        lx, ly = before[lo] @ geo.x, before[lo] @ geo.y
        o = np.argsort(lx)
        h = before @ geo.y - np.interp(before @ geo.x, lx[o], ly[o])
        f = geo.field(geo.upper_lid[s], 0.003)
        f[lo] = 0.0
        near = np.flatnonzero((f > 0) & (f < 1) & (geo.side == s))
        above, below = near[h[near] > 0], near[h[near] <= 0]
        up = [p for p in geo.upper_lid[s] if f[p] > 0]
        aperture = max(h[up].max(), 0.0)
        assert len(above) > 0 and len(below) > 0
        assert np.all(d[above] <= 1e-12)
        assert (d[above] < -1e-9).any()
        assert np.all(-d[above] <= aperture + 1e-9)  # c = 1 at the midpoint
        assert np.allclose(after[below], before[below])


def test_blink_changes_nothing_outside_blinks():
    aug = BlinkInsertion()
    clip = _clip(frames=40)
    out = _blink_apply(aug, clip, [[10, 7]])
    keep = np.r_[0:10, 17:40]
    assert _same(out.face_local[keep], clip.face_local[keep])
    assert _same(out.blendshapes[keep], clip.blendshapes[keep])
    assert _same(out.face_local[10], clip.face_local[10])  # closure is 0 at the ends


def test_blink_scores_take_max():
    aug = BlinkInsertion()
    clip = _clip(frames=40)
    clip.blendshapes[13, NAMES.index("eyeBlinkLeft")] = 0.99
    clip.blendshapes[10, NAMES.index("eyeBlinkLeft")] = 0.5
    out = _blink_apply(aug, clip, [[10, 7]])
    assert out.blendshapes[10, NAMES.index("eyeBlinkLeft")] == 0.5
    assert out.blendshapes[13, NAMES.index("eyeBlinkLeft")] == pytest.approx(1.0)


def test_blinks_avoid_invalid_frames_and_respect_gap():
    valid = np.ones(120, dtype=bool)
    valid[30:50] = False
    valid[90:92] = False
    clip = _clip(frames=120, valid=valid)
    aug = BlinkInsertion({"count": [2, 2], "duration_ms": [100, 300], "min_gap_ms": 300})
    gap = int(np.ceil(300 * clip.fps / 1000))
    for seed in range(40):
        draw = aug.sample(np.random.default_rng(seed), clip, None)
        blinks = draw["blinks"]
        for s, length in blinks:
            assert length >= 3
            assert valid[s : s + length].all()
        for (s0, l0), (s1, _) in zip(blinks, blinks[1:]):
            assert s1 - (s0 + l0) >= gap
        out = aug.apply(clip, draw, None)
        assert np.isfinite(out.face_local[valid]).all()
        assert np.isnan(out.face_local[~valid]).all()


def test_blink_count_and_skip_when_no_room():
    clip = _clip(frames=60)
    aug = BlinkInsertion({"count": [0, 2]})
    counts = {len(aug.sample(np.random.default_rng(s), clip, None)["blinks"]) for s in range(60)}
    assert counts == {0, 1, 2}
    short = _clip(frames=4)
    full = BlinkInsertion({"count": [2, 2], "duration_ms": [300, 300]})
    assert full.sample(np.random.default_rng(0), short, None)["blinks"] == []


def test_blink_identity_and_no_face_fallback():
    aug = BlinkInsertion()
    clip = _clip(frames=20)
    assert aug.identity_draw() == {"blinks": []}
    assert aug.apply(clip, aug.identity_draw(), None) is clip
    none = _clip(frames=20, valid=np.zeros(20, dtype=bool))
    draw = aug.sample(np.random.default_rng(0), none, None)
    assert draw["blinks"] == [] and draw["fallback"] == "no_face_frames"
    draw = {"blinks": [[2, 5]]}
    assert aug.apply(none, draw, None) is none and draw["fallback"] == "no_face_frames"


def test_blink_range_validation():
    with pytest.raises(ValueError):
        BlinkInsertion({"count": [0.5, 2]})
    with pytest.raises(ValueError):
        BlinkInsertion({"count": [3, 1]})
    with pytest.raises(ValueError):
        BlinkInsertion({"bogus": 1})


class _PoseClip:
    def __init__(self, rotations):
        self.rotations = rotations

    def replace(self, **changes):
        out = _PoseClip(self.rotations)
        for k, v in changes.items():
            setattr(out, k, v)
        return out


def _pose_clip(frames=12, seed=0):
    rng = np.random.default_rng(seed)
    rot = rng.normal(scale=0.2, size=(frames, 55, 3))
    return _PoseClip(rot), SimpleNamespace(parents=np.arange(-1, 54))  # a chain: parent = j - 1


def test_head_pose_registered_and_validated():
    from kinetic_augment.augmentations.base import AugmentationRegistry

    assert AugmentationRegistry.get("face.head_pose") is HeadPose
    assert HeadPose.regions == ("face",)
    with pytest.raises(ValueError):
        HeadPose({"yaw_truncate_deg": 0.0})


def test_head_pose_identity_exact():
    clip, ctx = _pose_clip()
    aug = HeadPose()
    out = aug.apply(clip, aug.identity_draw(), ctx)
    assert np.array_equal(out.rotations, clip.rotations)


def test_head_pose_changes_only_head_joint_and_world_angle_matches():
    clip, ctx = _pose_clip()
    aug = HeadPose()
    draw = {"yaw_deg": 4.0, "pitch_deg": -3.0, "roll_deg": 2.0}
    out = aug.apply(clip, draw, ctx)
    other = np.arange(55) != HEAD
    assert np.array_equal(out.rotations[:, other], clip.rotations[:, other])
    assert not np.allclose(out.rotations[:, HEAD], clip.rotations[:, HEAD])
    off = Rotation.from_euler("YXZ", [4.0, -3.0, 2.0], degrees=True).as_matrix()
    for t in range(clip.rotations.shape[0]):
        old = global_rotations(clip.rotations[t], ctx.parents)[HEAD]
        new = global_rotations(out.rotations[t], ctx.parents)[HEAD]
        assert np.allclose(new, off @ old, atol=1e-9)


def test_head_pose_skips_non_finite_frames():
    clip, ctx = _pose_clip()
    clip.rotations[3, HEAD] = np.nan
    out = HeadPose().apply(clip, {"yaw_deg": 4.0, "pitch_deg": 0.0, "roll_deg": 0.0}, ctx)
    assert np.isnan(out.rotations[3, HEAD]).all()
    assert not np.allclose(out.rotations[4, HEAD], clip.rotations[4, HEAD])


def test_head_pose_sample_within_truncation_and_json():
    aug = HeadPose()
    limits = {"yaw_deg": 5.0, "pitch_deg": 5.0, "roll_deg": 3.0}
    for seed in range(50):
        draw = aug.sample(np.random.default_rng(seed), None, None)
        assert set(draw) == set(limits)
        assert all(abs(draw[k]) <= v for k, v in limits.items())
        json.dumps(draw)
    json.dumps(aug.identity_draw())
