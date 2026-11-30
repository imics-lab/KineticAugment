"""
Checks for the four scene entries: `scene.mirror`, `scene.view`, `scene.scale`, `scene.uncentre`.

Each compares the step's before / after outputs with a relationship written here from the draw's
numbers, never by calling the entry or its helpers: a reflection and a mirror permutation for
the mirror, a Kabsch fit for the view, pairwise distances for the scale and the uncentre, and a
projection-free measure of the image shift. The permutation tables (`FACE_MIRROR`) and
`blendshape_mirror` are used as data; the pose table is written out below, so the pose half of the
mirror check also cross-checks `POSE_MIRROR`. The mirror also gets a blacklist check: a gloss on
the profile's blacklist file (read here as YAML data) must never be mirrored.

Hands are compared only where they are valid and finite on both sides, so a hand missing on some
frames neither fails nor counts. Image-space checks need a camera and are NOT EVALUATED without.
"""

from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml

from ...augmentations.face_mirror import FACE_MIRROR
from ...augmentations.outputs import blendshape_mirror
from ..results import CheckResult, Status
from ..snapshots import PARTS, CheckContext, StepSnapshot, part_points
from . import register
from .universal import EXACT_TOL, _not_evaluated, outputs_pair

ANGLE_TOL = 1e-6  # radians, recovered yaw / pitch against the draw
_HAND_PARTS = ("left_hand", "right_hand")

# MediaPipe pose landmark pairs that swap sides under a mirror (nose and the centre rows stay).
_POSE_PAIRS = ((1, 4), (2, 5), (3, 6)) + tuple((i, i + 1) for i in range(7, 32, 2))
_POSE_SWAP = np.arange(33)
for _a, _b in _POSE_PAIRS:
    _POSE_SWAP[_a], _POSE_SWAP[_b] = _b, _a


# --------------------------------------------------------------------------- helpers


def _pair(snapshot: StepSnapshot, name: str):
    before, after = outputs_pair(snapshot)
    if before is None or after is None:
        return None, None, _not_evaluated(name, "no outputs")
    if len(before.times_s) != len(after.times_s):
        return None, None, _not_evaluated(name, "frame count differs")
    return before, after, None


def _pool(before, after, space: str, parts=PARTS):
    """Points of `parts` stacked: (before (T, N, D), after (T, N, D), valid on both (T, N))."""
    bs, as_, vs = [], [], []
    for part in parts:
        pb, vb = part_points(before, part, space)
        pa, va = part_points(after, part, space)
        if pb is None or pa is None:
            continue
        bs.append(pb)
        as_.append(pa)
        vs.append(vb & va)
    if not bs:
        return None, None, None
    return np.concatenate(bs, axis=1), np.concatenate(as_, axis=1), np.concatenate(vs, axis=1)


def _similarity_fit(b: np.ndarray, a: np.ndarray, reflect: bool):
    """Orthogonal Procrustes: the scale s, orthogonal Q and shift t minimising |a - (s Q b + t)|.

    One SVD per frame, so O(N). `reflect=False` keeps Q a proper rotation. Returns (s, Q, t).
    """
    mb, ma = b.mean(axis=0), a.mean(axis=0)
    bc, ac = b - mb, a - ma
    u, sing, vt = np.linalg.svd(ac.T @ bc)
    flip = np.ones(len(sing))
    if not reflect and np.linalg.det(u) * np.linalg.det(vt) < 0:
        flip[-1] = -1.0
    q = (u * flip) @ vt
    denom = float((bc**2).sum())
    s = float((sing * flip).sum() / denom) if denom > 0 else 1.0
    return s, q, ma - s * (q @ mb)


def _distance_ratio_check(
    name, before, after, space, factor, dims, reflect: bool = False
) -> CheckResult:
    """Each frame's valid points after are `factor` x a rigid motion of those before, within 1e-6.

    Fitted per frame with an orthogonal Procrustes (similarity) fit rather than all pairwise
    distances: the fit must reproduce every point (residual) and its scale must equal `factor`.
    A proper rotation is required unless `reflect`.
    """
    pb, pa, valid = _pool(before, after, space)
    if pb is None:
        return _not_evaluated(name, "no camera" if space == "image" else "no points")
    worst, points, bad_frames = 0.0, 0, []
    for t in range(len(pb)):
        keep = valid[t]
        if keep.sum() < 2:
            continue
        b, a = pb[t, keep][:, :dims], pa[t, keep][:, :dims]
        s, q, shift = _similarity_fit(b, a, reflect)
        residual = float(np.abs(a - (s * (b @ q.T) + shift)).max())
        gap = max(residual, abs(s - factor) * float(np.abs(b - b.mean(axis=0)).max()))
        points += int(keep.sum())
        worst = max(worst, gap) if not np.isnan(gap) else float("inf")
        if not (gap <= EXACT_TOL):
            bad_frames.append(t)
    if points == 0:
        return _not_evaluated(name, "no frame has two valid points on both sides")
    status = Status.FAIL if bad_frames else Status.PASS
    reason = (
        f"{len(bad_frames)} frames not a rigid motion scaled by {factor:.6g} to within "
        f"{EXACT_TOL:g}"
        if bad_frames
        else None
    )
    return CheckResult(
        name, status, worst, "m" if space == "world" else "", EXACT_TOL, None, points, reason,
        bad_frames,
    )  # fmt: skip


def _nan_aware_gap(a: np.ndarray, b: np.ndarray) -> Tuple[float, int]:
    """Largest |a - b| over entries finite in both, and the count of NaN-position mismatches."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return float("inf"), int(max(a.size, b.size))
    nan_a, nan_b = np.isnan(a), np.isnan(b)
    both = ~nan_a & ~nan_b
    gap = float(np.abs(a - b)[both].max()) if both.any() else 0.0
    return gap, int((nan_a != nan_b).sum())


def _kabsch(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """The proper rotation R minimising |target - R source| for centred (N, 3) point sets."""
    u, _, vt = np.linalg.svd(source.T @ target)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    return vt.T @ np.diag([1.0, 1.0, d if d != 0 else 1.0]) @ u.T


# --------------------------------------------------------------------------- mirror


def _reflect(points: np.ndarray, centre_x: float) -> np.ndarray:
    out = np.array(points, dtype=np.float64, copy=True)
    out[..., 0] = 2.0 * centre_x - out[..., 0]
    return out


_REPO_ROOT = Path(__file__).resolve().parents[4]


@lru_cache(maxsize=None)
def _blacklist_table(path: str) -> Dict[str, str]:
    """{gloss (lower case): category} read from the blacklist YAML, as data."""
    config = yaml.safe_load(Path(path).read_text())
    return {
        str(gloss).lower(): str(category)
        for category, entry in config["categories"].items()
        for gloss in entry["glosses"]
    }


def check_mirror_blacklist(snapshot: StepSnapshot, ctx: CheckContext) -> CheckResult:
    """A blacklisted gloss is never mirrored and its block names the right category.

    The gloss comes from the clip before the step, the list from the profile's `blacklist` file
    (read here as data, not through the entry's lookup). An allowed gloss must not be blocked.
    No gloss is REVIEW: the clip could not be screened. `blacklist: null` is NOT EVALUATED.
    """
    name = f"{snapshot.name}.blacklist"
    ranges = ctx.ranges or {}
    if "blacklist" not in ranges:
        return _not_evaluated(name, "the profile ranges carry no blacklist setting")
    setting = ranges["blacklist"]
    if setting is None:
        return _not_evaluated(name, "blacklist turned off in the profile (blacklist: null)")
    path = Path(setting)
    path = path if path.is_absolute() else _REPO_ROOT / path
    if not path.is_file():
        return _not_evaluated(name, f"blacklist file not found: {setting}")
    try:
        table = _blacklist_table(str(path))
    except Exception as exc:  # unreadable list: the clip cannot be screened
        return _not_evaluated(name, f"blacklist {setting} could not be read: {exc!r}")
    draw = snapshot.draw or {}
    mirrored, blocked = bool(draw.get("mirror")), draw.get("blocked")
    gloss = getattr(snapshot.before, "gloss", None)
    if not gloss:
        if blocked:
            return CheckResult(name, Status.FAIL, reason=f"blocked ({blocked}) without a gloss")
        return CheckResult(
            name, Status.REVIEW, reason=f"gloss unknown: not screened against {setting}"
        )
    problems: List[str] = []
    if draw.get("blacklist") == "gloss_unknown":
        problems.append(f"draw records gloss_unknown but the clip's gloss is '{gloss}'")
    category = table.get(gloss.lower())
    if category is None:
        if blocked:
            problems.append(f"'{gloss}' is not on {setting} but the mirror was blocked ({blocked})")
        note = None
    else:
        if mirrored:
            problems.append(f"'{gloss}' is blacklisted ({category}) but the clip was mirrored")
        if blocked != f"blacklist:{category}":
            expected = f"blacklist:{category}"
            problems.append(f"'{gloss}' block recorded as {blocked!r}, expected {expected}")
        note = f"'{gloss}' is blacklisted ({category}); mirror withheld"
    if problems:
        return CheckResult(name, Status.FAIL, reason="; ".join(problems))
    return CheckResult(name, Status.PASS, reason=note)


def check_mirror(snapshot: StepSnapshot, ctx: CheckContext) -> List[CheckResult]:
    results = [check_mirror_blacklist(snapshot, ctx)]
    name = f"{snapshot.name}.reflection"
    before, after, skip = _pair(snapshot, name)
    if skip is not None:
        return results + [skip]
    mirrored = bool(snapshot.draw["mirror"])
    cx = float(np.asarray(ctx.pivot, dtype=np.float64)[0])

    def expect(points, perm=None, swap_hands=False):
        if not mirrored:
            return np.asarray(points, dtype=np.float64)
        if swap_hands:
            return _reflect(points[:, ::-1], cx)
        return _reflect(points if perm is None else points[:, perm], cx)

    pairs = (
        ("pose", after.pose_world, expect(before.pose_world, _POSE_SWAP)),
        ("hands", after.hands_world, expect(before.hands_world, swap_hands=True)),
        ("face", after.face_world, expect(before.face_world, np.asarray(FACE_MIRROR, dtype=int))),
        ("head", after.head_world, expect(before.head_world)),
    )
    problems: List[str] = []
    worst = 0.0
    for label, got, want in pairs:
        gap, nan_mismatch = _nan_aware_gap(got, want)
        worst = max(worst, gap)
        if gap > EXACT_TOL or nan_mismatch:
            problems.append(f"{label}: max gap {gap:.3g}, {nan_mismatch} NaN mismatches")
    shapes = np.asarray(before.blendshapes, dtype=np.float64)
    if mirrored:
        shapes = shapes[:, blendshape_mirror(before.blendshape_names)]
    gap, nan_mismatch = _nan_aware_gap(after.blendshapes, shapes)
    worst = max(worst, gap)
    if gap > EXACT_TOL or nan_mismatch:
        problems.append(f"blendshapes: max gap {gap:.3g}, {nan_mismatch} NaN mismatches")
    hand_valid = np.asarray(before.hand_valid, dtype=bool)
    if mirrored:
        hand_valid = hand_valid[:, ::-1]
    if not np.array_equal(np.asarray(after.hand_valid, dtype=bool), hand_valid):
        problems.append("hand_valid is not the side-swapped before mask")
    for mask in ("face_valid", "body_ok"):
        if not np.array_equal(getattr(after, mask), getattr(before, mask)):
            problems.append(f"{mask} changed")
    status = Status.FAIL if problems else Status.PASS
    return results + [
        CheckResult(
            name, status, worst, "m", EXACT_TOL, reason="; ".join(problems) if problems else None
        )
    ]


def bounds_mirror(draw: Dict, ctx: CheckContext):
    return []  # the sampled value is a flag, not a number


# --------------------------------------------------------------------------- view


def check_view(snapshot: StepSnapshot, ctx: CheckContext) -> List[CheckResult]:
    name = f"{snapshot.name}.rotation"
    before, after, skip = _pair(snapshot, name)
    if skip is not None:
        return [skip, _not_evaluated(f"{snapshot.name}.distances_3d", skip.reason)]
    results = [
        _distance_ratio_check(f"{snapshot.name}.distances_3d", before, after, "world", 1.0, 3)
    ]
    pb, pa, valid = _pool(before, after, "world")
    if pb is None or valid.sum() < 3:
        return [_not_evaluated(name, "fewer than three valid points"), *results]
    b, a = pb[valid], pa[valid]
    rotation = _kabsch(b - b.mean(axis=0), a - a.mean(axis=0))
    # Yaw about y then pitch about the fixed x axis is R = Rx(pitch) Ry(yaw), whose entries give
    # R[0,2] = sin yaw, R[0,0] = cos yaw, R[2,1] = sin pitch, R[1,1] = cos pitch.
    yaw = float(np.arctan2(rotation[0, 2], rotation[0, 0]))
    pitch = float(np.arctan2(rotation[2, 1], rotation[1, 1]))
    want_yaw = float(np.radians(snapshot.draw["yaw_deg"]))
    want_pitch = float(np.radians(snapshot.draw["pitch_deg"]))
    pivot = np.asarray(ctx.pivot, dtype=np.float64)
    about_pivot = float(np.abs(a - ((b - pivot) @ rotation.T + pivot)).max())
    gap = max(abs(yaw - want_yaw), abs(pitch - want_pitch))
    problems = []
    if gap > ANGLE_TOL:
        problems.append(
            f"recovered yaw {np.degrees(yaw):.6f} / pitch {np.degrees(pitch):.6f} deg, "
            f"drawn {snapshot.draw['yaw_deg']:.6f} / {snapshot.draw['pitch_deg']:.6f}"
        )
    if about_pivot > EXACT_TOL:
        problems.append(f"points are {about_pivot:.3g} m from a rotation about the pivot")
    status = Status.FAIL if problems else Status.PASS
    results.insert(
        0,
        CheckResult(
            name, status, gap, "rad", ANGLE_TOL, reason="; ".join(problems) if problems else None
        ),
    )
    return results


def bounds_view(draw: Dict, ctx: CheckContext):
    r = ctx.tier1_ranges
    return [
        ("yaw_deg", draw["yaw_deg"], -r.yaw_deg, r.yaw_deg),
        ("pitch_deg", draw["pitch_deg"], -r.pitch_deg, r.pitch_deg),
    ]


# --------------------------------------------------------------------------- scale


def check_scale(snapshot: StepSnapshot, ctx: CheckContext) -> List[CheckResult]:
    before, after, skip = _pair(snapshot, f"{snapshot.name}.distances_3d")
    if skip is not None:
        return [skip, _not_evaluated(f"{snapshot.name}.image_differences", skip.reason)]
    factor = float(snapshot.draw["factor"])
    return [
        _distance_ratio_check(f"{snapshot.name}.distances_3d", before, after, "world", factor, 3),
        _distance_ratio_check(
            f"{snapshot.name}.image_differences", before, after, "image", factor, 2
        ),
    ]


def bounds_scale(draw: Dict, ctx: CheckContext):
    lo, hi = ctx.tier1_ranges.scale
    return [("factor", draw["factor"], lo, hi)]


# --------------------------------------------------------------------------- uncentre


def check_uncentre(snapshot: StepSnapshot, ctx: CheckContext) -> List[CheckResult]:
    names = {k: f"{snapshot.name}.{k}" for k in ("distances_3d", "image_shift", "hands_in_frame")}
    before, after, skip = _pair(snapshot, names["distances_3d"])
    if skip is not None:
        return [skip] + [
            _not_evaluated(names[k], skip.reason) for k in ("image_shift", "hands_in_frame")
        ]
    results = [_distance_ratio_check(names["distances_3d"], before, after, "world", 1.0, 3)]
    ib, ia, valid = _pool(before, after, "image")
    if ib is None or not valid.any():
        reason = "no camera" if ib is None else "no valid points"
        return results + [
            _not_evaluated(names[k], reason) for k in ("image_shift", "hands_in_frame")
        ]

    # the shift: one constant over every valid point and frame, equal to the recorded one
    delta = (ia - ib)[valid]  # (M, 3): x, y, z
    shift = np.asarray(snapshot.draw.get("image_shift", [np.nan, np.nan]), dtype=np.float64)
    problems = []
    have_shift = bool(np.isfinite(shift).all())
    spread = float("nan")
    if have_shift:
        spread = float(np.abs(delta[:, :2] - shift).max())
        if not (spread <= EXACT_TOL):
            problems.append(
                f"image points move by {spread:.3g} away from the shift {shift.tolist()}"
            )
    else:
        problems.append("no image_shift recorded")
    z_change = float(np.abs(delta[:, 2]).max())
    if not (z_change <= EXACT_TOL):
        problems.append(f"image z changed by {z_change:.3g}")
    # independent cross-check: the world translation, seen through the camera scale
    wb, wa, wvalid = _pool(before, after, "world")
    camera = ctx.camera
    if camera is not None and wb is not None and wvalid.any():
        move = (wa - wb)[wvalid]
        derived = np.median(move[:, :2], axis=0) * np.asarray(camera.scale, dtype=np.float64)
        if not have_shift:
            problems.append(f"world translation x camera scale gives {derived.tolist()}")
        elif not (float(np.abs(derived - shift).max()) <= EXACT_TOL):
            problems.append(
                f"world translation x camera scale gives {derived.tolist()}, not the "
                f"recorded shift {shift.tolist()}"
            )
    status = Status.FAIL if problems else Status.PASS
    reason = "; ".join(problems) if problems else None
    results.append(
        CheckResult(
            names["image_shift"], status, None if np.isnan(spread) else spread, "", EXACT_TOL,
            reason=reason,
        )  # fmt: skip
    )

    # the promise: hand points in frame before stay in frame
    hb, ha, hvalid = _pool(before, after, "image", _HAND_PARTS)
    inside_before = ((hb[..., :2] >= 0.0) & (hb[..., :2] <= 1.0)).all(axis=-1) & hvalid
    if not inside_before.any():
        results.append(_not_evaluated(names["hands_in_frame"], "no hand point was in frame"))
        return results
    inside_after = ((ha[..., :2] >= -EXACT_TOL) & (ha[..., :2] <= 1.0 + EXACT_TOL)).all(axis=-1)
    lost = inside_before & ~inside_after
    frames = [int(t) for t in np.nonzero(lost.any(axis=1))[0]]
    results.append(
        CheckResult(
            names["hands_in_frame"],
            Status.FAIL if lost.any() else Status.PASS,
            numerator=int(lost.sum()),
            denominator=int(inside_before.sum()),
            reason=f"{int(lost.sum())} hand points left the frame" if lost.any() else None,
            frames=frames,
        )
    )
    return results


def bounds_uncentre(draw: Dict, ctx: CheckContext):
    limit = float(draw["limit"])
    out = [
        ("u_x", draw["u"][0], 0.0, 1.0),
        ("u_y", draw["u"][1], 0.0, 1.0),
        ("limit", limit, 0.0, float(ctx.ranges.get("limit", limit))),
    ]
    shift: Optional[List[float]] = draw.get("image_shift")
    if shift is not None:
        out += [("shift_x", shift[0], -limit, limit), ("shift_y", shift[1], -limit, limit)]
    return out


register("scene.mirror", check_mirror, bounds_mirror)
register("scene.view", check_view, bounds_view)
register("scene.scale", check_scale, bounds_scale)
register("scene.uncentre", check_uncentre, bounds_uncentre)
