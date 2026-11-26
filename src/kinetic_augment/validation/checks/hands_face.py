"""
Checks for the finger and face entries: `fingers.joint_coupled_noise`, `fingers.handshape_jitter`
and `face.expression_jitter`.

Finger checks read the joint rotations in `ClipData.rotations`: the turn a joint received is
`R_after R_before^T` (the offsets are applied in the parent frame), and it is compared with the
rotation the draw promises (flexion about the joint's flexion axis, signed). The flexion axes
(`handshape.flexion_axes`) and the slot tables are read as data. `handshape.features_changed` and
`handshape_features` are used because they are the definition of the feature `handshape_jitter`
promises to preserve, not that entry's own code path. Hand bone lengths are read from the output
hand landmarks. Face checks rebuild the expected blendshapes from the drawn offsets, the recorded
noise and the [0, 1] clip, and check which face points may move from the group region tables.

Only frames where the quantity exists are compared (hand rotations finite, `face_valid` with finite
scores); the rest carry NaN and are left out, so a clip with missing frames neither fails nor
counts them. Nothing here calls an entry's `apply` or its private helpers.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np

from ...augmentations.face import BLENDSHAPE_GROUPS, GROUP_REGIONS
from ...augmentations.handshape import (
    FINGER_SLOTS,
    FINGERS,
    HAND_START,
    features_changed,
    handshape_features,
)
from ...body_model.face_correspondence import RIGID
from ..results import CheckResult, Status
from ..snapshots import CheckContext, StepSnapshot, fingerprint, part_points
from . import register
from ._geometry import left_delta_rotvec
from .universal import EXACT_TOL, _not_evaluated, outputs_pair

# Exact rotations: the turn recovered from the matrices differs from the drawn turn by float noise
# (measured max 5.6e-15 deg synthetic, 4.7e-14 deg pilot clip), so the
# constant is the 1e-9 degree floor used by the body checks.
ANGLE_TOL_DEG = 1e-9
SIDES = ("left", "right")
_HAND_INDEX = {"left": 0, "right": 1}
SLOT_COUNT = 15

# Fingertip landmarks are skinned from the hand mesh, not placed on a joint, so a finger turn
# changes the last segment's length a little. Measured max change of a tip segment over the
# synthetic clip and the pilot clip 01991 (`real_clip()`): per entry 60 seeded draws, the first 10
# with every offset at +-its truncation (corners), the rest uniform inside it (+-7.5 deg MCP/PIP
# for the noise, +-15 deg on all 45 handshape offsets, the widest limit):
#   noise     2.01e-4 m (synthetic), 1.67e-4 m (real)  -> 2x largest, rounded up: 5e-4 m
#   handshape 2.80e-3 m (synthetic), 3.08e-3 m (real)  -> 2x largest, rounded up: 6.2e-3 m
# Every other segment moved by 1e-16 m.
NOISE_TIP_TOL = 5e-4  # metres
JITTER_TIP_TOL = 6.2e-3  # metres

# MediaPipe hand landmarks: 0 wrist; thumb 1-4, index 5-8, middle 9-12, ring 13-16, pinky 17-20.
_TIPS = (4, 8, 12, 16, 20)
_HAND_SEGMENTS = tuple(
    [(0, base) for base in (1, 5, 9, 13, 17)]
    + [(i, i + 1) for base in (1, 5, 9, 13, 17) for i in range(base, base + 3)]
)


def _verdict(name: str, err: np.ndarray, tol: float, units: str) -> CheckResult:
    """PASS when the largest finite error is within `tol`; NOT EVALUATED when none is finite."""
    err = np.asarray(err, dtype=np.float64)
    finite = np.isfinite(err)
    if not finite.any():
        return _not_evaluated(name, "no frame to compare")
    worst = float(np.nanmax(err))
    if worst <= tol:
        return CheckResult(name, Status.PASS, value=worst, units=units, tolerance=tol)
    frames = sorted({int(t) for t in np.argwhere(finite & (err > tol))[:, 0]})[:3]
    return CheckResult(
        name, Status.FAIL, value=worst, units=units, tolerance=tol, frames=frames,
        reason=f"{worst:.6g} {units} exceeds {tol:.6g}",
    )  # fmt: skip


# --------------------------------------------------------------------------- fingers


def _row_max(values: np.ndarray) -> np.ndarray:
    """Per-row max of the finite entries; NaN for a row with none (one NaN hides nothing)."""
    finite = np.isfinite(values)
    return np.where(finite.any(axis=1), np.where(finite, values, -np.inf).max(axis=1), np.nan)


def _hands_in_clip(clip) -> List[str]:
    """Sides valid in at least one frame (the hands the entries turn)."""
    valid = np.asarray(clip.hand_valid, dtype=bool)
    return [s for s in SIDES if valid[:, _HAND_INDEX[s]].any()]


def _hand_bone_lengths(snapshot: StepSnapshot, tip_tol: float) -> List[CheckResult]:
    """Joint-to-joint segments stay exact; the skinned tip segments within `tip_tol`."""
    return [
        _segment_lengths(snapshot, "hand_bone_lengths", False, EXACT_TOL),
        _segment_lengths(snapshot, "fingertip_lengths", True, tip_tol),
    ]


def _segment_lengths(snapshot: StepSnapshot, label: str, tips: bool, tol: float) -> CheckResult:
    name = f"{snapshot.name}.{label}"
    before, after = outputs_pair(snapshot)
    if before is None or after is None or len(before.times_s) != len(after.times_s):
        return _not_evaluated(name, "no comparable outputs")
    pairs = np.array([p for p in _HAND_SEGMENTS if (p[1] in _TIPS) == tips])
    errs = []
    for part in ("left_hand", "right_hand"):
        b, b_ok = part_points(before, part, "world")
        a, a_ok = part_points(after, part, "world")

        def lengths(points):
            return np.linalg.norm(points[:, pairs[:, 0]] - points[:, pairs[:, 1]], axis=-1)

        ok = (b_ok[:, pairs[:, 0]] & b_ok[:, pairs[:, 1]]) & (
            a_ok[:, pairs[:, 0]] & a_ok[:, pairs[:, 1]]
        )
        diff = np.where(ok, np.abs(lengths(a) - lengths(b)), np.nan)
        errs.append(_row_max(diff))
    return _verdict(name, np.stack(errs, 1), tol, "m")


def _joint_bases(rest_joints, side: str) -> np.ndarray:
    """
    Per hand joint the basis (15, 3, 3), rows (flexion axis a, bone b, normal n = a x b), from rest.

    Written here from the clip's rest joints, not from `handshape.flexion_axes` (a test compares
    the two). The bone of a joint is its outgoing bone (the last joint of a finger uses its
    incoming bone; fingertips are not joints). The palm normal is the normalised cross product of
    the wrist-to-pinky-MCP and wrist-to-index-MCP vectors, signed to point to the palm side, which
    in the SMPL-X rest (T) pose is down (-y) on both hands. The flexion axis is `bone x normal`,
    so a positive turn about it curls the finger towards the palm.
    """
    rest = np.asarray(rest_joints, dtype=np.float64)
    start, wrist = HAND_START[side], 20 if side == "left" else 21
    to_index = rest[start + FINGER_SLOTS["index"][0]] - rest[wrist]
    to_pinky = rest[start + FINGER_SLOTS["pinky"][0]] - rest[wrist]
    palm = np.cross(to_pinky, to_index)
    palm = palm / np.linalg.norm(palm)
    if palm[1] > 0:
        palm = -palm
    bones = np.zeros((SLOT_COUNT, 3))
    for s0, s1, s2 in FINGER_SLOTS.values():
        p0, p1, p2 = rest[start + s0], rest[start + s1], rest[start + s2]
        bones[s0], bones[s1], bones[s2] = p1 - p0, p2 - p1, p2 - p1
    b = bones / np.linalg.norm(bones, axis=1, keepdims=True)
    a = np.cross(b, palm)
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    return np.stack([a, b, np.cross(a, b)], axis=1)


# Twist and abduction axes are true vectors, flexion a pseudovector: the right hand negates the
# first two (the documented mirror convention of the offsets), flexion keeps its sign.
_SIDE_SIGN = {"left": 1.0, "right": -1.0}


def _offset_turns(rest_joints, side: str, offsets_deg) -> np.ndarray:
    """(15, 3) expected rotation vectors (radians) of `offsets_deg` (flexion, twist, abduction)."""
    basis = _joint_bases(rest_joints, side)
    o = np.radians(np.asarray(offsets_deg, dtype=np.float64))
    return o[:, 0:1] * basis[:, 0] + _SIDE_SIGN[side] * (
        o[:, 1:2] * basis[:, 1] + o[:, 2:3] * basis[:, 2]
    )


def _turn_error(
    snapshot: StepSnapshot, label: str, offsets_of_side: Dict[str, np.ndarray]
) -> CheckResult:
    """Every joint's applied turn matches the expected one; every other joint is still."""
    name = f"{snapshot.name}.{label}"
    before, after = snapshot.before, snapshot.after
    expected = np.zeros(before.rotations.shape[1:])  # (J, 3), radians
    for side in _hands_in_clip(before):
        start = HAND_START[side]
        expected[start : start + SLOT_COUNT] = _offset_turns(
            before.rest_joints, side, offsets_of_side[side]
        )
    delta = left_delta_rotvec(before.rotations, after.rotations)  # (T, J, 3)
    err = np.degrees(np.linalg.norm(delta - expected[None], axis=-1))
    return _verdict(name, err, ANGLE_TOL_DEG, "deg")


def _noise_offsets(draw: Dict) -> np.ndarray:
    """(15, 3) flexion offsets (degrees) the draw gives each joint; DIP follows the PIP."""
    ratio = float(draw["dip_ratio"])
    offsets = np.zeros((SLOT_COUNT, 3))
    for f, finger in enumerate(FINGERS):
        s0, s1, s2 = FINGER_SLOTS[finger]
        mcp, pip = float(draw["mcp_deg"][f]), float(draw["pip_deg"][f])
        offsets[s0, 0], offsets[s1, 0], offsets[s2, 0] = mcp, pip, ratio * pip
    return offsets


def _noise_check(snapshot: StepSnapshot, ctx: CheckContext) -> List[CheckResult]:
    offsets = _noise_offsets(snapshot.draw)
    turns = _turn_error(snapshot, "joint_angles", {side: offsets for side in SIDES})
    return [turns] + _hand_bone_lengths(snapshot, NOISE_TIP_TOL)


def _noise_bounds(draw: Dict, ctx: CheckContext):
    limit = float(ctx.ranges["truncate_deg"])
    out = []
    for key in ("mcp_deg", "pip_deg"):
        for finger, value in zip(FINGERS, draw[key]):
            out.append((f"{finger}.{key}", value, -limit, limit))
    ratio = float(ctx.ranges["dip_ratio"])
    out.append(("dip_ratio", draw["dip_ratio"], ratio, ratio))
    return out


def _jitter_limits(draw: Dict, ranges: Dict, side: str) -> np.ndarray:
    """(15, 3) bound `truncate_sigmas * sigma` of every drawn offset of one hand."""
    trunc = float(ranges["truncate_sigmas"])
    selected = draw.get("selected", {}).get(side)
    limits = np.zeros((SLOT_COUNT, 3))
    for f, finger in enumerate(FINGERS):
        if selected is not None and selected[f] and finger != "thumb":
            sigmas = (
                float(ranges["selected_flexion_sigma_deg"]),
                float(ranges["selected_sigma_deg"]),
                float(ranges["selected_sigma_deg"]),
            )
        else:
            sigmas = (float(ranges["nonselected_sigma_deg"]),) * 3
        for slot in FINGER_SLOTS[finger]:
            limits[slot] = [trunc * s for s in sigmas]
    return limits


def _jitter_bounds(draw: Dict, ctx: CheckContext):
    out = []
    for side in SIDES:
        offsets = np.asarray(draw["offsets_deg"][side], dtype=np.float64)
        limits = _jitter_limits(draw, ctx.ranges, side)
        for (slot, axis), value in np.ndenumerate(offsets):
            lim = limits[slot, axis]
            out.append((f"{side}.joint{slot}.axis{axis}", value, -lim, lim))
    return out


def _jitter_offsets_of(draw: Dict) -> Dict[str, np.ndarray]:
    return {s: np.asarray(draw["offsets_deg"][s], dtype=np.float64) for s in SIDES}


def _jitter_offsets(snapshot: StepSnapshot, ctx: CheckContext) -> CheckResult:
    name = f"{snapshot.name}.offsets_within_truncation"
    outside = [
        f"{label}={value:.6g}"
        for label, value, lo, hi in _jitter_bounds(snapshot.draw, ctx)
        if not (lo - 1e-9 <= float(value) <= hi + 1e-9)
    ]
    if outside:
        return CheckResult(name, Status.FAIL, reason="; ".join(outside[:5]))
    return CheckResult(name, Status.PASS)


def _jitter_features(snapshot: StepSnapshot, ctx: CheckContext) -> CheckResult:
    name = f"{snapshot.name}.features_unchanged"
    before, after = snapshot.before, snapshot.after
    margin = float(ctx.ranges["feature_margin_deg"])
    compared, changed = 0, []
    for side in _hands_in_clip(before):
        start = HAND_START[side]
        block_b = before.rotations[:, start : start + SLOT_COUNT]
        block_a = after.rotations[:, start : start + SLOT_COUNT]
        frames = (
            np.asarray(before.hand_valid, dtype=bool)[:, _HAND_INDEX[side]]
            & np.isfinite(block_b).all(axis=(1, 2))
            & np.isfinite(block_a).all(axis=(1, 2))
        )
        if not frames.any():
            continue
        compared += 1
        fb = handshape_features(before.rotations[frames], before.rest_joints, ctx.parents, side)
        fa = handshape_features(after.rotations[frames], after.rest_joints, ctx.parents, side)
        if features_changed(fb, fa, margin):
            changed.append(side)
    if not compared:
        return _not_evaluated(name, "no valid hand frame")
    if changed:
        return CheckResult(
            name, Status.FAIL, reason=f"handshape class changed on the {' and '.join(changed)} hand"
        )
    return CheckResult(name, Status.PASS)


def _fallback_identity(snapshot: StepSnapshot) -> CheckResult:
    """A recorded `no_valid_redraw` means the output rotations and landmarks equal the input."""
    name = f"{snapshot.name}.fallback_identity"
    before, after = outputs_pair(snapshot)
    problems = []
    if not np.array_equal(snapshot.before.rotations, snapshot.after.rotations, equal_nan=True):
        problems.append("rotations changed")
    if before is None or after is None:
        if problems:
            return CheckResult(name, Status.FAIL, reason="fallback recorded but " + problems[0])
        return _not_evaluated(name, "no outputs to compare")
    # every output array: world and image landmarks, masks, times (bytes, so NaN == NaN)
    if fingerprint(before) != fingerprint(after):
        problems.append("output landmarks or masks changed")
    if problems:
        return CheckResult(name, Status.FAIL, reason="fallback recorded but " + "; ".join(problems))
    return CheckResult(name, Status.PASS)


def _jitter_check(snapshot: StepSnapshot, ctx: CheckContext) -> List[CheckResult]:
    results = [
        _jitter_features(snapshot, ctx),
        _jitter_offsets(snapshot, ctx),
        _turn_error(snapshot, "applied_offsets", _jitter_offsets_of(snapshot.draw)),
    ] + _hand_bone_lengths(snapshot, JITTER_TIP_TOL)
    if snapshot.draw.get("fallback") == "no_valid_redraw":
        results.append(_fallback_identity(snapshot))
    return results


# --------------------------------------------------------------------------- face


def _group_of(names) -> List[Optional[str]]:
    """The group each non-neutral score belongs to (None if none)."""
    return [next((g for g, m in BLENDSHAPE_GROUPS.items() if m(n)), None) for n in names[1:]]


def _enabled(ctx: CheckContext, group: Optional[str]) -> bool:
    return group is not None and bool(ctx.ranges[group]["enabled"])


def _face_frames(clip) -> np.ndarray:
    return np.asarray(clip.face_valid, dtype=bool) & np.isfinite(clip.blendshapes).all(axis=1)


def _expression_offsets(snapshot: StepSnapshot, ctx: CheckContext) -> List[CheckResult]:
    draw, before, after = snapshot.draw, snapshot.before, snapshot.after
    groups = _group_of(before.blendshape_names)
    on = np.array([_enabled(ctx, g) for g in groups])
    delta = np.asarray(draw["offsets"], dtype=np.float64)[None, :]
    if delta.shape[1] != len(groups):
        return [
            CheckResult(
                f"{snapshot.name}.blendshape_offsets",
                Status.FAIL,
                reason=f"{delta.shape[1]} drawn offsets for {len(groups)} non-neutral scores",
            )
        ]
    if draw.get("noise") is not None:
        noise = np.asarray(draw["noise"], dtype=np.float64)
        if noise.shape[0] != before.blendshapes.shape[0]:
            return [
                CheckResult(
                    f"{snapshot.name}.blendshape_offsets",
                    Status.FAIL,
                    reason=f"noise has {noise.shape[0]} frames, clip {before.blendshapes.shape[0]}",
                )
            ]
        delta = delta + noise
    old = np.asarray(before.blendshapes, dtype=np.float64)
    new = np.asarray(after.blendshapes, dtype=np.float64)
    valid = _face_frames(before)
    expected = old.copy()
    if delta.shape[0] == 1:
        delta = np.broadcast_to(delta, (old.shape[0], delta.shape[1]))
    drawn = np.where(on[None, :], delta, 0.0)
    expected[valid, 1:] = np.clip(old[valid, 1:] + drawn[valid], 0.0, 1.0)
    diff = np.abs(new - expected)
    cols = np.concatenate([[True], on])  # neutral score and the enabled groups' scores
    usable = cols[None, :] & np.isfinite(diff)
    per_frame = np.where(usable.any(axis=1), np.where(usable, diff, 0.0).max(axis=1), np.nan)
    offsets = _verdict(f"{snapshot.name}.blendshape_offsets", per_frame, EXACT_TOL, "score")
    off_change = np.abs(new - old)[:, 1:][:, ~on]
    disabled = _verdict(
        f"{snapshot.name}.disabled_groups_unchanged",
        _row_max(off_change) if off_change.size else np.full(len(old), np.nan),
        0.0,
        "score",
    )
    return [offsets, disabled]


def _expression_truncation(snapshot: StepSnapshot, ctx: CheckContext) -> CheckResult:
    name = f"{snapshot.name}.offsets_within_truncation"
    names = snapshot.before.blendshape_names
    offsets = snapshot.draw["offsets"]
    if len(offsets) != len(names) - 1:
        return CheckResult(
            name,
            Status.FAIL,
            reason=f"{len(offsets)} drawn offsets for {len(names) - 1} non-neutral scores",
        )
    outside = []
    for score, group, value in zip(names[1:], _group_of(names), offsets):
        limit = float(ctx.ranges[group]["truncate"]) if _enabled(ctx, group) else 0.0
        if abs(float(value)) > limit + 1e-9:
            outside.append(f"{score}={float(value):.6g} beyond {limit:.6g}")
    if outside:
        return CheckResult(name, Status.FAIL, reason="; ".join(outside[:5]))
    return CheckResult(name, Status.PASS)


def _rigid_points(snapshot: StepSnapshot, ctx: CheckContext) -> CheckResult:
    """Face points outside every enabled group's region keep their head-frame position."""
    name = f"{snapshot.name}.rigid_points_unchanged"
    before, after = snapshot.before, snapshot.after
    movable = np.zeros(before.face_local.shape[1], dtype=bool)
    if snapshot.draw.get("fallback") != "too_few_face_frames":
        for group, region in GROUP_REGIONS.items():
            if bool(ctx.ranges[group]["enabled"]):
                movable[list(region)] = True
    movable[list(RIGID)] = False
    frames = np.asarray(before.face_valid, dtype=bool)
    b, a = before.face_local[frames][:, ~movable], after.face_local[frames][:, ~movable]
    diff = np.abs(a - b).max(axis=-1)  # (frames, points)
    if not np.isfinite(diff).any():
        return _not_evaluated(name, "no valid face frame")
    per_frame = np.full(len(frames), np.nan)
    per_frame[frames] = np.nanmax(np.where(np.isfinite(diff), diff, -1.0), axis=1)
    per_frame[per_frame < 0] = np.nan
    return _verdict(name, per_frame, EXACT_TOL, "m")


def _expression_check(snapshot: StepSnapshot, ctx: CheckContext) -> List[CheckResult]:
    return _expression_offsets(snapshot, ctx) + [
        _expression_truncation(snapshot, ctx),
        _rigid_points(snapshot, ctx),
    ]


def _expression_bounds(draw: Dict, ctx: CheckContext):
    # The score names are not in the context; the per-group bound is `offsets_within_truncation`.
    limit = max(
        [float(ctx.ranges[g]["truncate"]) for g in BLENDSHAPE_GROUPS if ctx.ranges[g]["enabled"]]
        or [0.0]
    )
    return [(f"offset{i}", v, -limit, limit) for i, v in enumerate(draw["offsets"])]


register(
    "fingers.joint_coupled_noise",
    _noise_check,
    _noise_bounds,
    untouched=("arms", "face", "blendshapes"),
)
register(
    "fingers.handshape_jitter",
    _jitter_check,
    _jitter_bounds,
    untouched=("arms", "face", "blendshapes"),
)
register(
    "face.expression_jitter",
    _expression_check,
    _expression_bounds,
    untouched=("arms", "left_hand", "right_hand"),
)
