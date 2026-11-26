"""
Checks for the five body entries: `body.tier1_arm_joints`, `body.joint_coupled_noise`,
`body.limb_length_scaling`, `body.movement_size`, `body.location_jitter`.

Each reads the step's `ClipData` before and after, poses both with the shared forward kinematics
(`body_model.kinematics`, each clip's own `rest_joints`) and compares with a relationship written
here from the draw's numbers. Joint angles are the angle of the relative rotation
`R_before^T R_after` (Rodrigues and the angle are written below); the torso frame is rebuilt here
from the shoulder, spine and neck joints. Nothing calls the entries, their IK or their helpers.

Only fitted frames (`body_ok` and finite rotations) are compared; the others carry NaN and are
left out, so a clip with missing frames neither fails nor counts them.
"""

from types import SimpleNamespace
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ...body_model.kinematics import forward_kinematics
from ..results import CheckResult, Status
from ..snapshots import CheckContext, StepSnapshot
from . import register
from .universal import EXACT_TOL, _not_evaluated

# Tolerances measured over the synthetic clip and the pilot clip 01991 (`real_clip()`) with the
# default ranges: every corner of the range plus random interior draws (12 movement factors, 18
# offsets, 13 non-fallback limb draws per clip). Both measured numbers sit beside each constant.
# The measured maxima are float noise (~1e-15 m), so 2x rounded up would be a few 1e-15 and
# fragile across platforms; the constants are rounded up to 1e-9 m instead, still 1000x tighter
# than the 1e-6 exact tolerance.
# movement_size / location_jitter: the wrist's miss may not exceed the entry's recorded `residual_m`
# by more than PATH_TOL (self-consistency; measured excess over it: 2.0e-15 m synthetic, 3.4e-16 m
# real for movement, 2.7e-16 / 3.9e-16 for offsets).
PATH_TOL = (
    1e-9  # measured max: movement 2.0e-15 (synthetic), 3.4e-16 (real); offset 2.7e-16, 3.9e-16
)
# Independent reach bound: a target beyond |T - S| > a + b cannot be reached, so the miss is at
# least |T - S| - (a + b). The IK misses by more than that sphere clamp (the elbow is a hinge
# about a fixed local axis and cannot always straighten fully): measured max of
# (miss - clamp) over 12 movement factors and 18 offsets, 8.6 mm on the synthetic clip and 10.0 mm
# on the pilot clip. Constant = 2x measured max, rounded up.
REACH_SLACK = 0.02  # metres
# A target within NEAR_MARGIN of full extension (|T - S| > (1 - margin)(a + b)) is near-singular.
# On the other frames the IK lands on the target to float noise: max miss over 12 movement factors
# and 22 offsets (all corners + random), 9.2e-16 m on the synthetic clip and 6.5e-16 m on the pilot
# clip 01991 at margin 0.05, so 5% was enough and not widened. Their allowance is PATH_TOL. On
# near frames the max miss was 29.1 mm (synthetic) and 35.6 mm (real).
NEAR_MARGIN = 0.05
# Recorded residual above this is REVIEW (the limb entry's default `max_residual_mm`; movement
# size and location jitter have no such range of their own).
REVIEW_RESIDUAL_M = 0.010
# Largest |recomputed wrist displacement - recorded `residual_m`| after limb scaling, metres.
RESIDUAL_TOL = 1e-9  # measured max: 1.1e-15 (synthetic), 2.8e-16 (real)
# Exact rotations. Measured max over 24 random draws per clip (both arm entries): joint_angles
# 1.8e-15 deg (synthetic), 4.2e-14 deg (real); untouched joints 0.0. Float noise, so floored at 1e-9.
ANGLE_TOL_DEG = 1e-9

MIN_ELBOW_BEND_DEG = 5.0  # the anatomical floor the elbow's bend is clamped to

# SMPL-X joint indices (written out here so the check does not import the entries' tables).
_ARM = {
    "left": {"shoulder": 16, "elbow": 18, "wrist": 20},
    "right": {"shoulder": 17, "elbow": 19, "wrist": 21},
}
_SIDES = ("left", "right")
_BONES_PAIRS = ((16, 18), (18, 20), (17, 19), (19, 21))  # upper arm / forearm, left then right
_SPINE3, _NECK = 9, 12
_ARM_JOINTS = (16, 17, 18, 19, 20, 21)


# --------------------------------------------------------------------------- geometry


def _fitted(clip) -> np.ndarray:
    return np.asarray(clip.body_ok, dtype=bool) & np.isfinite(clip.rotations).all(axis=(1, 2))


def _pose(clip, parents: np.ndarray, fitted: np.ndarray) -> np.ndarray:
    """(T, 55, 3) posed joints from the clip's own rest joints; NaN on unfitted frames."""
    skeleton = SimpleNamespace(
        rest_joints=np.asarray(clip.rest_joints, dtype=np.float64),
        parents=np.asarray(parents, dtype=int),
        num_joints=len(parents),
    )
    out = np.full((clip.rotations.shape[0], len(parents), 3), np.nan)
    for t in np.flatnonzero(fitted):
        out[t] = forward_kinematics(clip.rotations[t], skeleton)
    return out


def _descendants(parents: np.ndarray, joint: int) -> List[int]:
    found = {int(joint)}
    for j in range(len(parents)):
        if int(parents[j]) in found:
            found.add(j)
    return sorted(found)


def _rodrigues(vectors: np.ndarray) -> np.ndarray:
    """(..., 3) axis-angle vectors to (..., 3, 3) rotation matrices."""
    v = np.asarray(vectors, dtype=np.float64)
    theta = np.linalg.norm(v, axis=-1)[..., None, None]
    small = theta < 1e-8
    safe = np.where(small, 1.0, theta)
    sin_term = np.where(small, 1.0, np.sin(safe) / safe)
    cos_term = np.where(small, 0.5, (1.0 - np.cos(safe)) / safe**2)
    k = np.zeros(v.shape[:-1] + (3, 3))
    k[..., 0, 1], k[..., 0, 2] = -v[..., 2], v[..., 1]
    k[..., 1, 0], k[..., 1, 2] = v[..., 2], -v[..., 0]
    k[..., 2, 0], k[..., 2, 1] = -v[..., 1], v[..., 0]
    return np.eye(3) + sin_term * k + cos_term * (k @ k)


def _relative_angle_deg(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """Angle (degrees) of `R_before^T R_after` for (..., 3) axis-angle arrays."""
    rel = np.swapaxes(_rodrigues(before), -1, -2) @ _rodrigues(after)
    vee = 0.5 * np.stack(
        [
            rel[..., 2, 1] - rel[..., 1, 2],
            rel[..., 0, 2] - rel[..., 2, 0],
            rel[..., 1, 0] - rel[..., 0, 1],
        ],
        axis=-1,
    )
    cos = 0.5 * (np.trace(rel, axis1=-2, axis2=-1) - 1.0)
    return np.degrees(np.arctan2(np.linalg.norm(vee, axis=-1), cos))


def _torso_frame(pose: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Per-frame torso origin (T, 3) and axes (T, 3, 3, rows are the axes) from posed joints.

    Origin: mid-shoulder. x: left shoulder to right shoulder. y: spine3 to neck made orthogonal
    to x. z: x cross y.
    """
    left_s, right_s = pose[:, 16], pose[:, 17]
    origin = 0.5 * (left_s + right_s)
    x = right_s - left_s
    x = x / np.linalg.norm(x, axis=-1, keepdims=True)
    up = pose[:, _NECK] - pose[:, _SPINE3]
    y = up - np.sum(up * x, axis=-1, keepdims=True) * x
    y = y / np.linalg.norm(y, axis=-1, keepdims=True)
    return origin, np.stack([x, y, np.cross(x, y)], axis=1)


def _to_torso(points: np.ndarray, origin: np.ndarray, axes: np.ndarray) -> np.ndarray:
    """(T, N, 3) world points in the torso frame (origin, axes)."""
    return np.einsum("tnj,tkj->tnk", points - origin[:, None], axes)


# --------------------------------------------------------------------------- results


class _Frames:
    """What every check needs: both clips, their fitted mask and posed joints."""

    def __init__(self, snapshot: StepSnapshot, ctx: CheckContext):
        self.before, self.after = snapshot.before, snapshot.after
        self.parents = np.asarray(ctx.parents, dtype=int)
        self.fitted = _fitted(self.before)
        self.pose_before = _pose(self.before, self.parents, self.fitted)
        self.pose_after = _pose(self.after, self.parents, self.fitted)


def _verdict(
    name: str, per_frame: np.ndarray, tol: float, units: str, fitted: np.ndarray
) -> CheckResult:
    """PASS when the largest per-frame error is within `tol`; NOT EVALUATED without a frame."""
    err = np.where(fitted, per_frame, np.nan)
    finite = np.isfinite(err)
    if not finite.any():
        return _not_evaluated(name, "no fitted frame")
    worst = float(np.nanmax(err))
    if worst <= tol:
        return CheckResult(name, Status.PASS, value=worst, units=units, tolerance=tol)
    order = [int(t) for t in np.argsort(np.where(finite, -err, np.inf))[:3] if finite[t]]
    return CheckResult(
        name, Status.FAIL, value=worst, units=units, tolerance=tol, frames=order,
        reason=f"{worst:.6g} {units} exceeds {tol:.6g}",
    )  # fmt: skip


def _bone_lengths(name: str, f: _Frames) -> CheckResult:
    def lengths(pose):
        return np.stack(
            [np.linalg.norm(pose[:, c] - pose[:, p], axis=-1) for p, c in _BONES_PAIRS], 1
        )

    err = np.abs(lengths(f.pose_after) - lengths(f.pose_before)).max(axis=1)
    return _verdict(f"{name}.arm_bone_lengths", err, EXACT_TOL, "m", f.fitted)


def _wrist_moved(name: str, f: _Frames, draw: Dict) -> CheckResult:
    check = f"{name}.wrist_moved_mm_max"
    recorded = draw.get("wrist_moved_mm_max")
    if recorded is None:
        return _not_evaluated(check, "the draw carries no wrist_moved_mm_max")
    move = np.linalg.norm(f.pose_after[:, [20, 21]] - f.pose_before[:, [20, 21]], axis=-1)
    move = move[np.isfinite(move)]
    if not move.size:
        return _not_evaluated(check, "no fitted frame with finite wrists")
    measured = float(move.max() * 1000.0)
    diff = abs(measured - float(recorded))
    status = Status.PASS if diff <= 1e-6 else Status.FAIL
    return CheckResult(
        check, status, value=diff, units="mm", tolerance=1e-6,
        reason=None if status == Status.PASS else f"recorded {recorded:.9g}, recomputed {measured:.9g}",
    )  # fmt: skip


# --------------------------------------------------------------------------- arm noise


def _angle_limits_noise(ranges: Dict) -> Tuple[float, float]:
    return float(ranges["truncate_deg"]), float(ranges["elbow_truncate_deg"])


def _angle_limits_tier1(ranges: Dict) -> Tuple[float, float]:
    # The Tier 1 draw uses shoulder_wrist_deg for the elbow too (the `elbow_deg` range is unused).
    return float(ranges["shoulder_wrist_deg"]), float(ranges["shoulder_wrist_deg"])


def _hand_rigid(name: str, f: _Frames) -> CheckResult:
    err = np.zeros(len(f.fitted))
    for side in _SIDES:
        joints = _descendants(f.parents, _ARM[side]["wrist"])

        def dists(pose):
            pts = pose[:, joints]
            return np.linalg.norm(pts[:, :, None] - pts[:, None], axis=-1)

        err = np.maximum(err, np.abs(dists(f.pose_after) - dists(f.pose_before)).max(axis=(1, 2)))
    return _verdict(f"{name}.hand_rigid", err, EXACT_TOL, "m", f.fitted)


def _arm_angles(
    name: str, f: _Frames, draw: Dict, limits: Tuple[float, float]
) -> List[CheckResult]:
    rel = _relative_angle_deg(f.before.rotations, f.after.rotations)  # (T, 55)
    rel = np.where(f.fitted[:, None], rel, np.nan)
    drift = draw.get("drift")
    drift = None if drift is None else np.asarray(drift, dtype=np.float64)
    drawn = set()
    over = np.zeros(len(f.fitted))  # worst excess over the bound, per frame
    mismatch = np.zeros(len(f.fitted))  # non-elbow: |measured - |angle + drift||
    for i, entry in enumerate(draw["joints"]):
        index = _ARM[entry["side"]][entry["joint"]]
        drawn.add(index)
        elbow = entry["joint"] == "elbow"
        extra = np.zeros(len(f.fitted)) if drift is None else np.abs(drift[:, i])
        total = np.abs(float(entry["angle_deg"]) + (0.0 if drift is None else drift[:, i]))
        bound = limits[1 if elbow else 0] + extra
        if elbow:
            bound = np.maximum(bound, MIN_ELBOW_BEND_DEG)
        else:
            mismatch = np.fmax(mismatch, np.abs(rel[:, index] - total))
        over = np.fmax(over, rel[:, index] - bound)
    angles = _verdict(
        f"{name}.joint_angles",
        np.fmax(np.fmax(over, mismatch), 0.0),
        ANGLE_TOL_DEG,
        "deg",
        f.fitted,
    )
    others = [j for j in range(rel.shape[1]) if j not in drawn]
    untouched = _verdict(
        f"{name}.only_arm_joints_rotated",
        np.fmax.reduce(rel[:, others], axis=1),
        ANGLE_TOL_DEG,
        "deg",
        f.fitted,
    )
    return [angles, untouched]


def _arm_noise_check(limits_of: Callable[[Dict], Tuple[float, float]]):
    def check(snapshot: StepSnapshot, ctx: CheckContext) -> List[CheckResult]:
        f = _Frames(snapshot, ctx)
        return [
            _bone_lengths(snapshot.name, f),
            _hand_rigid(snapshot.name, f),
            _wrist_moved(snapshot.name, f, snapshot.draw),
        ] + _arm_angles(snapshot.name, f, snapshot.draw, limits_of(ctx.ranges))

    return check


def _arm_noise_bounds(limits_of: Callable[[Dict], Tuple[float, float]]):
    def bounds(draw: Dict, ctx: CheckContext):
        shoulder_wrist, elbow = limits_of(ctx.ranges)
        out = []
        for entry in draw["joints"]:
            limit = elbow if entry["joint"] == "elbow" else shoulder_wrist
            out.append(
                (f"{entry['side']}.{entry['joint']}.angle_deg", entry["angle_deg"], -limit, limit)
            )
        return out

    return bounds


# --------------------------------------------------------------------------- limb length


def _range_pair(value) -> Tuple[float, float]:
    bounds = value["range"] if isinstance(value, dict) else value
    return float(bounds[0]), float(bounds[1])


def _limb_check(snapshot: StepSnapshot, ctx: CheckContext) -> List[CheckResult]:
    name, draw = snapshot.name, snapshot.draw
    f = _Frames(snapshot, ctx)
    fallback = bool(draw.get("fallback"))
    factors = {} if fallback else {b: float(v) for b, v in draw["factors"].items()}
    rest_b = np.asarray(f.before.rest_joints, dtype=np.float64)
    rest_a = np.asarray(f.after.rest_joints, dtype=np.float64)

    # The ratio after / before of each bone's rest length equals its drawn factor.
    worst, bad = 0.0, []
    for side in _SIDES:
        arm = _ARM[side]
        wrist_fingers = [j for j in _descendants(f.parents, arm["wrist"]) if j != arm["wrist"]]
        measures = {
            "upper_arm": [(arm["shoulder"], arm["elbow"])],
            "forearm": [(arm["elbow"], arm["wrist"])],
            "hand": [(arm["wrist"], j) for j in wrist_fingers],
        }
        for bone, pairs in measures.items():
            expected = factors.get(bone, 1.0)
            for p, c in pairs:
                ratio = np.linalg.norm(rest_a[c] - rest_a[p]) / np.linalg.norm(
                    rest_b[c] - rest_b[p]
                )
                err = abs(float(ratio) - expected)
                if err > worst:
                    worst = err
                if err > EXACT_TOL:
                    bad.append(f"{side} {bone}")
    ratios = CheckResult(
        f"{name}.bone_ratios",
        Status.FAIL if worst > EXACT_TOL else Status.PASS,
        value=worst, units="ratio", tolerance=EXACT_TOL,
        reason=("ratio differs from the drawn factor for " + ", ".join(sorted(set(bad)))) if bad else None,
    )  # fmt: skip

    # Rotations: only the arm joints may change, and only when the arms were retargeted.
    retargeted = bool(ctx.ranges.get("retarget", True)) and not fallback
    rel = _relative_angle_deg(f.before.rotations, f.after.rotations)
    allowed = list(_ARM_JOINTS) if retargeted else []
    others = [j for j in range(rel.shape[1]) if j not in allowed]
    rotations = _verdict(
        f"{name}.rotations", np.fmax.reduce(np.where(f.fitted[:, None], rel, np.nan)[:, others], axis=1),
        ANGLE_TOL_DEG, "deg", f.fitted,
    )  # fmt: skip
    results = [ratios, rotations]

    wrists_b, wrists_a = f.pose_before[:, [20, 21]], f.pose_after[:, [20, 21]]
    displacement = np.linalg.norm(wrists_a - wrists_b, axis=-1).max(axis=1)
    if retargeted or fallback:
        limit = EXACT_TOL if fallback else float(ctx.ranges["max_residual_mm"]) / 1000.0 + EXACT_TOL
        results.append(_verdict(f"{name}.wrists_stay", displacement, limit, "m", f.fitted))
    recorded = draw.get("residual_m")
    if retargeted and recorded is None:
        results.append(
            _not_evaluated(f"{name}.recorded_residual", "the draw carries no residual_m")
        )
    elif retargeted:
        finite = np.isfinite(displacement[f.fitted]).any()
        diff = abs(float(np.nanmax(displacement[f.fitted])) - float(recorded)) if finite else np.nan
        results.append(
            _verdict(
                f"{name}.recorded_residual", np.array([diff]), RESIDUAL_TOL, "m", np.array([True])
            )
        )
    return results


def _limb_bounds(draw: Dict, ctx: CheckContext):
    lo, hi = _range_pair(ctx.ranges["factor"])
    return [(f"factor.{bone}", v, lo, hi) for bone, v in draw["factors"].items()]


# --------------------------------------------------------------------------- IK-placed wrists


def _path_misses(
    f: _Frames, expected_of, margin: float = NEAR_MARGIN
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Per frame and side, the wrist's miss and the miss the arm cannot avoid, metres: (T, 2) each.

    Both clips' wrists are read in `before`'s torso frame, so a torso that moved in `after` is
    not absorbed. `expected_of(before_paths)` gives the target in that frame. The unavoidable
    miss is how far the target lies beyond the arm's reach: |T - S| - (a + b), with S the
    shoulder and a, b the bone lengths before, floored at 0.
    """
    origin, axes = _torso_frame(f.pose_before)
    before = _to_torso(f.pose_before[:, [20, 21]], origin, axes)
    after = _to_torso(f.pose_after[:, [20, 21]], origin, axes)
    shoulders = _to_torso(f.pose_before[:, [16, 17]], origin, axes)
    upper = np.linalg.norm(f.pose_before[:, [18, 19]] - f.pose_before[:, [16, 17]], axis=-1)
    fore = np.linalg.norm(f.pose_before[:, [20, 21]] - f.pose_before[:, [18, 19]], axis=-1)
    target = expected_of(before)
    distance = np.linalg.norm(target - shoulders, axis=-1)
    unavoidable = np.maximum(0.0, distance - (upper + fore))
    near = distance > (1.0 - margin) * (upper + fore)  # target near or beyond full extension
    return np.linalg.norm(after - target, axis=-1), unavoidable, near


def _movement_expected(f: _Frames, factor: float):
    def expected(before):
        centroid = np.nanmean(np.where(f.fitted[:, None, None], before, np.nan), axis=0)
        return centroid + factor * (before - centroid)

    return expected


def _path_results(
    name: str,
    label: str,
    f: _Frames,
    draw: Dict,
    path: Tuple[np.ndarray, np.ndarray, np.ndarray],
    identity: bool,
) -> List[CheckResult]:
    """
    The path check and the recorded-residual check.

    On frames whose target is comfortably inside the arm's reach the wrist must land on it to
    PATH_TOL. On near-singular frames (`near`) the miss may be as large as the smaller of the
    entry's recorded residual and the independent reach bound (unavoidable + REACH_SLACK), so an
    inflated residual does not widen the allowance. The recorded residual itself FAILs when the
    near-singular frames do not account for it (it exceeds their largest recomputed miss), is
    NOT EVALUATED when missing on a non-identity draw, and is REVIEW above REVIEW_RESIDUAL_M
    (an arm that could not reach).
    """
    miss, unavoidable, near = path
    check = f"{name}.recorded_residual"
    recorded = draw.get("residual_m")
    if recorded is None and identity:
        recorded = 0.0  # an identity draw returns the clip and records nothing
    allowed = np.where(
        near, np.minimum(float(recorded or 0.0), unavoidable + REACH_SLACK), PATH_TOL
    )
    results = [_verdict(f"{name}.{label}", (miss - allowed).max(axis=1), PATH_TOL, "m", f.fitted)]
    if recorded is None:
        results.append(_not_evaluated(check, "the draw carries no residual_m"))
        return results
    recorded = float(recorded)
    counted = f.fitted[:, None] & near
    if not f.fitted.any():
        results.append(_not_evaluated(check, "no fitted frame"))
        return results
    accounted = float(np.max(np.where(counted, miss, 0.0)))  # 0 when no frame is near-singular
    if recorded > accounted + PATH_TOL:
        results.append(
            CheckResult(
                check, Status.FAIL, value=recorded, units="m", tolerance=accounted + PATH_TOL,
                reason=f"recorded residual {recorded:.6g} m, near-singular frames miss by at most {accounted:.6g} m",
            )  # fmt: skip
        )
    elif recorded > REVIEW_RESIDUAL_M:
        results.append(
            CheckResult(
                check, Status.REVIEW, value=recorded, units="m", tolerance=REVIEW_RESIDUAL_M,
                reason="an arm could not reach its target; the wrist path is off by the recorded residual",
            )  # fmt: skip
        )
    else:
        results.append(
            CheckResult(
                check, Status.PASS, value=recorded, units="m", tolerance=accounted + PATH_TOL
            )
        )
    return results


def _movement_check(snapshot: StepSnapshot, ctx: CheckContext) -> List[CheckResult]:
    name = snapshot.name
    f = _Frames(snapshot, ctx)
    factor = float(snapshot.draw["factor"])
    path = _path_misses(f, _movement_expected(f, factor))
    return (
        [_bone_lengths(name, f)]
        + _path_results(name, "torso_path_scaling", f, snapshot.draw, path, factor == 1.0)
        + [_wrist_moved(name, f, snapshot.draw)]
    )


def _location_check(snapshot: StepSnapshot, ctx: CheckContext) -> List[CheckResult]:
    name = snapshot.name
    f = _Frames(snapshot, ctx)
    offset = np.asarray(snapshot.draw["offset_mm"], dtype=np.float64) / 1000.0
    path = _path_misses(f, lambda before: before + offset)
    return (
        [_bone_lengths(name, f)]
        + _path_results(name, "torso_offset", f, snapshot.draw, path, not offset.any())
        + [_wrist_moved(name, f, snapshot.draw)]
    )


def _movement_bounds(draw: Dict, ctx: CheckContext):
    lo, hi = _range_pair(ctx.ranges["factor"])
    return [("factor", draw["factor"], lo, hi)]


def _location_bounds(draw: Dict, ctx: CheckContext):
    limit = float(ctx.ranges["truncate_mm"])
    return [(f"offset_mm[{i}]", v, -limit, limit) for i, v in enumerate(draw["offset_mm"])]


register(
    "body.tier1_arm_joints",
    _arm_noise_check(_angle_limits_tier1),
    _arm_noise_bounds(_angle_limits_tier1),
    untouched=("face",),
)
register(
    "body.joint_coupled_noise",
    _arm_noise_check(_angle_limits_noise),
    _arm_noise_bounds(_angle_limits_noise),
    untouched=("face",),
)
register("body.limb_length_scaling", _limb_check, _limb_bounds, untouched=("face",))
register("body.movement_size", _movement_check, _movement_bounds, untouched=("face",))
register("body.location_jitter", _location_check, _location_bounds, untouched=("face",))
