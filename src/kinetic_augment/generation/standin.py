"""Stand-in generator: replays a real clip and injects known damage for the check-fix loop."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import List, Optional, Protocol, Tuple

import numpy as np

from kinetic_augment.generation.angles import compose, swing_twist
from kinetic_augment.generation.checks import Limits, joint_part
from kinetic_augment.generation.fitting import BODY_FITTED_MP, FrameFit, FrameFitter
from kinetic_augment.generation.frames import Frame

DAMAGE_TYPES = ("bone_stretch", "angle_violation", "joint_jump", "finger_violation")
MAGNITUDES = {
    "bone_stretch": (0.1, 0.2, 0.4),  # fraction of bone length, sign random
    "angle_violation": (0.1, 0.3, 0.6),  # rad beyond the calibrated limit
    "joint_jump": (0.03, 0.06, 0.12),  # metres, random direction
    "finger_violation": (0.1, 0.3, 0.6),  # rad beyond the calibrated limit
}

# Bone parents (MediaPipe): elbow <- shoulder, wrist <- elbow.
_STRETCH_PARENT = {13: 11, 14: 12, 15: 13, 16: 14}
_JUMP_POINTS = (13, 14, 15, 16)
_BODY_ANGLE_JOINTS = (16, 17, 18, 19)
_AXES = ("twist", "swing_u", "swing_v")
# Body twist about the bone axis moves no landmark (the upper arm's twist shows only through the
# elbow->wrist direction, which the arm IK already reproduces), so a refit never recovers it:
# verified empirically, every twist draw (joints 16-19, all magnitudes, both signs) refits to an
# in-limit rotation. angle_violation therefore draws swing components only.
DETECTABLE_BODY_AXES = ("swing_u", "swing_v")
# A finger bend pushed past its limit is often absorbed by the refit, which spreads it over the
# chain. Measured on clip 01988 (limits self-calibrated, 3 magnitudes, refit then check_frame,
# caught = at least one angle or residual violation on the damaged hand): single fits caught 54 of
# 90 draws at t=10, batched fits 51/53/55 of 90 at t=10/30/60. Joints caught at every magnitude
# and every measured frame (and in both fit modes) are below; finger_violation draws only these.
# Hand joints are 25-39 (left) and 40-54 (right); the set is clip- and calibration-dependent.
DETECTABLE_FINGER_JOINTS = (27, 29, 32, 33, 37, 48)
_ZERO_SWING_EPS = 1e-9


@dataclass
class Damage:
    kind: str
    part: str  # "body" | "left" | "right"
    joint: int  # SMPL-X joint (angle/finger) or MediaPipe index (stretch/jump)
    magnitude: float
    # Draw details, so apply_damage is deterministic. Defaults make a bare Damage usable.
    sign: float = 1.0  # stretch direction; angle: +1 pushes past hi, -1 past lo
    axis: Optional[str] = None  # angle_violation: "twist" | "swing_u" | "swing_v"
    direction: Optional[Tuple[float, float, float]] = None  # joint_jump unit vector


@dataclass
class Proposal:
    frame: Frame
    damage: Optional[Damage]


class Generator(Protocol):
    def propose(self, history: List[Frame], t: int) -> Proposal: ...


def _copy_frame(frame: Frame) -> Frame:
    return copy.deepcopy(frame)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def _stretch(frame: Frame, d: Damage) -> Frame:
    out = _copy_frame(frame)
    parent = _STRETCH_PARENT[d.joint]
    vec = frame.body[d.joint] - frame.body[parent]
    offset = d.sign * d.magnitude * vec  # along the bone, scaled by its length
    out.body[d.joint] = frame.body[d.joint] + offset
    if d.joint in (13, 14):  # the wrist rides along with its elbow
        out.body[d.joint + 2] = frame.body[d.joint + 2] + offset
    return out


def _jump(frame: Frame, d: Damage) -> Frame:
    out = _copy_frame(frame)
    out.body[d.joint] = frame.body[d.joint] + d.magnitude * np.asarray(d.direction)
    return out


def _angle(frame: Frame, fit: FrameFit, d: Damage, fitter: FrameFitter, limits: Limits) -> Frame:
    out = _copy_frame(frame)
    rot = np.array(fit.rotations, dtype=np.float64)
    params = swing_twist(rot[d.joint], limits.axes[d.joint])[0]
    k = _AXES.index(d.axis)
    lo, hi = limits.angle[d.joint][d.axis]
    params[k] = hi + d.magnitude if d.sign > 0 else lo - d.magnitude
    rot[d.joint] = compose(params[None], limits.axes[d.joint])[0]
    body = fitter.body_from_rotations(fit, rot)
    idx = list(BODY_FITTED_MP)
    out.body[idx] = body[idx]
    return out


def _finger(frame: Frame, fit: FrameFit, d: Damage, fitter: FrameFitter, limits: Limits) -> Frame:
    out = _copy_frame(frame)
    side = 0 if d.part == "left" else 1
    first = 25 if side == 0 else 40
    pose = np.array(fit.hand_fits[d.part].hand_pose, dtype=np.float64).reshape(-1, 3)
    k = d.joint - first
    axis = limits.axes[d.joint]
    twist, su, sv = swing_twist(pose[k][None], axis)[0]
    # Hand joints are limited on bend = |swing| only: scale the swing vector to hi + magnitude,
    # keeping the twist and the swing direction (u when the swing is ~0).
    hi = limits.angle[d.joint]["bend"][1]
    n = float(np.hypot(su, sv))
    su, sv = (su / n, sv / n) if n > _ZERO_SWING_EPS else (1.0, 0.0)
    bend = hi + d.magnitude
    pose[k] = compose(np.array([[twist, su * bend, sv * bend]]), axis)[0]
    out.hands[side] = fitter.hand_from_pose(fit, d.part, pose.reshape(-1))
    return out


def apply_damage(
    frame: Frame, fit: FrameFit, damage: Damage, fitter: FrameFitter, limits: Limits
) -> Frame:
    """Copy of `frame` with `damage` applied; the input frame is not modified."""
    if damage.kind == "bone_stretch":
        return _stretch(frame, damage)
    if damage.kind == "joint_jump":
        return _jump(frame, damage)
    if damage.kind == "angle_violation":
        return _angle(frame, fit, damage, fitter, limits)
    if damage.kind == "finger_violation":
        return _finger(frame, fit, damage, fitter, limits)
    raise ValueError(f"unknown damage kind {damage.kind!r}")


class StandInGenerator:
    """Replays `frames` (cycling), damaging a fraction `p` of them with a seeded RNG."""

    def __init__(
        self,
        frames: List[Frame],
        fits: List[FrameFit],
        fitter: FrameFitter,
        limits: Limits,
        seed: int = 0,
        p: float = 0.2,
    ):
        self.frames, self.fits, self.fitter, self.limits, self.p = frames, fits, fitter, limits, p
        self.rng = np.random.default_rng(seed)

    def _draw(self, kind: str, t: int) -> Optional[Damage]:
        """A random damage of `kind` for frame `t`, or None when it is impossible there."""
        frame, fit, rng = self.frames[t], self.fits[t], self.rng
        mag = float(rng.choice(MAGNITUDES[kind]))
        if kind == "bone_stretch" or kind == "joint_jump":
            points = _STRETCH_PARENT if kind == "bone_stretch" else {p: None for p in _JUMP_POINTS}
            ok = []
            for mp, parent in points.items():
                need = [mp] if parent is None else [mp, parent]
                if kind == "bone_stretch" and mp in (13, 14):
                    need.append(mp + 2)
                if frame.body_valid[need].all() and np.isfinite(frame.body[need]).all():
                    ok.append(mp)
            if not ok:
                return None
            mp = int(rng.choice(ok))
            if kind == "bone_stretch":
                return Damage(kind, "body", mp, mag, sign=float(rng.choice((-1.0, 1.0))))
            direction = _unit(rng.normal(size=3))
            return Damage(kind, "body", mp, mag, direction=tuple(float(x) for x in direction))
        if kind == "angle_violation":
            if not fit.body_ok:
                return None
            cands = [
                (j, a)
                for j in _BODY_ANGLE_JOINTS
                for a in DETECTABLE_BODY_AXES
                if a in self.limits.angle.get(j, {})
            ]
            if not cands:
                return None
            j, a = cands[int(rng.integers(len(cands)))]
            return Damage(kind, "body", j, mag, sign=float(rng.choice((-1.0, 1.0))), axis=a)
        cands = [
            (side, j)
            for side, name in enumerate(("left", "right"))
            if fit.hand_ok[side]
            for j in sorted(self.limits.angle)
            if j in DETECTABLE_FINGER_JOINTS and joint_part(j) == name
        ]
        if not cands:
            return None
        side, j = cands[int(rng.integers(len(cands)))]
        return Damage(kind, ("left", "right")[side], j, mag)

    def propose(self, history: List[Frame], t: int) -> Proposal:
        t = t % len(self.frames)
        if self.rng.random() >= self.p:
            return Proposal(_copy_frame(self.frames[t]), None)
        order = [DAMAGE_TYPES[i] for i in self.rng.permutation(len(DAMAGE_TYPES))]
        for kind in order:
            damage = self._draw(kind, t)
            if damage is not None:
                frame = apply_damage(self.frames[t], self.fits[t], damage, self.fitter, self.limits)
                return Proposal(frame, damage)
        return Proposal(_copy_frame(self.frames[t]), None)
