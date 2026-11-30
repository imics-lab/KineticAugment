"""Limits and per-frame checks for the generate-check-fix loop.

Body joints (root, shoulders, elbows) are checked on twist / swing_u / swing_v and on the geodesic
angle between consecutive rotations. Wrists and finger joints are checked on ``bend`` only, the
swing magnitude, because hand twist is unobservable from landmarks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from kinetic_augment.generation.angles import (
    BODY_JOINTS,
    HAND_JOINTS,
    ROOT,
    WRISTS,
    bend,
    relative_angle,
    swing_twist,
)
from kinetic_augment.generation.frames import BODY_FITTED_MP, Frame

if TYPE_CHECKING:
    from kinetic_augment.generation.fitting import FrameFit

AXES = ("twist", "swing_u", "swing_v")
# Arm bones as MediaPipe index pairs (shoulder-elbow, elbow-wrist, left then right); the child
# index names the bone in a "bone" violation.
ARM_BONES = ((11, 13), (13, 15), (12, 14), (14, 16))
JUMP_BODY_MP = BODY_FITTED_MP  # body landmarks checked for jumps (shoulders, elbows, wrists)


@dataclass
class SeedContext:
    """Per-clip reference for the bone-length check: the seed frames' median arm bone lengths."""

    arm_lengths: np.ndarray  # (4,) metres, order ARM_BONES; NaN where never observed

    @classmethod
    def from_frames(cls, frames: List[Frame]) -> "SeedContext":
        lengths = np.full((len(frames), len(ARM_BONES)), np.nan)
        for t, f in enumerate(frames):
            lengths[t] = arm_lengths(f)
        out = np.full(len(ARM_BONES), np.nan)
        for i in range(len(ARM_BONES)):
            col = lengths[:, i]
            col = col[np.isfinite(col)]
            if col.size:
                out[i] = float(np.median(col))
        return cls(arm_lengths=out)


def arm_lengths(frame: Frame) -> np.ndarray:
    """(4,) observed arm bone lengths of a frame (order ARM_BONES); NaN if an end is invalid."""
    out = np.full(len(ARM_BONES), np.nan)
    for i, (a, b) in enumerate(ARM_BONES):
        if frame.body_valid[a] and frame.body_valid[b]:
            d = float(np.linalg.norm(frame.body[b] - frame.body[a]))
            if np.isfinite(d):
                out[i] = d
    return out


def body_jump_speeds(frame: Frame, prev: Frame, dt: float) -> np.ndarray:
    """(6,) speed (m/s) of landmarks 11-16 since ``prev``; NaN where invalid in either frame."""
    out = np.full(len(JUMP_BODY_MP), np.nan)
    for i, mp in enumerate(JUMP_BODY_MP):
        if frame.body_valid[mp] and prev.body_valid[mp]:
            d = float(np.linalg.norm(frame.body[mp] - prev.body[mp])) / dt
            if np.isfinite(d):
                out[i] = d
    return out


def hand_jump_speed(frame: Frame, prev: Frame, side: int, dt: float) -> Optional[float]:
    """Max per-landmark speed (m/s) of one hand-local hand between adjacent frames, or None.

    None unless the hand is present and finite in both frames.
    """
    if not (frame.hand_valid[side] and prev.hand_valid[side]):
        return None
    d = np.linalg.norm(frame.hands[side] - prev.hands[side], axis=-1) / dt
    d = d[np.isfinite(d)]
    return float(d.max()) if d.size else None


@dataclass
class Violation:
    kind: str  # "residual" | "angle" | "speed" | "accel" | "bone" | "jump" | "flicker"
    part: str  # "body" | "left" | "right"
    joint: int  # SMPL-X joint; residual: MediaPipe index (body) or -1 (hand rms)
    axis: Optional[str]  # "twist" | "swing_u" | "swing_v" | "bend" for angle, else None
    value: float
    limit: float


@dataclass(eq=False)
class Limits:
    angle: dict  # joint -> {axis: (lo, hi)}; hand joints: {"bend": (0.0, hi)}
    speed: dict  # joint -> rad/s
    accel: dict  # joint -> rad/s^2
    residual_body_m: float
    residual_hand_mm: float
    axes: np.ndarray  # (55, 3)
    meta: dict = field(default_factory=dict)
    # Optional (version 2) limits; None disables the check, so v1 YAML files load unchanged.
    bone: Optional[Tuple[float, float]] = None  # band on arm bone length / seed length
    jump_body_mps: Optional[float] = None  # landmarks 11-16 speed
    jump_hand_mps: Optional[float] = None  # hand-local landmark speed
    flicker_min_run: Optional[int] = None  # frames a hand's presence must hold between changes

    def __post_init__(self) -> None:
        # Normalise to the form a YAML round trip produces, so in-memory == loaded.
        self.angle = {
            int(j): {a: (float(r[0]), float(r[1])) for a, r in d.items()}
            for j, d in self.angle.items()
        }
        self.meta = _plain(self.meta)
        if self.bone is not None:
            self.bone = (float(self.bone[0]), float(self.bone[1]))
        if self.jump_body_mps is not None:
            self.jump_body_mps = float(self.jump_body_mps)
        if self.jump_hand_mps is not None:
            self.jump_hand_mps = float(self.jump_hand_mps)
        if self.flicker_min_run is not None:
            self.flicker_min_run = int(self.flicker_min_run)

    def __eq__(self, other) -> bool:
        if not isinstance(other, Limits):
            return NotImplemented
        return (
            self.angle == other.angle
            and self.speed == other.speed
            and self.accel == other.accel
            and self.residual_body_m == other.residual_body_m
            and self.residual_hand_mm == other.residual_hand_mm
            and np.array_equal(self.axes, other.axes)
            and self.meta == other.meta
            and self.bone == other.bone
            and self.jump_body_mps == other.jump_body_mps
            and self.jump_hand_mps == other.jump_hand_mps
            and self.flicker_min_run == other.flicker_min_run
        )


def joint_part(joint: int) -> str:
    """Part that owns a joint: ``body``, ``left`` or ``right``."""
    if joint == ROOT or joint in BODY_JOINTS:
        return "body"
    for side in ("left", "right"):
        if joint == WRISTS[side] or joint in HAND_JOINTS[side]:
            return side
    raise ValueError(f"joint {joint} has no part")


def is_bend_joint(joint: int) -> bool:
    """Wrists and finger joints: checked on swing magnitude only."""
    return joint_part(joint) != "body"


def _plain(x):
    if isinstance(x, dict):
        return {(k.item() if isinstance(k, np.generic) else k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return _plain(x.tolist())
    if isinstance(x, np.generic):
        return x.item()
    return x


def save_limits(limits: Limits, path: Path) -> None:
    data = {
        "angle": {
            int(j): {a: [float(lo), float(hi)] for a, (lo, hi) in d.items()}
            for j, d in limits.angle.items()
        },
        "speed": {int(j): float(v) for j, v in limits.speed.items()},
        "accel": {int(j): float(v) for j, v in limits.accel.items()},
        "residual_body_m": float(limits.residual_body_m),
        "residual_hand_mm": float(limits.residual_hand_mm),
        "axes": np.asarray(limits.axes, dtype=float).tolist(),
        "meta": _plain(limits.meta),
        "bone": None if limits.bone is None else [float(limits.bone[0]), float(limits.bone[1])],
        "jump_body_mps": limits.jump_body_mps,
        "jump_hand_mps": limits.jump_hand_mps,
        "flicker_min_run": limits.flicker_min_run,
    }
    Path(path).write_text(yaml.safe_dump(data, sort_keys=True))


def load_limits(path: Path) -> Limits:
    data = yaml.safe_load(Path(path).read_text())
    return Limits(
        angle={
            int(j): {a: (float(r[0]), float(r[1])) for a, r in d.items()}
            for j, d in data["angle"].items()
        },
        speed={int(j): float(v) for j, v in data["speed"].items()},
        accel={int(j): float(v) for j, v in data["accel"].items()},
        residual_body_m=float(data["residual_body_m"]),
        residual_hand_mm=float(data["residual_hand_mm"]),
        axes=np.asarray(data["axes"], dtype=float),
        meta=data.get("meta") or {},
        bone=data.get("bone"),
        jump_body_mps=data.get("jump_body_mps"),
        jump_hand_mps=data.get("jump_hand_mps"),
        flicker_min_run=data.get("flicker_min_run"),
    )


def part_ok(fit: FrameFit, joint: int) -> bool:
    part = joint_part(joint)
    if part == "body":
        return bool(fit.body_ok)
    side = 0 if part == "left" else 1
    if joint in (20, 21):
        return bool(fit.body_ok) and bool(fit.hand_ok[side])
    return bool(fit.hand_ok[side])


def joint_speed(
    j: int, fit: FrameFit, prev: Optional[FrameFit], axes: np.ndarray, dt: float
) -> Optional[float]:
    """Angular speed of joint ``j`` since ``prev`` (rad/s); bend change for hand joints.

    None when there is no previous frame or the joint is not fitted in both.
    """
    if prev is None or not (part_ok(fit, j) and part_ok(prev, j)):
        return None
    if is_bend_joint(j):
        return abs(bend(fit.rotations[j], axes[j]) - bend(prev.rotations[j], axes[j])) / dt
    return float(relative_angle(prev.rotations[j][None], fit.rotations[j][None])[0]) / dt


def joint_accel(
    j: int,
    fit: FrameFit,
    prev: Optional[FrameFit],
    prev2: Optional[FrameFit],
    axes: np.ndarray,
    dt: float,
) -> Optional[float]:
    """Angular acceleration of joint ``j`` over three frames; None if any is not fitted."""
    if prev is None or prev2 is None or not all(part_ok(f, j) for f in (fit, prev, prev2)):
        return None
    if is_bend_joint(j):
        b0, b1, b2 = (bend(f.rotations[j], axes[j]) for f in (prev2, prev, fit))
        return abs((b2 - b1) - (b1 - b0)) / dt**2
    r0, r1, r2 = (Rotation.from_rotvec(f.rotations[j]) for f in (prev2, prev, fit))
    w1 = (r0.inv() * r1).as_rotvec() / dt
    w2 = (r1.inv() * r2).as_rotvec() / dt
    return float(np.linalg.norm(w2 - w1)) / dt


def presence_run(fits: List[FrameFit], side: int, now: bool) -> Optional[int]:
    """Length of the presence run that ends at ``fits[-1]`` if it is bounded by a change.

    None when the state at ``fits[-1]`` equals ``now`` (no change at this frame), or when no
    earlier change is visible in ``fits`` (the run's start is unknown).
    """
    if not fits or fits[-1].frame is None or bool(fits[-1].frame.hand_valid[side]) == now:
        return None
    state = bool(fits[-1].frame.hand_valid[side])
    run = 0
    for f in reversed(fits):
        if f.frame is None:
            return None
        if bool(f.frame.hand_valid[side]) != state:
            return run
        run += 1
    return None


def check_frame(
    fit: FrameFit,
    history: List[FrameFit],
    dt: float,
    limits: Limits,
    seed: Optional[SeedContext] = None,
) -> List[Violation]:
    out: List[Violation] = []

    if fit.body_ok:
        for i, mp in enumerate(BODY_FITTED_MP):
            r = fit.body_residual[i]
            if r > limits.residual_body_m:
                out.append(
                    Violation("residual", "body", mp, None, float(r), limits.residual_body_m)
                )
    for side, name in enumerate(("left", "right")):
        if fit.hand_ok[side]:
            r = fit.hand_rms_mm[side]
            if r > limits.residual_hand_mm:
                out.append(Violation("residual", name, -1, None, float(r), limits.residual_hand_mm))

    prev = history[-1] if len(history) >= 1 else None
    prev2 = history[-2] if len(history) >= 2 else None

    for j, ranges in limits.angle.items():
        if not part_ok(fit, j):
            continue
        part = joint_part(j)
        rot = fit.rotations[j]
        if is_bend_joint(j):
            lo, hi = ranges["bend"]
            b = bend(rot, limits.axes[j])
            if b > hi:
                out.append(Violation("angle", part, j, "bend", b, hi))
            continue
        vals = swing_twist(rot, limits.axes[j])[0]
        for k, axis in enumerate(AXES):
            if axis not in ranges:
                continue
            lo, hi = ranges[axis]
            if vals[k] > hi:
                out.append(Violation("angle", part, j, axis, float(vals[k]), hi))
            elif vals[k] < lo:
                out.append(Violation("angle", part, j, axis, float(vals[k]), lo))

    for j, lim in limits.speed.items():
        v = joint_speed(j, fit, prev, limits.axes, dt)
        if v is not None and v > lim:
            out.append(Violation("speed", joint_part(j), j, None, v, lim))

    for j, lim in limits.accel.items():
        a = joint_accel(j, fit, prev, prev2, limits.axes, dt)
        if a is not None and a > lim:
            out.append(Violation("accel", joint_part(j), j, None, a, lim))

    frame = fit.frame
    if frame is not None:
        if limits.bone is not None and seed is not None:
            lo, hi = limits.bone
            for i, (a, b) in enumerate(ARM_BONES):
                ref, cur = seed.arm_lengths[i], arm_lengths(frame)[i]
                if not (np.isfinite(ref) and ref > 0 and np.isfinite(cur)):
                    continue
                ratio = float(cur / ref)
                if ratio > hi:
                    out.append(Violation("bone", "body", b, None, ratio, hi))
                elif ratio < lo:
                    out.append(Violation("bone", "body", b, None, ratio, lo))

        prev_frame = prev.frame if prev is not None else None
        if prev_frame is not None:
            if limits.jump_body_mps is not None:
                speeds = body_jump_speeds(frame, prev_frame, dt)
                for mp, v in zip(JUMP_BODY_MP, speeds):
                    if np.isfinite(v) and v > limits.jump_body_mps:
                        out.append(
                            Violation("jump", "body", mp, None, float(v), limits.jump_body_mps)
                        )
            if limits.jump_hand_mps is not None:
                for side, name in enumerate(("left", "right")):
                    v = hand_jump_speed(frame, prev_frame, side, dt)
                    if v is not None and v > limits.jump_hand_mps:
                        out.append(Violation("jump", name, -1, None, v, limits.jump_hand_mps))

        if limits.flicker_min_run is not None:
            for side, name in enumerate(("left", "right")):
                run = presence_run(history, side, bool(frame.hand_valid[side]))
                if run is not None and run < limits.flicker_min_run:
                    out.append(
                        Violation(
                            "flicker", name, -1, None, float(run), float(limits.flicker_min_run)
                        )
                    )
    return out
