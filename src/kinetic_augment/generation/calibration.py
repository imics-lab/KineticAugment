"""Calibration of the generation limits from real fitted clips (Phase 0).

Angle limits are a two-sided percentile band widened by a margin. Speed, acceleration and fit
residual limits are one-sided percentiles times ``1 + margin``. Hand joints (wrists and
fingers) are limited on ``bend`` only: ``(0, hi)`` with ``hi`` the widened upper band edge.
"""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Dict, List, Sequence, Tuple

import numpy as np

from kinetic_augment.generation.angles import CHECKED_JOINTS, ROOT, SPEED_JOINTS, bend, swing_twist
from kinetic_augment.generation.checks import (
    AXES,
    Limits,
    part_ok,
    check_frame,
    is_bend_joint,
    joint_accel,
    joint_speed,
)

if TYPE_CHECKING:
    from kinetic_augment.generation.fitting import FrameFit

META_VERSION = 1


def _usable(clips: Sequence[List[FrameFit]]) -> Tuple[List[int], List[dict]]:
    keep, skipped = [], []
    for i, fits in enumerate(clips):
        if len(fits) < 3:
            skipped.append({"clip": i, "reason": "fewer than 3 frames"})
        elif not any(f.body_ok for f in fits):
            skipped.append({"clip": i, "reason": "no body_ok frame"})
        else:
            keep.append(i)
    return keep, skipped


def calibrate(
    clips: List[List[FrameFit]],
    fps: List[float],
    axes: np.ndarray,
    band: Tuple[float, float] = (0.25, 99.75),
    percentile: float = 99.5,
    margin: float = 0.1,
    min_samples: int = 50,
) -> Limits:
    """Limits covering the real clips' angles, speeds, accelerations and fit residuals."""
    keep, skipped = _usable(clips)
    angle_vals: Dict[int, List[np.ndarray]] = {j: [] for j in CHECKED_JOINTS}
    speed_vals: Dict[int, list] = {j: [] for j in SPEED_JOINTS}
    accel_vals: Dict[int, list] = {j: [] for j in SPEED_JOINTS}
    res_body: list = []
    res_hand: list = []
    n_frames = 0

    for i in keep:
        fits, dt = clips[i], 1.0 / fps[i]
        n_frames += len(fits)
        for j in CHECKED_JOINTS:
            ok = [t for t, f in enumerate(fits) if part_ok(f, j)]
            if not ok:
                continue
            rots = np.stack([fits[t].rotations[j] for t in ok])
            if is_bend_joint(j):
                angle_vals[j].append(bend(rots, axes[j])[:, None])
            else:
                angle_vals[j].append(swing_twist(rots, axes[j]))
        for t, f in enumerate(fits):
            prev = fits[t - 1] if t >= 1 else None
            prev2 = fits[t - 2] if t >= 2 else None
            if f.body_ok:
                res_body.extend(float(r) for r in f.body_residual if np.isfinite(r))
            for s in range(2):
                if f.hand_ok[s] and np.isfinite(f.hand_rms_mm[s]):
                    res_hand.append(float(f.hand_rms_mm[s]))
            for j in SPEED_JOINTS:
                v = joint_speed(j, f, prev, axes, dt)
                if v is not None:
                    speed_vals[j].append(v)
                a = joint_accel(j, f, prev, prev2, axes, dt)
                if a is not None:
                    accel_vals[j].append(a)

    lo_p, hi_p = band
    angle: dict = {}
    uncalibrated = set()
    for j, chunks in angle_vals.items():
        arr = np.concatenate(chunks) if chunks else np.empty((0, 3))
        if len(arr) < min_samples:
            uncalibrated.add(j)
            continue
        if is_bend_joint(j):
            lo, hi = np.percentile(arr[:, 0], [lo_p, hi_p])
            angle[j] = {"bend": (0.0, float(hi + margin * (hi - lo)))}
        else:
            angle[j] = {}
            for k, name in enumerate(AXES):
                lo, hi = np.percentile(arr[:, k], [lo_p, hi_p])
                w = margin * (hi - lo)
                angle[j][name] = (float(lo - w), float(hi + w))

    def one_sided(vals: Dict[int, list]) -> dict:
        out = {}
        for j, v in vals.items():
            if len(v) < min_samples:
                uncalibrated.add(j)
                continue
            out[j] = float(np.percentile(v, percentile) * (1.0 + margin))
        return out

    speed, accel = one_sided(speed_vals), one_sided(accel_vals)

    def residual(vals: list) -> float:
        return float(np.percentile(vals, percentile) * (1.0 + margin)) if vals else float("inf")

    meta = {
        "version": META_VERSION,
        "band": list(band),
        "percentile": percentile,
        "margin": margin,
        "min_samples": min_samples,
        "n_clips": len(keep),
        "n_frames": n_frames,
        "skipped": skipped,
        "uncalibrated": sorted(uncalibrated),
    }
    return Limits(
        angle=angle,
        speed=speed,
        accel=accel,
        residual_body_m=residual(res_body),
        residual_hand_mm=residual(res_hand),
        axes=np.asarray(axes, dtype=float),
        meta=meta,
    )


def false_positive_rate(clips: List[List[FrameFit]], fps: List[float], limits: Limits) -> dict:
    """Share of checkable frames flagged by ``check_frame`` on clips taken to be clean.

    A frame is checkable when the body or a hand was fitted. Each clip is walked in order with
    its own history. ``by_kind`` and ``by_joint`` count violations (not frames).
    """
    frames = flagged = 0
    by_kind: Counter = Counter()
    by_joint: Counter = Counter()
    for fits, f_s in zip(clips, fps):
        dt = 1.0 / f_s
        for t, f in enumerate(fits):
            if not (f.body_ok or bool(np.any(f.hand_ok))):
                continue
            frames += 1
            out = check_frame(f, fits[max(0, t - 2) : t], dt, limits)
            if out:
                flagged += 1
            for v in out:
                by_kind[v.kind] += 1
                if v.kind != "residual":
                    by_joint[int(v.joint)] += 1
    return {
        "frames": frames,
        "flagged": flagged,
        "rate": flagged / frames if frames else 0.0,
        "by_kind": dict(by_kind),
        "by_joint": dict(sorted(by_joint.items())),
    }


def handwritten_exceedances(clips: List[List[FrameFit]]) -> dict:
    """Frames per joint name that the hand-written SMPL-X limits flag, on body_ok frames."""
    from kinetic_augment.constraints.joint_limits import JointLimitConstraint

    constraint = JointLimitConstraint()
    counts: Counter = Counter()
    for fits in clips:
        for f in fits:
            if not f.body_ok or f.body_fit is None:
                continue
            names = {
                v.joint_name
                for v in constraint.check({"body_pose": np.asarray(f.body_fit.body_pose)})
            }
            counts.update(names)
    return dict(counts)
