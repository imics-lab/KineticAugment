"""Calibration of the generation limits from real fitted clips (Phase 0).

Angle limits are a two-sided percentile band widened by a margin. Speed, acceleration and fit
residual limits are one-sided percentiles times ``1 + margin``. Hand joints (wrists and
fingers) are limited on ``bend`` only: ``(0, hi)`` with ``hi`` the widened upper band edge.
"""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple

import numpy as np

from kinetic_augment.generation.angles import CHECKED_JOINTS, ROOT, SPEED_JOINTS, bend, swing_twist
from kinetic_augment.generation.checks import (
    ARM_BONES,
    AXES,
    Limits,
    SeedContext,
    arm_lengths,
    body_jump_speeds,
    hand_jump_speed,
    part_ok,
    check_frame,
    is_bend_joint,
    joint_accel,
    joint_speed,
)

if TYPE_CHECKING:
    from kinetic_augment.generation.fitting import FrameFit

META_VERSION = 1
BUDGET_META_VERSION = 2
MIN_SAMPLES = 50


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


class _Samples:
    """Raw per-frame measurements of the real clips, each tagged with a global frame row.

    ``rows`` index the frames of the kept clips in order; ``checkable`` marks the rows the loop
    would check (body or a hand fitted).
    """

    def __init__(self) -> None:
        self.n_frames = 0
        self.checkable: List[bool] = []
        self.angle: Dict[int, list] = {j: [] for j in CHECKED_JOINTS}  # j -> [(vals (n,3), rows)]
        self.speed: Dict[int, list] = {j: [] for j in SPEED_JOINTS}  # j -> [(value, row)]
        self.accel: Dict[int, list] = {j: [] for j in SPEED_JOINTS}
        self.res_body: list = []
        self.res_hand: list = []
        # Version 2 measurements (collected when seeds are given).
        self.bone: Dict[int, list] = {i: [] for i in range(len(ARM_BONES))}
        self.jump_body: list = []
        self.jump_hand: list = []
        self.flicker: list = []  # (run length before a presence change, row)


def _collect_samples(
    clips: Sequence[List[FrameFit]],
    keep: Sequence[int],
    fps: Sequence[float],
    axes: np.ndarray,
    seeds: Optional[Sequence[SeedContext]] = None,
) -> _Samples:
    """Measure every checked quantity on the kept clips.

    This is the part of calibration both versions share.
    """
    out = _Samples()
    for i in keep:
        fits, dt = clips[i], 1.0 / fps[i]
        base = out.n_frames
        out.n_frames += len(fits)
        out.checkable.extend(bool(f.body_ok or np.any(f.hand_ok)) for f in fits)
        for j in CHECKED_JOINTS:
            ok = [t for t, f in enumerate(fits) if part_ok(f, j)]
            if not ok:
                continue
            rots = np.stack([fits[t].rotations[j] for t in ok])
            rows = np.asarray(ok) + base
            if is_bend_joint(j):
                out.angle[j].append((bend(rots, axes[j])[:, None], rows))
            else:
                out.angle[j].append((swing_twist(rots, axes[j]), rows))
        last_change = {0: None, 1: None}  # side -> frame of the previous presence change
        for t, f in enumerate(fits):
            row = base + t
            prev = fits[t - 1] if t >= 1 else None
            prev2 = fits[t - 2] if t >= 2 else None
            if f.body_ok:
                out.res_body.extend((float(r), row) for r in f.body_residual if np.isfinite(r))
            for s in range(2):
                if f.hand_ok[s] and np.isfinite(f.hand_rms_mm[s]):
                    out.res_hand.append((float(f.hand_rms_mm[s]), row))
            for j in SPEED_JOINTS:
                v = joint_speed(j, f, prev, axes, dt)
                if v is not None:
                    out.speed[j].append((v, row))
                a = joint_accel(j, f, prev, prev2, axes, dt)
                if a is not None:
                    out.accel[j].append((a, row))
            if seeds is None or f.frame is None:
                continue
            if prev is not None and prev.frame is not None:
                for s in range(2):
                    if bool(f.frame.hand_valid[s]) != bool(prev.frame.hand_valid[s]):
                        if last_change[s] is not None and out.checkable[row]:
                            out.flicker.append((float(t - last_change[s]), row))
                        last_change[s] = t
            if not out.checkable[row]:
                continue
            ref, lengths = seeds[i].arm_lengths, arm_lengths(f.frame)
            for k in range(len(ARM_BONES)):
                if np.isfinite(ref[k]) and ref[k] > 0 and np.isfinite(lengths[k]):
                    out.bone[k].append((float(lengths[k] / ref[k]), row))
            if prev is not None and prev.frame is not None:
                for v in body_jump_speeds(f.frame, prev.frame, dt):
                    if np.isfinite(v):
                        out.jump_body.append((float(v), row))
                for s in range(2):
                    v = hand_jump_speed(f.frame, prev.frame, s, dt)
                    if v is not None:
                        out.jump_hand.append((v, row))
    return out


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
    samples = _collect_samples(clips, keep, fps, axes)
    n_frames = samples.n_frames
    angle_vals = {j: [v for v, _ in chunks] for j, chunks in samples.angle.items()}
    speed_vals = {j: [v for v, _ in vs] for j, vs in samples.speed.items()}
    accel_vals = {j: [v for v, _ in vs] for j, vs in samples.accel.items()}
    res_body = [v for v, _ in samples.res_body]
    res_hand = [v for v, _ in samples.res_hand]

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


def _arrays(pairs: list) -> Tuple[np.ndarray, np.ndarray]:
    """(values, rows) arrays from a list of (value, row) pairs."""
    if not pairs:
        return np.empty(0), np.empty(0, dtype=int)
    v, r = zip(*pairs)
    return np.asarray(v, dtype=float), np.asarray(r, dtype=int)


def _band(vals: np.ndarray, p: float, margin: float) -> Tuple[float, float]:
    """Percentile band holding mass 1 - p, widened by ``margin`` of its width on each side."""
    lo, hi = np.percentile(vals, [100.0 * p / 2, 100.0 * (1.0 - p / 2)])
    w = margin * (hi - lo)
    return float(lo - w), float(hi + w)


def _upper(vals: np.ndarray, p: float, margin: float) -> float:
    return float(np.percentile(vals, 100.0 * (1.0 - p)) * (1.0 + margin))


def _flicker_min_run(runs: np.ndarray, n_frames: int, p: float) -> Optional[int]:
    """Largest minimum run whose flagged share of frames (runs shorter than it) is at most p."""
    if runs.size == 0 or n_frames == 0:
        return None
    m = 1
    while np.count_nonzero(runs < m + 1) / n_frames <= p and m <= runs.max():
        m += 1
    return m


class _BudgetFit:
    """Limits at a tail mass ``p`` and the share of frames they flag on the samples."""

    def __init__(
        self,
        samples: _Samples,
        margin: float,
        axes: np.ndarray,
        angle_margin: Optional[float] = None,
    ) -> None:
        self.s, self.margin, self.axes = samples, margin, axes
        self.angle_margin = margin if angle_margin is None else angle_margin
        self.checkable = np.asarray(samples.checkable, dtype=bool)
        self.angle = {
            j: (np.concatenate([v for v, _ in ch]), np.concatenate([r for _, r in ch]))
            for j, ch in samples.angle.items()
            if ch
        }
        self.speed = {j: _arrays(v) for j, v in samples.speed.items()}
        self.accel = {j: _arrays(v) for j, v in samples.accel.items()}
        self.res_body = _arrays(samples.res_body)
        self.res_hand = _arrays(samples.res_hand)
        self.bone = _arrays([x for v in samples.bone.values() for x in v])
        self.jump_body = _arrays(samples.jump_body)
        self.jump_hand = _arrays(samples.jump_hand)
        self.flicker = _arrays(samples.flicker)

    def limits(self, p: float) -> Tuple[Limits, set]:
        m = self.margin
        am = self.angle_margin
        uncal = set()
        angle: dict = {}
        for j, (arr, _) in self.angle.items():
            if len(arr) < MIN_SAMPLES:
                uncal.add(j)
            elif is_bend_joint(j):
                angle[j] = {"bend": (0.0, _band(arr[:, 0], p, am)[1])}
            else:
                angle[j] = {name: _band(arr[:, k], p, am) for k, name in enumerate(AXES)}
        uncal |= {j for j in CHECKED_JOINTS if j not in self.angle}

        def one_sided(d: dict) -> dict:
            out = {}
            for j, (v, _) in d.items():
                if len(v) < MIN_SAMPLES:
                    uncal.add(j)
                else:
                    out[j] = _upper(v, p, m)
            return out

        def scalar(pair, fallback):
            return _upper(pair[0], p, m) if len(pair[0]) else fallback

        limits = Limits(
            angle=angle,
            speed=one_sided(self.speed),
            accel=one_sided(self.accel),
            residual_body_m=scalar(self.res_body, float("inf")),
            residual_hand_mm=scalar(self.res_hand, float("inf")),
            axes=np.asarray(self.axes, dtype=float),
            bone=_band(self.bone[0], p, m) if len(self.bone[0]) else None,
            jump_body_mps=scalar(self.jump_body, None),
            jump_hand_mps=scalar(self.jump_hand, None),
            flicker_min_run=_flicker_min_run(self.flicker[0], int(self.checkable.sum()), p),
        )
        return limits, uncal

    def rate(self, limits: Limits) -> float:
        """Share of checkable frames at least one limit flags (same tests as ``check_frame``)."""
        flagged = np.zeros(len(self.checkable), dtype=bool)

        def mark(rows, mask):
            flagged[rows[mask]] = True

        for j, ranges in limits.angle.items():
            arr, rows = self.angle[j]
            if is_bend_joint(j):
                mark(rows, arr[:, 0] > ranges["bend"][1])
                continue
            for k, name in enumerate(AXES):
                lo, hi = ranges[name]
                mark(rows, (arr[:, k] > hi) | (arr[:, k] < lo))
        for table, lims in ((self.speed, limits.speed), (self.accel, limits.accel)):
            for j, lim in lims.items():
                mark(table[j][1], table[j][0] > lim)
        mark(self.res_body[1], self.res_body[0] > limits.residual_body_m)
        mark(self.res_hand[1], self.res_hand[0] > limits.residual_hand_mm)
        if limits.bone is not None:
            v, r = self.bone
            mark(r, (v > limits.bone[1]) | (v < limits.bone[0]))
        if limits.jump_body_mps is not None:
            mark(self.jump_body[1], self.jump_body[0] > limits.jump_body_mps)
        if limits.jump_hand_mps is not None:
            mark(self.jump_hand[1], self.jump_hand[0] > limits.jump_hand_mps)
        if limits.flicker_min_run is not None:
            mark(self.flicker[1], self.flicker[0] < limits.flicker_min_run)
        n = int(self.checkable.sum())
        return float(np.count_nonzero(flagged & self.checkable)) / n if n else 0.0


def calibrate_budget(
    clips: List[List[FrameFit]],
    fps: List[float],
    axes: np.ndarray,
    seeds: List[SeedContext],
    budget: float = 0.01,
    margin: float = 0.1,
    tol: float = 0.001,
    max_iter: int = 30,
    window: Optional[int] = None,
    angle_margin: Optional[float] = None,
) -> Limits:
    """Limits whose union flags at most ``budget`` of the real frames (version 2).

    One tail mass ``p`` sets every limit: one-sided limits at percentile 100 (1 - p), angle and
    bone bands at (100 p / 2, 100 (1 - p / 2)), all widened by ``margin`` as in ``calibrate``.
    ``p`` is bisected (on a log scale) to the largest value whose frame-level flag rate is at most
    ``budget``. If even the smallest ``p`` tried exceeds the budget (tiny sets), those limits are
    returned and ``meta['achieved_rate']`` says so. ``flicker_min_run`` is the largest minimum
    run between presence changes that flags at most ``p`` of the frames. ``angle_margin`` (default:
    ``margin``) widens the angle bands and the bend upper limits instead of ``margin``; it is
    recorded in ``meta['angle_margin']``.
    """
    keep, skipped = _usable(clips)
    samples = _collect_samples(clips, keep, fps, axes, seeds)
    fit = _BudgetFit(samples, margin, axes, angle_margin)

    def at(p: float):
        limits, uncal = fit.limits(p)
        return limits, uncal, fit.rate(limits)

    p_lo, p_hi = 1e-7, budget
    best_p = p_hi
    best = at(p_hi)
    if best[2] > budget:
        best_p, best = p_lo, at(p_lo)  # stays so when even p_lo exceeds the budget (unreachable)
        lo, hi = np.log(p_lo), np.log(p_hi)
        for _ in range(max_iter if best[2] <= budget else 0):
            mid = 0.5 * (lo + hi)
            res = at(float(np.exp(mid)))
            if res[2] <= budget:
                best_p, best, lo = float(np.exp(mid)), res, mid
                if budget - res[2] < tol:
                    break
            else:
                hi = mid
    limits, uncal, rate = best
    limits.meta = {
        "version": BUDGET_META_VERSION,
        "budget": budget,
        "p": best_p,
        "achieved_rate": rate,
        "window": window,
        "margin": margin,
        "angle_margin": angle_margin,
        "tol": tol,
        "n_clips": len(keep),
        "n_frames": samples.n_frames,
        "skipped": skipped,
        "uncalibrated": sorted(uncal),
    }
    return limits


def false_positive_rate(
    clips: List[List[FrameFit]],
    fps: List[float],
    limits: Limits,
    seeds: Optional[Sequence[SeedContext]] = None,
) -> dict:
    """Share of checkable frames flagged by ``check_frame`` on clips taken to be clean.

    A frame is checkable when the body or a hand was fitted. Each clip is walked in order with
    its own history (and seed context, when given). ``by_kind`` and ``by_joint`` count violations
    (not frames).
    """
    frames = flagged = 0
    depth = max(2, (limits.flicker_min_run or 0))  # history frames a check can look back on
    by_kind: Counter = Counter()
    by_joint: Counter = Counter()
    for c, (fits, f_s) in enumerate(zip(clips, fps)):
        dt = 1.0 / f_s
        seed = seeds[c] if seeds is not None else None
        for t, f in enumerate(fits):
            if not (f.body_ok or bool(np.any(f.hand_ok))):
                continue
            frames += 1
            out = check_frame(f, fits[max(0, t - depth) : t], dt, limits, seed)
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


ANGLE_MARGIN_GRID = (0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)


def _signer_folds(signers: Sequence[str], folds: int) -> List[List[int]]:
    """Clip indices per fold: sorted signers dealt round-robin, all clips of a signer together."""
    by_signer: Dict[str, List[int]] = {}
    for i, s in enumerate(signers):
        by_signer.setdefault(s, []).append(i)
    out: List[List[int]] = [[] for _ in range(folds)]
    for k, s in enumerate(sorted(by_signer)):
        out[k % folds].extend(by_signer[s])
    return [sorted(f) for f in out if f]


def select_angle_margin(
    clips: List[List[FrameFit]],
    fps: List[float],
    axes: np.ndarray,
    seeds: List[SeedContext],
    signers: List[str],
    budget: float = 0.01,
    target: float = 0.015,
    folds: int = 5,
    grid: Sequence[float] = ANGLE_MARGIN_GRID,
    margin: float = 0.1,
    window: Optional[int] = None,
) -> Tuple[float, dict]:
    """Smallest angle margin whose signer-grouped out-of-fold false-positive rate is <= target.

    Clips are split into ``folds`` groups by signer (sorted signers, round-robin). For each grid
    value in increasing order and each fold, limits are calibrated with ``calibrate_budget`` on the
    other folds and ``false_positive_rate`` is measured on the held fold; the pooled rate is
    flagged / frames over all folds. Returns the first grid value at or under ``target``. If none
    is, it returns the smallest grid value whose rate equals the minimum rate (ties within 1e-12),
    so a huge margin that only disables the angle check is never chosen. Also returns
    ``{grid value: {"oof_rate", "by_kind"}}``.
    """
    groups = _signer_folds(signers, folds)
    report: dict = {}
    chosen = None
    for g in sorted(grid):
        frames = flagged = 0
        by_kind: Counter = Counter()
        for held in groups:
            held_set = set(held)
            train = [i for i in range(len(clips)) if i not in held_set]
            if not train:
                continue
            limits = calibrate_budget(
                [clips[i] for i in train],
                [fps[i] for i in train],
                axes,
                [seeds[i] for i in train],
                budget=budget,
                margin=margin,
                window=window,
                angle_margin=g,
            )
            fp = false_positive_rate(
                [clips[i] for i in held], [fps[i] for i in held], limits, [seeds[i] for i in held]
            )
            frames += fp["frames"]
            flagged += fp["flagged"]
            by_kind.update(fp["by_kind"])
        rate = flagged / frames if frames else 0.0
        report[g] = {"oof_rate": rate, "by_kind": dict(by_kind)}
        if chosen is None and rate <= target:
            chosen = g
    if chosen is None and report:
        best = min(r["oof_rate"] for r in report.values())
        chosen = min(g for g, r in report.items() if r["oof_rate"] <= best + 1e-12)
    return (chosen if chosen is not None else max(grid)), report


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
