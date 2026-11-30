"""Checks every chain step gets: no mutation, draw ranges, missingness, coverage, untouched parts."""

from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ...augmentations.outputs import ClipOutputs
from ..results import CheckResult, Status
from ..snapshots import PARTS, CheckContext, StepSnapshot, part_points

EXACT_TOL = 1e-6  # exact-geometry tolerance (metres / normalised units)
RANGE_SLACK = 1e-9
_MASK_OF_PART = {
    "left_hand": "hand_valid",
    "right_hand": "hand_valid",
    "face": "face_valid",
    "arms": "body_ok",
}


def outputs_pair(snapshot: StepSnapshot) -> Tuple[Optional[ClipOutputs], Optional[ClipOutputs]]:
    """The before / after `ClipOutputs` of a step (outputs-stage steps hold them directly)."""
    before, after = snapshot.before_outputs, snapshot.after_outputs
    if snapshot.stage == "outputs":
        before = snapshot.before if before is None else before
        after = snapshot.after if after is None else after
    return before, after


_OTHER_SIDE = {"left_hand": "right_hand", "right_hand": "left_hand"}


def swaps_sides(snapshot: StepSnapshot) -> bool:
    """A mirror step that mirrored relabels left and right, so each side came from the other."""
    return snapshot.name == "scene.mirror" and bool((snapshot.draw or {}).get("mirror"))


def source_part(snapshot: StepSnapshot, part: str) -> str:
    """The part of the step's input that `part` of its output came from."""
    return _OTHER_SIDE.get(part, part) if swaps_sides(snapshot) else part


def _not_evaluated(name: str, reason: str) -> CheckResult:
    return CheckResult(name, Status.NOT_EVALUATED, reason=reason)


def _runs(frames: Sequence[int]) -> int:
    longest = run = 0
    previous = None
    for f in frames:
        run = run + 1 if previous is not None and f == previous + 1 else 1
        longest = max(longest, run)
        previous = f
    return longest


def no_mutation(snapshot: StepSnapshot, ctx: CheckContext) -> List[CheckResult]:
    """FAIL when the step changed its `before` input in place."""
    name = f"{snapshot.name}.no_mutation"
    if snapshot.mutated:
        return [CheckResult(name, Status.FAIL, reason="the step mutated its input in place")]
    return [CheckResult(name, Status.PASS)]


def draw_in_range(
    snapshot: StepSnapshot, bounds: Iterable[Tuple[str, float, float, float]]
) -> List[CheckResult]:
    """FAIL listing every sampled `(label, value, lo, hi)` outside its range (1e-9 slack)."""
    name = f"{snapshot.name}.draw_in_range"
    bounds = list(bounds)
    outside = []
    for label, value, lo, hi in bounds:
        value = float(value)
        if not (np.isfinite(value) and lo - RANGE_SLACK <= value <= hi + RANGE_SLACK):
            outside.append(f"{label}={value:.6g} not in [{lo:.6g}, {hi:.6g}]")
    status = Status.FAIL if outside else Status.PASS
    return [
        CheckResult(
            name,
            status,
            numerator=len(outside),
            denominator=len(bounds),
            reason="; ".join(outside) if outside else None,
        )
    ]


def missingness(snapshot: StepSnapshot, may_invalidate: Sequence[str]) -> List[CheckResult]:
    """No mask gains validity, losses only where allowed, every valid point finite."""
    name = f"{snapshot.name}.missingness"
    before, after = outputs_pair(snapshot)
    if after is None:
        return [_not_evaluated(name, "no outputs")]
    problems = []
    for part in PARTS:
        points, _ = part_points(after, part, "world")
        mask = np.asarray(getattr(after, _MASK_OF_PART[part]), dtype=bool)
        if part.endswith("hand"):
            mask = mask[:, 0 if part == "left_hand" else 1]
        bad = mask[:, None] & ~np.isfinite(points).all(axis=-1)
        if bad.any():
            problems.append(f"{part}: {int(bad.sum())} valid points not finite")
    if problems:
        return [CheckResult(name, Status.FAIL, reason="; ".join(problems))]
    if before is None or len(before.times_s) != len(after.times_s):
        return [
            _not_evaluated(name, "frame count changed or no before outputs: masks not compared")
        ]
    for attr in ("hand_valid", "face_valid", "body_ok"):
        b = np.asarray(getattr(before, attr), dtype=bool)
        if attr == "hand_valid" and swaps_sides(snapshot):
            b = b[:, ::-1]  # compare each output side with the input side it came from
        a = np.asarray(getattr(after, attr), dtype=bool)
        gained = int((a & ~b).sum())
        lost = int((b & ~a).sum())
        if gained:
            problems.append(f"{attr} gained validity at {gained} entries")
        if lost and attr not in may_invalidate:
            problems.append(f"{attr} lost validity at {lost} entries (not allowed)")
    status = Status.FAIL if problems else Status.PASS
    return [CheckResult(name, status, reason="; ".join(problems) if problems else None)]


def _in_frame(points: np.ndarray) -> np.ndarray:
    xy = points[..., :2]
    return ((xy >= 0.0) & (xy <= 1.0)).all(axis=-1)


def coverage(snapshot: StepSnapshot, ctx: CheckContext) -> List[CheckResult]:
    """Per part: in-frame share of finite valid image points; newly out-of-frame is REVIEW."""
    before, after = outputs_pair(snapshot)
    results = []
    for part in PARTS:
        name = f"{snapshot.name}.coverage.{part}"
        if after is None:
            results.append(_not_evaluated(name, "no outputs"))
            continue
        points, valid = part_points(after, part, "image")
        if points is None:
            results.append(_not_evaluated(name, "no camera"))
            continue
        inside = _in_frame(points)
        total = int(valid.sum())
        if total == 0:
            absent_before = False
            if before is not None:
                b_pts, b_valid = part_points(before, source_part(snapshot, part), "image")
                absent_before = b_pts is not None and not bool(b_valid.any())
            results.append(
                _not_evaluated(name, "part absent in source" if absent_before else "no valid points")
            )
            continue
        n_in = int((valid & inside).sum())
        value = 100.0 * n_in / total
        newly_frames: List[int] = []
        counts = None
        comparable = before is not None and len(before.times_s) == len(after.times_s)
        if comparable:
            b_points, b_valid = part_points(before, source_part(snapshot, part), "image")
            if b_points is not None:
                newly = valid & ~inside & b_valid & _in_frame(b_points)
                counts = newly.sum(axis=1)
                newly_frames = [int(i) for i in np.nonzero(counts)[0]]
        if newly_frames:
            reason = (
                f"{len(newly_frames)} frames with a newly out-of-frame point; "
                f"worst frame {int(np.argmax(counts))}; longest run {_runs(newly_frames)} frames"
            )
            results.append(
                CheckResult(
                    name, Status.REVIEW, value, "%", None, n_in, total, reason, newly_frames
                )
            )
        elif n_in < total and not comparable:
            results.append(
                CheckResult(
                    name,
                    Status.NOT_EVALUATED,
                    value,
                    "%",
                    None,
                    n_in,
                    total,
                    "frame count changed: newly out-of-frame not measurable",
                )
            )
        else:
            results.append(CheckResult(name, Status.PASS, value, "%", None, n_in, total))
    return results


def untouched_parts(snapshot: StepSnapshot, untouched: Sequence[str]) -> List[CheckResult]:
    """Listed parts' valid world points (or blendshapes) are unchanged within 1e-6."""
    before, after = outputs_pair(snapshot)
    results = []
    for part in untouched:
        name = f"{snapshot.name}.untouched_parts.{part}"
        if before is None or after is None:
            results.append(_not_evaluated(name, "no outputs"))
            continue
        if len(before.times_s) != len(after.times_s):
            results.append(_not_evaluated(name, "frame count differs"))
            continue
        if part == "blendshapes":
            b = np.asarray(before.blendshapes, dtype=np.float64)
            a = np.asarray(after.blendshapes, dtype=np.float64)
            rows = np.asarray(before.face_valid, dtype=bool) & np.asarray(
                after.face_valid, dtype=bool
            )
            diff = np.abs(a - b)
            diff = np.where(rows[:, None] & np.isfinite(diff), diff, np.nan)
            moved = diff > EXACT_TOL
            per_frame = moved.sum(axis=1)
            compared = int(np.isfinite(diff).sum())
        else:
            b_points, b_valid = part_points(before, part, "world")
            a_points, a_valid = part_points(after, part, "world")
            both = b_valid & a_valid
            diff = np.where(both, np.abs(a_points - b_points).max(axis=-1), np.nan)
            moved = diff > EXACT_TOL
            per_frame = moved.sum(axis=1)
            compared = int(both.sum())
        if compared == 0:
            results.append(_not_evaluated(name, "no valid points on both sides"))
            continue
        frames = [int(i) for i in np.nonzero(per_frame)[0]]
        n_moved = int(moved.sum())
        status = Status.FAIL if n_moved else Status.PASS
        value = float(np.nanmax(diff))
        reason = f"{n_moved} values moved by more than {EXACT_TOL:g}" if n_moved else None
        results.append(
            CheckResult(name, status, value, "m", EXACT_TOL, n_moved, compared, reason, frames)
        )
    return results
