"""
Checks for the three temporal entries: `temporal.time_warp`, `temporal.frame_drop` and
`temporal.hand_dropout`.

Temporal entries change the frame count, so the universal frame-by-frame comparisons and
`untouched_parts` cannot run on them (they report NOT EVALUATED); these checks replace them with
timing rules written here from the draw's numbers, never by calling the entry or its helpers:

- time warp: the output length from the drawn durations / rates (the rate profile of
  `augmentations/timing.py`'s docstring is reimplemented below), the frame clock
  `times_s[0] + t / fps`, the shared Tier 1 duration, and the two kept end frames;
- frame drop: `keep` is strictly increasing and holds both ends, no gap beyond `max_gap_ms` unless
  the source itself has it, output times and frames match the fill mode;
- hand dropout: every run lies on frames where the hand was detected before, is within
  `max_run_frames`, and is masked exactly (NaN rows, `hand_valid` false) with the rest untouched.
  Runs index the frames the step saw, so they are checked against the `before` outputs' own
  length (a frame drop or time warp may have changed it).
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.interpolate import PchipInterpolator

from ..results import CheckResult, Status, worst
from ..snapshots import PARTS, CheckContext, StepSnapshot, part_points
from . import register
from .universal import EXACT_TOL, _not_evaluated, outputs_pair

TIME_TOL = 1e-9  # seconds, exact timing comparisons
_BLEND_FRAMES = 3  # segment warp: intervals blended at each window edge


# --------------------------------------------------------------------------- helpers


def _span(value: Any) -> Tuple[float, float]:
    """(lo, hi) of a resolved range: a scalar, `[lo, hi]` or `{"range": [lo, hi], ...}`."""
    if isinstance(value, dict):
        value = value["range"]
    if isinstance(value, (list, tuple)):
        return float(value[0]), float(value[1])
    return float(value), float(value)


def _outputs(snapshot: StepSnapshot, name: str):
    before, after = outputs_pair(snapshot)
    if before is None or after is None:
        return None, None, _not_evaluated(name, "no outputs")
    return before, after, None


def _fps(snapshot: StepSnapshot) -> Optional[float]:
    fps = getattr(snapshot.before, "fps", None)
    return None if fps is None else float(fps)


def _content(before, after, after_index: Sequence[int], before_index: Sequence[int]):
    """
    World points of `after[after_index]` against `before[before_index]` over every part.

    Returns `(worst difference, compared values, after frames that differ)`; only points valid
    and finite on both sides count.
    """
    ai = np.asarray(after_index, dtype=int)
    bi = np.asarray(before_index, dtype=int)
    worst, compared = 0.0, 0
    frames = set()
    for part in PARTS:
        pb, vb = part_points(before, part, "world")
        pa, va = part_points(after, part, "world")
        both = vb[bi] & va[ai]
        diff = np.where(both, np.abs(pa[ai] - pb[bi]).max(axis=-1), 0.0)
        compared += int(both.sum())
        if both.any():
            worst = max(worst, float(diff.max()))
        for row in np.nonzero((diff > EXACT_TOL).any(axis=1))[0]:
            frames.add(int(ai[row]))
    return worst, compared, sorted(frames)


def _content_result(name, before, after, after_index, before_index, what) -> CheckResult:
    worst, compared, frames = _content(before, after, after_index, before_index)
    if compared == 0:
        return _not_evaluated(name, "no valid points on both sides")
    status = Status.FAIL if frames else Status.PASS
    reason = f"{what} differ in {len(frames)} frames (largest {worst:.3g})" if frames else None
    return CheckResult(
        name, status, worst, "m", EXACT_TOL, len(frames), len(after_index), reason, frames
    )


# --------------------------------------------------------------------------- time warp


def _source_times(
    count: int, draw: Dict[str, Any], protect_end: float
) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """
    The source time (in frames) each output frame of a warp should show, from the drawn numbers.

    Per-interval output durations (`d[i]` = output frames source interval `i` lasts):
    mode none has none (a uniform grid `linspace(0, count - 1, n)`); varied is `1 / rate` for a
    monotone cubic (pchip) through the knot rates at `linspace(0, split, K)` with
    `split = n * (1 - protect_end)`, evaluated at the interval centres up to `split` and the last
    knot rate after it, normalised to sum to `duration * n`; segment is
    `duration * (1 + (factor - 1) * w)` with `w` ramping 0 to 1 over 3 intervals inside the window
    `[start, start + width]` of the clip. The output grid is `0..max(round(total), 1)` with the
    last point pinned to `total` (the sum of `d`), mapped back through the cumulative `d`.
    """
    duration = float(draw["duration"])
    mode = draw["mode"]
    if count < 2:
        return np.arange(count, dtype=np.float64), None
    n = count - 1
    if mode == "none":
        length = max(int(round(n * duration)) + 1, 2)
        return np.linspace(0.0, float(n), length), None
    centres = np.arange(n) + 0.5
    if mode == "varied":
        rates = np.asarray(draw["knot_rates"], dtype=np.float64)
        if len(rates) < 2 or not np.all(rates > 0):
            return None, "knot rates must be at least two positive numbers"
        split = n * (1.0 - protect_end)
        if split <= 0:
            rate = np.full(n, rates[-1])
        else:
            curve = PchipInterpolator(np.linspace(0.0, split, len(rates)), rates)
            rate = np.where(centres <= split, curve(np.minimum(centres, split)), rates[-1])
        durations = 1.0 / rate
        durations = durations * (duration * n / durations.sum())
    elif mode == "segment":
        lo = float(draw["start_frac"]) * n
        hi = (float(draw["start_frac"]) + float(draw["width_frac"])) * n
        weight = np.clip(np.minimum(centres - lo, hi - centres) / _BLEND_FRAMES, 0.0, 1.0)
        durations = duration * (1.0 + (float(draw["factor"]) - 1.0) * weight)
    else:
        return None, f"unknown mode {mode!r}"
    cumulative = np.concatenate([[0.0], np.cumsum(durations)])
    total = float(cumulative[-1])
    grid = np.arange(max(int(round(total)), 1) + 1, dtype=np.float64)
    grid[-1] = total
    return np.interp(grid, cumulative, np.arange(n + 1, dtype=np.float64)), None


def _quat(rotvec: np.ndarray) -> np.ndarray:
    """(..., 3) axis-angle to (..., 4) unit quaternions (w, x, y, z)."""
    angle = np.linalg.norm(rotvec, axis=-1, keepdims=True)
    half = 0.5 * angle
    scale = np.where(angle < 1e-12, 0.5, np.sin(half) / np.where(angle < 1e-12, 1.0, angle))
    return np.concatenate([np.cos(half), scale * rotvec], axis=-1)


def _slerp(qa: np.ndarray, qb: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Shortest-arc quaternion slerp (the entry's `a * exp(w * log(a^-1 b))`, angle <= pi)."""
    dot = np.sum(qa * qb, axis=-1, keepdims=True)
    qb = np.where(dot < 0, -qb, qb)
    dot = np.abs(dot)
    theta = np.arccos(np.clip(dot, -1.0, 1.0))
    sin = np.sin(theta)
    near = sin < 1e-9
    safe = np.where(near, 1.0, sin)
    wa = np.where(near, 1.0 - w, np.sin((1.0 - w) * theta) / safe)
    wb = np.where(near, w, np.sin(w * theta) / safe)
    out = wa * qa + wb * qb
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


def _angle_between(qa: np.ndarray, qb: np.ndarray) -> np.ndarray:
    """Rotation angle (radians) taking unit quaternion `qa` to `qb`."""
    dot = np.sum(qa * qb, axis=-1)
    cross = np.linalg.norm(
        np.cross(qa[..., 1:], qb[..., 1:]) + qa[..., :1] * qb[..., 1:] - qb[..., :1] * qa[..., 1:],
        axis=-1,
    )
    return 2.0 * np.arctan2(cross, np.abs(dot))


# Measured worst error of the entries' own output against this slerp / linear interpolation:
# 2.2e-16 (rad and m) on the synthetic clip (time warp, all three modes) and 9.7e-16 on pilot clip
# 01991 (the smoke run's two samples); the interpolate fill gave 1.1e-16 on the synthetic clip.
# The floor is 1e-9.
ROTATION_TOL = 1e-9  # radians; translation tolerance in metres is the same number


def _rotation_result(name, before, after, after_index, a_index, b_index, weight, what):
    """
    Each listed `after` frame has every joint's local rotation at the shortest-arc slerp of the
    two source frames' rotations at weight `w`, and `transl` at their linear interpolation.

    `before` / `after` are the `ClipData`s around the step. A value finite in only one source
    frame is taken from it; non-finite in both sources, the output must be non-finite too (a
    finite one is an invented value). A frame with nothing finite in either source cannot be
    compared: it is left out of the denominator and counted in the reason; with no comparable
    frame at all the result is NOT EVALUATED. The value is the largest rotation error in radians
    (translation errors, in metres, go in the reason).
    """
    if not hasattr(before, "rotations") or not hasattr(after, "rotations"):
        return _not_evaluated(name, "no clip rotations")
    ai, a, b = (np.asarray(v, dtype=int) for v in (after_index, a_index, b_index))
    w = np.asarray(weight, dtype=np.float64)
    ra, rb = before.rotations[a], before.rotations[b]  # (N, J, 3)
    fa, fb = np.isfinite(ra).all(axis=-1), np.isfinite(rb).all(axis=-1)
    qa, qb = _quat(np.where(fa[..., None], ra, 0.0)), _quat(np.where(fb[..., None], rb, 0.0))
    expected = _slerp(qa, qb, w[:, None, None])
    expected = np.where((fa & ~fb)[..., None], qa, expected)
    expected = np.where((fb & ~fa)[..., None], qb, expected)
    known = fa | fb
    got_ok = np.isfinite(after.rotations[ai]).all(axis=-1)
    missing = known & ~got_ok
    invented = ~known & got_ok
    err = _angle_between(_quat(np.where(got_ok[..., None], after.rotations[ai], 0.0)), expected)
    err = np.where(known & got_ok, err, 0.0)
    ta, tb = before.transl[a], before.transl[b]
    ka, kb = np.isfinite(ta).all(axis=-1), np.isfinite(tb).all(axis=-1)
    t_expect = np.where(
        (ka & kb)[:, None],
        (1.0 - w)[:, None] * np.where(ka[:, None], ta, 0.0)
        + w[:, None] * np.where(kb[:, None], tb, 0.0),
        np.where(ka[:, None], ta, tb),
    )
    t_known = ka | kb
    t_got = np.isfinite(after.transl[ai]).all(axis=-1)
    t_missing = t_known & ~t_got
    t_invented = ~t_known & t_got
    t_err = np.where(t_known & t_got, np.abs(after.transl[ai] - t_expect).max(axis=-1), 0.0)
    comparable = known.any(axis=1) | t_known
    if not comparable.any():
        if invented.any() or t_invented.any():
            bad_rows = np.nonzero(invented.any(axis=1) | t_invented)[0]
            return CheckResult(
                name,
                Status.FAIL,
                reason=f"{what}: value invented where both sources are non-finite",
                frames=[int(ai[i]) for i in bad_rows],
            )
        return _not_evaluated(name, f"no {what} with finite source rotations or translation")
    bad_rot = (err > ROTATION_TOL).any(axis=1)
    bad_t = t_err > ROTATION_TOL
    bad = bad_rot | bad_t | missing.any(axis=1) | t_missing | invented.any(axis=1) | t_invented
    frames = [int(ai[i]) for i in np.nonzero(bad)[0]]
    notes = []
    if missing.any() or t_missing.any():
        notes.append("output missing where the sources are finite")
    if invented.any() or t_invented.any():
        notes.append("value invented where both sources are non-finite")
    if bad_rot.any():
        notes.append(f"rotation off the slerp by up to {err.max():.3g} rad")
    if bad_t.any():
        notes.append(f"translation off the interpolation by up to {t_err.max():.3g} m")
    skipped = int((~comparable).sum())
    if skipped:
        notes.append(f"{skipped} {what} not compared (nothing finite in the source frames)")
    return CheckResult(
        name,
        Status.FAIL if frames else Status.PASS,
        float(err.max()) if err.size else 0.0,
        "rad",
        ROTATION_TOL,
        len(frames),
        int(comparable.sum()),
        f"{what}: " + "; ".join(notes) if notes else None,
        frames,
    )


def _mapping_results(name, snapshot, before, after, expected: np.ndarray) -> CheckResult:
    """
    Output frames agree with the expected source times: integer ones are that source frame
    (the first and last always are) and the others are the slerp of their two source frames.
    The verdict is the worst of the parts; the value is the largest rotation error (radians).
    """
    count = len(before.times_s)
    nearest = np.rint(expected)
    is_int = np.abs(expected - nearest) <= TIME_TOL
    parts: List[CheckResult] = []
    if np.any(np.diff(expected) <= 0) and count > 1:
        parts.append(CheckResult(name, Status.FAIL, reason="expected source times not increasing"))
    ints = np.nonzero(is_int)[0]
    if ints.size:
        parts.append(
            _content_result(
                name, before, after, ints, np.clip(nearest[ints], 0, count - 1), "whole frames"
            )
        )
    mid = np.nonzero(~is_int)[0]
    rotation = None
    if mid.size:
        lo = np.clip(np.floor(expected[mid]).astype(int), 0, count - 2)
        rotation = _rotation_result(
            name,
            snapshot.before,
            snapshot.after,
            mid,
            lo,
            lo + 1,
            expected[mid] - lo,
            "blended frames",
        )
        parts.append(rotation)
    status = worst(p.status for p in parts)
    reasons = [p.reason for p in parts if p.reason]
    frames = sorted({f for p in parts for f in p.frames})
    return CheckResult(
        name,
        status,
        None if rotation is None else rotation.value,
        None if rotation is None else "rad",
        None if rotation is None else ROTATION_TOL,
        len(frames),
        len(expected),
        "; ".join(dict.fromkeys(reasons)) if reasons else None,
        frames,
    )


def check_time_warp(snapshot: StepSnapshot, ctx: CheckContext) -> List[CheckResult]:
    names = {k: f"{snapshot.name}.{k}" for k in ("shared_duration", "length", "clock", "mapping")}
    draw = snapshot.draw
    results = []
    if ctx.tier1_draw is None:
        results.append(_not_evaluated(names["shared_duration"], "no Tier 1 draw"))
    else:
        gap = abs(float(draw["duration"]) - float(ctx.tier1_draw.duration))
        same = gap <= 1e-12  # written so a NaN gap fails
        results.append(
            CheckResult(
                names["shared_duration"],
                Status.PASS if same else Status.FAIL,
                gap,
                None,
                1e-12,
                reason=(
                    None if same else "recorded duration is not the shared Tier 1 duration"
                ),
            )
        )
    before, after, skip = _outputs(snapshot, names["length"])
    fps = _fps(snapshot)
    if skip is not None or fps is None:
        reason = "no outputs" if skip is not None else "no frame rate"
        return results + [_not_evaluated(names[k], reason) for k in ("length", "clock", "mapping")]
    count, got = len(before.times_s), len(after.times_s)
    source, problem = _source_times(count, draw, float(ctx.ranges["protect_end"]))
    expected = None if source is None else len(source)
    if expected is None:
        results.append(CheckResult(names["length"], Status.FAIL, reason=problem))
    else:
        recorded = draw.get("output_frames")
        bad = got != expected or (recorded is not None and int(recorded) != got)
        reason = None
        if bad:
            reason = f"expected {expected} frames, got {got}"
            if recorded is not None and int(recorded) != got:
                reason += f" (recorded output_frames {recorded})"
        results.append(
            CheckResult(
                names["length"],
                Status.FAIL if bad else Status.PASS,
                float(got),
                "frames",
                0.0,
                abs(got - expected),
                expected,
                reason,
            )
        )
    t0 = float(before.times_s[0])
    clock = t0 + np.arange(got) / fps
    gap = float(np.abs(np.asarray(after.times_s) - clock).max()) if got else 0.0
    unchanged = got == count and np.array_equal(after.times_s, before.times_s)  # identity warp
    ok = gap <= TIME_TOL or unchanged
    results.append(
        CheckResult(
            names["clock"],
            Status.PASS if ok else Status.FAIL,
            gap,
            "s",
            TIME_TOL,
            reason=None if ok else "output times are not times_s[0] + frame / fps",
        )
    )
    if source is None or got != expected or count < 2:
        reason = "frame count is wrong" if source is not None else "no source times"
        results.append(_not_evaluated(names["mapping"], reason))
    else:
        results.append(_mapping_results(names["mapping"], snapshot, before, after, source))
    return results


def bounds_time_warp(draw: Dict, ctx: CheckContext):
    low, high = ctx.tier1_ranges.duration
    out = [("duration", draw["duration"], float(low), float(high))]
    k_lo, k_hi = _span(ctx.ranges["knot_rate"])
    out += [(f"knot_rate[{i}]", v, k_lo, k_hi) for i, v in enumerate(draw["knot_rates"])]
    w_lo, w_hi = _span(ctx.ranges["segment_width"])
    f_lo, f_hi = _span(ctx.ranges["segment_factor"])
    width = float(draw["width_frac"])
    return out + [
        ("width_frac", width, w_lo, w_hi),
        ("start_frac", draw["start_frac"], 0.0, 1.0 - width),
        ("factor", draw["factor"], f_lo, f_hi),
    ]


# --------------------------------------------------------------------------- frame drop


def _keep_problem(keep: Any, count: int) -> Optional[str]:
    if keep is None:
        return None
    keep = [int(i) for i in keep]
    if not keep:
        return "keep is empty"
    if any(b <= a for a, b in zip(keep, keep[1:])):
        return "keep is not strictly increasing"
    if keep[0] < 0 or keep[-1] > count - 1:
        return f"keep has an index outside 0..{count - 1}"
    if keep[0] != 0 or keep[-1] != count - 1:
        return "keep does not include both end frames"
    return None


def _min_fps_result(name, src: np.ndarray, index: np.ndarray, ctx: CheckContext) -> CheckResult:
    """
    Rate mode keeps frames on a grid of `max(target_fps, min_fps)` (capped at the clip's own rate),
    so the kept frames per second of the clip's time span reach `min(min_fps, source rate)`.
    """
    span = float(src[-1] - src[0]) if len(src) > 1 else 0.0
    if len(src) < 2 or span <= 0:
        return _not_evaluated(name, "clip has a single frame or no time span")
    floor = min(float(ctx.ranges["min_fps"]), len(src) / span)
    rate = len(index) / span
    bad = rate < floor - TIME_TOL
    return CheckResult(
        name,
        Status.FAIL if bad else Status.PASS,
        rate,
        "fps",
        floor,
        reason=f"effective rate {rate:.3g} fps is under {floor:.3g} fps" if bad else None,
    )


def check_frame_drop(snapshot: StepSnapshot, ctx: CheckContext) -> List[CheckResult]:
    names = {
        k: f"{snapshot.name}.{k}"
        for k in ("keep", "max_gap", "min_fps", "times", "frames", "fill_between")
    }
    before, after, skip = _outputs(snapshot, names["keep"])
    if skip is not None:
        return [_not_evaluated(n, skip.reason) for n in names.values()]
    draw = snapshot.draw
    count, got = len(before.times_s), len(after.times_s)
    keep = draw.get("keep")
    if keep is not None and len(keep) == count and _keep_problem(keep, count) is None:
        keep = None  # nothing dropped: the entry returns the clip as it is
    problem = _keep_problem(draw.get("keep"), count)
    fill = draw.get("fill", "none")
    results = [CheckResult(names["keep"], Status.FAIL if problem else Status.PASS, reason=problem)]
    if problem:
        reason = "keep is invalid"
        return results + [_not_evaluated(names[k], reason) for k in ("max_gap", "times", "frames")]
    if fill != ctx.ranges.get("fill", fill):
        results[0] = CheckResult(
            names["keep"], Status.FAIL, reason=f"fill {fill!r} is not the profile's"
        )
    src = np.asarray(before.times_s, dtype=np.float64)
    index = np.arange(count) if keep is None else np.asarray(keep, dtype=int)
    # gap rule: no step over max_gap_ms unless the source frames are themselves that far apart
    max_gap = float(ctx.ranges["max_gap_ms"]) / 1000.0
    steps = src[index[1:]] - src[index[:-1]]
    long = np.nonzero((steps > max_gap + TIME_TOL) & (np.diff(index) > 1))[0]
    results.append(
        CheckResult(
            names["max_gap"],
            Status.FAIL if long.size else Status.PASS,
            float(steps.max()) if steps.size else 0.0,
            "s",
            max_gap,
            int(long.size),
            int(steps.size),
            (
                f"{long.size} gaps over {max_gap * 1000:g} ms, "
                f"first after kept frame {int(index[long[0]])}"
                if long.size
                else None
            ),
            [int(index[i]) for i in long],
        )
    )
    if draw.get("mode") == "rate":
        results.append(_min_fps_result(names["min_fps"], src, index, ctx))
    # output length and times by fill mode
    if keep is None:
        expect_times, expect_len = src, count
        after_index, before_index = np.arange(count), np.arange(count)
    elif fill == "none":
        expect_times, expect_len = src[index], len(index)
        after_index, before_index = np.arange(len(index)), index
    elif fill == "hold":
        previous = index[np.searchsorted(index, np.arange(count), side="right") - 1]
        expect_times, expect_len = src, count
        after_index, before_index = np.arange(count), previous
    elif fill == "interpolate":
        expect_times = np.interp(np.arange(count, dtype=np.float64), index, src[index])
        expect_len = count
        after_index, before_index = index, index  # kept frames survive; between them is blended
    else:
        reason = f"unknown fill {fill!r}"
        return results + [
            CheckResult(names[k], Status.FAIL, reason=reason) for k in ("times", "frames")
        ]
    if got != expect_len:
        results.append(
            CheckResult(
                names["times"],
                Status.FAIL,
                float(got),
                "frames",
                0.0,
                abs(got - expect_len),
                expect_len,
                f"expected {expect_len} frames, got {got}",
            )
        )
        return results + [_not_evaluated(names["frames"], "frame count is wrong")]
    gap = float(np.abs(np.asarray(after.times_s) - expect_times).max()) if got else 0.0
    results.append(
        CheckResult(
            names["times"],
            Status.PASS if gap <= TIME_TOL else Status.FAIL,
            gap,
            "s",
            TIME_TOL,
            reason=None if gap <= TIME_TOL else f"output times differ from the {fill} rule",
        )
    )
    what = "kept frames" if keep is not None and fill == "interpolate" else "frames"
    results.append(_content_result(names["frames"], before, after, after_index, before_index, what))
    if keep is not None and fill == "interpolate":
        filled = np.setdiff1d(np.arange(count), index)
        if filled.size:
            a = index[np.searchsorted(index, filled, side="right") - 1]
            b = index[np.searchsorted(index, filled, side="left")]
            results.append(
                _rotation_result(
                    names["fill_between"],
                    snapshot.before,
                    snapshot.after,
                    filled,
                    a,
                    b,
                    (filled - a) / (b - a),
                    "filled frames",
                )
            )
    return results


def bounds_frame_drop(draw: Dict, ctx: CheckContext):
    f_lo, f_hi = _span(ctx.ranges["target_fps"])
    p_lo, p_hi = _span(ctx.ranges["p"])
    return [("target_fps", draw["target_fps"], f_lo, f_hi), ("p", draw["p"], p_lo, p_hi)]


# --------------------------------------------------------------------------- hand dropout


def check_hand_dropout(snapshot: StepSnapshot, ctx: CheckContext) -> List[CheckResult]:
    names = {k: f"{snapshot.name}.{k}" for k in ("runs", "masked", "outside")}
    before, after, skip = _outputs(snapshot, names["runs"])
    if skip is not None:
        return [_not_evaluated(n, skip.reason) for n in names.values()]
    runs = [[int(v) for v in run] for run in (snapshot.draw.get("runs") or [])]
    count = len(before.times_s)
    cap = int(_span(ctx.ranges["max_run_frames"])[1])
    b_valid = np.asarray(before.hand_valid, dtype=bool)
    problems: List[str] = []
    covered = np.zeros((count, 2), dtype=bool)
    if len(after.times_s) != count:
        problems.append(f"after has {len(after.times_s)} frames, before {count}")
    for hand, start, length in runs:
        label = f"run (hand {hand}, start {start}, length {length})"
        if hand not in (0, 1) or length < 1 or start < 0 or start + length > count:
            problems.append(f"{label} is outside the {count} frames the step saw")
            continue
        if length > cap:
            problems.append(f"{label} is longer than max_run_frames {cap}")
        if not b_valid[start : start + length, hand].all():
            problems.append(f"{label} covers a frame with no detection")
        if covered[start : start + length, hand].any():
            problems.append(f"{label} overlaps another run")
        covered[start : start + length, hand] = True
    results = [
        CheckResult(
            names["runs"],
            Status.FAIL if problems else Status.PASS,
            None,
            None,
            None,
            len(problems),
            len(runs),
            "; ".join(problems) if problems else None,
        )
    ]
    if problems and any("outside the" in p or "after has" in p for p in problems):
        reason = "runs do not fit the frames"
        return results + [_not_evaluated(names[k], reason) for k in ("masked", "outside")]
    a_valid = np.asarray(after.hand_valid, dtype=bool)
    issues = []
    if (a_valid & covered).any():
        issues.append(f"{int((a_valid & covered).sum())} run frames still valid")
    for part_index, part in enumerate(("left_hand", "right_hand")):
        world = after.hands_world[:, part_index]
        if not np.isnan(world[covered[:, part_index]]).all():
            issues.append(f"{part} world points not NaN inside its runs")
        if after.hands_image is not None:
            image = after.hands_image[:, part_index]
            if not np.isnan(image[covered[:, part_index]]).all():
                issues.append(f"{part} image points not NaN inside its runs")
    recorded = snapshot.draw.get("masked_hand_frames")
    if recorded is not None and int(recorded) != int(covered.sum()):
        issues.append(f"masked_hand_frames {recorded} but runs cover {int(covered.sum())}")
    lost = int((b_valid & ~a_valid & ~covered).sum())
    if lost:
        issues.append(f"{lost} hand frames lost outside the runs")
    frames = sorted({int(t) for t in np.nonzero((a_valid & covered).any(axis=1))[0]})
    results.append(
        CheckResult(
            names["masked"],
            Status.FAIL if issues else Status.PASS,
            None,
            None,
            None,
            len(issues),
            int(covered.sum()),
            "; ".join(issues) if issues else None,
            frames,
        )
    )
    # outside the runs the hands are exactly as before
    moved_frames, compared = set(), 0
    for part_index, part in enumerate(("left_hand", "right_hand")):
        pb, vb = part_points(before, part, "world")
        pa, va = part_points(after, part, "world")
        keep_rows = ~covered[:, part_index]
        both = vb & va & keep_rows[:, None]
        diff = np.where(both, np.abs(pa - pb).max(axis=-1), 0.0)
        compared += int(both.sum())
        moved_frames.update(int(t) for t in np.nonzero((diff > EXACT_TOL).any(axis=1))[0])
        # a NaN appearing outside the runs (even with hand_valid still true) is a change too
        nan_new = np.isnan(pa).any(axis=-1) & ~np.isnan(pb).any(axis=-1) & keep_rows[:, None]
        moved_frames.update(int(t) for t in np.nonzero(nan_new.any(axis=1))[0])
        compared += int((~np.isnan(pb).any(axis=-1) & keep_rows[:, None]).sum()) - int(both.sum())
    if compared == 0:
        results.append(_not_evaluated(names["outside"], "no valid hand points outside the runs"))
    else:
        results.append(
            CheckResult(
                names["outside"],
                Status.FAIL if moved_frames else Status.PASS,
                None,
                "m",
                EXACT_TOL,
                len(moved_frames),
                compared,
                (
                    f"hands changed outside the runs in {len(moved_frames)} frames"
                    if moved_frames
                    else None
                ),
                sorted(moved_frames),
            )
        )
    return results


def bounds_hand_dropout(draw: Dict, ctx: CheckContext):
    r_lo, r_hi = _span(ctx.ranges["start_rate"])
    cap = float(_span(ctx.ranges["max_run_frames"])[1])
    out = [("start_rate", draw["start_rate"], r_lo, r_hi)]
    for i, (_, _, length) in enumerate(draw.get("runs") or []):
        out.append((f"run_length[{i}]", length, 1.0, cap))
    return out


register("temporal.time_warp", check_time_warp, bounds_time_warp)
register("temporal.frame_drop", check_frame_drop, bounds_frame_drop)
register(
    "temporal.hand_dropout",
    check_hand_dropout,
    bounds_hand_dropout,
    untouched=("arms", "face"),
    may_invalidate=("hand_valid",),
)
