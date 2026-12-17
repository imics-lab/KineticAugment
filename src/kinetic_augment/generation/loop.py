"""The generate-check-fix loop: propose a frame, fit it, check it, fix it, log what happened."""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from kinetic_augment.generation.checks import Limits, SeedContext, check_frame
from kinetic_augment.generation.fitting import BODY_FITTED_MP, FrameFit, FrameFitter
from kinetic_augment.generation.fixers import Fixer
from kinetic_augment.generation.frames import Frame
from kinetic_augment.generation.standin import Generator


@dataclass
class LoopResult:
    frames: List[Frame]  # seed + generated, in order
    log: List[dict]  # one per generated frame
    skipped: Optional[str] = None  # reason when the clip could not run


def _mpjpe(frame: Frame, source: Frame) -> float:
    """Mean distance (m) to `source` over BODY_FITTED_MP and the hand points valid in `source`."""
    idx = list(BODY_FITTED_MP)
    pts_a = [frame.body[idx]]
    pts_b = [source.body[idx]]
    keep = [source.body_valid[idx]]
    for side in range(2):
        pts_a.append(frame.hands[side])
        pts_b.append(source.hands[side])
        keep.append(np.full(21, bool(source.hand_valid[side])))
    a, b, k = np.concatenate(pts_a), np.concatenate(pts_b), np.concatenate(keep)
    d = np.linalg.norm(a - b, axis=-1)[k]
    d = d[np.isfinite(d)]
    return float(d.mean()) if d.size else float("nan")


def _same(a: Frame, b: Frame) -> bool:
    return (
        np.array_equal(a.body, b.body, equal_nan=True)
        and np.array_equal(a.hands, b.hands, equal_nan=True)
        and np.array_equal(a.body_valid, b.body_valid)
        and np.array_equal(a.hand_valid, b.hand_valid)
    )


def run_loop(
    generator: Generator,
    fitter: FrameFitter,
    limits: Limits,
    fixer: Fixer,
    source: List[Frame],
    fps: float,
    k: int = 8,
    mode: str = "teacher",
    window: int = 8,
    seed_context: Optional[SeedContext] = None,
) -> LoopResult:
    """Run the loop over `source[k:]`, seeded with `source[:k]`.

    teacher: the history always holds the clean source frames (isolates the checker and fixer).
    free: the history holds the loop's own output frames (errors and fixes feed forward).
    Every frame is fitted with ``fit_window`` over the last ``window`` frames, as calibration
    fits its clips. ``seed_context`` (default: from the seed frames) feeds the bone-length check.
    """
    if mode not in ("teacher", "free"):
        raise ValueError("mode must be 'teacher' or 'free'")
    if len(source) < k + 1:
        return LoopResult(frames=[], log=[], skipped="shorter than seed")
    dt = 1.0 / fps
    frames: List[Frame] = list(source[:k])  # output stream
    history: List[Frame] = list(source[:k])  # what the generator and checker see
    if seed_context is None:
        seed_context = SeedContext.from_frames(source[:k])
    # Windowed fits, like every later frame, so all history fits come from one fitting mode.
    hist_fits: List[FrameFit] = [fitter.fit_window(history[: i + 1], window) for i in range(k)]
    log: List[dict] = []
    prev_damaged_fixed = False  # previous generated frame was damaged and the fixer changed it

    for t in range(k, len(source)):
        t0 = time.perf_counter()
        prop = generator.propose(history, t)
        frame = prop.frame
        fit = fitter.fit_window(history + [frame], window)
        before = _mpjpe(frame, source[t])
        entry = {
            "t": t,
            "damage": dataclasses.asdict(prop.damage) if prop.damage is not None else None,
            "violations": [],
            "unchecked": False,
            "fixed": False,
            "passes_after_fix": None,
            "mpjpe_before": before,
            "mpjpe_after": before,
            "follow_on": False,
        }
        out_frame, out_fit = frame, fit
        if not fit.body_ok and not fit.hand_ok.any():
            entry["unchecked"] = True
        else:
            viol = check_frame(fit, hist_fits, dt, limits, seed_context)
            entry["violations"] = [dataclasses.asdict(v) for v in viol]
            if viol:
                out_frame = fixer.fix(frame, fit, viol, hist_fits, dt, frames=history, t=t)
                out_fit = fitter.fit_window(history + [out_frame], window)
                entry["fixed"] = True
                entry["passes_after_fix"] = not check_frame(
                    out_fit, hist_fits, dt, limits, seed_context
                )
                entry["mpjpe_after"] = _mpjpe(out_frame, source[t])
                if mode == "free" and prop.damage is None and prev_damaged_fixed:
                    entry["follow_on"] = True
        prev_damaged_fixed = entry["fixed"] and prop.damage is not None

        frames.append(out_frame)
        entry["seconds"] = time.perf_counter() - t0
        if mode == "teacher":
            hist_fits.append(
                fit if _same(frame, source[t]) else fitter.fit_window(history + [source[t]], window)
            )
            history.append(source[t])
        else:
            history.append(out_frame)
            hist_fits.append(out_fit)
        log.append(entry)
    return LoopResult(frames=frames, log=log)
