"""Metrics for the generate-check-fix loop: loop-log summary and motion jitter."""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from kinetic_augment.generation.frames import BODY_FITTED_MP, Frame


def _mean(vals: List[float]) -> float:
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


def _ratio(num: int, den: int) -> float:
    return num / den if den else float("nan")


def summarize(logs: List[dict]) -> dict:
    """Aggregate per-frame loop logs (see ``run_loop``) into recall, precision and friends."""
    # Unchecked frames could not be checked at all: they stay out of recall, precision and
    # fp_rate (reported through unchecked_count) but still count for mpjpe and timing.
    checked = [e for e in logs if not e["unchecked"]]
    damaged = [e for e in checked if e["damage"] is not None]
    not_follow = [e for e in checked if not e.get("follow_on")]

    recall: Dict[str, Dict[float, float]] = {}
    for kind in sorted({e["damage"]["kind"] for e in damaged}):
        recall[kind] = {}
        of_kind = [e for e in damaged if e["damage"]["kind"] == kind]
        for mag in sorted({e["damage"]["magnitude"] for e in of_kind}):
            sel = [e for e in of_kind if e["damage"]["magnitude"] == mag]
            recall[kind][mag] = _ratio(sum(bool(e["violations"]) for e in sel), len(sel))

    flagged_nf = [e for e in not_follow if e["violations"]]
    undamaged_nf = [e for e in not_follow if e["damage"] is None]
    undamaged = [e for e in checked if e["damage"] is None]
    mpjpe = {}
    for kind in sorted(recall):
        sel = [e for e in damaged if e["damage"]["kind"] == kind]
        mpjpe[kind] = {
            "before": _mean([e["mpjpe_before"] for e in sel]),
            "after": _mean([e["mpjpe_after"] for e in sel]),
        }
    fixed = [e for e in logs if e["fixed"]]
    return {
        "recall": recall,
        "precision": _ratio(sum(e["damage"] is not None for e in flagged_nf), len(flagged_nf)),
        "fp_rate": _ratio(sum(bool(e["violations"]) for e in undamaged_nf), len(undamaged_nf)),
        # follow_on frames included: every flagged undamaged checked frame counts
        "fp_rate_raw": _ratio(sum(bool(e["violations"]) for e in undamaged), len(undamaged)),
        "mpjpe": mpjpe,
        "repass_rate": _ratio(sum(bool(e["passes_after_fix"]) for e in fixed), len(fixed)),
        "follow_on_count": sum(bool(e.get("follow_on")) for e in logs),
        "unchecked_count": sum(bool(e["unchecked"]) for e in logs),
        "seconds_per_frame": _mean([e["seconds"] for e in logs]),
    }


def motion_jitter(frames: List[Frame], fps: float) -> float:
    """Mean |second difference| of the body landmarks in BODY_FITTED_MP x fps^2 (m/s^2)."""
    if len(frames) < 3:
        return float("nan")
    idx = list(BODY_FITTED_MP)
    pos = np.stack([f.body[idx] for f in frames]).astype(np.float64)
    valid = np.stack([f.body_valid[idx] for f in frames])
    pos = np.where(valid[..., None], pos, np.nan)
    second = pos[2:] - 2 * pos[1:-1] + pos[:-2]
    if not np.isfinite(second).any():
        return float("nan")
    return float(np.nanmean(np.abs(second)) * fps**2)
