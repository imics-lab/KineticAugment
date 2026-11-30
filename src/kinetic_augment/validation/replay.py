"""
Replay of one manifest record: rerun the chain on the stored source with the recorded draws.

`replay(record, run_dir, skeleton)` loads `sources/<clip_id>.npz`, builds the chain from
`profile.resolved` and runs it with a `draw_hook` that compares each fresh draw with the manifest's
`sampled` entry and then applies a deep copy of the recorded one, and a `step_hook` that records
one `StepSnapshot` per entry (gated-out and fallback entries included). It returns the snapshots,
a base `CheckContext`, the per-step resolved ranges and the four replay checks: `replay.source`,
`replay.draws`, `replay.pivot` and `replay.final` (spec section 5.2).
"""

import copy
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from ..augmentations.blacklist import gloss_for_clip
from ..augmentations.chain import AugmentationChain
from ..augmentations.clip import ClipData
from ..augmentations.outputs import ClipOutputs, build_outputs
from ..augmentations.profile import profile_from_dict, resolved_ranges, tier1_ranges
from .manifest import ManifestRecord, load_sample, load_source
from .results import CheckResult, Status, compare_draws
from .snapshots import CheckContext, StepSnapshot, fingerprint

PIVOT_ATOL = 1e-9
FINAL_ATOL = 1e-6  # m or normalised units
_MASKS = ("hand_valid", "face_valid", "body_ok")
_MAX_LISTED = 8


@dataclass
class ReplayResult:
    """
    A replayed sample: its snapshots, base context, per-step ranges and replay checks.

    `context.ranges` is empty: a check for step `name` reads `ranges[name]` (the entry's resolved
    ranges), e.g. via `dataclasses.replace(context, ranges=ranges[name])`.
    """

    record: ManifestRecord
    snapshots: List[StepSnapshot]
    context: CheckContext
    checks: List[CheckResult]
    final: ClipOutputs
    ranges: Dict[str, Dict[str, Any]] = field(default_factory=dict)


def _listed(items: List[str]) -> str:
    more = f" (+{len(items) - _MAX_LISTED} more)" if len(items) > _MAX_LISTED else ""
    return "; ".join(items[:_MAX_LISTED]) + more


def _is_marker(entry: Any) -> bool:
    return isinstance(entry, dict) and (entry.get("gated") is True or "skipped" in entry)


def _compare_final(fresh: ClipOutputs, stored: ClipOutputs) -> CheckResult:
    """Masks and frame counts exactly, coordinates within `FINAL_ATOL`."""
    problems: List[str] = []
    worst = 0.0
    if tuple(fresh.blendshape_names) != tuple(stored.blendshape_names):
        problems.append("blendshape_names differ")
    if fresh.frame_size != stored.frame_size:
        problems.append(f"frame_size {fresh.frame_size} != {stored.frame_size}")
    for name in stored.__dataclass_fields__:
        if name in ("vertices", "blendshape_names", "frame_size"):
            continue
        a, b = getattr(fresh, name), getattr(stored, name)
        if (a is None) != (b is None):
            problems.append(f"{name}: present in only one of replay and stored sample")
            continue
        if a is None:
            continue
        a, b = np.asarray(a), np.asarray(b)
        if a.shape[:1] != b.shape[:1]:
            problems.append(f"{name}: {a.shape[0]} frames != {b.shape[0]}")
        elif a.shape != b.shape:
            problems.append(f"{name}: shape {a.shape} != {b.shape}")
        elif name in _MASKS:
            if not np.array_equal(a, b):
                problems.append(f"{name}: {int((a != b).sum())} entries differ")
        else:
            a, b = a.astype(float), b.astype(float)
            if not np.array_equal(np.isnan(a), np.isnan(b)):
                problems.append(f"{name}: NaN positions differ")
                continue
            both = ~np.isnan(a)
            diff = float(np.abs(a[both] - b[both]).max()) if both.any() else 0.0
            worst = max(worst, diff)
            if diff > FINAL_ATOL:
                problems.append(f"{name}: max difference {diff:.3g}")
    return CheckResult(
        "replay.final",
        Status.FAIL if problems else Status.PASS,
        value=None if problems else worst,
        tolerance=FINAL_ATOL,
        reason=_listed(problems) if problems else None,
    )


def replay(record: ManifestRecord, run_dir: Path, skeleton) -> ReplayResult:
    """
    Replay `record` from the run directory `run_dir`; see the module docstring.

    `replay.source` failing does not stop the replay: the stored clip still loads and the other
    checks report what they find.
    """
    run_dir = Path(run_dir)
    source = load_source(run_dir / record.source["clip_path"])
    source_fp = fingerprint(source)
    expected_fp = record.source["clip_sha256"]
    checks: List[CheckResult] = [
        CheckResult(
            "replay.source",
            Status.PASS if source_fp == expected_fp else Status.FAIL,
            reason=None if source_fp == expected_fp else "source clip fingerprint != clip_sha256",
        )
    ]

    profile = dataclasses.replace(profile_from_dict(record.profile["resolved"]), seed=record.seed)
    sampled = record.sampled
    mismatches: List[str] = []
    draws_seen = set()
    snapshots: List[StepSnapshot] = []
    built: Dict[int, Any] = {}  # id -> (object, outputs): holding the object keeps its id unique

    def outputs_of(clip: ClipData) -> ClipOutputs:
        hit = built.get(id(clip))
        if hit is None:
            hit = built[id(clip)] = (clip, build_outputs(clip, skeleton))
        return hit[1]

    # what the chain starts from: run() fills a missing gloss from the clip-id map
    start = source
    if start.gloss is None and gloss_for_clip(start.clip_id) is not None:
        start = start.replace(gloss=gloss_for_clip(start.clip_id))
    state: Dict[str, Any] = {
        "after_fp": fingerprint(start),
        "clip": None,
        "pending_outputs": True,
    }

    def draw_hook(name, draw, aug):
        draws_seen.add(name)
        recorded = sampled.get(name)
        if recorded is None:
            mismatches.append(f"{name}: no recorded draw")
            return draw
        if _is_marker(recorded):
            mismatches.append(f"{name}: recorded as {recorded} but it drew")
            return draw
        mismatches.extend(f"{name}: {m}" for m in compare_draws(recorded, draw))
        return copy.deepcopy(recorded)

    def step_hook(name, before, after, draw):
        stage = chain.augmentations[name].stage
        recorded = sampled.get(name)
        if draw is None:
            fallback: Optional[str] = "no_camera"
            if recorded != {"skipped": "no_camera"}:
                mismatches.append(f"{name}: skipped (no camera) but recorded {recorded}")
        elif draw.get("gated") is True and len(draw) == 1:
            fallback = None
            if recorded != {"gated": True}:
                mismatches.append(f"{name}: gated out but recorded {recorded}")
        else:
            fallback = draw.get("fallback")
            if _is_marker(recorded):
                mismatches.append(f"{name}: ran but recorded {recorded}")
        if stage == "clip":
            before_outputs, after_outputs = outputs_of(before), outputs_of(after)
        else:
            before_outputs, after_outputs = before, after
            if state["pending_outputs"]:  # the outputs stage starts from the last clip's outputs
                state["pending_outputs"] = False
                last = state["clip"] if state["clip"] is not None else start
                state["after_fp"] = fingerprint(outputs_of(last))
        mutated = fingerprint(before) != state["after_fp"]
        state["after_fp"] = fingerprint(after)
        if stage == "clip":
            state["clip"] = after
        snapshots.append(
            StepSnapshot(
                name=name,
                stage=stage,
                before=before,
                after=after,
                draw=draw,
                gated=draw is not None and draw.get("gated") is True and len(draw) == 1,
                fallback=fallback,
                before_outputs=before_outputs,
                after_outputs=after_outputs,
                mutated=mutated,
            )
        )

    chain = AugmentationChain(profile, skeleton, draw_hook=draw_hook, step_hook=step_hook)
    result = chain.run(source)
    ctx = chain.last_context

    for name in sampled:
        if name not in {s.name for s in snapshots}:
            mismatches.append(f"{name}: recorded but not reached by the replayed chain")
    checks.append(
        CheckResult(
            "replay.draws",
            Status.FAIL if mismatches else Status.PASS,
            numerator=len({m.split(":", 1)[0] for m in mismatches}),
            denominator=len(sampled),
            reason=_listed(mismatches) if mismatches else None,
        )
    )

    recorded_pivot = np.asarray(record.pivot, dtype=float)
    pivot_diff = float(np.abs(np.asarray(ctx.pivot, dtype=float) - recorded_pivot).max())
    pivot_ok = bool(pivot_diff <= PIVOT_ATOL)
    checks.append(
        CheckResult(
            "replay.pivot",
            Status.PASS if pivot_ok else Status.FAIL,
            value=pivot_diff,
            units="m",
            tolerance=PIVOT_ATOL,
            reason=None if pivot_ok else "pivot differs from the manifest's",
        )
    )

    stored = load_sample(run_dir / "samples" / f"{record.sample_id}.npz")
    checks.append(_compare_final(result.outputs, stored))

    context = CheckContext(
        ranges={},
        pivot=ctx.pivot,
        tier1_draw=ctx.tier1_draw,
        parents=ctx.parents,
        camera=source.camera,
        tier1_ranges=tier1_ranges(profile),
        skeleton=skeleton,
    )
    ranges = {s.name: dict(resolved_ranges(profile, s.name) or {}) for s in snapshots}
    return ReplayResult(record, snapshots, context, checks, result.outputs, ranges)
