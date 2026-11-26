"""Shared helper for the validation check tests: one real entry run, captured as a snapshot."""

import copy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from kinetic_augment.augmentations.blacklist import gloss_for_clip
from kinetic_augment.augmentations.chain import ORDER, AugmentationChain
from kinetic_augment.augmentations.outputs import build_outputs
from kinetic_augment.augmentations.profile import load_profile, resolved_ranges, tier1_ranges
from kinetic_augment.validation import CheckContext, StepSnapshot, fingerprint
from tests.clip_fixtures import get_skeleton, synthetic_clip

DEFAULT = Path(__file__).resolve().parents[1] / "configs" / "slr_week4_default.yaml"


def make_snapshot(
    name: str,
    clip=None,
    ranges_overrides: Optional[Dict[str, Any]] = None,
    probability: float = 1.0,
    draw_overrides: Optional[Dict[str, Any]] = None,
    preceding: Optional[List[str]] = None,
    preceding_ranges: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[StepSnapshot, CheckContext]:
    """
    One non-gated run of chain entry `name` on `clip` (default `synthetic_clip()`).

    The profile is the week-4 default with only `name` enabled; `ranges_overrides` update that
    entry's ranges and `draw_overrides` are written into the sampled draw by a `draw_hook` (to
    force, say, a non-identity mirror; they apply to `name` only). `preceding` lists other entries
    enabled before it (with `preceding_ranges` {entry: range overrides}), so the step sees the
    clip they changed, e.g. a frame drop before hand dropout. Returns `(snapshot, ctx)` as the
    replay would build them: `ctx.ranges` is the entry's resolved ranges, `snapshot.draw` the post-apply draw.
    """
    skeleton = get_skeleton()
    clip = synthetic_clip() if clip is None else clip
    preceding = list(preceding or [])
    enabled = preceding + [name]
    profile = load_profile(DEFAULT, enable=enabled, disable=[n for n in ORDER if n not in enabled])
    for other, overrides in (preceding_ranges or {}).items():
        profile.entry(other).ranges.update(overrides)
    entry = profile.entry(name)
    entry.probability = float(probability)
    entry.ranges.update(ranges_overrides or {})
    captured: Dict[str, Any] = {}

    def draw_hook(_name, draw, _aug):
        if _name == name:
            draw.update(copy.deepcopy(draw_overrides or {}))
        return draw

    start = clip
    if start.gloss is None and gloss_for_clip(start.clip_id) is not None:
        start = start.replace(gloss=gloss_for_clip(start.clip_id))
    previous_fp = [fingerprint(start)]

    def step_hook(_name, before, after, draw):
        if _name == name:
            captured.update(before=before, after=after, draw=draw)
            if before is not None and not hasattr(before, "pose_world"):
                captured["mutated"] = fingerprint(before) != previous_fp[0]
        elif not hasattr(after, "pose_world"):
            previous_fp[0] = fingerprint(after)

    chain = AugmentationChain(profile, skeleton, draw_hook=draw_hook, step_hook=step_hook)
    chain.run(clip)
    assert captured, (
        f"the step hook never fired for {name!r}: the entry was gated or skipped "
        "(probability, or a precondition such as a camera)"
    )
    before, after, draw = captured["before"], captured["after"], captured["draw"]
    stage = chain.augmentations[name].stage
    if stage == "clip":
        before_outputs, after_outputs = build_outputs(before, skeleton), build_outputs(
            after, skeleton
        )
    else:
        before_outputs, after_outputs = before, after
    snapshot = StepSnapshot(
        name=name,
        stage=stage,
        before=before,
        after=after,
        draw=draw,
        gated=draw is not None and draw.get("gated") is True and len(draw) == 1,
        fallback=None if draw is None else draw.get("fallback"),
        before_outputs=before_outputs,
        after_outputs=after_outputs,
        mutated=bool(captured.get("mutated", False)),
    )
    ctx = CheckContext(
        ranges=dict(resolved_ranges(profile, name) or {}),
        pivot=chain.last_context.pivot,
        tier1_draw=chain.last_context.tier1_draw,
        parents=chain.last_context.parents,
        camera=clip.camera,
        tier1_ranges=tier1_ranges(profile),
        skeleton=skeleton,
    )
    return snapshot, ctx
