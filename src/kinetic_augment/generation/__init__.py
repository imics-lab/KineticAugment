"""Generate-check-fix loop for pose generation."""

from kinetic_augment.generation.angles import (
    BODY_JOINTS,
    CHECKED_JOINTS,
    HAND_JOINTS,
    ROOT,
    SPEED_JOINTS,
    WRISTS,
    bone_axes,
    compose,
    relative_angle,
    swing_twist,
)
from kinetic_augment.generation.frames import (
    Frame,
    frames_from_hand_clip,
    hand_clip_with_frames,
    split_by_signer,
)
from kinetic_augment.generation.metrics import motion_jitter, summarize

# loop imports fitting -> assembly -> torch, so its names load on first use.
_LAZY = {"LoopResult": "loop", "run_loop": "loop"}


def __getattr__(name):
    if name in _LAZY:
        import importlib

        value = getattr(importlib.import_module(f"kinetic_augment.generation.{_LAZY[name]}"), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BODY_JOINTS",
    "CHECKED_JOINTS",
    "Frame",
    "HAND_JOINTS",
    "LoopResult",
    "ROOT",
    "SPEED_JOINTS",
    "WRISTS",
    "bone_axes",
    "compose",
    "frames_from_hand_clip",
    "hand_clip_with_frames",
    "motion_jitter",
    "relative_angle",
    "run_loop",
    "split_by_signer",
    "summarize",
    "swing_twist",
]
