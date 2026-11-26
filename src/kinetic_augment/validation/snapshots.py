"""What a check sees: one chain step's before / after state and the context around it."""

import dataclasses
import hashlib
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Optional, Tuple

import numpy as np

from ..augmentations.outputs import ClipOutputs

PARTS = ("left_hand", "right_hand", "face", "arms")
_ARMS = slice(11, 17)  # MediaPipe pose rows: L/R shoulder, elbow, wrist


def fingerprint(obj: Any) -> str:
    """
    A sha256 hex digest over every field of `obj`, in field order, with the field names.

    Arrays contribute dtype, shape and bytes; dataclasses, None, str, bool, numbers, tuples,
    lists and dicts (sorted keys) are walked recursively, so two different dataclasses with
    equal arrays differ.
    """
    digest = hashlib.sha256()
    _feed(digest, obj)
    return digest.hexdigest()


def _feed(digest, obj: Any) -> None:
    def put(text: str) -> None:
        digest.update(text.encode("utf-8"))
        digest.update(b"\x00")

    if obj is None:
        put("None")
    elif isinstance(obj, np.ndarray):
        put(f"ndarray:{obj.dtype.str}:{obj.shape}")
        digest.update(np.ascontiguousarray(obj).tobytes())
    elif isinstance(obj, np.generic):
        _feed(digest, obj.item())
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        put(f"dataclass:{type(obj).__name__}")
        for f in dataclasses.fields(obj):
            put(f"field:{f.name}")
            _feed(digest, getattr(obj, f.name))
    elif isinstance(obj, Enum):
        put(f"enum:{type(obj).__name__}:{obj.value!r}")
    elif isinstance(obj, (bool, int, float, str)):
        put(f"{type(obj).__name__}:{obj!r}")
    elif isinstance(obj, (tuple, list)):
        put(f"{type(obj).__name__}:{len(obj)}")
        for item in obj:
            _feed(digest, item)
    elif isinstance(obj, dict):
        put(f"dict:{len(obj)}")
        for key in sorted(obj, key=str):
            put(f"key:{key!s}")
            _feed(digest, obj[key])
    else:
        put(f"{type(obj).__name__}:{obj!r}")


@dataclass
class StepSnapshot:
    """One chain entry's before / after state. `before` / `after` are `ClipData` or `ClipOutputs`."""

    name: str
    stage: str
    before: Any
    after: Any
    draw: Optional[Dict[str, Any]]
    gated: bool
    fallback: Optional[str]
    before_outputs: Optional[ClipOutputs] = None
    after_outputs: Optional[ClipOutputs] = None
    mutated: bool = False


@dataclass
class CheckContext:
    """The entry's resolved ranges and the chain-level inputs a check may read."""

    ranges: Dict[str, Any]
    pivot: np.ndarray
    tier1_draw: Any
    parents: np.ndarray
    camera: Any
    tier1_ranges: Any
    skeleton: Any


def _finite(points: np.ndarray) -> np.ndarray:
    return np.isfinite(points).all(axis=-1)


def part_points(outputs: ClipOutputs, part: str, space: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    One part's points and which are valid.

    Returns `(points (T, N, D), valid (T, N) bool)`; valid is the part's mask (`hand_valid`,
    `face_valid`, `body_ok`) and finite. `space` is "world" (D = 3) or "image" (the arrays'
    x, y, z); image space gives `(None, None)` when the clip had no camera.
    """
    if part not in PARTS:
        raise ValueError(f"part must be one of {PARTS}, got {part!r}")
    if space not in ("world", "image"):
        raise ValueError(f"space must be world or image, got {space!r}")
    world = space == "world"
    if part in ("left_hand", "right_hand"):
        side = 0 if part == "left_hand" else 1
        source = outputs.hands_world if world else outputs.hands_image
        if source is None:
            return None, None
        points = source[:, side]
        mask = outputs.hand_valid[:, side]
    elif part == "face":
        points = outputs.face_world if world else outputs.face_image
        if points is None:
            return None, None
        mask = outputs.face_valid
    else:
        source = outputs.pose_world if world else outputs.pose_image
        if source is None:
            return None, None
        points = source[:, _ARMS]
        mask = outputs.body_ok
    valid = np.asarray(mask, dtype=bool)[:, None] & _finite(points)
    return points, valid
