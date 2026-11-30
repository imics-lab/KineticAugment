"""Per-frame pose container and the signer split for the generate-check-fix loop."""

from __future__ import annotations

import copy
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np

from kinetic_augment.body_model.hand_observations import HandClip

# MediaPipe indices the body fit places: shoulders, elbows, wrists.
BODY_FITTED_MP = (11, 12, 13, 14, 15, 16)


@dataclass
class Frame:
    """One frame: MediaPipe pose world (hip-centred) and hand world landmarks, in metres."""

    body: np.ndarray  # (33, 3)
    body_valid: np.ndarray  # (33,) bool
    hands: np.ndarray  # (2, 21, 3), order SIDES = ("left", "right")
    hand_valid: np.ndarray  # (2,) bool


def frames_from_hand_clip(clip: HandClip, visibility: float = 0.5) -> List[Frame]:
    """Split a HandClip into Frames; landmarks below `visibility` or non-finite are invalid."""
    body_valid = np.isfinite(clip.pose_world).all(-1) & (clip.pose_visibility >= visibility)
    hand_valid = np.asarray(clip.present, dtype=bool) & np.isfinite(clip.world).all((-1, -2))
    return [
        Frame(
            body=np.array(clip.pose_world[t], dtype=np.float64),
            body_valid=body_valid[t].copy(),
            hands=np.array(clip.world[t], dtype=np.float64),
            hand_valid=hand_valid[t].copy(),
        )
        for t in range(len(clip.pose_world))
    ]


def hand_clip_with_frames(clip: HandClip, frames: List[Frame]) -> HandClip:
    """Copy of `clip` with pose_world, world and present replaced from `frames`.

    ``image``, ``pose_image`` and ``pose_visibility`` are copied from the
    source clip and not updated, so the output is not a classifier-ready clip in image coordinates.
    """
    out = copy.deepcopy(clip)
    out.pose_world = np.stack([f.body for f in frames]).astype(clip.pose_world.dtype)
    out.world = np.stack([f.hands for f in frames]).astype(clip.world.dtype)
    out.present = np.stack([f.hand_valid for f in frames]).astype(bool)
    return out


def split_by_signer(
    clip_ids: List[str], csv_path: Path, held_out_frac: float = 0.2, seed: int = 0
) -> Tuple[List[str], List[str], List[str]]:
    """Split clips into (calib_ids, held_ids, held_signers) with disjoint signers.

    Reads clip_id and signer_id from `csv_path`. Clips missing from the CSV go to the
    calibration side. ceil(frac * n_signers) signers are drawn from the sorted signer list.
    """
    signer_of = {}
    with open(csv_path, newline="") as fh:
        for row in csv.DictReader(fh):
            signer_of[row["clip_id"]] = row["signer_id"]
    signers = sorted({signer_of[c] for c in clip_ids if c in signer_of})
    n_held = min(len(signers), math.ceil(held_out_frac * len(signers)))
    rng = np.random.default_rng(seed)
    picked = rng.choice(len(signers), size=n_held, replace=False) if n_held else []
    held_signers = sorted(signers[i] for i in picked)
    held_set = set(held_signers)
    calib = [c for c in clip_ids if signer_of.get(c) not in held_set]
    held = [c for c in clip_ids if signer_of.get(c) in held_set]
    return calib, held, held_signers
