"""
SMPL-X joint-space noise on generated frames, with the week-4 body and finger augmentations.

A generated clip has body and hands but no face, so the week-4 `ClipData` is built from the
per-frame SMPL-X fits (`FrameFitter.fit_clip`) with an empty face: NaN face points, `face_valid`
false and zero blendshapes. Only the profile's `body.*` and `fingers.*` entries run; scene,
timing and face entries are switched off, so the frame count, the clock and the camera frame stay
as generated. Each of those week-4 entries draws its offsets once per clip (arm drift off), so the
noise is smooth over time by construction.

Two ways back to landmarks (`mode`):

- ``"delta"``: each frame keeps its generated landmarks and gains only the change the noise made,
  `generated + (noisy SMPL-X - clean SMPL-X)`, for pose rows 11-16 and both hands. The fit error
  (and the generated hand's own shape) stays.
- ``"replace"``: pose rows 11-16 and the hands become the noisy SMPL-X landmarks. Every hand is
  then a possible MANO hand. Hands are moved so their wrist sits where the generated hand's
  wrist was, because MediaPipe hand world landmarks are not in the pose's frame.

Frames without a body fit, and hands without a hand fit, are returned unchanged.
"""

from __future__ import annotations

import copy
import dataclasses
from typing import List, Optional, Sequence

import numpy as np

from kinetic_augment.augmentations.chain import AugmentationChain
from kinetic_augment.augmentations.clip import ClipData, SceneTransform
from kinetic_augment.augmentations.outputs import POSE_ARMS, build_outputs
from kinetic_augment.augmentations.profile import Profile
from kinetic_augment.evaluation.datasets.face_features import MEDIAPIPE_BLENDSHAPE_NAMES
from kinetic_augment.generation.fitting import FrameFit, FrameFitter
from kinetic_augment.generation.frames import Frame

JOINT_REGIONS = ("body", "fingers")
MODES = ("delta", "replace")


def clip_from_fits(
    fits: Sequence[FrameFit], fitter: FrameFitter, fps: float, clip_id: str = "generated"
) -> ClipData:
    """A body-and-hands `ClipData` from per-frame fits, with an empty face."""
    T = len(fits)
    rotations = np.full((T, 55, 3), np.nan)
    transl = np.full((T, 3), np.nan)
    body_ok = np.zeros(T, dtype=bool)
    hand_valid = np.zeros((T, 2), dtype=bool)
    for t, fit in enumerate(fits):
        if fit.body_ok and fit.body_fit is not None:
            rotations[t] = fit.rotations
            transl[t] = np.asarray(fit.body_fit.transl, dtype=np.float64)
            body_ok[t] = True
            hand_valid[t] = np.asarray(fit.hand_ok, dtype=bool)
    names = tuple(MEDIAPIPE_BLENDSHAPE_NAMES)
    return ClipData(
        clip_id=str(clip_id),
        rotations=rotations,
        transl=transl,
        betas=np.array(fitter.betas, dtype=np.float64),
        rest_joints=np.array(fitter.body_skeleton.rest_joints, dtype=np.float64),
        face_local=np.full((T, 478, 3), np.nan),
        face_valid=np.zeros(T, dtype=bool),
        blendshapes=np.zeros((T, len(names))),
        blendshape_names=names,
        body_ok=body_ok,
        hand_valid=hand_valid,
        times_s=np.arange(T, dtype=np.float64) / float(fps),
        fps=float(fps),
        camera=None,
        scene=SceneTransform(),
    )


def joint_profile(profile: Profile, seed: Optional[int] = None) -> Profile:
    """A copy of `profile` with only its enabled `body.*` and `fingers.*` entries left on."""
    entries = [
        dataclasses.replace(e, enabled=e.enabled and e.region in JOINT_REGIONS)
        for e in profile.entries
    ]
    return dataclasses.replace(
        profile, seed=profile.seed if seed is None else int(seed), entries=entries
    )


def smplx_noise(
    frames: List[Frame],
    profile: Profile,
    fitter: FrameFitter,
    seed: Optional[int] = None,
    mode: str = "delta",
    fps: float = 30.0,
    fits: Optional[Sequence[FrameFit]] = None,
    clip_id: str = "generated",
) -> List[Frame]:
    """
    `frames` with the profile's body and finger joint noise added in SMPL-X (module docstring).

    `seed` replaces the profile's seed, so each seed is a different draw. Pass `fits` to reuse a
    `fitter.fit_clip(frames)` already run. Returns new `Frame`s; the input is not changed.

    Raises:
        ValueError: unknown `mode`, or `fits` of a different length than `frames`.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    fits = fitter.fit_clip(frames) if fits is None else list(fits)
    if len(fits) != len(frames):
        raise ValueError(f"{len(fits)} fits for {len(frames)} frames")
    clip = clip_from_fits(fits, fitter, fps, clip_id)
    chain = AugmentationChain(joint_profile(profile, seed), fitter.skeleton)
    noisy = chain.run(clip).outputs
    clean = build_outputs(clip, fitter.skeleton) if mode == "delta" else None

    out: List[Frame] = []
    for t, frame in enumerate(frames):
        new = copy.deepcopy(frame)
        if clip.body_ok[t]:
            arms = noisy.pose_world[t, POSE_ARMS]
            if mode == "delta":
                arms = frame.body[POSE_ARMS] + arms - clean.pose_world[t, POSE_ARMS]
            new.body[POSE_ARMS] = np.where(np.isfinite(arms), arms, frame.body[POSE_ARMS])
            for s in range(2):
                if not clip.hand_valid[t, s]:
                    continue
                hand = noisy.hands_world[t, s]
                if mode == "delta":
                    hand = frame.hands[s] + hand - clean.hands_world[t, s]
                else:
                    hand = hand - hand[0] + frame.hands[s][0]
                if np.isfinite(hand).all():
                    new.hands[s] = hand
        out.append(new)
    return out
