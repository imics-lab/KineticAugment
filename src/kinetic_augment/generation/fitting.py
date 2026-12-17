"""Per-frame SMPL-X fit of body and hands, with the rotations the generation loop checks."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from kinetic_augment.body_model.assembly import attach_hands, body_rotations
from kinetic_augment.body_model.converter import BodyFit, fit_body, reconstruct_body
from kinetic_augment.body_model.hand_converter import fit_hands, reconstruct_hand
from kinetic_augment.body_model.hand_model import HandModel
from kinetic_augment.body_model.hand_observations import SIDES
from kinetic_augment.body_model.shape import fit_shape
from kinetic_augment.body_model.skeleton import SMPLXSkeleton
from kinetic_augment.generation.frames import BODY_FITTED_MP, Frame  # noqa: F401

_HAND_MODELS: Dict[tuple, Dict[str, HandModel]] = {}


def _hand_models(model_dir: str) -> Dict[str, HandModel]:
    """SMPL-X hand models, loaded once per process and model directory."""
    if model_dir not in _HAND_MODELS:
        _HAND_MODELS[model_dir] = {s: HandModel("smplx", s, model_dir=model_dir) for s in SIDES}
    return _HAND_MODELS[model_dir]


@dataclass
class FrameFit:
    body_ok: bool
    body_fit: Optional[BodyFit]
    rotations: np.ndarray  # (55, 3) local axis-angle; zeros where not fitted
    hand_ok: np.ndarray  # (2,) bool, order SIDES
    hand_fits: dict  # side -> HandFit
    body_recon: np.ndarray  # (33, 3), NaN outside BODY_FITTED_MP
    hand_recon: np.ndarray  # (2, 21, 3)
    body_residual: np.ndarray  # (6,) metres at BODY_FITTED_MP; NaN if unplaced
    hand_rms_mm: np.ndarray  # (2,); NaN if not ok
    frame: Optional[Frame] = None  # the observed frame this fit came from


def _hand_valid_mask(frames: List[Frame], side_idx: int) -> np.ndarray:
    """(T, 21) validity of one hand: flagged present and finite."""
    hands = np.stack([f.hands[side_idx] for f in frames])
    flag = np.array([bool(f.hand_valid[side_idx]) for f in frames])
    return flag[:, None] & np.isfinite(hands).all(-1)


class FrameFitter:
    def __init__(self, skeleton: SMPLXSkeleton, hand_models: dict, betas: np.ndarray):
        self.skeleton = skeleton
        self.hand_models = hand_models
        self.betas = np.asarray(betas, dtype=np.float64)
        self.body_skeleton = skeleton.shaped(self.betas)

    @classmethod
    def for_frames(
        cls,
        frames: List[Frame],
        model_dir: str = "models",
        skeleton: Optional[SMPLXSkeleton] = None,
    ) -> "FrameFitter":
        """Fitter with this clip's body shape; pass ``skeleton`` to reuse a loaded SMPL-X model."""
        skeleton = skeleton if skeleton is not None else SMPLXSkeleton(model_dir)
        landmarks = np.stack([f.body for f in frames])
        validity = np.stack([f.body_valid for f in frames])
        betas = fit_shape(landmarks, validity, skeleton)
        return cls(skeleton, _hand_models(model_dir), betas)

    def _hand_tracks(self, frames: List[Frame]):
        fits = {}
        for i, side in enumerate(SIDES):
            observed = np.nan_to_num(np.stack([f.hands[i] for f in frames]))
            valid = _hand_valid_mask(frames, i)
            fits[side] = fit_hands(observed, valid, self.hand_models[side])
        return fits

    def _assemble(self, frame: Frame, hand_fits: dict) -> FrameFit:
        hand_recon = np.full((2, 21, 3), np.nan)
        hand_ok = np.zeros(2, dtype=bool)
        rms = np.full(2, np.nan)
        for i, side in enumerate(SIDES):
            fit = hand_fits[side]
            if bool(frame.hand_valid[i]) and fit.status == "ok":
                hand_ok[i] = True
                hand_recon[i] = reconstruct_hand(fit, self.hand_models[side])
                rms[i] = fit.rms_mm

        body_fit: Optional[BodyFit] = None
        rotations = np.zeros((55, 3))
        body_recon = np.full((33, 3), np.nan)
        try:
            body_fit = fit_body(frame.body, frame.body_valid, self.body_skeleton)
        except ValueError:
            pass
        if body_fit is not None:
            rotations = body_rotations(body_fit)
            body_recon = reconstruct_body(body_fit, self.body_skeleton)
            recon = {s: hand_recon[i] for i, s in enumerate(SIDES)}
            rotations, _ = attach_hands(
                rotations, self.skeleton.parents, hand_fits, recon, self.hand_models
            )

        idx = list(BODY_FITTED_MP)
        usable = frame.body_valid[idx] & np.isfinite(frame.body[idx]).all(-1)
        residual = np.linalg.norm(frame.body[idx] - body_recon[idx], axis=-1)
        residual = np.where(usable, residual, np.nan)
        return FrameFit(
            body_ok=body_fit is not None,
            body_fit=body_fit,
            rotations=rotations,
            hand_ok=hand_ok,
            hand_fits=hand_fits,
            body_recon=body_recon,
            hand_recon=hand_recon,
            body_residual=residual,
            hand_rms_mm=rms,
            frame=frame,
        )

    def fit(self, frame: Frame) -> FrameFit:
        tracks = self._hand_tracks([frame])
        return self._assemble(frame, {s: tracks[s][0] for s in SIDES})

    def fit_clip(self, frames: List[Frame]) -> List[FrameFit]:
        if not frames:
            return []
        tracks = self._hand_tracks(frames)
        return [self._assemble(f, {s: tracks[s][t] for s in SIDES}) for t, f in enumerate(frames)]

    def fit_window(self, frames: List[Frame], window: int = 8) -> FrameFit:
        """Fit of the last frame, with the hand tracks fitted over the last ``window`` frames.

        Equal to ``fit_clip(frames[-window:])[-1]`` without fitting the earlier bodies.
        """
        frames = frames[-window:]
        tracks = self._hand_tracks(frames)
        return self._assemble(frames[-1], {s: tracks[s][-1] for s in SIDES})

    def body_from_rotations(self, fit: FrameFit, rotations: np.ndarray) -> np.ndarray:
        """(33, 3) reconstruction (NaN outside BODY_FITTED_MP) of the body at `rotations`."""
        if fit.body_fit is None:
            raise ValueError("frame has no body fit")
        rotations = np.asarray(rotations, dtype=np.float64)
        new = dataclasses.replace(
            fit.body_fit,
            global_orient=rotations[0].copy(),
            body_pose=rotations[1:22].reshape(63).copy(),
        )
        return reconstruct_body(new, self.body_skeleton)

    def hand_from_pose(self, fit: FrameFit, side: str, hand_pose: np.ndarray) -> np.ndarray:
        """(21, 3) landmarks of `side`'s hand with its finger pose replaced."""
        new = dataclasses.replace(
            fit.hand_fits[side], hand_pose=np.asarray(hand_pose, dtype=np.float64).reshape(-1)
        )
        return reconstruct_hand(new, self.hand_models[side])
