"""Fixers for the generate-check-fix loop.

Fixer A (:class:`ProjectClampFixer`) clamps every checked joint into its calibrated limits, caps
joint speed, and rebuilds the landmarks from the corrected rotations. Fixers B and C need a trained
generator and are stubs until Phase 2.
"""

from __future__ import annotations

import copy
from typing import List, Protocol

import numpy as np
from scipy.spatial.transform import Rotation

from kinetic_augment.body_model.assembly import global_rotations
from kinetic_augment.generation.angles import (
    BODY_JOINTS,
    HAND_JOINTS,
    ROOT,
    WRISTS,
    bend,
    compose,
    swing_twist,
    with_bend,
)
from kinetic_augment.generation.checks import (
    AXES,
    Limits,
    Violation,
    part_ok,
    is_bend_joint,
)
from kinetic_augment.generation.fitting import BODY_FITTED_MP, FrameFit, FrameFitter
from kinetic_augment.generation.frames import Frame

_NEAR_PI = 1e-3  # swing within this of pi: twist/swing components are arbitrary, skip clamping
_SIDES = ("left", "right")
_BODY_ROOTS = (ROOT,) + BODY_JOINTS
_EPS = 1e-9
_WRIST_IDS = tuple(WRISTS.values())


class Fixer(Protocol):
    def fix(
        self,
        frame: Frame,
        fit: FrameFit,
        violations: List[Violation],
        history: List[FrameFit],
        dt: float,
    ) -> Frame: ...


def _inset(lo: float, hi: float) -> float:
    """Distance a clamp stays inside its limit, so a refit's noise does not re-flag the value."""
    return min(max(2e-3, 0.01 * (hi - lo)), 0.5 * (hi - lo))


def _near_pi(su: float, sv: float) -> bool:
    return abs(float(np.hypot(su, sv)) - np.pi) < _NEAR_PI


class ProjectClampFixer:
    """Fixer A: clamp angles, cap speed, then project back through the SMPL-X model."""

    def __init__(self, fitter: FrameFitter, limits: Limits):
        self.fitter = fitter
        self.limits = limits

    def _clamp(self, rot: np.ndarray, j: int) -> np.ndarray:
        axis = self.limits.axes[j]
        ranges = self.limits.angle[j]
        if is_bend_joint(j):
            hi = ranges["bend"][1]
            su, sv = swing_twist(rot[None], axis)[0][1:]
            if bend(rot, axis) > hi and not _near_pi(su, sv):
                return with_bend(rot, axis, hi - _inset(0.0, hi))
            return rot
        vals = swing_twist(rot[None], axis)[0]
        if _near_pi(vals[1], vals[2]):
            return rot
        clamped = vals.copy()
        for k, name in enumerate(AXES):
            if name in ranges:
                lo, hi = ranges[name]
                d = _inset(lo, hi)
                if vals[k] > hi:
                    clamped[k] = hi - d
                elif vals[k] < lo:
                    clamped[k] = lo + d
        if np.array_equal(clamped, vals):
            return rot
        return compose(clamped[None], axis)[0]

    def _cap_speed(
        self, rot: np.ndarray, prev: np.ndarray, j: int, limit: float, dt: float
    ) -> np.ndarray:
        axis = self.limits.axes[j]
        if is_bend_joint(j):
            b_cur, b_prev = bend(rot, axis), bend(prev, axis)
            if abs(b_cur - b_prev) / dt <= limit:
                return rot
            step = limit * dt
            target = b_prev + step if b_cur > b_prev else b_prev - step
            return with_bend(rot, axis, max(target, 0.0))
        r_prev, r_cur = Rotation.from_rotvec(prev), Rotation.from_rotvec(rot)
        delta = (r_prev.inv() * r_cur).as_rotvec()
        angle = float(np.linalg.norm(delta))
        if angle / dt <= limit:
            return rot
        return (r_prev * Rotation.from_rotvec(delta * (limit * dt / angle))).as_rotvec()

    def fix_rotations(self, fit: FrameFit, history: List[FrameFit], dt: float) -> np.ndarray:
        """(55, 3) rotations after clamping every checked joint and capping speed."""
        new = np.array(fit.rotations, dtype=np.float64)
        prev = history[-1] if history else None
        joints = sorted(set(self.limits.angle) | set(self.limits.speed))
        parents = self.fitter.skeleton.parents
        g_old = global_rotations(fit.rotations, parents) if fit.body_ok else None
        for j in joints:
            if not part_ok(fit, j):
                continue
            if j in _WRIST_IDS:
                # Keep the observed hand orientation when the forearm was corrected: the wrist's
                # local rotation is re-expressed under the corrected forearm before it is limited.
                g_par = global_rotations(new, parents)[parents[j]]
                new[j] = Rotation.from_matrix(g_par.T @ g_old[j]).as_rotvec()
            if j in self.limits.angle:
                new[j] = self._clamp(new[j], j)
            if prev is not None and j in self.limits.speed and part_ok(prev, j):
                new[j] = self._cap_speed(new[j], prev.rotations[j], j, self.limits.speed[j], dt)
        return new

    def fix(
        self,
        frame: Frame,
        fit: FrameFit,
        violations: List[Violation],
        history: List[FrameFit],
        dt: float,
    ) -> Frame:
        """Fixed copy of ``frame``. ``violations`` is unused: every checked joint is processed."""
        out = copy.deepcopy(frame)
        if not fit.body_ok and not fit.hand_ok.any():
            return out
        new = self.fix_rotations(fit, history, dt)
        lim = self.limits
        if fit.body_ok:
            # A landmark further from the model than any real clip is replaced by its projection.
            # Every other landmark keeps its observed position and follows the rotation
            # corrections by the shift they cause. Replacing them all would displace correct
            # landmarks, because the projection of a single outlier is spread over all six.
            moved = np.abs(new[list(_BODY_ROOTS)] - fit.rotations[list(_BODY_ROOTS)]).max() > _EPS
            res = np.nan_to_num(fit.body_residual, nan=0.0)
            off = res > lim.residual_body_m
            if moved or off.any():
                idx = np.array(BODY_FITTED_MP)
                proj = self.fitter.body_from_rotations(fit, new)[idx]
                target = proj.copy()
                if moved:
                    # translation-only shift: rotations of the landmarks are not propagated
                    shift = proj - self.fitter.body_from_rotations(fit, fit.rotations)[idx]
                    target = np.where(off[:, None], proj, out.body[idx] + shift)
                take = (off | moved) & np.isfinite(target).all(axis=-1)
                out.body[idx[take]] = target[take]
        g_old = None
        if fit.body_ok:
            g_old = global_rotations(fit.rotations, self.fitter.skeleton.parents)
        eye = np.eye(3)
        for i, side in enumerate(_SIDES):
            if not fit.hand_ok[i]:
                continue
            joints = list(HAND_JOINTS[side])
            d = eye
            if g_old is not None:
                w = WRISTS[side]
                g_new = global_rotations(new, self.fitter.skeleton.parents)
                d = g_new[w] @ g_old[w].T
            changed = np.abs(new[joints] - fit.rotations[joints]).max() > _EPS
            changed = changed or np.abs(d - eye).max() > _EPS
            off = fit.hand_rms_mm[i] > lim.residual_hand_mm
            if not (changed or off):
                continue
            pts = self.fitter.hand_from_pose(fit, side, new[joints].reshape(-1))
            if not off:
                # Same rule as the body: the observed landmark follows the rotation correction by
                # the shift it causes. Replacing the whole hand would add the fit residual to
                # every landmark.
                old = self.fitter.hand_from_pose(fit, side, fit.rotations[joints].reshape(-1))
                pts = out.hands[i] + (pts - old)
                pivot = out.hands[i][0]
            else:
                pivot = pts[0]
            out.hands[i] = (pts - pivot) @ d.T + pivot
        return out


class ResampleFixer:
    """Fixer B: resample from the generator. Needs a trained generator (Phase 2)."""

    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs

    def fix(self, *args, **kwargs) -> Frame:
        raise NotImplementedError("fixer B needs a trained generator (Phase 2)")


class GuidedFixer:
    """Fixer C: guided sampling. Needs differentiable checks inside the sampler (Phase 2)."""

    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs

    def fix(self, *args, **kwargs) -> Frame:
        raise NotImplementedError(
            "fixer C needs differentiable checks inside the sampler (Phase 2)"
        )
