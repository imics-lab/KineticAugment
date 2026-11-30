"""Fixers for the generate-check-fix loop.

Fixer A (:class:`ProjectClampFixer`) clamps every checked joint into its calibrated limits, caps
joint speed, and rebuilds the landmarks from the corrected rotations. A+
(:class:`SmoothProjectClampFixer`) also caps angular acceleration and restores the seed arm bone
lengths. B (:class:`ResampleFixer`) draws new proposals from the generator; C
(:class:`GuidedFixer`) re-samples with a plausibility-energy gradient in the sampler. B and C fall
back to another fixer (normally A+) when nothing they draw passes.
"""

from __future__ import annotations

import copy
from typing import Callable, List, Optional, Protocol, Tuple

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
    SeedContext,
    Violation,
    check_frame,
    is_bend_joint,
    part_ok,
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
        *,
        frames: Optional[List[Frame]] = None,
        t: Optional[int] = None,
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
        joints = sorted(self._joints())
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
            new[j] = self._smooth(new[j], j, history, dt)
        return new

    def _joints(self) -> set:
        """Joints :meth:`fix_rotations` processes."""
        return set(self.limits.angle) | set(self.limits.speed)

    def _smooth(self, rot: np.ndarray, j: int, history: List[FrameFit], dt: float) -> np.ndarray:
        """Per-joint hook after clamping and the speed cap; fixer A leaves the rotation as is."""
        return rot

    def fix(
        self,
        frame: Frame,
        fit: FrameFit,
        violations: List[Violation],
        history: List[FrameFit],
        dt: float,
        *,
        frames: Optional[List[Frame]] = None,
        t: Optional[int] = None,
    ) -> Frame:
        """Fixed copy of ``frame``. ``violations``, ``frames`` and ``t`` are unused: every checked
        joint is processed."""
        out = copy.deepcopy(frame)
        if not fit.body_ok and not fit.hand_ok.any():
            return out
        return self._rebuild(out, fit, self.fix_rotations(fit, history, dt))

    def _rebuild(self, out: Frame, fit: FrameFit, new: np.ndarray) -> Frame:
        """Move ``out``'s landmarks (in place) to follow the rotation change ``fit`` -> ``new``."""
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


_ACCEL_MARGIN = 0.99  # accel cap lands this fraction of the limit, so refit noise does not re-flag
# (shoulder, elbow, wrist) and the indices of their two bones in checks.ARM_BONES, left then right.
_ARM_CHAINS = (((11, 13, 15), (0, 1)), ((12, 14, 16), (2, 3)))
# Pose hand points carried with each wrist (pinky, index, thumb).
_WRIST_HAND_POINTS = {15: (17, 19, 21), 16: (18, 20, 22)}


class SmoothProjectClampFixer(ProjectClampFixer):
    """Fixer A+: fixer A, then an angular acceleration cap and the seed arm bone lengths.

    The acceleration cap moves each joint toward the constant-velocity prediction from the last two
    accepted frames (wrists and fingers on bend) until :func:`checks.joint_accel` is within its
    limit; the angle clamp is re-applied after it. The arm landmarks are then set so the four
    ``ARM_BONES`` have the seed lengths, keeping their directions and chaining from the shoulder.
    """

    def __init__(self, fitter: FrameFitter, limits: Limits, seed: SeedContext):
        super().__init__(fitter, limits)
        self.seed = seed

    def _joints(self) -> set:
        return super()._joints() | set(self.limits.accel)

    def _smooth(self, rot: np.ndarray, j: int, history: List[FrameFit], dt: float) -> np.ndarray:
        lim = self.limits.accel.get(j)
        if lim is None or len(history) < 2:
            return rot
        p1, p0 = history[-1], history[-2]
        if not (part_ok(p1, j) and part_ok(p0, j)):
            return rot
        step = lim * dt**2 * _ACCEL_MARGIN
        axis = self.limits.axes[j]
        if is_bend_joint(j):
            b0, b1, b2 = bend(p0.rotations[j], axis), bend(p1.rotations[j], axis), bend(rot, axis)
            pred = 2.0 * b1 - b0
            if abs(b2 - pred) <= lim * dt**2:
                return rot
            out = with_bend(rot, axis, max(pred + np.sign(b2 - pred) * step, 0.0))
        else:
            r0, r1 = Rotation.from_rotvec(p0.rotations[j]), Rotation.from_rotvec(p1.rotations[j])
            d_prev = (r0.inv() * r1).as_rotvec()  # constant-velocity step
            d = (r1.inv() * Rotation.from_rotvec(rot)).as_rotvec()
            err = float(np.linalg.norm(d - d_prev))
            if err <= lim * dt**2:
                return rot
            d_new = d_prev + (d - d_prev) * (step / err)
            out = (r1 * Rotation.from_rotvec(d_new)).as_rotvec()
        return self._clamp(out, j) if j in self.limits.angle else out

    def project_arms(self, frame: Frame) -> Frame:
        """Copy of ``frame`` with each arm bone rescaled to its seed length, shoulder fixed."""
        out = copy.deepcopy(frame)
        ref = np.asarray(self.seed.arm_lengths, dtype=np.float64)
        body, valid = out.body, out.body_valid
        for (s, e, w), (i_up, i_lo) in _ARM_CHAINS:
            shift_e = np.zeros(3)
            if valid[s] and valid[e]:
                d = body[e] - body[s]
                n = float(np.linalg.norm(d))
                if np.isfinite(ref[i_up]) and ref[i_up] > 0 and np.isfinite(n) and n > _EPS:
                    new_e = body[s] + d * (ref[i_up] / n)
                    shift_e = new_e - body[e]
            if not valid[e]:
                continue
            old_e = body[e].copy()
            body[e] = old_e + shift_e
            if not valid[w]:
                continue
            d = body[w] - old_e
            n = float(np.linalg.norm(d))
            if np.isfinite(ref[i_lo]) and ref[i_lo] > 0 and np.isfinite(n) and n > _EPS:
                new_w = body[e] + d * (ref[i_lo] / n)
            else:
                new_w = body[w] + shift_e
            shift_w = new_w - body[w]
            body[w] = new_w
            for h in _WRIST_HAND_POINTS[w]:
                if valid[h]:
                    body[h] = body[h] + shift_w
        return out

    def fix(
        self,
        frame: Frame,
        fit: FrameFit,
        violations: List[Violation],
        history: List[FrameFit],
        dt: float,
        *,
        frames: Optional[List[Frame]] = None,
        t: Optional[int] = None,
    ) -> Frame:
        out = super().fix(frame, fit, violations, history, dt, frames=frames, t=t)
        return self.project_arms(out)


def _checkable(fit: FrameFit) -> bool:
    return bool(fit.body_ok) or bool(np.asarray(fit.hand_ok).any())


def total_excess(violations: List[Violation]) -> float:
    """Sum over violations of |value - limit| / |limit| (the normalised excess of each)."""
    return float(sum(abs(v.value - v.limit) / max(abs(v.limit), 1e-6) for v in violations))


def _need_frames(frames: Optional[List[Frame]], t: Optional[int], name: str) -> None:
    if frames is None or t is None:
        raise ValueError(f"{name} needs the frame history (frames=) and the step (t=)")


class ResampleFixer:
    """Fixer B: draw up to ``n`` more proposals, keep the first that passes.

    If none passes, the candidate (the original frame included) with the smallest
    :func:`total_excess` goes to ``fallback``. ``last_tries`` is the number of proposals drawn on
    the last call and ``last_used_fallback`` whether the fallback ran.
    """

    def __init__(
        self,
        generator,
        fitter: FrameFitter,
        limits: Limits,
        fallback: Fixer,
        n: int = 4,
        seed: Optional[SeedContext] = None,
        window: int = 8,
    ):
        self.generator = generator
        self.fitter = fitter
        self.limits = limits
        self.fallback = fallback
        self.n = n
        self.seed = seed
        self.window = window
        self.last_tries = 0
        self.last_used_fallback = False

    def fix(
        self,
        frame: Frame,
        fit: FrameFit,
        violations: List[Violation],
        history: List[FrameFit],
        dt: float,
        *,
        frames: Optional[List[Frame]] = None,
        t: Optional[int] = None,
    ) -> Frame:
        _need_frames(frames, t, "ResampleFixer")
        best: Tuple[float, Frame, FrameFit, List[Violation]] = (
            total_excess(violations),
            frame,
            fit,
            violations,
        )
        self.last_tries = 0
        self.last_used_fallback = False
        for i in range(self.n):
            cand = self.generator.propose(frames, t).frame
            self.last_tries = i + 1
            cfit = self.fitter.fit_window(list(frames) + [cand], self.window)
            if not _checkable(cfit):
                continue
            viol = check_frame(cfit, history, dt, self.limits, self.seed)
            if not viol:
                return cand
            exc = total_excess(viol)
            if exc < best[0]:
                best = (exc, cand, cfit, viol)
        self.last_used_fallback = True
        _, bframe, bfit, bviol = best
        return self.fallback.fix(bframe, bfit, bviol, history, dt, frames=frames, t=t)


def _history_tensors(frames: List[Frame]):
    """Last two bodies (2, 33, 3) with invalid landmarks NaN, last body validity and presence."""
    last2 = list(frames[-2:])
    if len(last2) == 1:
        last2 = last2 * 2
    body = np.stack([np.where(f.body_valid[:, None], f.body, np.nan) for f in last2])
    return body, np.asarray(frames[-1].body_valid, bool), np.asarray(frames[-1].hand_valid, float)


class GuidedFixer:
    """Fixer C: re-sample the chunk with the plausibility energy as guidance.

    The energy uses the last two accepted frames for speed and acceleration, drops body landmarks
    invalid in the last accepted frame, and weights each hand by its presence there. If the guided
    frame still fails (or cannot be fitted), ``fallback`` fixes it (the original frame when the
    guided one is unfittable); ``last_used_fallback`` records which happened.
    """

    def __init__(
        self,
        generator,
        fitter: FrameFitter,
        limits: Limits,
        plaus,
        fallback: Fixer,
        guide_scale: float = 1.0,
        seed: Optional[SeedContext] = None,
        window: int = 8,
    ):
        self.generator = generator
        self.fitter = fitter
        self.limits = limits
        self.plaus = plaus
        self.fallback = fallback
        self.guide_scale = guide_scale
        self.seed = seed
        self.window = window
        self.last_used_fallback = False

    def energy_fn(self, frames: List[Frame], dt: float) -> Callable:
        """Normalised x0 (B, H, D) -> energy (B,), decoded against ``frames``."""
        import torch

        from kinetic_augment.generation.plausibility import energy

        hist, body_valid, presence = _history_tensors(frames)

        def fn(x0):
            body, hands = self.generator.decode_torch(x0, frames)
            b = x0.shape[0]
            hb = torch.as_tensor(hist, dtype=body.dtype, device=body.device).expand(b, 2, 33, 3)
            mask = torch.as_tensor(body_valid, device=body.device).expand(b, 33)
            w = torch.as_tensor(presence, dtype=body.dtype, device=body.device).expand(b, 2)
            return energy(body, hands, hb, dt, self.plaus, hand_weight=w, body_mask=mask)

        return fn

    def fix(
        self,
        frame: Frame,
        fit: FrameFit,
        violations: List[Violation],
        history: List[FrameFit],
        dt: float,
        *,
        frames: Optional[List[Frame]] = None,
        t: Optional[int] = None,
    ) -> Frame:
        _need_frames(frames, t, "GuidedFixer")
        fn = self.energy_fn(frames, dt)
        cand = self.generator.propose_guided(frames, t, fn, self.guide_scale).frame
        cfit = self.fitter.fit_window(list(frames) + [cand], self.window)
        self.last_used_fallback = True
        if _checkable(cfit):
            viol = check_frame(cfit, history, dt, self.limits, self.seed)
            if not viol:
                self.last_used_fallback = False
                return cand
            return self.fallback.fix(cand, cfit, viol, history, dt, frames=frames, t=t)
        return self.fallback.fix(frame, fit, violations, history, dt, frames=frames, t=t)
