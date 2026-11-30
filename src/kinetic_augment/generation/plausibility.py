"""Differentiable plausibility energy for guided sampling (fixer C), calibrated on real clips.

All terms are in landmark space: body landmark speed and acceleration above a per-landmark cap,
elbow bend outside a band, and finger bend (angle between consecutive hand bone directions) above
a per-landmark cap. Each term is a squared hinge on the excess normalised by its limit. Bone
lengths need no term: the generator's representation fixes them.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml

from kinetic_augment.generation.frames import Frame
from kinetic_augment.generation.skeleton_tree import HAND_PARENTS

# Elbow bend: (shoulder, elbow, wrist) MediaPipe pose indices, left then right.
ELBOW_TRIPLES: Tuple[Tuple[int, int, int], ...] = ((11, 13, 15), (12, 14, 16))
# Finger bend at hand landmark j: angle between bone parent(j)->j and bone j->child(j).
FINGER_BEND_TRIPLES: Tuple[Tuple[int, int, int], ...] = tuple(
    (HAND_PARENTS[j], j, c)
    for j in range(21)
    for c in range(21)
    if HAND_PARENTS[j] >= 0 and HAND_PARENTS[c] == j
)
_EPS = 1e-9


@dataclass
class PlausibilityLimits:
    speed_mps: np.ndarray  # (33,) body landmark speed cap (m/s); NaN: no term
    accel_mps2: np.ndarray  # (33,) body landmark acceleration cap (m/s^2); NaN: no term
    elbow_bend: np.ndarray  # (2,) (lo, hi) radians, shared by both elbows
    finger_bend_hi: np.ndarray  # (21,) radians at each hand landmark; NaN where undefined
    meta: Optional[dict] = None

    def __post_init__(self) -> None:
        self.speed_mps = np.asarray(self.speed_mps, dtype=np.float64).reshape(33)
        self.accel_mps2 = np.asarray(self.accel_mps2, dtype=np.float64).reshape(33)
        self.elbow_bend = np.asarray(self.elbow_bend, dtype=np.float64).reshape(2)
        self.finger_bend_hi = np.asarray(self.finger_bend_hi, dtype=np.float64).reshape(21)
        self.meta = dict(self.meta or {})

    def save(self, path) -> None:
        def lst(a):
            return [None if not np.isfinite(v) else float(v) for v in a]

        data = {
            "speed_mps": lst(self.speed_mps),
            "accel_mps2": lst(self.accel_mps2),
            "elbow_bend": lst(self.elbow_bend),
            "finger_bend_hi": lst(self.finger_bend_hi),
            "meta": self.meta,
        }
        Path(path).write_text(yaml.safe_dump(data, sort_keys=True))

    @classmethod
    def load(cls, path) -> "PlausibilityLimits":
        data = yaml.safe_load(Path(path).read_text())

        def arr(key):
            return np.array([np.nan if v is None else float(v) for v in data[key]])

        return cls(
            speed_mps=arr("speed_mps"),
            accel_mps2=arr("accel_mps2"),
            elbow_bend=arr("elbow_bend"),
            finger_bend_hi=arr("finger_bend_hi"),
            meta=data.get("meta") or {},
        )


# ------------------------------------------------------------------ numpy measurements


def _angles_np(pts: np.ndarray, triples: Sequence[Tuple[int, int, int]]) -> np.ndarray:
    """(..., len(triples)) angle between bone a->b and bone b->c; NaN where degenerate."""
    a, b, c = (np.array([t[i] for t in triples]) for i in range(3))
    u = pts[..., b, :] - pts[..., a, :]
    v = pts[..., c, :] - pts[..., b, :]
    nu, nv = np.linalg.norm(u, axis=-1), np.linalg.norm(v, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.sum(u * v, axis=-1) / (nu * nv)
    out = np.arccos(np.clip(cos, -1.0, 1.0))
    return np.where((nu > _EPS) & (nv > _EPS), out, np.nan)


def _body_array(frames: List[Frame]) -> np.ndarray:
    """(T, 33, 3) body landmarks with invalid ones set to NaN."""
    body = np.stack([f.body for f in frames]).astype(np.float64)
    valid = np.stack([f.body_valid for f in frames])
    return np.where(valid[..., None], body, np.nan)


def _pct(samples: List[np.ndarray], q: float) -> float:
    x = np.concatenate([s.ravel() for s in samples]) if samples else np.zeros(0)
    x = x[np.isfinite(x)]
    return float(np.percentile(x, q)) if x.size else float("nan")


def calibrate_plausibility(
    clips: List[List[Frame]], fps: List[float], percentile: float = 99.5
) -> PlausibilityLimits:
    """Caps at ``percentile`` of real clips; the elbow band spans [100 - p, p] percentiles."""
    speeds, accels, elbows, fingers = [], [], [], []
    for frames, f in zip(clips, fps):
        dt = 1.0 / f
        body = _body_array(frames)
        vel = np.diff(body, axis=0) / dt
        speeds.append(np.linalg.norm(vel, axis=-1))  # (T-1, 33)
        accels.append(np.linalg.norm(np.diff(vel, axis=0) / dt, axis=-1))  # (T-2, 33)
        elbows.append(_angles_np(body, ELBOW_TRIPLES))
        for fr in frames:
            for s in range(2):
                if fr.hand_valid[s]:
                    fingers.append(_angles_np(fr.hands[s][None], FINGER_BEND_TRIPLES))
    speed = np.array([_pct([s[:, j] for s in speeds], percentile) for j in range(33)])
    accel = np.array([_pct([a[:, j] for a in accels], percentile) for j in range(33)])
    elbow = np.array([_pct(elbows, 100.0 - percentile), _pct(elbows, percentile)])
    finger = np.full(21, np.nan)
    for k, (_, j, _) in enumerate(FINGER_BEND_TRIPLES):
        finger[j] = _pct([x[:, k] for x in fingers], percentile)
    meta = {"percentile": float(percentile), "n_clips": len(clips)}
    return PlausibilityLimits(speed, accel, elbow, finger, meta=meta)


# ------------------------------------------------------------------ torch energy


def _angles_torch(pts: torch.Tensor, triples: Sequence[Tuple[int, int, int]]) -> torch.Tensor:
    a, b, c = ([t[i] for t in triples] for i in range(3))
    u = pts[..., b, :] - pts[..., a, :]
    v = pts[..., c, :] - pts[..., b, :]
    nu = u.norm(dim=-1).clamp_min(1e-6)
    nv = v.norm(dim=-1).clamp_min(1e-6)
    cos = ((u * v).sum(-1) / (nu * nv)).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    return torch.acos(cos)


def _hinge(value: torch.Tensor, limit: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Squared relative excess of value over limit, zero where ``mask`` is False."""
    ex = torch.relu(value / limit - 1.0)
    return torch.where(mask, ex * ex, torch.zeros_like(ex))


def _norm_safe(x: torch.Tensor) -> torch.Tensor:
    """Vector norm over the last axis with a finite gradient at zero."""
    return torch.sqrt((x * x).sum(-1) + 1e-12)


def energy(
    body: torch.Tensor,
    hands: torch.Tensor,
    hist_body: torch.Tensor,
    dt: float,
    lim: PlausibilityLimits,
    hand_weight: Optional[torch.Tensor] = None,
    body_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Plausibility energy (...,) of a chunk: body (...,H,33,3), hands (...,H,2,21,3).

    ``hist_body`` (...,2,33,3) holds the last two accepted frames (NaN where invalid); speed and
    acceleration run over history + chunk, and a landmark missing from the history is checked
    only within the chunk. ``hand_weight`` (...,2) scales each hand's finger term (presence);
    default 1. ``body_mask`` (...,33) bool drops landmarks from the speed and acceleration terms
    (e.g. legs invalid in the seed); default all kept. Limits that are NaN switch their term off.
    Elbow excess below the band is normalised by the band's upper limit (the lower one can be 0).
    Zero when everything is within limits.
    """
    dev, dty = body.device, body.dtype

    def ok_np(a):
        return np.isfinite(a) & (np.nan_to_num(a) > 0)

    def t(a):
        # unusable limits become 1: their terms are masked, and a finite divisor keeps the
        # masked branch (and so the gradient through torch.where) finite
        return torch.as_tensor(np.where(ok_np(a), a, 1.0), dtype=dty, device=dev)

    def ok(a):
        return torch.as_tensor(ok_np(a), device=dev)

    hist_valid = torch.isfinite(hist_body).all(-1)  # (...,2,33)
    seq = torch.cat([torch.nan_to_num(hist_body.to(dty)), body], dim=-3)  # (...,H+2,33,3)
    valid = torch.cat([hist_valid, torch.ones_like(body[..., 0], dtype=torch.bool)], dim=-2)
    if body_mask is not None:
        valid = valid & body_mask.to(dev).bool().unsqueeze(-2)

    vel = (seq[..., 1:, :, :] - seq[..., :-1, :, :]) / dt
    v_ok = valid[..., 1:, :] & valid[..., :-1, :]
    e_speed = _hinge(_norm_safe(vel), t(lim.speed_mps), v_ok & ok(lim.speed_mps))
    acc = (vel[..., 1:, :, :] - vel[..., :-1, :, :]) / dt
    a_ok = v_ok[..., 1:, :] & v_ok[..., :-1, :]
    e_accel = _hinge(_norm_safe(acc), t(lim.accel_mps2), a_ok & ok(lim.accel_mps2))
    total = e_speed.sum((-1, -2)) + e_accel.sum((-1, -2))

    lo, hi = (float(x) for x in lim.elbow_bend)
    if np.isfinite(hi) and hi > 0:
        ang = _angles_torch(body, ELBOW_TRIPLES)  # (...,H,2)
        scale = hi
        ex_hi = torch.relu(ang - hi) / scale
        ex_lo = torch.relu(lo - ang) / scale if np.isfinite(lo) else torch.zeros_like(ang)
        total = total + (ex_hi * ex_hi + ex_lo * ex_lo).sum((-1, -2))

    js = [j for _, j, _ in FINGER_BEND_TRIPLES]
    f_lim = lim.finger_bend_hi[js]
    fb = _angles_torch(hands, FINGER_BEND_TRIPLES)  # (...,H,2,n)
    mask = ok(f_lim).expand_as(fb)
    e_f = _hinge(fb, t(f_lim), mask).sum(-1)  # (...,H,2)
    if hand_weight is not None:
        e_f = e_f * hand_weight.to(dty).unsqueeze(-2)
    return total + e_f.sum((-1, -2))
