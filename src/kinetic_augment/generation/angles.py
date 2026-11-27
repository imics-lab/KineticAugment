"""Swing/twist decomposition of joint rotations about each joint's bone axis."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = 0
BODY_JOINTS: Tuple[int, ...] = (16, 17, 18, 19)  # shoulders, elbows
WRISTS: Dict[str, int] = {"left": 20, "right": 21}
HAND_JOINTS: Dict[str, Tuple[int, ...]] = {
    "left": tuple(range(25, 40)),
    "right": tuple(range(40, 55)),
}
CHECKED_JOINTS: Tuple[int, ...] = BODY_JOINTS + (20, 21) + tuple(range(25, 55))  # angle limits
SPEED_JOINTS: Tuple[int, ...] = (ROOT,) + CHECKED_JOINTS  # speed / accel limits

_ZERO_SWING_EPS = 1e-9

# Wrists point at the middle-finger base rather than their first child (index finger base).
_WRIST_CHILD = {20: 28, 21: 43}


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def bone_axes(rest_joints: np.ndarray, parents: np.ndarray) -> np.ndarray:
    """Unit bone axis of every joint, in its local frame, shape (J, 3).

    The axis of joint j points at its first child; wrists use the middle-finger base. A joint
    without a child (a finger tip) reuses the direction of its own parent bone.
    """
    rest = np.asarray(rest_joints, dtype=float)
    parents = np.asarray(parents)
    axes = np.zeros((len(parents), 3))
    for j in range(len(parents)):
        children = np.nonzero(parents == j)[0]
        if j in _WRIST_CHILD and _WRIST_CHILD[j] < len(parents):
            axes[j] = rest[_WRIST_CHILD[j]] - rest[j]
        elif len(children) > 0:
            axes[j] = rest[children[0]] - rest[j]
        else:
            axes[j] = rest[j] - rest[parents[j]]
    return _unit(axes)


def _basis(axis: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    axis = _unit(np.asarray(axis, dtype=float))
    e = np.zeros(3)
    e[int(np.argmin(np.abs(axis)))] = 1.0
    u = _unit(np.cross(axis, e))
    v = np.cross(axis, u)
    return u, v


def swing_twist(rotvecs: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """(N, 3) rotvecs -> (N, 3) of [twist, swing_u, swing_v] about ``axis``."""
    rotvecs = np.asarray(rotvecs, dtype=float).reshape(-1, 3)
    axis = _unit(np.asarray(axis, dtype=float))
    u, v = _basis(axis)
    quat = Rotation.from_rotvec(rotvecs).as_quat()  # (x, y, z, w)
    quat = np.where(quat[:, 3:4] < 0, -quat, quat)  # w >= 0 keeps twist in [-pi, pi]
    w = quat[:, 3]
    s = quat[:, :3] @ axis
    twist = 2.0 * np.arctan2(s, w)
    twist_inv = Rotation.from_rotvec(-twist[:, None] * axis[None, :])
    swing_rv = (Rotation.from_quat(quat) * twist_inv).as_rotvec()
    return np.stack([twist, swing_rv @ u, swing_rv @ v], axis=1)


def compose(params: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """Inverse of :func:`swing_twist`: (N, 3) [twist, swing_u, swing_v] -> (N, 3) rotvecs."""
    params = np.asarray(params, dtype=float).reshape(-1, 3)
    axis = _unit(np.asarray(axis, dtype=float))
    u, v = _basis(axis)
    twist = Rotation.from_rotvec(params[:, 0:1] * axis[None, :])
    swing = Rotation.from_rotvec(params[:, 1:2] * u[None, :] + params[:, 2:3] * v[None, :])
    return (swing * twist).as_rotvec()


def bend(rotvec: np.ndarray, axis: np.ndarray):
    """Swing magnitude about ``axis``: a float for a (3,) rotvec, an (N,) array for (N, 3)."""
    rotvec = np.asarray(rotvec, dtype=float)
    sw = swing_twist(rotvec.reshape(-1, 3), axis)
    out = np.hypot(sw[:, 1], sw[:, 2])
    return float(out[0]) if rotvec.ndim == 1 else out


def with_bend(rotvec: np.ndarray, axis: np.ndarray, target: float) -> np.ndarray:
    """Rotvec with its swing vector rescaled to magnitude ``target`` (twist and direction kept).

    A zero swing has no direction; it is taken along the first swing basis vector.
    """
    twist, su, sv = swing_twist(np.asarray(rotvec, dtype=float)[None], axis)[0]
    n = float(np.hypot(su, sv))
    su, sv = (su / n, sv / n) if n > _ZERO_SWING_EPS else (1.0, 0.0)
    return compose(np.array([[twist, su * target, sv * target]]), axis)[0]


def relative_angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Geodesic angle in radians between two rotvec arrays, (N, 3) x (N, 3) -> (N,)."""
    ra = Rotation.from_rotvec(np.asarray(a, dtype=float).reshape(-1, 3))
    rb = Rotation.from_rotvec(np.asarray(b, dtype=float).reshape(-1, 3))
    return (ra.inv() * rb).magnitude()
