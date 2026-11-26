"""Rotation helpers shared by the check modules (axis-angle, relative rotation angle)."""

import numpy as np


def _rodrigues(vectors: np.ndarray) -> np.ndarray:
    """(..., 3) axis-angle vectors to (..., 3, 3) rotation matrices."""
    v = np.asarray(vectors, dtype=np.float64)
    theta = np.linalg.norm(v, axis=-1)[..., None, None]
    small = theta < 1e-8
    safe = np.where(small, 1.0, theta)
    sin_term = np.where(small, 1.0, np.sin(safe) / safe)
    cos_term = np.where(small, 0.5, (1.0 - np.cos(safe)) / safe**2)
    k = np.zeros(v.shape[:-1] + (3, 3))
    k[..., 0, 1], k[..., 0, 2] = -v[..., 2], v[..., 1]
    k[..., 1, 0], k[..., 1, 2] = v[..., 2], -v[..., 0]
    k[..., 2, 0], k[..., 2, 1] = -v[..., 1], v[..., 0]
    return np.eye(3) + sin_term * k + cos_term * (k @ k)


def _relative_angle_deg(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """Angle (degrees) of `R_before^T R_after` for (..., 3) axis-angle arrays."""
    rel = np.swapaxes(_rodrigues(before), -1, -2) @ _rodrigues(after)
    vee = 0.5 * np.stack(
        [
            rel[..., 2, 1] - rel[..., 1, 2],
            rel[..., 0, 2] - rel[..., 2, 0],
            rel[..., 1, 0] - rel[..., 0, 1],
        ],
        axis=-1,
    )
    cos = 0.5 * (np.trace(rel, axis1=-2, axis2=-1) - 1.0)
    return np.degrees(np.arctan2(np.linalg.norm(vee, axis=-1), cos))


def left_delta_rotvec(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """
    (..., 3) rotation vector (radians) of `R_after R_before^T` for (..., 3) axis-angle arrays.

    This is the turn applied in the parent frame, `R_after = delta R_before`. Valid for turns
    below 180 degrees.
    """
    delta = _rodrigues(after) @ np.swapaxes(_rodrigues(before), -1, -2)
    vee = 0.5 * np.stack(
        [
            delta[..., 2, 1] - delta[..., 1, 2],
            delta[..., 0, 2] - delta[..., 2, 0],
            delta[..., 1, 0] - delta[..., 0, 1],
        ],
        axis=-1,
    )
    sin = np.linalg.norm(vee, axis=-1, keepdims=True)
    cos = 0.5 * (np.trace(delta, axis1=-2, axis2=-1) - 1.0)[..., None]
    angle = np.arctan2(sin, cos)
    scale = np.where(sin < 1e-12, 1.0, angle / np.where(sin < 1e-12, 1.0, sin))
    return vee * scale
