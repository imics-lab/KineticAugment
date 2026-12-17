"""Skeleton trees and bone-direction encoding (numpy; torch only inside the torch decoder).

A pose is stored as a root position plus one unit direction per bone (parent -> child). Decoding
with fixed per-bone lengths keeps every bone length constant by construction.
"""

from typing import List, Sequence, Tuple

import numpy as np

_BODY_PARENT_MAP = {
    23: -1,
    24: 23,
    11: 23,
    12: 11,
    13: 11,
    15: 13,
    17: 15,
    19: 15,
    21: 15,
    14: 12,
    16: 14,
    18: 16,
    20: 16,
    22: 16,
    0: 11,
    25: 23,
    27: 25,
    29: 27,
    31: 27,
    26: 24,
    28: 26,
    30: 28,
    32: 28,
}
for _i in range(1, 11):
    _BODY_PARENT_MAP[_i] = 0

BODY_PARENTS: Tuple[int, ...] = tuple(_BODY_PARENT_MAP[i] for i in range(33))

# MediaPipe hand: wrist 0; thumb 1-4; index 5-8; middle 9-12; ring 13-16; pinky 17-20.
HAND_PARENTS: Tuple[int, ...] = (
    (-1, 0, 1, 2, 3) + (0, 5, 6, 7) + (0, 9, 10, 11) + (0, 13, 14, 15) + (0, 17, 18, 19)
)

_DEFAULT_DIR = np.array([0.0, 1.0, 0.0])  # "downward" in MediaPipe world (y points down)


def _topological_order(parents: Sequence[int]) -> List[int]:
    """Node indices ordered so every parent precedes its children (roots first)."""
    children = {i: [] for i in range(len(parents))}
    roots = []
    for i, p in enumerate(parents):
        if p < 0:
            roots.append(i)
        else:
            children[p].append(i)
    order = []
    stack = list(reversed(roots))
    while stack:
        n = stack.pop()
        order.append(n)
        stack.extend(reversed(children[n]))
    return order


def _root_index(parents: Sequence[int]) -> int:
    return list(parents).index(-1)


def bone_lengths(points: np.ndarray, parents: Sequence[int]) -> np.ndarray:
    """Median parent->child length over time per child, shape (N,); NaN for the root or unseen."""
    points = np.asarray(points, dtype=float)
    n = len(parents)
    out = np.full(n, np.nan)
    for c, p in enumerate(parents):
        if p < 0:
            continue
        d = np.linalg.norm(points[:, c] - points[:, p], axis=-1)
        d = d[~np.isnan(d)]
        if d.size:
            out[c] = np.median(d)
    return out


def to_directions(
    points: np.ndarray, parents: Sequence[int]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (root (T,3), dirs (T,N,3), valid (T,N)); unit parent->child, root row zeros."""
    points = np.asarray(points, dtype=float)
    t, n, _ = points.shape
    dirs = np.zeros((t, n, 3))
    valid = np.zeros((t, n), dtype=bool)
    for c, p in enumerate(parents):
        if p < 0:
            continue
        vec = points[:, c] - points[:, p]
        norm = np.linalg.norm(vec, axis=-1)
        ok = np.isfinite(norm) & (norm > 1e-12)
        valid[:, c] = ok
        dirs[ok, c] = vec[ok] / norm[ok, None]
    return points[:, _root_index(parents)].copy(), dirs, valid


def from_directions(
    root: np.ndarray, dirs: np.ndarray, lengths: np.ndarray, parents: Sequence[int]
) -> np.ndarray:
    """Forward kinematics: normalise dirs, scale by lengths, accumulate from the root."""
    dirs = np.asarray(dirs, dtype=float)
    norm = np.linalg.norm(dirs, axis=-1, keepdims=True)
    unit = dirs / np.maximum(norm, 1e-12)
    out = np.zeros(dirs.shape)
    for c in _topological_order(parents):
        p = parents[c]
        if p < 0:
            out[:, c] = root
        else:
            out[:, c] = out[:, p] + unit[:, c] * lengths[c]
    return out


def from_directions_torch(root, dirs, lengths, parents):
    """Differentiable from_directions; batched over leading dims, nodes on axis -2."""
    import torch

    unit = torch.nn.functional.normalize(dirs, dim=-1, eps=1e-12)
    lengths = torch.as_tensor(lengths, dtype=unit.dtype, device=unit.device)
    cols = [None] * len(parents)
    for c in _topological_order(parents):
        p = parents[c]
        cols[c] = root if p < 0 else cols[p] + unit[..., c, :] * lengths[c]
    return torch.stack(cols, dim=-2)


def fill_invalid(dirs: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Forward-fill invalid directions in time; leading gaps use the next valid, else downward."""
    dirs = np.array(dirs, dtype=float)
    valid = np.asarray(valid, dtype=bool)
    t, n, _ = dirs.shape
    for c in range(n):
        v = valid[:, c]
        if v.all():
            continue
        if not v.any():
            dirs[:, c] = _DEFAULT_DIR
            continue
        last = dirs[np.argmax(v), c]  # first valid seeds leading frames
        for i in range(t):
            if v[i]:
                last = dirs[i, c]
            else:
                dirs[i, c] = last
    return dirs
