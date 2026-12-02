"""Pure maths for lifting an object mask into the body's 3D frame (numpy / scipy only).

World frame: MediaPipe world, metres, y down, camera along +z (nearer to the camera = smaller z).
Camera: weak perspective, ``uv_norm = scale * frame_scale * world[..., :2] + offset``. Image
coordinates here use the pixel-index convention of ``body_silhouettes.py`` (``uv * (W, H)``).

Rotations are (3, 3) matrices whose columns are the object's principal axes in world coordinates;
``Box.axes`` holds the same axes as rows.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import itertools

import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation


def backproject(uv, z, scale, frame_scale, offset) -> np.ndarray:
    """World (x, y, z) of normalised image points at known world depth z (weak camera)."""
    uv = np.asarray(uv, float)
    xy = (uv - np.asarray(offset, float)) / (np.asarray(scale, float) * frame_scale)
    return np.concatenate([xy, np.asarray(z, float)[..., None]], axis=-1)


def project(points, scale, frame_scale, offset) -> np.ndarray:
    """Normalised image coordinates of world points (z ignored)."""
    p = np.asarray(points, float)
    return np.asarray(scale, float) * frame_scale * p[..., :2] + np.asarray(offset, float)


def fit_affine(x, y, iters: int = 30) -> Tuple[float, float]:
    """Robust (Huber, IRLS) fit y ~ a x + b. Returns (a, b)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    design = np.stack([x, np.ones_like(x)], 1)
    w = np.ones_like(x)
    coef = np.zeros(2)
    for _ in range(iters):
        sw = np.sqrt(w)
        coef = np.linalg.lstsq(design * sw[:, None], y * sw, rcond=None)[0]
        r = y - design @ coef
        scale = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-9
        delta = 1.345 * scale
        w = np.where(np.abs(r) <= delta, 1.0, delta / np.maximum(np.abs(r), 1e-12))
    return float(coef[0]), float(coef[1])


def alignment_residual(x, z, a: float, b: float) -> Tuple[float, float]:
    """(median |resid| / robust span of z, median |resid| in z units) of the fit z ~ a x + b."""
    z = np.asarray(z, float)
    resid = np.abs(z - (a * np.asarray(x, float) + b))
    span = np.percentile(z, 95) - np.percentile(z, 5)
    med = float(np.median(resid))
    return med / max(float(span), 1e-9), med


@dataclass
class Box:
    center: np.ndarray  # (3,)
    axes: np.ndarray  # (3, 3) rows = principal axes, right-handed
    half: np.ndarray  # (3,) half extents along the axes

    @property
    def rot(self) -> np.ndarray:
        return self.axes.T


@dataclass
class Cylinder:
    center: np.ndarray  # (3,)
    axis: np.ndarray  # (3,) unit
    radius: float
    half_length: float


def _principal_axes(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mean = points.mean(0)
    _, _, vt = np.linalg.svd(points - mean, full_matrices=False)
    axes = vt.copy()
    if np.linalg.det(axes) < 0:
        axes[2] = -axes[2]
    return mean, axes


def pca_box(points, trim: float = 0.02) -> Box:
    """PCA-oriented box; extents are the [trim, 1 - trim] percentiles along each axis."""
    pts = np.asarray(points, float)
    mean, axes = _principal_axes(pts)
    local = (pts - mean) @ axes.T
    lo = np.percentile(local, 100 * trim, axis=0)
    hi = np.percentile(local, 100 * (1 - trim), axis=0)
    return Box(mean + ((lo + hi) / 2) @ axes, axes, (hi - lo) / 2)


def fit_cylinder(points, trim: float = 0.02) -> Cylinder:
    """Cylinder with axis = first principal component and radius = median radial distance."""
    pts = np.asarray(points, float)
    mean, axes = _principal_axes(pts)
    axis = axes[0]
    t = (pts - mean) @ axis
    lo, hi = np.percentile(t, [100 * trim, 100 * (1 - trim)])
    centre = mean + axis * (lo + hi) / 2
    radial = np.linalg.norm((pts - centre) - np.outer((pts - centre) @ axis, axis), axis=1)
    return Cylinder(centre, axis, float(np.median(radial)), float((hi - lo) / 2))


def box_corners(box: Box) -> np.ndarray:
    """(8, 3) corners, ordered so bit i of the index selects the sign along axis i."""
    signs = np.array(list(itertools.product([-1, 1], repeat=3)), float)
    return box.center + (signs * box.half) @ box.axes


BOX_EDGES = [(a, b) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count("1") == 1]


def cylinder_outline(cyl: Cylinder, n: int = 24) -> np.ndarray:
    """(2n, 3) points on the two end-cap circles (enough for a hull / wireframe)."""
    helper = np.array([1.0, 0, 0]) if abs(cyl.axis[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(cyl.axis, helper)
    u /= np.linalg.norm(u)
    v = np.cross(cyl.axis, u)
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = cyl.radius * (np.outer(np.cos(th), u) + np.outer(np.sin(th), v))
    return np.concatenate([cyl.center + cyl.axis * s * cyl.half_length + ring for s in (-1.0, 1.0)])


_SIGNED_PERMS = [
    m
    for perm in itertools.permutations(range(3))
    for signs in itertools.product([-1, 1], repeat=3)
    for m in [np.diag(signs).astype(float)[:, list(perm)]]
    if np.linalg.det(m) > 0
]


def align_axes(rots: Sequence[np.ndarray]) -> np.ndarray:
    """Relabel each rotation's axes (signed permutation, 24 proper choices) to follow the previous
    frame, so PCA sign flips and axis swaps do not look like rotation. NaN frames pass through."""
    out = np.array(rots, float)
    prev: Optional[np.ndarray] = None
    for i in range(len(out)):
        if not np.isfinite(out[i]).all():
            continue
        if prev is not None:
            best = max(_SIGNED_PERMS, key=lambda p: np.trace(prev.T @ out[i] @ p))
            out[i] = out[i] @ best
        prev = out[i]
    return out


def moving_average(x: np.ndarray, window: int = 5) -> np.ndarray:
    """NaN-aware centred moving average along axis 0; NaN input frames stay NaN."""
    x = np.asarray(x, float)
    out = np.full_like(x, np.nan)
    h = window // 2
    for i in range(len(x)):
        if not np.isfinite(x[i]).all():
            continue
        seg = x[max(0, i - h) : i + h + 1]
        seg = seg[np.isfinite(seg.reshape(len(seg), -1)).all(1)]
        out[i] = seg.mean(0)
    return out


def _orthonormalise(m: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(m)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, 2] = -u[:, 2]
        r = u @ vt
    return r


def smooth_track(centers, rots, window: int = 5, extra=None):
    """Smooth a track: centres (and optional per-frame extras) by moving average, axes sign-aligned
    first and averaged then re-orthonormalised. Returns (centers, rots) or (centers, rots, extra).
    """
    c = moving_average(np.asarray(centers, float), window)
    aligned = align_axes(rots)
    avg = moving_average(aligned, window)
    r = np.array([_orthonormalise(m) if np.isfinite(m).all() else m for m in avg])
    if extra is None:
        return c, r
    return c, r, moving_average(np.asarray(extra, float), window)


def to_wrist_frame(points, wrist_rot, wrist_pos) -> np.ndarray:
    """World points expressed in the wrist frame: R^T (p - t)."""
    return (np.asarray(points, float) - wrist_pos) @ wrist_rot


def from_wrist_frame(local, wrist_rot, wrist_pos) -> np.ndarray:
    """Inverse of ``to_wrist_frame``."""
    return np.asarray(local, float) @ wrist_rot.T + wrist_pos


def rigidity(trans, rots) -> Dict[str, float]:
    """Spread of a relative pose over frames: total translation std (mm) and rms rotation deviation
    from the chordal-mean rotation (deg)."""
    trans = np.asarray(trans, float)
    rots = np.asarray(rots, float)
    t_std = float(np.sqrt(trans.var(0).sum()) * 1000.0)
    mean_r = _orthonormalise(rots.sum(0))
    ang = np.array([np.linalg.norm(Rotation.from_matrix(mean_r.T @ r).as_rotvec()) for r in rots])
    return {"trans_std_mm": t_std, "rot_std_deg": float(np.degrees(np.sqrt((ang**2).mean())))}


def jitter_mm(x) -> float:
    """Mean norm of the second difference of a position track, in mm (NaN triples skipped)."""
    x = np.asarray(x, float)
    if len(x) < 3:
        return float("nan")
    d2 = np.linalg.norm(x[2:] - 2 * x[1:-1] + x[:-2], axis=1)
    d2 = d2[np.isfinite(d2)]
    return float(d2.mean() * 1000.0) if len(d2) else float("nan")


def rot_jitter_deg(rots) -> float:
    """Mean angle between successive rotations, in degrees (NaN pairs skipped)."""
    rots = np.asarray(rots, float)
    out = []
    for a, b in zip(rots[:-1], rots[1:]):
        if np.isfinite(a).all() and np.isfinite(b).all():
            out.append(np.linalg.norm(Rotation.from_matrix(a.T @ b).as_rotvec()))
    return float(np.degrees(np.mean(out))) if out else float("nan")


def hull_mask(uv, shape: Tuple[int, int]) -> np.ndarray:
    """Bool image (H, W) of the convex hull of normalised image points (pixel-index convention)."""
    h, w = shape
    px = np.asarray(uv, float) * np.array([w, h])
    out = np.zeros((h, w), bool)
    px = px[np.isfinite(px).all(1)]
    if len(px) < 3:
        return out
    try:
        hull = ConvexHull(px)
    except QhullError:
        return out
    x0, y0 = np.maximum(np.floor(px.min(0)).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(px.max(0)).astype(int), [w - 1, h - 1])
    if x1 < x0 or y1 < y0:
        return out
    gy, gx = np.mgrid[y0 : y1 + 1, x0 : x1 + 1]
    pts = np.stack([gx.ravel(), gy.ravel()], 1).astype(float)
    inside = (pts @ hull.equations[:, :2].T + hull.equations[:, 2] <= 0.5).all(1)
    out[y0 : y1 + 1, x0 : x1 + 1] = inside.reshape(gy.shape)
    return out


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def hull_iou(uv, mask: np.ndarray) -> float:
    """IoU of the convex hull of projected points with a bool mask."""
    return mask_iou(hull_mask(uv, mask.shape), mask)


def subsample_cloud(points, n: int = 500, seed: int = 0) -> Tuple[np.ndarray, int]:
    """(n, 3) float32 cloud of at most n points, NaN padded, and the number of real points."""
    pts = np.asarray(points, np.float32)
    out = np.full((n, 3), np.nan, np.float32)
    if len(pts) > n:
        idx = np.random.default_rng(seed).choice(len(pts), n, replace=False)
        pts = pts[np.sort(idx)]
    out[: len(pts)] = pts
    return out, len(pts)
