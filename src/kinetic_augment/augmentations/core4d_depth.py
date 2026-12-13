"""Pure helpers for the CORE4D 3D object experiments (numpy and OpenCV only).

GT depth renders, the metric inverse-depth model, depth-alignment gain, centre / size errors and
the hand-to-object relative pose used by the R4 rigidity test. The lifting maths itself is
``object3d.py``; the loader is ``core4d.py``.
"""

from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from kinetic_augment.augmentations import object3d as o3

NEAR = 0.05  # metres: triangles with a vertex nearer than this are not drawn


def zbuffer_pinhole(verts_cam, faces, K, shape: Tuple[int, int], image_scale: float = 0.25):
    """(H, W) float32 camera z of the nearest surface per pixel (1e9 where empty), painter's order.

    ``verts_cam`` (V, 3) metres in the camera frame (OpenCV axes), ``K`` the full-resolution
    intrinsics, ``image_scale`` the output size over the full size (480 / 1920 = 0.25).
    """
    h, w = shape
    v = np.asarray(verts_cam, float)
    img = np.full((h, w), 1e9, np.float32)
    z = v[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = (K[0, 0] * v[:, 0] / z + K[0, 2]) * image_scale
        r = (K[1, 1] * v[:, 1] / z + K[1, 2]) * image_scale
    px = np.rint(np.stack([u, r], 1))
    good = np.isfinite(px).all(1) & (z > NEAR)
    px = np.where(good[:, None], px, 0).astype(np.int32)
    faces = np.asarray(faces)
    keep = good[faces].all(1)
    f = faces[keep]
    order = np.argsort(-z[f].mean(1))
    for tri in f[order]:
        cv2.fillConvexPoly(img, px[tri], (float(z[tri].mean()),))
    return img


def fit_metric_inverse(inv, z, iters: int = 30) -> Tuple[float, float]:
    """Robust fit of ``z = 1 / (a * inv + b)``: Huber line through ``1/z ~ a * inv + b``."""
    z = np.asarray(z, float)
    return o3.fit_affine(np.asarray(inv, float), 1.0 / z, iters)


def predict_metric(inv, a: float, b: float) -> np.ndarray:
    """``1 / (a * inv + b)`` where the denominator is positive, NaN elsewhere."""
    den = a * np.asarray(inv, float) + b
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 1e-6, 1.0 / den, np.nan)


def alignment_scores(z, pred) -> Dict[str, float]:
    """Residual of a depth prediction, relative to the 5-95 percentile span of z, and the same
    for a constant (median) depth: ``rel``, ``const_rel``, ``gain`` (1 - rel / const_rel), ``abs_mm``
    and ``span_mm``. Pixels with a NaN prediction count as wrong by the whole span."""
    z = np.asarray(z, float)
    span = max(float(np.percentile(z, 95) - np.percentile(z, 5)), 1e-9)
    resid = np.abs(z - pred)
    resid = np.where(np.isfinite(resid), resid, span)
    rel = float(np.median(resid)) / span
    const_rel = float(np.median(np.abs(z - np.median(z)))) / span
    return {
        "rel": rel,
        "const_rel": const_rel,
        "gain": 1.0 - rel / max(const_rel, 1e-9),
        "abs_mm": float(np.median(resid)) * 1000.0,
        "span_mm": span * 1000.0,
    }


def centre_errors(pred, gt, pred_root=None, gt_root=None) -> Tuple[np.ndarray, np.ndarray]:
    """Per-frame distance (mm) between predicted and GT centres, absolute and root-relative
    (each root subtracted from its own centre). NaN where either centre or a root is not finite."""
    pred, gt = np.asarray(pred, float), np.asarray(gt, float)
    absolute = np.linalg.norm(pred - gt, axis=-1) * 1000.0
    if pred_root is None or gt_root is None:
        return absolute, np.full_like(absolute, np.nan)
    rel = (pred - np.asarray(pred_root, float)) - (gt - np.asarray(gt_root, float))
    return absolute, np.linalg.norm(rel, axis=-1) * 1000.0


def error_components(pred, gt, pred_root=None, gt_root=None):
    """Per-frame lateral (x, y camera-frame norm, mm) and signed z (pred - gt, mm, positive =
    farther from the camera) error, absolute and root-relative. Returns a dict with keys
    ``lateral_abs``, ``z_abs``, ``lateral_rel``, ``z_rel`` (the ``_rel`` arrays are NaN without
    roots). Same inputs and NaN rules as ``centre_errors``."""
    pred, gt = np.asarray(pred, float), np.asarray(gt, float)

    def split(d):
        return np.linalg.norm(d[..., :2], axis=-1) * 1000.0, d[..., 2] * 1000.0

    out = {}
    out["lateral_abs"], out["z_abs"] = split(pred - gt)
    if pred_root is None or gt_root is None:
        out["lateral_rel"], out["z_rel"] = np.full_like(out["z_abs"], np.nan), np.full_like(
            out["z_abs"], np.nan
        )
    else:
        out["lateral_rel"], out["z_rel"] = split(
            (pred - np.asarray(pred_root, float)) - (gt - np.asarray(gt_root, float))
        )
    return out


def size_error(half, extents) -> np.ndarray:
    """Per-frame mean relative error of the sorted box dimensions (2 * half) against the sorted GT
    extents. ``half`` is (n, 3) (NaN rows allowed), ``extents`` (3,)."""
    dims = np.sort(2.0 * np.asarray(half, float), axis=-1)
    gt = np.sort(np.asarray(extents, float))
    return (np.abs(dims - gt) / gt).mean(-1)


def relative_pose(obj_centre, obj_rot, wrist_pos, wrist_rot) -> Tuple[np.ndarray, np.ndarray]:
    """Object pose in the wrist frame per frame: translation R^T (c - p) and rotation R^T R_obj.
    Inputs are (n, 3), (n, 3, 3), (n, 3), (n, 3, 3); frames with a non-finite input give NaN."""
    n = len(obj_centre)
    tr = np.full((n, 3), np.nan)
    ro = np.full((n, 3, 3), np.nan)
    for i in range(n):
        if all(np.isfinite(x[i]).all() for x in (obj_centre, obj_rot, wrist_pos, wrist_rot)):
            tr[i] = o3.to_wrist_frame(obj_centre[i], wrist_rot[i], wrist_pos[i])
            ro[i] = wrist_rot[i].T @ obj_rot[i]
    return tr, ro


def drift(tr, ro, select: Optional[np.ndarray] = None, min_frames: int = 5):
    """``object3d.rigidity`` of a relative pose over the selected finite frames, plus ``n``;
    None when fewer than ``min_frames`` frames remain."""
    tr, ro = np.asarray(tr, float), np.asarray(ro, float)
    ok = np.isfinite(tr).all(1) & np.isfinite(ro).all((1, 2))
    if select is not None:
        ok &= np.asarray(select, bool)
    if ok.sum() < min_frames:
        return None
    out = o3.rigidity(tr[ok], ro[ok])
    out["n"] = int(ok.sum())
    return out


def verdict_3d(rel_centre_median, size_median, works_mm=150.0, fails_mm=300.0, works_size=0.30):
    """works: root-relative centre error <= 150 mm and size error <= 30%; fails: centre error
    > 300 mm; otherwise needs owner review. NaN inputs give needs owner review."""
    if rel_centre_median is None or not np.isfinite(rel_centre_median):
        return "needs owner review"
    if rel_centre_median > fails_mm:
        return "fails"
    if rel_centre_median <= works_mm and size_median is not None and size_median <= works_size:
        return "works"
    return "needs owner review"
