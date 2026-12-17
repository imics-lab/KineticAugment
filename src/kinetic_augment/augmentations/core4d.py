"""
CORE4D loader and ground-truth helpers (model-free).

CORE4D-Real (Liu et al., CVPR 2025, CC BY 4.0) gives two people moving one large object, filmed by
four calibrated cameras, with ground-truth (GT) SMPL-X fits, a 6D object pose and masks. This module
reads that layout and provides the geometry and metric helpers the CORE4D experiments share. It
needs numpy and scipy only; nothing here loads SMPL-X (pass the skinning weights in).

Layout under ``root`` (see docs/superpowers/plans/2026-12-06-core4d-ground-truth-validation.md):
camera_parameters/<date>/camera<c>_{intrinsic.json,extrinsic.txt}, human_object_motions/<date>/<seq>/,
human_object_segmentations/<date>/<seq>/camera<c>_mask.npz, object_models/<category>/<name>_m.obj.
"""

import json
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree

from kinetic_augment.body_model.alignment import similarity_transform

NUM_JOINTS = 55
LEFT_HAND_JOINTS = [20] + list(range(25, 40))
RIGHT_HAND_JOINTS = [21] + list(range(40, 55))
MID_HIP = (1, 2)
JOINT_GROUPS = {
    "arms": [16, 17, 18, 19, 20, 21],
    "legs": [1, 2, 4, 5, 7, 8, 10, 11],
    "spine": [0, 3, 6, 9],
    "head": [12, 15],
}
MASK_STRIDE = 3  # mask k belongs to motion frame 3k
# View left out of every score: the tracked person is the wrong one in 198 of 199 frames
# (body/metrics.json views_excluded; body_fit.excluded_views derives it from the flags).
EXCLUDED_VIEWS = ("20231030_044_c2_p1",)


# --------------------------------------------------------------------------------------------
# Cameras and projection
# --------------------------------------------------------------------------------------------
def load_cameras(root, date: str) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    """Return {camera: (K 3x3, world_to_cam 4x4)} for cameras 1..4 of a recording date."""
    cam_dir = Path(root) / "camera_parameters" / date
    out = {}
    for c in range(1, 5):
        intr = json.loads((cam_dir / f"camera{c}_intrinsic.json").read_text())
        K = np.array(intr["intrinsic_matrix"], dtype=np.float64).reshape(3, 3).T
        cam_to_world = np.loadtxt(cam_dir / f"camera{c}_extrinsic.txt").reshape(4, 4)
        out[c] = (K, np.linalg.inv(cam_to_world))
    return out


def to_camera(points_world: np.ndarray, world_to_cam: np.ndarray) -> np.ndarray:
    """Transform (..., 3) world points into the camera frame."""
    p = np.asarray(points_world, dtype=np.float64)
    return p @ world_to_cam[:3, :3].T + world_to_cam[:3, 3]


def project(points_world: np.ndarray, K: np.ndarray, world_to_cam: np.ndarray):
    """Pinhole projection of (..., 3) world points. Returns (uv (..., 2) pixels, z (...) metres)."""
    cam = to_camera(points_world, world_to_cam)
    z = cam[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = np.stack(
            [K[0, 0] * cam[..., 0] / z + K[0, 2], K[1, 1] * cam[..., 1] / z + K[1, 2]], axis=-1
        )
    return uv, z


# --------------------------------------------------------------------------------------------
# Sequences and meshes
# --------------------------------------------------------------------------------------------
def load_obj(path) -> Tuple[np.ndarray, np.ndarray]:
    """Read a Wavefront OBJ: vertices (V, 3) and triangle faces (F, 3) (polygons are fanned)."""
    verts: List[List[float]] = []
    faces: List[List[int]] = []
    for line in Path(path).read_text().splitlines():
        if line.startswith("v "):
            verts.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            idx = [int(tok.split("/")[0]) for tok in line.split()[1:]]
            idx = [i - 1 if i > 0 else len(verts) + i for i in idx]
            for k in range(1, len(idx) - 1):
                faces.append([idx[0], idx[k], idx[k + 1]])
    return np.array(verts, dtype=np.float64), np.array(faces, dtype=np.int64)


def object_mesh_path(root, obj_name: str) -> Path:
    low = obj_name.lower()
    return Path(root) / "object_models" / low.rstrip("0123456789") / f"{low}_m.obj"


def load_sequence(root, seq_id: str) -> dict:
    """
    Load one sequence ``"<date>/<seq>"``.

    Returns a dict: ``persons`` (two dicts with joints (T,127,3), vertices (T,10475,3), betas,
    global_orient, transl, body_pose, left_hand_pose, right_hand_pose), ``obj_poses`` (T,4,4)
    model to world, ``obj_name``, ``obj_vertices`` (V,3), ``obj_faces`` (F,3), ``alignment`` (T,6)
    int table (column c-1 is the working hypothesis for camera c's color.mp4 frame), ``action``
    (str or None), ``date``, ``seq``.
    """
    root = Path(root)
    date, seq = seq_id.split("/")
    mot = root / "human_object_motions" / date / seq
    persons = []
    for k in (1, 2):
        persons.append(np.load(mot / f"person{k}_poses.npz", allow_pickle=True)["arr_0"].item())
    meta = json.loads((mot / "object_metadata.json").read_text())
    verts, faces = load_obj(object_mesh_path(root, meta["obj_name"]))
    labels_path = root / "action_labels.json"
    action = None
    if labels_path.exists():
        labels = json.loads(labels_path.read_text())
        action = labels.get(seq_id)
        if action is None:
            action = labels.get(f"{date}_{seq}")
    return {
        "date": date,
        "seq": seq,
        "persons": persons,
        "obj_poses": np.load(mot / "smooth_objposes.npy"),
        "obj_name": meta["obj_name"],
        "obj_vertices": verts,
        "obj_faces": faces,
        "alignment": np.loadtxt(
            mot / "aligned_frame_ids.txt", delimiter=",", dtype=np.int64
        ).reshape(-1, 6),
        "action": action,
    }


def load_masks(root, seq_id: str, camera: int) -> np.ndarray:
    """(M, 1080, 1920) uint8 labels: 0 background, 1 person 1, 2 person 2, 3 object."""
    date, seq = seq_id.split("/")
    path = Path(root) / "human_object_segmentations" / date / seq / f"camera{camera}_mask.npz"
    return np.load(path)["arr_0"]


# --------------------------------------------------------------------------------------------
# Hands, object surface, contact
# --------------------------------------------------------------------------------------------
def hand_vertex_ids(lbs_weights: np.ndarray) -> Dict[str, np.ndarray]:
    """SMPL-X vertices whose largest skinning weight is the wrist or a finger joint of that hand."""
    owner = np.argmax(np.asarray(lbs_weights), axis=1)
    return {
        "left": np.flatnonzero(np.isin(owner, LEFT_HAND_JOINTS)),
        "right": np.flatnonzero(np.isin(owner, RIGHT_HAND_JOINTS)),
    }


def densify_surface(vertices: np.ndarray, faces: np.ndarray, spacing: float = 0.005) -> np.ndarray:
    """
    Points on a triangle mesh surface at most ``spacing`` apart: the mesh vertices plus a barycentric
    lattice on every triangle, so large flat faces do not hide contact.
    """
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces)
    tri = v[f]  # (F, 3, 3)
    edge = np.stack(
        [
            np.linalg.norm(tri[:, 1] - tri[:, 0], axis=1),
            np.linalg.norm(tri[:, 2] - tri[:, 1], axis=1),
            np.linalg.norm(tri[:, 0] - tri[:, 2], axis=1),
        ],
        axis=1,
    ).max(axis=1)
    n_per_face = np.maximum(1, np.ceil(edge / spacing).astype(int))
    chunks = [v]
    for n in np.unique(n_per_face):
        sel = tri[n_per_face == n]
        if n == 1:
            continue
        ij = np.array([(i, j) for i in range(n + 1) for j in range(n + 1 - i)], dtype=np.float64)
        w1, w2 = ij[:, 0] / n, ij[:, 1] / n
        w0 = 1.0 - w1 - w2
        bary = np.stack([w0, w1, w2], axis=1)  # (P, 3)
        chunks.append(np.einsum("pk,fkd->fpd", bary, sel).reshape(-1, 3))
    return np.concatenate(chunks, axis=0)


def contact_distance(hand_verts: np.ndarray, obj_points) -> np.ndarray:
    """
    Minimum distance from any hand vertex to the object surface points, in the same units as the
    inputs (metres). ``hand_verts`` is (N, 3) or (T, N, 3); ``obj_points`` is (P, 3) or a prebuilt
    ``cKDTree`` (reuse it across frames). Returns a scalar, or (T,) for stacked input.
    """
    tree = obj_points if isinstance(obj_points, cKDTree) else cKDTree(np.asarray(obj_points))
    h = np.asarray(hand_verts, dtype=np.float64)
    if h.ndim == 2:
        return float(tree.query(h)[0].min())
    return np.array([tree.query(x)[0].min() for x in h])


def gt_contact(dist: np.ndarray, thr: float = 0.02) -> np.ndarray:
    """Boolean contact: the minimum distance is below ``thr`` metres. NaN is not in contact."""
    d = np.asarray(dist, dtype=np.float64)
    return np.where(np.isfinite(d), d < thr, False)


# --------------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------------
def mpjpe_root_relative(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """
    Per-joint error in mm after subtracting each skeleton's mid-hip point ((J1 + J2) / 2).
    ``pred`` and ``gt`` are (..., J, 3) metres with joints 1 and 2 present. Returns (..., J).
    """
    p = np.asarray(pred, dtype=np.float64)
    g = np.asarray(gt, dtype=np.float64)
    p = p - p[..., list(MID_HIP), :].mean(axis=-2, keepdims=True)
    g = g - g[..., list(MID_HIP), :].mean(axis=-2, keepdims=True)
    return np.linalg.norm(p - g, axis=-1) * 1000.0


def pa_mpjpe(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """
    Per-joint error in mm after a per-frame similarity (scale, rotation, translation) Procrustes of
    ``pred`` onto ``gt``. Inputs are (J, 3) or (T, J, 3) metres. Frames with a non-finite joint
    return NaN.
    """
    p = np.asarray(pred, dtype=np.float64)
    g = np.asarray(gt, dtype=np.float64)
    single = p.ndim == 2
    if single:
        p, g = p[None], g[None]
    out = np.full(p.shape[:2], np.nan)
    for t in range(p.shape[0]):
        if not (np.isfinite(p[t]).all() and np.isfinite(g[t]).all()):
            continue
        s, R, tr = similarity_transform(p[t], g[t])
        aligned = s * p[t] @ R.T + tr
        out[t] = np.linalg.norm(aligned - g[t], axis=-1) * 1000.0
    return out[0] if single else out


# --------------------------------------------------------------------------------------------
# Oracle crop
# --------------------------------------------------------------------------------------------
def _interp_nan(x: np.ndarray) -> np.ndarray:
    """Linear interpolation over NaN rows (per column); edge values are held."""
    x = np.array(x, dtype=np.float64)
    idx = np.arange(len(x))
    for j in range(x.shape[1]):
        ok = np.isfinite(x[:, j])
        if not ok.any():
            raise ValueError("no finite centres to track")
        x[:, j] = np.interp(idx, idx[ok], x[ok, j])
    return x


def _moving_average(x: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return x
    half = window // 2
    pad = np.pad(x, ((half, half), (0, 0)), mode="edge")
    kernel = np.ones(2 * half + 1) / (2 * half + 1)
    return np.stack([np.convolve(pad[:, j], kernel, mode="valid") for j in range(x.shape[1])], 1)


def crop_track(
    centres: np.ndarray,
    sizes: np.ndarray,
    frame_shape: Tuple[int, int],
    margin: float = 0.25,
    smooth: int = 9,
) -> np.ndarray:
    """
    Per-frame square crop boxes that follow a target and keep one constant size.

    Args:
        centres: (T, 2) target centre (x, y) in pixels; NaN rows are interpolated.
        sizes: (T,) the target's extent in pixels per frame (NaN ignored).
        frame_shape: (H, W) of the full frame.
        margin: fractional margin added to the 95th percentile of ``sizes``.
        smooth: moving-average window over the centres.

    Returns:
        (T, 4) int boxes (x0, y0, x1, y1), all the same side, inside the frame.
    """
    H, W = frame_shape
    s = np.asarray(sizes, dtype=np.float64)
    side = int(round(min(np.nanpercentile(s, 95) * (1.0 + margin), H, W)))
    side = max(side, 2)
    c = _moving_average(_interp_nan(np.asarray(centres, dtype=np.float64)), smooth)
    x0 = np.clip(np.round(c[:, 0] - side / 2.0), 0, W - side).astype(int)
    y0 = np.clip(np.round(c[:, 1] - side / 2.0), 0, H - side).astype(int)
    return np.stack([x0, y0, x0 + side, y0 + side], axis=1)


def crop_to_full(points_crop: np.ndarray, box, out_size: int) -> np.ndarray:
    """Map (..., 2) pixels of a crop video (square, ``out_size`` px) to full-frame pixels."""
    x0, y0, x1, _ = box
    scale = (x1 - x0) / float(out_size)
    return np.asarray(points_crop, dtype=np.float64) * scale + np.array([x0, y0], dtype=np.float64)


def full_to_crop(points_full: np.ndarray, box, out_size: int) -> np.ndarray:
    """Inverse of :func:`crop_to_full`."""
    x0, y0, x1, _ = box
    scale = out_size / float(x1 - x0)
    return (
        np.asarray(points_full, dtype=np.float64) - np.array([x0, y0], dtype=np.float64)
    ) * scale


def crop_norm_to_full_norm(xy_crop_norm: np.ndarray, box, frame_shape: Tuple[int, int]):
    """Map (..., 2) crop-normalised (0..1) coordinates to full-frame normalised coordinates."""
    H, W = frame_shape
    x0, y0, x1, y1 = box
    p = np.asarray(xy_crop_norm, dtype=np.float64)
    return np.stack([(x0 + p[..., 0] * (x1 - x0)) / W, (y0 + p[..., 1] * (y1 - y0)) / H], axis=-1)


def full_norm_to_crop_norm(xy_full_norm: np.ndarray, box, frame_shape: Tuple[int, int]):
    """Inverse of :func:`crop_norm_to_full_norm`."""
    H, W = frame_shape
    x0, y0, x1, y1 = box
    p = np.asarray(xy_full_norm, dtype=np.float64)
    return np.stack([(p[..., 0] * W - x0) / (x1 - x0), (p[..., 1] * H - y0) / (y1 - y0)], axis=-1)


def oriented_box_extents(vertices: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Model-frame box (axis-aligned in the model frame): returns (centre (3,), dimensions (3,))."""
    lo, hi = np.asarray(vertices).min(axis=0), np.asarray(vertices).max(axis=0)
    return (lo + hi) / 2.0, hi - lo


def mask_box_norm(mask: np.ndarray, label: int, min_pixels: int = 1) -> Optional[np.ndarray]:
    """Tight box (x0, y0, x1, y1) of ``mask == label``, normalised to 0..1, or None if absent."""
    m = mask == label
    if m.sum() < min_pixels:
        return None
    ys, xs = np.flatnonzero(m.any(axis=1)), np.flatnonzero(m.any(axis=0))
    H, W = mask.shape
    return np.array([xs[0] / W, ys[0] / H, (xs[-1] + 1) / W, (ys[-1] + 1) / H])


# --------------------------------------------------------------------------------------------
# Crops from GT, wrong-person check
# --------------------------------------------------------------------------------------------
# MediaPipe pose landmark -> SMPL-X joint: shoulders, elbows, wrists, hips, knees, ankles.
MP_TO_SMPLX = {
    11: 16,
    12: 17,
    13: 18,
    14: 19,
    15: 20,
    16: 21,
    23: 1,
    24: 2,
    25: 4,
    26: 5,
    27: 7,
    28: 8,
}
# The subset the wrong-person check compares: shoulders, elbows, wrists, hips.
CHECK_MP = (11, 12, 13, 14, 15, 16, 23, 24)


def joint_box_track(joints_uv: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Per-frame box of projected joints (T, J, 2): returns centres (T, 2) and sizes (T,) (the longer
    box side in pixels). Joints that are not finite are ignored; frames with none give NaN.
    """
    p = np.asarray(joints_uv, dtype=np.float64)
    finite = np.isfinite(p).all(axis=-1)
    q = np.where(finite[..., None], p, np.nan)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lo, hi = np.nanmin(q, axis=1), np.nanmax(q, axis=1)
    return (lo + hi) / 2.0, (hi - lo).max(axis=-1)


def crop_out_size(side: int, minimum: int = 512, maximum: int = 1080) -> int:
    """Output size of a square crop video: the crop's own size, raised to ``minimum``, even."""
    size = int(min(max(side, minimum), maximum))
    return size - size % 2


def wrong_person_flags(pose_px: np.ndarray, own_px: np.ndarray, other_px: np.ndarray):
    """
    Frames where the detected pose lies closer to the other person than to the target.

    Args:
        pose_px: (T, K, 2) detected landmarks in full-frame pixels (NaN where absent).
        own_px, other_px: (T, K, 2) the target's and the other person's GT projections of the same
            K joints.

    Returns:
        ``(flag (T,) bool, d_own (T,), d_other (T,))`` with the mean landmark distance in pixels;
        a frame with no finite landmark gets NaN distances and is not flagged.
    """
    p = np.asarray(pose_px, dtype=np.float64)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        d_own = np.nanmean(np.linalg.norm(p - own_px, axis=-1), axis=1)
        d_other = np.nanmean(np.linalg.norm(p - other_px, axis=-1), axis=1)
    return d_other < d_own, d_own, d_other


def map_landmarks_to_full(xyz_crop: np.ndarray, boxes: np.ndarray, frame_shape: Tuple[int, int]):
    """
    Map crop-normalised MediaPipe image landmarks (T, ..., 3) to full-frame normalised ones.

    x and y follow the per-frame box; z (MediaPipe scales it like x, in image widths) is rescaled
    from crop widths to full-frame widths. NaN stays NaN.
    """
    a = np.asarray(xyz_crop, dtype=np.float64)
    H, W = frame_shape
    out = np.array(a)
    for t in range(len(a)):
        x0, y0, x1, y1 = boxes[t]
        out[t, ..., :2] = crop_norm_to_full_norm(a[t, ..., :2], boxes[t], frame_shape)
        out[t, ..., 2] = a[t, ..., 2] * (x1 - x0) / float(W)
    return out


def rotation_aligned_mpjpe(pred: np.ndarray, gt: np.ndarray):
    """
    Per-joint error in mm after a per-frame rigid rotation about the mid-hip (no scale, no shift).

    ``pred`` and ``gt`` are (T, J, 3) metres with joints 1 and 2 present; both are made
    root-relative (mid-hip subtracted), then ``pred`` is rotated onto ``gt`` by the Kabsch
    rotation over all J joints. Returns ``(error (T, J) mm, angle (T,) degrees)``, the angle being
    the rotation applied; frames with a non-finite joint give NaN for both.
    """
    p = np.asarray(pred, dtype=np.float64)
    g = np.asarray(gt, dtype=np.float64)
    p = p - p[:, list(MID_HIP)].mean(axis=1, keepdims=True)
    g = g - g[:, list(MID_HIP)].mean(axis=1, keepdims=True)
    err = np.full(p.shape[:2], np.nan)
    ang = np.full(p.shape[0], np.nan)
    for t in range(p.shape[0]):
        if not (np.isfinite(p[t]).all() and np.isfinite(g[t]).all()):
            continue
        u, _, vt = np.linalg.svd(p[t].T @ g[t])
        d = np.sign(np.linalg.det(vt.T @ u.T)) or 1.0
        rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
        err[t] = np.linalg.norm(p[t] @ rot.T - g[t], axis=-1) * 1000.0
        ang[t] = np.degrees(np.arccos(np.clip((np.trace(rot) - 1.0) / 2.0, -1.0, 1.0)))
    return err, ang


# --------------------------------------------------------------------------------------------
# Object localisation scores against GT masks (Task 3)
# --------------------------------------------------------------------------------------------
VISIBLE_MIN_PIXELS = 500  # a GT object is "visible" above this many pixels at 1080p
IOU_WORKS, IOU_FAILS, RECALL_WORKS, RECALL_FAILS = 0.5, 0.3, 0.6, 0.3


def union_box(boxes) -> Optional[np.ndarray]:
    """Enclosing box (x0, y0, x1, y1) of the rows of ``boxes`` that are finite, or None."""
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    b = b[np.isfinite(b).all(axis=1)]
    if not len(b):
        return None
    return np.array([b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()])


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection over union of two boolean masks (0.0 when both are empty)."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    union = int((a | b).sum())
    return float((a & b).sum() / union) if union else 0.0


def mask_body_fraction(mask: np.ndarray, body: np.ndarray) -> Optional[float]:
    """Fraction of ``mask`` pixels that lie on ``body`` pixels; None for an empty mask."""
    m = np.asarray(mask, bool)
    n = int(m.sum())
    return float((m & np.asarray(body, bool)).sum() / n) if n else None


def pearson(x, y) -> Optional[float]:
    """Pearson correlation over the finite pairs, None with fewer than 3 pairs or no variance."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return None
    return float(np.corrcoef(x[ok], y[ok])[0, 1])


def spearman(x, y) -> Optional[float]:
    """Spearman rank correlation (average ranks for ties) over the finite pairs."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return None

    def rank(v):
        order = np.argsort(v, kind="mergesort")
        r = np.empty(len(v))
        r[order] = np.arange(len(v), dtype=np.float64)
        for val in np.unique(v):
            same = v == val
            r[same] = r[same].mean()
        return r

    return pearson(rank(x[ok]), rank(y[ok]))


def localisation_summary(iou, has_output, visible) -> dict:
    """
    Per-frame localisation scores of one method.

    Args:
        iou: (N,) IoU with the GT object (NaN where the method has no output or GT is invisible).
        has_output: (N,) the method produced a box or mask on that frame.
        visible: (N,) the GT object has more than ``VISIBLE_MIN_PIXELS`` pixels.

    Returns a dict: ``median_iou`` and ``frac_iou_ge_05`` over visible frames with an output,
    ``median_iou_all`` and ``frac_iou_ge_05_all`` over all visible frames (a missing output counts
    as IoU 0), ``recall`` (visible frames with an output / visible frames), ``false_output_rate``
    (invisible frames with an output / invisible frames), and the frame counts.
    """
    iou = np.asarray(iou, dtype=np.float64)
    out = np.asarray(has_output, bool)
    vis = np.asarray(visible, bool)
    located = vis & out & np.isfinite(iou)
    all_iou = np.where(located, iou, 0.0)[vis]
    n_vis, n_inv = int(vis.sum()), int((~vis).sum())
    return {
        "frames": int(len(vis)),
        "visible_frames": n_vis,
        "invisible_frames": n_inv,
        "located_frames": int(located.sum()),
        "median_iou": float(np.median(iou[located])) if located.any() else None,
        "frac_iou_ge_05": float((iou[located] >= 0.5).mean()) if located.any() else None,
        "median_iou_all": float(np.median(all_iou)) if n_vis else None,
        "frac_iou_ge_05_all": float((all_iou >= 0.5).mean()) if n_vis else None,
        "recall": float((vis & out).sum() / n_vis) if n_vis else None,
        "false_output_rate": float((~vis & out).sum() / n_inv) if n_inv else None,
        "false_output_frames": int((~vis & out).sum()),
    }


def object_verdict(median_iou: Optional[float], recall: Optional[float]) -> str:
    """``works``: median IoU >= 0.5 and recall >= 0.6; ``fails``: median IoU < 0.3 or recall < 0.3."""
    if median_iou is None or recall is None:
        return "fails" if recall is not None and recall < RECALL_FAILS else "needs owner review"
    if median_iou < IOU_FAILS or recall < RECALL_FAILS:
        return "fails"
    if median_iou >= IOU_WORKS and recall >= RECALL_WORKS:
        return "works"
    return "needs owner review"
