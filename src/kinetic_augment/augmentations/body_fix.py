"""
Body error corrections for fitted full-body clips (ETRI experiment B1 to B3).

Three faults show in renders of a full-body SMPL-X fit made from MediaPipe landmarks: the head
sinks into the chest when the person bends, the feet float or slide, and joints jitter. Each has a
helper here, all on plain arrays so they are testable without model files:

- **B1, smoothing** (`smooth_pose`): axis-angle to quaternions with continuous signs, then a
  one-euro filter (`one_euro`) or a Savitzky-Golay filter (`savgol`) on every joint, and the same
  on the translation. NaN frames (body not fitted) split the clip into runs that are filtered
  on their own.
- **B2, head clamp** (`clamp_head`): swing-twist decomposition of the neck and head rotation, with
  the swing angle clamped to a cone (`clamp_swing`). The neck is limited relative to spine3, the
  head relative to spine3 as well (the neck and head rotations composed).
- **B3, foot pinning** (`fit_floor`, `stance_mask`, `pin_feet`): a RANSAC floor plane through the
  lowest foot joints, stance frames (foot slow and near the floor), and a translation correction
  that holds the stance foot still.

Frame convention (MediaPipe world): metres, y points down, so "up" is -y (`UP`). A plane is a unit
normal ``n`` pointing up and an offset ``d``; the height of a point is ``p @ n - d``.
Metrics: `mean_acceleration`, `foot_skate_mm`, `floor_penetration_mm`, `head_above_shoulders`.
"""

from typing import Callable, List, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation

UP = np.array([0.0, -1.0, 0.0])
NECK, HEAD, SPINE3, L_SHOULDER, R_SHOULDER = 12, 15, 9, 16, 17
FOOT_JOINTS = (7, 8, 10, 11)  # ankles and feet, left then right
FOOT_BALLS = (10, 11)

MIN_CUTOFF_HZ = 1.0
BETA = 0.3
SG_WINDOW = 9
SG_ORDER = 2
NECK_MAX_DEG = 45.0
HEAD_MAX_DEG = 50.0
STANCE_SPEED_MS = 0.1
STANCE_HEIGHT_M = 0.03


# --------------------------------------------------------------------------- runs


def _runs(valid: np.ndarray) -> List[Tuple[int, int]]:
    """(start, stop) of each run of True in a 1-D bool array."""
    v = np.concatenate([[False], np.asarray(valid, dtype=bool), [False]])
    edges = np.flatnonzero(v[1:] != v[:-1])
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def _finite_frames(x: np.ndarray) -> np.ndarray:
    return np.isfinite(x).reshape(len(x), -1).all(axis=1)


def _apply_runs(x: np.ndarray, fn: Callable[[np.ndarray], np.ndarray], valid=None) -> np.ndarray:
    out = np.array(x, dtype=np.float64, copy=True)
    valid = _finite_frames(out) if valid is None else valid
    for a, b in _runs(valid):
        out[a:b] = fn(out[a:b])
    return out


# --------------------------------------------------------------------------- quaternions


def continuous_quats(q: np.ndarray) -> np.ndarray:
    """Flip quaternion signs along axis 0 so each frame has a non-negative dot with the last."""
    q = np.array(q, dtype=np.float64, copy=True)
    for t in range(1, len(q)):
        flip = np.sum(q[t] * q[t - 1], axis=-1, keepdims=True) < 0
        q[t] = np.where(flip, -q[t], q[t])
    return q


def rotvec_to_continuous_quats(rotvec: np.ndarray) -> np.ndarray:
    """(T, ..., 3) finite axis-angle to (T, ..., 4) xyzw quaternions, continuous in time."""
    rotvec = np.asarray(rotvec, dtype=np.float64)
    q = Rotation.from_rotvec(rotvec.reshape(-1, 3)).as_quat().reshape(rotvec.shape[:-1] + (4,))
    return continuous_quats(q)


def quats_to_rotvec(q: np.ndarray) -> np.ndarray:
    """(..., 4) quaternions (normalised here) to (..., 3) axis-angle."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    return Rotation.from_quat(q.reshape(-1, 4)).as_rotvec().reshape(q.shape[:-1] + (3,))


# --------------------------------------------------------------------------- filters


def one_euro(
    x: np.ndarray,
    fps: float,
    min_cutoff: float = MIN_CUTOFF_HZ,
    beta: float = BETA,
    d_cutoff: float = 1.0,
) -> np.ndarray:
    """
    One-euro filter along axis 0 of ``x`` (T, ..., D); the speed is the norm over the last axis,
    so each vector (a joint's quaternion, a 3-D translation) gets one cutoff. All finite input.
    """
    x = np.asarray(x, dtype=np.float64)

    def alpha(cutoff):
        tau = 1.0 / (2.0 * np.pi * cutoff)
        return 1.0 / (1.0 + tau * fps)

    out = np.empty_like(x)
    out[0] = x[0]
    dx_hat = np.zeros_like(x[0])
    a_d = alpha(d_cutoff)
    for t in range(1, len(x)):
        dx = (x[t] - out[t - 1]) * fps
        dx_hat = a_d * dx + (1 - a_d) * dx_hat
        speed = np.linalg.norm(dx_hat, axis=-1, keepdims=True)
        a = alpha(min_cutoff + beta * speed)
        out[t] = a * x[t] + (1 - a) * out[t - 1]
    return out


def savgol(x: np.ndarray, window: int = SG_WINDOW, order: int = SG_ORDER) -> np.ndarray:
    """Savitzky-Golay filter along axis 0; a run shorter than ``window`` is returned unchanged."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) < window:
        return x.copy()
    return savgol_filter(x, window, order, axis=0, mode="interp")


def one_euro_runs(x: np.ndarray, fps: float, **kw) -> np.ndarray:
    """`one_euro` on each run of finite frames; NaN frames stay NaN."""
    return _apply_runs(x, lambda r: one_euro(r, fps, **kw))


def savgol_runs(x: np.ndarray, fps: float = 0.0, **kw) -> np.ndarray:
    """`savgol` on each run of finite frames (``fps`` is unused); NaN frames stay NaN."""
    return _apply_runs(x, lambda r: savgol(r, **kw))


def smooth_pose(
    rotations: np.ndarray, transl: np.ndarray, fps: float, method: str = "one_euro"
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Smooth (T, 55, 3) axis-angle rotations (through continuous quaternions) and (T, 3) transl.

    ``method`` is "one_euro" or "savgol". Frames where either is not finite are left as they are
    and split the clip into runs that are filtered separately.
    """
    if method == "one_euro":
        flt = lambda a: one_euro(a, fps)  # noqa: E731
    elif method == "savgol":
        flt = savgol
    else:
        raise ValueError("method must be 'one_euro' or 'savgol', got %r" % (method,))
    rotations = np.asarray(rotations, dtype=np.float64)
    transl = np.asarray(transl, dtype=np.float64)
    valid = _finite_frames(rotations) & _finite_frames(transl)
    rot_out, tr_out = rotations.copy(), transl.copy()
    for a, b in _runs(valid):
        q = flt(rotvec_to_continuous_quats(rotations[a:b]))
        rot_out[a:b] = quats_to_rotvec(q)
        tr_out[a:b] = flt(transl[a:b])
    return rot_out, tr_out


# --------------------------------------------------------------------------- head clamp


def clamp_swing(rot: Rotation, axis: np.ndarray, max_deg: float):
    """
    Swing-twist split ``rot = swing * twist`` about the unit ``axis`` (in the joint's own frame)
    and clamp the swing angle to ``max_deg``. Returns (clamped rotation, touched) with the
    twist kept; ``touched`` is a bool (or an array for stacked rotations).
    """
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    single = rot.single
    q = np.atleast_2d(rot.as_quat())
    q = np.where(q[:, 3:] < 0, -q, q)  # shortest way round
    proj = (q[:, :3] @ axis)[:, None] * axis
    tq = np.concatenate([proj, q[:, 3:]], axis=1)
    norm = np.linalg.norm(tq, axis=1, keepdims=True)
    tq = np.where(norm > 1e-12, tq / np.maximum(norm, 1e-12), [0.0, 0.0, 0.0, 1.0])
    twist = Rotation.from_quat(tq)
    swing = Rotation.from_quat(q) * twist.inv()
    vec = swing.as_rotvec()
    angle = np.linalg.norm(vec, axis=1)
    limit = np.radians(max_deg)
    touched = angle > limit + 1e-12
    scale = np.where(touched, limit / np.maximum(angle, 1e-12), 1.0)
    out = Rotation.from_rotvec(vec * scale[:, None]) * twist
    if single:
        return out[0], bool(touched[0])
    return out, touched


def clamp_head(
    rotations: np.ndarray,
    rest_joints: np.ndarray,
    neck_deg: float = NECK_MAX_DEG,
    head_deg: float = HEAD_MAX_DEG,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Limit the neck (12) and head (15) to cones about the rest pose, relative to spine3.

    SMPL-X local rotations are zero at rest, so a joint's local rotation is its deviation from
    rest. The neck's swing (about the neck-to-head bone) is clamped to ``neck_deg``. The head is
    limited relative to spine3: the neck and head rotations composed are clamped to ``head_deg``
    and the head's own rotation is recomputed from that. Frames with non-finite rotations are
    left alone. Returns (rotations, touched (T,)); untouched frames are returned exactly.
    """
    rotations = np.array(rotations, dtype=np.float64, copy=True)
    axis = np.asarray(rest_joints, dtype=np.float64)[HEAD] - np.asarray(rest_joints)[NECK]
    ok = _finite_frames(rotations)
    touched = np.zeros(len(rotations), dtype=bool)
    idx = np.flatnonzero(ok)
    if not len(idx):
        return rotations, touched
    neck = Rotation.from_rotvec(rotations[idx, NECK])
    head = Rotation.from_rotvec(rotations[idx, HEAD])
    neck2, hit_neck = clamp_swing(neck, axis, neck_deg)
    total2, hit_head = clamp_swing(neck2 * head, axis, head_deg)
    head2 = neck2.inv() * total2
    hit = hit_neck | hit_head
    rotations[idx[hit], NECK] = neck2[hit].as_rotvec()
    rotations[idx[hit], HEAD] = head2[hit].as_rotvec()
    touched[idx] = hit
    return rotations, touched


# --------------------------------------------------------------------------- kinematics


def forward_kinematics(
    rotations: np.ndarray, rest_joints: np.ndarray, parents: np.ndarray, transl: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Posed joints (T, J, 3) and world rotations (T, J, 3, 3) as the skinning builds them (the
    chain on the given rest joints, plus ``transl``). Frames with non-finite input give NaN.
    """
    rotations = np.asarray(rotations, dtype=np.float64)
    rest = np.asarray(rest_joints, dtype=np.float64)
    transl = np.asarray(transl, dtype=np.float64)
    T, J = rotations.shape[:2]
    pos = np.full((T, J, 3), np.nan)
    rotm = np.full((T, J, 3, 3), np.nan)
    ok = _finite_frames(rotations) & _finite_frames(transl)
    idx = np.flatnonzero(ok)
    if not len(idx):
        return pos, rotm
    local = Rotation.from_rotvec(rotations[idx].reshape(-1, 3)).as_matrix().reshape(-1, J, 3, 3)
    wr = np.empty_like(local)
    wp = np.empty((len(idx), J, 3))
    for j in range(J):
        p = int(parents[j])
        if p < 0:
            wr[:, j], wp[:, j] = local[:, j], rest[j]
        else:
            wr[:, j] = wr[:, p] @ local[:, j]
            wp[:, j] = np.einsum("tab,b->ta", wr[:, p], rest[j] - rest[p]) + wp[:, p]
    pos[idx] = wp + transl[idx][:, None, :]
    rotm[idx] = wr
    return pos, rotm


def head_above_shoulders(pos: np.ndarray, rotm: np.ndarray) -> np.ndarray:
    """
    Height (m) of the head joint above the shoulders' midpoint along spine3's up axis, (T,).
    Positive when the head sits above the shoulders; at or below zero it has sunk into the chest.
    """
    up = rotm[:, SPINE3, :, 1]  # the joint's y axis in the world: up in the SMPL-X rest frame
    mid = 0.5 * (pos[:, L_SHOULDER] + pos[:, R_SHOULDER])
    return np.sum((pos[:, HEAD] - mid) * up, axis=-1)


# --------------------------------------------------------------------------- floor and stance


def heights(points: np.ndarray, n: np.ndarray, d: float) -> np.ndarray:
    """Signed height of points above the plane (n, d)."""
    return np.asarray(points) @ n - d


def lowest_points(joints: np.ndarray, ids=FOOT_JOINTS, up: np.ndarray = UP) -> np.ndarray:
    """Per frame, the lowest of the given joints (largest height along ``up``'s opposite)."""
    pts = joints[:, list(ids)]
    low = np.argmin(pts @ up, axis=1)
    out = pts[np.arange(len(pts)), low]
    return out[np.isfinite(out).all(axis=1)]


def _plane_from_points(pts: np.ndarray, up: np.ndarray):
    centre = pts.mean(axis=0)
    _, s, vt = np.linalg.svd(pts - centre, full_matrices=False)
    n = vt[-1]
    if n @ up < 0:
        n = -n
    return n, float(n @ centre), s


def fit_floor(
    points: np.ndarray,
    up: np.ndarray = UP,
    thresh: float = 0.02,
    iters: int = 500,
    max_tilt_deg: float = 30.0,
    min_spread: float = 0.05,
    seed: int = 0,
) -> Tuple[np.ndarray, float]:
    """
    RANSAC plane through (N, 3) points, normal pointing along ``up``; returns (n, d).

    A model is three random points whose plane tilts at most ``max_tilt_deg`` from level; its
    inliers lie within ``thresh`` m. The best model is refitted by least squares on its inliers.
    When the inliers do not spread over the plane (every foot point in one spot or one line, so
    the tilt is not determined: smaller in-plane spread than ``min_spread`` m), or no model
    forms, the floor is the level plane at the median height of the points.
    """
    pts = np.asarray(points, dtype=np.float64)
    pts = pts[np.isfinite(pts).all(axis=1)]
    up = np.asarray(up, dtype=np.float64)
    level = (up.copy(), float(np.median(pts @ up)) if len(pts) else 0.0)
    if len(pts) < 3:
        return level
    rng = np.random.default_rng(seed)
    cos_tilt = np.cos(np.radians(max_tilt_deg))
    best, best_count = None, 2
    for _ in range(iters):
        tri = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n = n / norm
        if n @ up < 0:
            n = -n
        if n @ up < cos_tilt:
            continue
        inliers = np.abs(pts @ n - n @ tri[0]) < thresh
        if inliers.sum() > best_count:
            best, best_count = inliers, int(inliers.sum())
    if best is None:
        return level
    n, d, s = _plane_from_points(pts[best], up)
    spread = s[:2] / np.sqrt(best.sum())
    if spread[1] < min_spread or n @ up < cos_tilt:
        return level
    return n, d


def _speed(pos: np.ndarray, fps: float, half: int) -> np.ndarray:
    T = len(pos)
    t = np.arange(T)
    lo, hi = np.maximum(t - half, 0), np.minimum(t + half, T - 1)
    span = np.maximum(hi - lo, 1) / fps
    return np.linalg.norm(pos[hi] - pos[lo], axis=-1) / span


def stance_mask(
    pos: np.ndarray,
    height: np.ndarray,
    fps: float,
    speed_max: float = STANCE_SPEED_MS,
    height_max: float = STANCE_HEIGHT_M,
    min_run: int = 5,
    half: int = 2,
) -> np.ndarray:
    """
    Stance frames of one foot, (T,) bool: speed below ``speed_max`` m/s (from positions
    ``half`` frames either side, to damp jitter), height at most ``height_max`` above the
    floor, and in a run of at least ``min_run`` frames.
    """
    with np.errstate(invalid="ignore"):
        mask = (_speed(pos, fps, half) < speed_max) & (np.asarray(height) < height_max)
    mask &= np.isfinite(pos).all(axis=1)
    for a, b in _runs(mask):
        if b - a < min_run:
            mask[a:b] = False
    return mask


def pin_feet(
    transl: np.ndarray,
    foot: np.ndarray,
    stance: np.ndarray,
    n: np.ndarray,
    d: float,
    ramp: int = 15,
    follow_sigma: float = 8.0,
    snap_to_floor: bool = False,
    correction_sigma: float = 0.0,
) -> np.ndarray:
    """
    Translation with each stance foot held still. ``foot`` (T, 2, 3) are the foot positions
    under ``transl``, ``stance`` (T, 2) the stance masks.

    On a stance run the foot's target is its position low-passed over the run (a Gaussian of
    ``follow_sigma`` frames, edges held), so the jitter goes but a slow creep is followed
    instead of building an offset that pops on release; ``follow_sigma=None`` holds the run's
    median position instead. With ``snap_to_floor`` (off by default: on the ETRI clips it raised
    penetration and error for no skate gain) the target is also moved onto the floor plane
    (n, d) along its normal: this lifts or lowers the stance foot vertically to the floor and
    so moves the whole body with it. The correction that moves the foot to the target is
    added to ``transl``. Both feet in stance: the weighted average of their corrections. The
    correction fades out over ``ramp`` frames on either side of a run (half-cosine) and the two
    feet's weights fade separately, so the body does not jump when one foot's stance ends.
    ``correction_sigma`` (frames, 0 = off) low-passes the combined correction in time: without
    it the foot's own jitter is copied into the whole body (the correction is target minus the
    jittery foot), which raises the joints' acceleration.
    """
    T = len(transl)
    delta = np.zeros((T, 2, 3))
    weight = np.zeros((T, 2))
    for s in range(2):
        for a, b in _runs(stance[:, s]):
            run = foot[a:b, s]
            if follow_sigma is None:
                target = np.tile(np.median(run, axis=0), (b - a, 1))
            else:
                target = gaussian_filter1d(run, follow_sigma, axis=0, mode="nearest")
            if snap_to_floor:
                target = target - np.outer(target @ n - d, n)
            delta[a:b, s] = target - run
            weight[a:b, s] = 1.0
            for k in range(1, ramp + 1):
                w = 0.5 * (1 + np.cos(np.pi * k / (ramp + 1)))
                for idx, edge in ((a - k, a), (b - 1 + k, b - 1)):
                    if 0 <= idx < T and weight[idx, s] < w:
                        weight[idx, s] = w
                        delta[idx, s] = delta[edge, s]
    total = weight.sum(axis=1)
    mean = np.einsum("ts,tsc->tc", weight, delta) / np.maximum(total, 1.0)[:, None]
    if correction_sigma:
        mean = gaussian_filter1d(mean, correction_sigma, axis=0, mode="nearest")
    return np.asarray(transl, dtype=np.float64) + mean


# --------------------------------------------------------------------------- metrics


def mean_acceleration(joints: np.ndarray, fps: float) -> float:
    """Mean joint acceleration norm (m/s^2) over (T, K, 3) positions; NaN frames are skipped."""
    acc = (joints[2:] - 2 * joints[1:-1] + joints[:-2]) * fps**2
    mag = np.linalg.norm(acc, axis=-1)
    mag = mag[np.isfinite(mag)]
    return float(mag.mean()) if len(mag) else float("nan")


def foot_skate_mm(pos: np.ndarray, stance: np.ndarray, n: np.ndarray) -> float:
    """Mean in-plane foot displacement (mm per frame) between consecutive stance frames."""
    steps = []
    for s in range(pos.shape[1]):
        both = stance[1:, s] & stance[:-1, s]
        move = pos[1:, s] - pos[:-1, s]
        move = move - (move @ n)[:, None] * n
        steps.append(np.linalg.norm(move[both], axis=-1))
    steps = np.concatenate(steps)
    steps = steps[np.isfinite(steps)]
    return float(steps.mean() * 1000.0) if len(steps) else float("nan")


def floor_penetration_mm(joints: np.ndarray, n: np.ndarray, d: float) -> dict:
    """
    How far the foot joints (T, K, 3) sit below the floor: per frame the deepest joint.
    Returns mean over frames, max, and the number of frames deeper than 1 mm.
    """
    depth = np.maximum(-heights(joints, n, d), 0.0).max(axis=1) * 1000.0
    depth = depth[np.isfinite(depth)]
    if not len(depth):
        return {"mean_mm": float("nan"), "max_mm": float("nan"), "frames": 0}
    return {
        "mean_mm": float(depth.mean()),
        "max_mm": float(depth.max()),
        "frames": int((depth > 1.0).sum()),
    }
