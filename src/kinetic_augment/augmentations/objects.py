"""Pure helpers for object box tracks and masks (numpy only, no torch or SAM 2).

Boxes are ``(x0, y0, x1, y1)``. A box track is a ``(T, 4)`` float array with NaN rows where no
box is located.
"""

from typing import List, Optional, Sequence, Tuple

import numpy as np


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection over union of two boxes; 0.0 when either is degenerate."""
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(iw, 0.0) * max(ih, 0.0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


def mask_to_box(mask: np.ndarray) -> Optional[Tuple[float, float, float, float]]:
    """Tight box (x1 and y1 exclusive) around the True pixels of a mask, or None if empty."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))


def track_runs(valid: np.ndarray) -> List[Tuple[int, int]]:
    """Maximal runs of True as ``(start, end_exclusive)`` pairs."""
    v = np.concatenate([[0], np.asarray(valid, bool).astype(np.int8), [0]])
    d = np.diff(v)
    return list(zip(np.nonzero(d == 1)[0].tolist(), np.nonzero(d == -1)[0].tolist()))


def _diag(b) -> float:
    return float(np.hypot(b[2] - b[0], b[3] - b[1]))


def _area(b) -> float:
    return float(max(b[2] - b[0], 0.0) * max(b[3] - b[1], 0.0))


def _area_jump(a, b, max_ratio: float) -> bool:
    """True when two boxes differ in area by more than ``max_ratio`` times (both non-empty)."""
    aa, ab = _area(a), _area(b)
    return aa > 0 and ab > 0 and max(aa, ab) / min(aa, ab) > max_ratio


def _centre_jump(a, b, max_jump: float) -> bool:
    """True when the centres are further apart than ``max_jump`` x the larger box diagonal."""
    d = np.hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2)
    return bool(d > max_jump * max(_diag(a), _diag(b)))


def fill_boxes(
    boxes: np.ndarray, max_gap: int = 15, max_jump: float = 1.5, max_area_ratio: float = 4.0
) -> np.ndarray:
    """Linearly interpolate interior gaps of at most ``max_gap`` frames; longer gaps stay NaN.

    A gap is also left open (the track splits) when its two end boxes are far apart (centre jump
    over ``max_jump`` x the larger diagonal) or differ in area by more than ``max_area_ratio``.
    """
    out = np.array(boxes, float, copy=True)
    present = ~np.isnan(out[:, 0])
    idx = np.nonzero(present)[0]
    for i0, i1 in zip(idx[:-1], idx[1:]):
        gap = i1 - i0 - 1
        if not 0 < gap <= max_gap:
            continue
        if _centre_jump(out[i0], out[i1], max_jump) or _area_jump(out[i0], out[i1], max_area_ratio):
            continue
        t = (np.arange(i0 + 1, i1) - i0) / (i1 - i0)
        out[i0 + 1 : i1] = out[i0] + t[:, None] * (out[i1] - out[i0])
    return out


def smooth_boxes(boxes: np.ndarray, window: int = 5, runs=None) -> np.ndarray:
    """Centred moving average inside each run (shrinks at run edges).

    ``runs`` defaults to the runs of located frames.
    """
    out = np.full_like(boxes, np.nan, dtype=float)
    half = window // 2
    for s, e in runs if runs is not None else track_runs(~np.isnan(boxes[:, 0])):
        seg = boxes[s:e]
        for i in range(e - s):
            out[s + i] = seg[max(0, i - half) : i + half + 1].mean(axis=0)
    return out


def build_o2_runs(
    boxes: np.ndarray,
    max_gap: int = 15,
    window: int = 5,
    max_jump: float = 1.5,
    max_area_ratio: float = 4.0,
):
    """Method O2 with its tracks: ``(o2, runs)``.

    Gaps of at most ``max_gap`` frames are filled unless the ends jump (see :func:`fill_boxes`);
    runs are also cut between adjacent boxes whose areas differ by more than ``max_area_ratio``.
    Smoothing stays inside each run.
    """
    boxes = np.asarray(boxes, float)
    filled = fill_boxes(boxes, max_gap, max_jump, max_area_ratio)
    runs = []
    for s, e in track_runs(~np.isnan(filled[:, 0])):
        start = s
        for i in range(s + 1, e):
            if (
                not np.isnan(boxes[i - 1, 0])
                and not np.isnan(boxes[i, 0])
                and _area_jump(boxes[i - 1], boxes[i], max_area_ratio)
            ):
                runs.append((start, i))
                start = i
        runs.append((start, e))
    return smooth_boxes(filled, window, runs), runs


def build_o2(boxes: np.ndarray, max_gap: int = 15, window: int = 5) -> np.ndarray:
    """Method O2: fill gaps (with the split rule), then smooth."""
    return build_o2_runs(boxes, max_gap, window)[0]


def center_jitter(boxes: np.ndarray) -> float:
    """Median acceleration magnitude of the box centre (pixels per frame squared).

    Uses only triples of consecutive located frames; NaN if there are none.
    """
    c = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], axis=1)
    if len(c) < 3:
        return float("nan")
    acc = c[2:] - 2 * c[1:-1] + c[:-2]
    acc = acc[~np.isnan(acc).any(axis=1)]
    if len(acc) == 0:
        return float("nan")
    return float(np.median(np.linalg.norm(acc, axis=1)))


def area_cv(areas: Sequence[float]) -> float:
    """Coefficient of variation (population std over mean) of mask areas; NaN if empty."""
    a = np.asarray(areas, float)
    if a.size == 0 or a.mean() == 0:
        return float("nan")
    return float(a.std() / a.mean())


def pack_masks(masks: np.ndarray) -> np.ndarray:
    """Pack ``(T, H, W)`` bool masks to ``(T, ceil(H*W/8))`` uint8 (row-major, big bit order)."""
    m = np.asarray(masks, bool)
    return np.packbits(m.reshape(m.shape[0], -1), axis=1)


def unpack_masks(packed: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    """Inverse of :func:`pack_masks`; ``shape`` is ``(H, W)``."""
    n = shape[0] * shape[1]
    bits = np.unpackbits(packed, axis=1, count=n)
    return bits.reshape(packed.shape[0], *shape).astype(bool)


def prompt_frames(
    o1_present: np.ndarray, start: int, end: int, chunk: int = 250, every: int = 10
) -> List[Tuple[int, bool]]:
    """Frames of a track that get a SAM 2 box prompt, as ``(frame, uses_o1_box)``.

    The track is cut into chunks of ``chunk`` frames. Each chunk is prompted on its first frame
    (with the O1 box if present there, else the O2 box) and on every ``every``-th O1 frame counted
    from the chunk start.
    """
    out: List[Tuple[int, bool]] = []
    for c0 in range(start, end, chunk):
        k = 0
        for t in range(c0, min(end, c0 + chunk)):
            has = bool(o1_present[t])
            if t == c0 or (has and k % every == 0):
                out.append((t, has))
            if has:
                k += 1
    return out


def person_box(
    pose_xy: np.ndarray, visibility: np.ndarray, thr: float = 0.5, min_points: int = 4
) -> Optional[Tuple[float, float, float, float]]:
    """Bounding box of the visible pose landmarks (``visibility > thr``), or None if too few."""
    pts = np.asarray(pose_xy)[:, :2][np.asarray(visibility) > thr]
    if len(pts) < min_points:
        return None
    return (
        float(pts[:, 0].min()),
        float(pts[:, 1].min()),
        float(pts[:, 0].max()),
        float(pts[:, 1].max()),
    )


def is_person_like(box, person, iou_thr: float = 0.5, area_frac: float = 0.4) -> bool:
    """True when a box is probably the whole person: IoU above ``iou_thr`` with the person box,
    or area above ``area_frac`` of the person box area. False if there is no person box."""
    if person is None:
        return False
    pa = _area(person)
    return box_iou(box, person) > iou_thr or (pa > 0 and _area(box) > area_frac * pa)


def negative_points(
    pose_xy: np.ndarray, visibility: np.ndarray, box, rows, thr: float = 0.5
) -> np.ndarray:
    """Visible pose landmarks (of ``rows``) that fall outside ``box``, as an ``(n, 2)`` array."""
    pose_xy = np.asarray(pose_xy, float)
    pts = []
    for r in rows:
        if visibility[r] > thr:
            x, y = pose_xy[r, 0], pose_xy[r, 1]
            if not (box[0] <= x <= box[2] and box[1] <= y <= box[3]):
                pts.append((x, y))
    return np.array(pts, float).reshape(-1, 2)


def boxes_to_mask(boxes: np.ndarray, shape: Tuple[int, int], scale: float) -> np.ndarray:
    """Union of boxes (pixel units, multiplied by ``scale``) rasterised to an ``(H, W)`` bool mask."""
    m = np.zeros(shape, bool)
    for b in np.asarray(boxes, float).reshape(-1, 4):
        if np.isnan(b).any():
            continue
        x0, y0 = max(int(np.floor(b[0] * scale)), 0), max(int(np.floor(b[1] * scale)), 0)
        x1, y1 = int(np.ceil(b[2] * scale)), int(np.ceil(b[3] * scale))
        m[y0:y1, x0:x1] = True
    return m


def leak_fraction(mask: np.ndarray, silhouette: np.ndarray, exclude: np.ndarray) -> float:
    """Share of mask pixels that lie inside the body silhouette but outside ``exclude`` (the hand
    boxes, where a held object legitimately overlaps the body). NaN for an empty mask."""
    n = int(np.count_nonzero(mask))
    if n == 0:
        return float("nan")
    return float(np.count_nonzero(mask & silhouette & ~exclude) / n)


# ---------------------------------------------------------------- contact methods (Task 6)
def cohens_kappa(a, b) -> float:
    """Cohen's kappa between two binary per-frame signals.

    Frames where either signal is NaN are ignored. NaN when no frame remains or when the chance
    agreement is 1 (both signals constant and equal), where kappa is undefined. It is also NaN
    when either signal is constant: kappa is then 0 by construction and says nothing.
    """
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok] > 0.5, b[ok] > 0.5
    n = len(a)
    if n == 0:
        return float("nan")
    if a.all() or not a.any() or b.all() or not b.any():
        return float("nan")
    po = float(np.mean(a == b))
    pe = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    if pe >= 1.0:
        return float("nan")
    return (po - pe) / (1 - pe)


def windows_to_flags(windows, hand: str, n_frames: int) -> np.ndarray:
    """Per-frame bool flags of one hand from windows with ``hand``, ``start`` and ``end`` (inclusive)."""
    flags = np.zeros(n_frames, bool)
    for w in windows:
        if w.hand == hand:
            flags[max(w.start, 0) : max(w.end + 1, 0)] = True
    return flags


def majority_vote(*flags) -> np.ndarray:
    """Per-frame strict majority of the bool signals (a tie is not a majority)."""
    if not flags:
        raise ValueError("majority_vote needs at least one signal")
    stack = np.stack([np.asarray(f, bool) for f in flags])
    return stack.sum(axis=0) * 2 > len(flags)


def disagreement_fraction(*flags) -> float:
    """Fraction of frames where the signals are not all equal."""
    stack = np.stack([np.asarray(f, bool) for f in flags])
    if stack.shape[1] == 0:
        return float("nan")
    return float(np.mean(stack.any(axis=0) & ~stack.all(axis=0)))


def mask_coverage(mask: np.ndarray, box) -> float:
    """Fraction of a normalised box (x0, y0, x1, y1) covered by a bool mask; NaN for an empty box."""
    h, w = mask.shape
    x0, x1 = int(np.floor(box[0] * w)), int(np.ceil(box[2] * w))
    y0, y1 = int(np.floor(box[1] * h)), int(np.ceil(box[3] * h))
    if box[2] <= box[0] or box[3] <= box[1]:
        return float("nan")
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return (
        float(mask[y0:y1, x0:x1].mean())
        * (x1 - x0)
        * (y1 - y0)
        / ((box[2] - box[0]) * w * (box[3] - box[1]) * h)
    )


def box_coverage(obj_box, hand_box) -> float:
    """Fraction of ``hand_box`` covered by ``obj_box`` (same units); NaN for an empty hand box."""
    hand_area = _area(hand_box)
    if hand_area <= 0:
        return float("nan")
    iw = min(obj_box[2], hand_box[2]) - max(obj_box[0], hand_box[0])
    ih = min(obj_box[3], hand_box[3]) - max(obj_box[1], hand_box[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    return float(iw * ih / hand_area)


def valid_track_frames(has_mask, track_id, min_len: int) -> np.ndarray:
    """Frames that belong to a track run of at least ``min_len`` frames.

    A run is a stretch of frames with a mask and one constant track id (a change of id splits it).
    """
    has = np.asarray(has_mask, bool)
    tid = np.asarray(track_id)
    keep = np.zeros(len(has), bool)
    for lo, hi in track_runs(has):
        start = lo
        for t in range(lo + 1, hi + 1):
            if t == hi or tid[t] != tid[t - 1]:
                if t - start >= min_len:
                    keep[start:t] = True
                start = t
    return keep


def precision_recall_f1(pred, truth) -> Tuple[float, float, float]:
    """Frame-wise precision, recall and F1 of a bool signal against labels (NaN where undefined)."""
    pred, truth = np.asarray(pred, bool), np.asarray(truth, bool)
    tp = float(np.sum(pred & truth))
    p = tp / pred.sum() if pred.sum() else float("nan")
    r = tp / truth.sum() if truth.sum() else float("nan")
    f = 2 * p * r / (p + r) if np.isfinite(p) and np.isfinite(r) and p + r > 0 else float("nan")
    return float(p), float(r), float(f)
