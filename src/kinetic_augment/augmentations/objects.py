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


def fill_boxes(boxes: np.ndarray, max_gap: int = 15) -> np.ndarray:
    """Linearly interpolate interior gaps of at most ``max_gap`` frames; longer gaps stay NaN."""
    out = np.array(boxes, float, copy=True)
    present = ~np.isnan(out[:, 0])
    idx = np.nonzero(present)[0]
    for i0, i1 in zip(idx[:-1], idx[1:]):
        gap = i1 - i0 - 1
        if 0 < gap <= max_gap:
            t = (np.arange(i0 + 1, i1) - i0) / (i1 - i0)
            out[i0 + 1 : i1] = out[i0] + t[:, None] * (out[i1] - out[i0])
    return out


def smooth_boxes(boxes: np.ndarray, window: int = 5) -> np.ndarray:
    """Centred moving average inside each run of located frames (shrinks at run edges)."""
    out = np.full_like(boxes, np.nan, dtype=float)
    half = window // 2
    for s, e in track_runs(~np.isnan(boxes[:, 0])):
        seg = boxes[s:e]
        for i in range(e - s):
            out[s + i] = seg[max(0, i - half) : i + half + 1].mean(axis=0)
    return out


def build_o2(boxes: np.ndarray, max_gap: int = 15, window: int = 5) -> np.ndarray:
    """Method O2: fill gaps of at most ``max_gap`` frames, then smooth."""
    return smooth_boxes(fill_boxes(boxes, max_gap), window)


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
