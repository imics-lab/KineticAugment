"""Hand contact track from Hands23 detections, contact windows and a hand-labelled check.

Data only: nothing enforces contact yet. Conventions used here and by the report and viewer:

- Frame indices are 0-based clip rows; a window's ``end`` is INCLUSIVE (``end - start + 1`` frames).
  Rows equal source-video frames when the clip is built on all frames.
- Boxes are normalised full-frame ``[x0, y0, x1, y1]`` in source-image coordinates (as in the
  Hands23 JSON). Pixel distances (``wrist_gap``) use the image width and height.
- Side index 0 is the anatomical left hand, 1 the right (MediaPipe pose landmarks 15 and 16).
- Labels file: ``<clip id>_contact_labels.json`` (see :func:`labels_filename`), written by the
  viewer::

      {"clip": "1", "n_frames": 143, "fps": 29.97,
       "windows": [{"hand": "left", "kind": "object", "start": 10, "end": 40}]}

Pure numpy, no model files.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np

NONE, OBJECT, BODY, UNKNOWN = 0, 1, 2, -1
CONTACT_KIND = {
    "no_contact": NONE,
    "object_contact": OBJECT,
    "obj_to_obj_contact": OBJECT,
    "self_contact": BODY,
    "other_person_contact": BODY,
}
KIND_NAMES = {OBJECT: "object", BODY: "body"}
HANDS = ("left", "right")

WRIST_BOX_MAX_GAP = 0.5  # wrist to Hands23 box, in box diagonals; beyond it the frame is UNKNOWN
OPEN_FRAMES = 3  # consecutive contact frames that open a window
CLOSE_FRAMES = 5  # NONE frames since the last contact frame that close it
MAX_UNKNOWN_FRAMES = 15  # a gap since the last contact frame longer than this closes it
STILL_SPEED_M_S = 0.15  # median wrist speed below this during an object window: held still
NEAR_HEAD_M = 0.25  # wrist-to-nose distance counted as near the head
CROSS_CHECK_STEP = 0.15  # confidence change from the body cross-check
MATCH_IOU = 0.3  # temporal IoU needed to match a rule window to a labelled one
WRIST_VISIBILITY = 0.5  # pose wrist visibility needed to match a Hands23 box to it

_POSE_WRISTS = (15, 16)


def labels_filename(clip_id) -> str:
    """Name of the hand-labels file for a clip."""
    return "%s_contact_labels.json" % clip_id


@dataclass(frozen=True, eq=False)
class ContactWindow:
    """One contact interval of one hand. ``start`` and ``end`` are 0-based, ``end`` inclusive."""

    hand: str
    kind: str
    start: int
    end: int
    confidence: float
    obj_boxes: np.ndarray  # (end - start + 1, 4) normalised boxes, NaN rows where absent

    def to_json(self) -> dict:
        rows = [
            None if np.isnan(r).any() else [float(v) for v in r]
            for r in np.asarray(self.obj_boxes, dtype=float)
        ]
        return {
            "hand": self.hand,
            "kind": self.kind,
            "start": int(self.start),
            "end": int(self.end),
            "confidence": float(self.confidence),
            "obj_boxes": rows,
        }

    @classmethod
    def from_json(cls, d: dict) -> "ContactWindow":
        start, end = int(d["start"]), int(d["end"])
        rows = d.get("obj_boxes")
        if rows is None:
            boxes = np.full((end - start + 1, 4), np.nan)
        else:
            boxes = np.array([[np.nan] * 4 if r is None else r for r in rows], dtype=float).reshape(
                -1, 4
            )
        return cls(
            hand=d["hand"],
            kind=d["kind"],
            start=start,
            end=end,
            confidence=float(d.get("confidence", 1.0)),
            obj_boxes=boxes,
        )


def _swap(a: np.ndarray) -> np.ndarray:
    return a[:, ::-1].copy()


@dataclass(frozen=True, eq=False)
class ContactTrack:
    """Per-frame, per-anatomical-side Hands23 contact data (index 0 = left)."""

    raw: Tuple[Optional[dict], ...]  # the Hands23 JSON frames, unchanged
    found: np.ndarray  # (T, 2) bool
    kind: np.ndarray  # (T, 2) int: NONE, OBJECT, BODY or UNKNOWN
    label: Tuple[Tuple[Optional[str], Optional[str]], ...]  # raw contact string per side
    score: np.ndarray  # (T, 2)
    box: np.ndarray  # (T, 2, 4) normalised, NaN where absent
    obj_box: np.ndarray  # (T, 2, 4) normalised, NaN where absent
    obj_score: np.ndarray  # (T, 2)
    wrist_gap: np.ndarray  # (T, 2) box diagonals, NaN where absent
    windows: Tuple[ContactWindow, ...] = ()
    mirrored: bool = False

    def take(self, index: np.ndarray) -> "ContactTrack":
        """Rows ``index`` (source frames per output frame). Windows move to the first and last
        output frame whose source frame lies in them and are dropped when there is none."""
        index = np.asarray(index, dtype=int)
        windows = []
        for w in self.windows:
            hit = np.flatnonzero((index >= w.start) & (index <= w.end))
            if hit.size == 0:
                continue
            first, last = int(hit[0]), int(hit[-1])
            src = np.clip(index[first : last + 1], w.start, w.end) - w.start
            windows.append(replace(w, start=first, end=last, obj_boxes=w.obj_boxes[src]))
        return ContactTrack(
            raw=tuple(self.raw[i] for i in index),
            found=self.found[index],
            kind=self.kind[index],
            label=tuple(self.label[i] for i in index),
            score=self.score[index],
            box=self.box[index],
            obj_box=self.obj_box[index],
            obj_score=self.obj_score[index],
            wrist_gap=self.wrist_gap[index],
            windows=tuple(windows),
            mirrored=self.mirrored,
        )

    def mirror(self) -> "ContactTrack":
        """Swap left and right (boxes stay in source-image coordinates) and flip ``mirrored``."""
        flip = {"left": "right", "right": "left"}
        return ContactTrack(
            raw=self.raw,
            found=_swap(self.found),
            kind=_swap(self.kind),
            label=tuple((b, a) for a, b in self.label),
            score=_swap(self.score),
            box=self.box[:, ::-1].copy(),
            obj_box=self.obj_box[:, ::-1].copy(),
            obj_score=_swap(self.obj_score),
            wrist_gap=_swap(self.wrist_gap),
            windows=tuple(replace(w, hand=flip[w.hand]) for w in self.windows),
            mirrored=not self.mirrored,
        )


def _box_center(box, size) -> np.ndarray:
    b = np.asarray(box, dtype=float)
    return np.array([(b[0] + b[2]) / 2 * size[0], (b[1] + b[3]) / 2 * size[1]])


def match_sides(
    hands: List[dict],
    wrists_px: np.ndarray,
    wrist_ok: np.ndarray,
    size: Tuple[float, float] = (1.0, 1.0),
) -> List[Optional[int]]:
    """Anatomical side (0 left, 1 right) of each Hands23 hand, or None.

    Greedy smallest box-centre-to-wrist distance over visible wrists (``wrists_px`` is (2, 2) in
    the units of the boxes times ``size`` = (width, height); pass the image size when the boxes are
    normalised). A side whose wrist is not visible goes to an unmatched hand whose Hands23 ``side``
    label names it. Remaining hands (a third hand, a duplicate) get None.
    """
    result: List[Optional[int]] = [None] * len(hands)
    taken = set()
    pairs = []
    for i, h in enumerate(hands):
        c = _box_center(h["box"], size)
        for s in (0, 1):
            if wrist_ok[s]:
                pairs.append((float(np.linalg.norm(c - wrists_px[s])), i, s))
    for _, i, s in sorted(pairs):
        if result[i] is None and s not in taken:
            result[i] = s
            taken.add(s)
    for s in (0, 1):
        if s in taken or wrist_ok[s]:
            continue
        for i, h in enumerate(hands):
            if result[i] is None and h.get("side") == HANDS[s]:
                result[i] = s
                taken.add(s)
                break
    return result


def _gap_diagonals(box, wrist_px: np.ndarray, size) -> float:
    x0, y0, x1, y1 = (float(v) for v in box)
    x0, x1, y0, y1 = x0 * size[0], x1 * size[0], y0 * size[1], y1 * size[1]
    dx = max(x0 - wrist_px[0], 0.0, wrist_px[0] - x1)
    dy = max(y0 - wrist_px[1], 0.0, wrist_px[1] - y1)
    diag = float(np.hypot(x1 - x0, y1 - y0))
    return float(np.hypot(dx, dy) / diag) if diag > 0 else float("inf")


def build_track(
    hands23: Optional[dict],
    pose_image: np.ndarray,
    pose_visibility: np.ndarray,
    width: int,
    height: int,
    n_frames: int,
) -> ContactTrack:
    """Contact track from the parsed Hands23 JSON (``{"frames": [...]}``) or None (all UNKNOWN).

    ``pose_image`` (T, 33, >=2) holds normalised image landmarks and ``pose_visibility`` (T, 33)
    their visibility. Frame t of the track is entry t of ``hands23["frames"]`` (slice it first when
    the clip uses a frame subset); missing trailing entries count as null frames. Windows are not
    computed here: call :func:`contact_windows` and attach the result.
    """
    T = n_frames
    size = (float(width), float(height))
    raw_in = list(hands23["frames"]) if hands23 else []
    raw = tuple(raw_in[t] if t < len(raw_in) else None for t in range(T))
    found = np.zeros((T, 2), bool)
    kind = np.full((T, 2), UNKNOWN, int)
    label: List[Tuple[Optional[str], Optional[str]]] = []
    score = np.full((T, 2), np.nan)
    box = np.full((T, 2, 4), np.nan)
    obj_box = np.full((T, 2, 4), np.nan)
    obj_score = np.full((T, 2), np.nan)
    gap = np.full((T, 2), np.nan)
    for t in range(T):
        lab: List[Optional[str]] = [None, None]
        frame = raw[t]
        if frame is not None and frame.get("hands"):
            hands = frame["hands"]
            wr = np.asarray(pose_image[t, list(_POSE_WRISTS), :2], dtype=float) * size
            ok = (
                np.asarray(pose_visibility[t, list(_POSE_WRISTS)]) >= WRIST_VISIBILITY
            ) & np.isfinite(wr).all(axis=1)
            for h, s in zip(hands, match_sides(hands, wr, ok, size)):
                if s is None or found[t, s]:
                    continue
                found[t, s] = True
                lab[s] = h.get("contact")
                k = CONTACT_KIND.get(h.get("contact"), UNKNOWN)
                score[t, s] = h.get("score", np.nan)
                box[t, s] = h["box"]
                if h.get("obj_box") is not None:
                    obj_box[t, s] = h["obj_box"]
                if h.get("obj_score") is not None:
                    obj_score[t, s] = h["obj_score"]
                if ok[s]:
                    gap[t, s] = _gap_diagonals(h["box"], wr[s], size)
                    if gap[t, s] > WRIST_BOX_MAX_GAP:
                        k = UNKNOWN
                kind[t, s] = k
        label.append((lab[0], lab[1]))
    return ContactTrack(
        raw=raw,
        found=found,
        kind=kind,
        label=tuple(label),
        score=score,
        box=box,
        obj_box=obj_box,
        obj_score=obj_score,
        wrist_gap=gap,
    )


def _runs(kinds: np.ndarray) -> List[Tuple[int, int]]:
    """Hysteresis over "any contact": inclusive (start, last contact frame) runs."""
    out = []
    n = len(kinds)
    contact = (kinds == OBJECT) | (kinds == BODY)
    opened = None
    last = -1
    run = 0
    none_run = 0  # NONE frames since the last contact frame
    for t in range(n):
        if opened is None:
            run = run + 1 if contact[t] else 0
            if run == OPEN_FRAMES:
                opened = t - OPEN_FRAMES + 1
                last = t
                none_run = 0
            continue
        if contact[t]:
            last = t
            none_run = 0
            continue
        if kinds[t] == NONE:
            none_run += 1
        # Both rules count from the last contact frame, so NONE/UNKNOWN flicker cannot hold it open.
        if none_run >= CLOSE_FRAMES or t - last > MAX_UNKNOWN_FRAMES:
            out.append((opened, last))
            opened, run = None, 0
    if opened is not None:
        out.append((opened, last))
    return out


def contact_windows(
    track: ContactTrack, wrist_world: np.ndarray, nose_world: np.ndarray, fps: float
) -> Tuple[ContactWindow, ...]:
    """Contact windows per hand from the track and the body cross-check.

    ``wrist_world`` (T, 2, 3) and ``nose_world`` (T, 3) are in metres. See the module constants for
    the hysteresis rule; ``end`` is the last contact frame (inclusive).
    """
    wrist_world = np.asarray(wrist_world, dtype=float)
    nose_world = np.asarray(nose_world, dtype=float)
    windows = []
    for s, hand in enumerate(HANDS):
        kinds = track.kind[:, s]
        for start, end in _runs(kinds):
            seg = kinds[start : end + 1]
            n_obj, n_body = int(np.sum(seg == OBJECT)), int(np.sum(seg == BODY))
            kind = OBJECT if n_obj >= n_body else BODY
            mask = seg == kind
            sc = track.score[start : end + 1, s][mask]
            sc = sc[np.isfinite(sc)]
            base = mask.sum() / len(seg) * (float(sc.mean()) if sc.size else 0.0)
            w = wrist_world[start : end + 1, s]
            adj = 0.0
            if kind == OBJECT:
                speed = np.linalg.norm(np.diff(w, axis=0), axis=1) * fps
                if speed.size and np.isfinite(speed).any():
                    med = float(np.nanmedian(speed))
                    adj = CROSS_CHECK_STEP if med < STILL_SPEED_M_S else -CROSS_CHECK_STEP
            else:
                dist = np.linalg.norm(w - nose_world[start : end + 1], axis=1)
                if np.mean(dist <= NEAR_HEAD_M) >= 0.5:
                    adj = CROSS_CHECK_STEP
            windows.append(
                ContactWindow(
                    hand=hand,
                    kind=KIND_NAMES[kind],
                    start=int(start),
                    end=int(end),
                    confidence=float(np.clip(base + adj, 0.0, 1.0)),
                    obj_boxes=track.obj_box[start : end + 1, s].copy(),
                )
            )
    return tuple(windows)


@dataclass
class ContactComparison:
    """Rule windows against hand labels. Errors are signed, rule minus label, in seconds."""

    verified: bool
    labels: int = 0
    rule: int = 0
    matched: int = 0
    missed: int = 0  # labelled windows no rule window matched
    false_contacts: int = 0  # rule windows no label matched
    kind_mismatch: int = 0  # matched pairs whose kinds differ
    start_error_s: Optional[List[float]] = None
    end_error_s: Optional[List[float]] = None

    def __post_init__(self):
        if self.start_error_s is None:
            self.start_error_s = []
        if self.end_error_s is None:
            self.end_error_s = []


def _iou(a: ContactWindow, b: ContactWindow) -> float:
    inter = min(a.end, b.end) - max(a.start, b.start) + 1
    if inter <= 0:
        return 0.0
    union = (a.end - a.start + 1) + (b.end - b.start + 1) - inter
    return inter / union


def compare_windows(
    rule: Sequence[ContactWindow], labels: Optional[Sequence[ContactWindow]], fps: float
) -> ContactComparison:
    """Match rule windows to labelled ones per hand (greedy, temporal IoU >= MATCH_IOU).

    ``labels=None`` (no label file) gives ``verified=False`` with zero counts.
    """
    if labels is None:
        return ContactComparison(verified=False)
    out = ContactComparison(verified=True, labels=len(labels), rule=len(rule))
    for hand in HANDS:
        r = [w for w in rule if w.hand == hand]
        lb = [w for w in labels if w.hand == hand]
        pairs = sorted(
            ((_iou(a, b), i, j) for i, a in enumerate(r) for j, b in enumerate(lb)),
            key=lambda p: -p[0],
        )
        used_r, used_l = set(), set()
        for iou, i, j in pairs:
            if iou < MATCH_IOU or i in used_r or j in used_l:
                continue
            used_r.add(i)
            used_l.add(j)
            out.matched += 1
            out.kind_mismatch += int(r[i].kind != lb[j].kind)
            out.start_error_s.append((r[i].start - lb[j].start) / fps)
            out.end_error_s.append((r[i].end - lb[j].end) / fps)
        out.false_contacts += len(r) - len(used_r)
        out.missed += len(lb) - len(used_l)
    return out


def load_labels(path: Union[str, Path]) -> Optional[List[ContactWindow]]:
    """Hand-labelled windows from a labels file, or None when the file does not exist.

    Windows carry ``confidence=1.0`` and NaN object boxes. Raises ValueError for an unknown hand
    or kind, or ``end < start``.
    """
    p = Path(path)
    if not p.exists():
        return None
    data = json.loads(p.read_text())
    windows = []
    for d in data.get("windows", []):
        if d["hand"] not in HANDS or d["kind"] not in KIND_NAMES.values():
            raise ValueError("bad contact label %r in %s" % (d, p))
        start, end = int(d["start"]), int(d["end"])
        if end < start:
            raise ValueError("contact label ends before it starts: %r in %s" % (d, p))
        windows.append(
            ContactWindow(
                hand=d["hand"],
                kind=d["kind"],
                start=start,
                end=end,
                confidence=1.0,
                obj_boxes=np.full((end - start + 1, 4), np.nan),
            )
        )
    return windows
