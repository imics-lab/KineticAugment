"""
Week-4/5 face augmentation: expression jitter in millimetres.

`ExpressionJitter` edits the 478 face landmarks directly, in the head frame, and updates the
blendshape scores to match. The downstream classifier reads the landmarks, so the landmark motion is
what counts. Per clip it draws one offset per side for the brows, the upper eyelids and the
cheeks/nose (in mm, along the face's up axis), one yaw and pitch for the gaze (both eyes alike) and,
if switched on, one scale for the lips. The rigid skull points, the iris (except for gaze) and the
lips (except for the mouth scale) never move. The mouth is off by default: lexical mouthing can
change the sign.

`face_geometry` and `FaceGeometry.field` are public: the blink augmentation reuses them.

The draw holds `brows_mm`, `eyes_mm`, `cheeks_mm` (each `{"x_neg": mm, "x_pos": mm}`, the side at
negative / positive head-frame `x`), `gaze_deg` (`yaw`, `pitch`), `mouth_scale` and `noise_mm`
(per-frame (T, 3) mm for brows / eyes / cheeks, or None).
"""

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from ..body_model.assembly import HEAD, global_rotations
from ..body_model.face_correspondence import (
    INNER_LIP,
    LEFT_EYE,
    LEFT_EYEBROW,
    OUTER_LIP,
    RIGHT_EYE,
    RIGHT_EYEBROW,
    RIGID,
)
from .base import AugmentationRegistry, ClipAugmentation
from .clip import ChainContext, ClipData
from .ranges import check_truncation, lowpass_noise, parse_range, truncated_normal

BLENDSHAPE_GROUPS: Dict[str, Callable[[str], bool]] = {
    "brows": lambda n: n.startswith("brow"),
    "eyes": lambda n: n.startswith("eye"),
    "cheeks_nose": lambda n: n.startswith("cheekSquint") or n.startswith("noseSneer"),
    "mouth_jaw": lambda n: n.startswith("jaw")
    or n.startswith("mouth")
    or n in ("cheekPuff", "tongueOut"),
}
SIDES = ("x_neg", "x_pos")  # the side at negative / positive head-frame x
_NUM_POINTS = 478
_MM_GROUPS = ("brows", "eyes", "cheeks_nose")
_DRAW_KEY = {"brows": "brows_mm", "eyes": "eyes_mm", "cheeks_nose": "cheeks_mm"}
_GROUP_KEYS = {
    "brows": ("enabled", "sigma_mm", "truncate_mm"),
    "eyes": ("enabled", "sigma_mm", "truncate_mm"),
    "cheeks_nose": ("enabled", "sigma_mm", "truncate_mm"),
    "gaze": ("enabled", "sigma_deg", "truncate_deg"),
    "mouth_jaw": ("enabled", "scale"),
}
_BROW_RADIUS_M = 0.008
_LID_RADIUS_M = 0.003
_CHEEK_RADIUS_M = 0.012
_EYEBALL_DEPTH_M = 0.012  # iris centre to eyeball centre, behind the face (-z)
_MIN_LID_GAP_M = 0.0005
_IRIS = (tuple(range(468, 473)), tuple(range(473, 478)))
_CHEEK_ANCHORS = (50, 280)
_NO_FIELD = np.array(sorted(set(RIGID) | set(OUTER_LIP) | set(INNER_LIP) | set(range(468, 478))))


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


@dataclass
class FaceGeometry:
    """
    The head-frame geometry of a clip's face, from the median of its valid frames.

    Attributes:
        median: (478, 3) median face in metres.
        x, y, z: unit axes. `x` runs between the outer eye corners, `y` points from the eyes to the
            brows (up), `z` points out of the face (towards the nose tip).
        side: (478,) 0 for points at negative `x`, 1 for positive (relative to the eye midpoint).
        brows: indices of both eyebrows.
        upper_lid, lower_lid, iris, cheek_anchor: per side (index 0 = `x_neg`, 1 = `x_pos`),
            index arrays (`cheek_anchor`: one index each).
        lips: indices of the outer and inner lip points.
    """

    median: np.ndarray
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    side: np.ndarray
    brows: np.ndarray
    upper_lid: Sequence[np.ndarray]
    lower_lid: Sequence[np.ndarray]
    iris: Sequence[np.ndarray]
    cheek_anchor: Sequence[np.ndarray]
    lips: np.ndarray

    def field(self, seeds: Sequence[int], radius_m: float) -> np.ndarray:
        """
        (478,) weights: 1 on `seeds`, `exp(-d^2 / (2 r^2))` elsewhere, with `d` the distance from a
        point to its nearest seed (median face), `r = radius_m`. Rigid, lip and iris points get 0.
        """
        seeds = np.asarray(seeds, dtype=int)
        if seeds.size == 0:
            return np.zeros(_NUM_POINTS)
        d = np.linalg.norm(self.median[:, None, :] - self.median[seeds][None, :, :], axis=2).min(1)
        w = np.exp(-(d**2) / (2.0 * float(radius_m) ** 2))
        w[seeds] = 1.0
        w[_NO_FIELD] = 0.0
        return w


def face_geometry(face_local: np.ndarray, valid: np.ndarray) -> FaceGeometry:
    """Build the `FaceGeometry` from the valid frames of `face_local` (T, 478, 3)."""
    pts = np.asarray(face_local, dtype=np.float64)[np.asarray(valid, dtype=bool)]
    if len(pts) == 0:
        raise ValueError("face_geometry needs at least one valid frame")
    m = np.median(pts, axis=0)
    brows = np.array(sorted(RIGHT_EYEBROW + LEFT_EYEBROW))
    eye_pts = np.array(RIGHT_EYE + LEFT_EYE)
    x = _unit(m[263] - m[33])
    up = m[brows].mean(axis=0) - m[eye_pts].mean(axis=0)
    y = _unit(up - (up @ x) * x)
    z = np.cross(x, y)
    if (m[4] - m[[33, 133, 362, 263]].mean(axis=0)) @ z < 0:
        z = -z
    mid = 0.5 * (m[33] + m[263])
    side = ((m - mid) @ x > 0).astype(int)

    eyes = [np.array(RIGHT_EYE), np.array(LEFT_EYE)]
    centroids = [m[e].mean(axis=0) for e in eyes]
    order = sorted(range(2), key=lambda i: (centroids[i] - mid) @ x)  # x_neg first
    eyes = [eyes[i] for i in order]
    centroids = [centroids[i] for i in order]
    upper, lower = [], []
    for e, c in zip(eyes, centroids):
        h = (m[e] - c) @ y
        upper.append(e[h > 0])
        lower.append(e[h <= 0])
    iris = [[], []]
    for group in _IRIS:
        c = m[list(group)].mean(axis=0)
        iris[int(np.argmin([np.linalg.norm(c - cc) for cc in centroids]))].extend(group)
    anchors = [[], []]
    for a in _CHEEK_ANCHORS:
        anchors[int(np.argmin([np.linalg.norm(m[a] - cc) for cc in centroids]))].append(a)
    return FaceGeometry(
        median=m,
        x=x,
        y=y,
        z=z,
        side=side,
        brows=brows,
        upper_lid=upper,
        lower_lid=lower,
        iris=[np.array(i, dtype=int) for i in iris],
        cheek_anchor=[np.array(a, dtype=int) for a in anchors],
        lips=np.array(sorted(set(OUTER_LIP) | set(INNER_LIP))),
    )


def _rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues rotation matrix about unit `axis` by `angle` radians."""
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)


@AugmentationRegistry.register("face.expression_jitter")
class ExpressionJitter(ClipAugmentation):
    """Millimetre edits of brows, eyelids, cheeks, gaze (and optionally the lips), per clip.

    Blendshape score deltas use the unclamped side-average offset; the eyelid clamp only limits
    landmark motion.
    """

    key = "expression_jitter"
    regions = ("face",)
    DEFAULT_RANGES = {
        "brows": {"enabled": True, "sigma_mm": 1.25, "truncate_mm": 3.0},
        "eyes": {"enabled": True, "sigma_mm": 0.75, "truncate_mm": 2.0},
        "cheeks_nose": {"enabled": True, "sigma_mm": 0.75, "truncate_mm": 2.0},
        "gaze": {"enabled": True, "sigma_deg": 4.0, "truncate_deg": 10.0},
        "mouth_jaw": {"enabled": False, "scale": [0.8, 1.2]},
        "side_coupling": 0.7,
        "frame_noise_mm": 0.0,
    }

    def __init__(self, ranges: Optional[Dict[str, Any]] = None, probability: float = 1.0):
        given = dict(ranges or {})
        for group, allowed in _GROUP_KEYS.items():
            if group in given:
                value = given[group]
                if not isinstance(value, dict):
                    raise ValueError(f"{group} must be a mapping, got {value!r}")
                for k in value:
                    if k not in allowed:
                        raise ValueError(f"Unknown key {k!r} in group {group!r}")
                given[group] = {**self.DEFAULT_RANGES[group], **value}
        super().__init__(ranges=given, probability=probability)
        for group in _MM_GROUPS:
            g = self.ranges[group]
            check_truncation(g["sigma_mm"], g["truncate_mm"], group)
        g = self.ranges["gaze"]
        check_truncation(g["sigma_deg"], g["truncate_deg"], "gaze")
        spec = parse_range(self.ranges["mouth_jaw"]["scale"], "log_uniform")
        if spec.lo <= 0:
            raise ValueError(f"mouth_jaw scale must be > 0, got {spec.lo!r}")
        if not 0.0 <= float(self.ranges["side_coupling"]) <= 1.0:
            raise ValueError(
                f"side_coupling must be in [0, 1], got {self.ranges['side_coupling']!r}"
            )
        if float(self.ranges["frame_noise_mm"]) < 0:
            raise ValueError(f"frame_noise_mm must be >= 0, got {self.ranges['frame_noise_mm']!r}")

    @staticmethod
    def _valid_frames(clip: ClipData) -> np.ndarray:
        return np.asarray(clip.face_valid, dtype=bool)

    def sample(self, rng: np.random.Generator, clip: ClipData, ctx: Any) -> Dict[str, Any]:
        c = float(self.ranges["side_coupling"])
        draw: Dict[str, Any] = {}
        for group in _MM_GROUPS:
            g = self.ranges[group]
            z = rng.normal(
                size=3
            )  # always drawn: the mm groups' values do not depend on which groups are enabled
            if bool(g["enabled"]):
                sigma, limit = float(g["sigma_mm"]), float(g["truncate_mm"])
                offs = [
                    float(
                        np.clip(sigma * (c * z[0] + np.sqrt(1 - c * c) * z[1 + i]), -limit, limit)
                    )
                    for i in range(2)
                ]
            else:
                offs = [0.0, 0.0]
            draw[_DRAW_KEY[group]] = dict(zip(SIDES, offs))
        gaze = self.ranges["gaze"]
        yaw = pitch = 0.0
        if bool(gaze["enabled"]):
            sigma, limit = float(gaze["sigma_deg"]), float(gaze["truncate_deg"])
            yaw = float(truncated_normal(rng, sigma, limit))
            pitch = float(truncated_normal(rng, sigma, limit))
        draw["gaze_deg"] = {"yaw": yaw, "pitch": pitch}
        mouth = self.ranges["mouth_jaw"]
        draw["mouth_scale"] = (
            float(parse_range(mouth["scale"], "log_uniform").draw(rng))
            if bool(mouth["enabled"])
            else 1.0
        )
        std = float(self.ranges["frame_noise_mm"])
        draw["noise_mm"] = None
        if std > 0:
            noise = lowpass_noise(rng, clip.blendshapes.shape[0], 3, clip.fps, 2.0) * std
            draw["noise_mm"] = noise.tolist()
        if not self._valid_frames(clip).any():
            draw["fallback"] = "no_face_frames"
        return draw

    def apply(self, target: ClipData, draw: Dict[str, Any], ctx: ChainContext) -> ClipData:
        valid = self._valid_frames(target)
        if not valid.any():
            draw.setdefault("fallback", "no_face_frames")
            return target
        n_frames = target.blendshapes.shape[0]
        noise = np.zeros((n_frames, 3))
        if draw.get("noise_mm") is not None:
            noise = np.asarray(draw["noise_mm"], dtype=np.float64)
            if noise.shape[0] != n_frames:
                raise ValueError(f"draw noise has {noise.shape[0]} frames, clip has {n_frames}")
        # delta[group] -> (2, T) mm per side and frame; disabled groups are zero in the draw
        delta = {}
        for i, group in enumerate(_MM_GROUPS):
            d = draw[_DRAW_KEY[group]]
            base = np.array([float(d[s]) for s in SIDES])
            on = bool(self.ranges[group]["enabled"])
            delta[group] = base[:, None] + (noise[None, :, i] if on else np.zeros((1, n_frames)))
        geo = face_geometry(target.face_local, valid)
        face = np.array(target.face_local, dtype=np.float64, copy=True)
        pts = face[valid]  # (V, 478, 3)
        n = len(pts)
        d_valid = {g: v[:, valid] * np.ones((2, n)) for g, v in delta.items()}
        moved = False
        # eyes last, so the lid clamp sees the brow and cheek moves
        for group in ("brows", "cheeks_nose", "eyes"):
            for s in range(2):
                if group == "brows":
                    f = geo.field(geo.brows[geo.side[geo.brows] == s], _BROW_RADIUS_M)
                elif group == "eyes":
                    f = geo.field(geo.upper_lid[s], _LID_RADIUS_M)
                    f[geo.lower_lid[s]] = 0.0  # the lower lid stays put, so the gap is exact
                else:
                    f = geo.field(geo.cheek_anchor[s], _CHEEK_RADIUS_M)
                f = f * (geo.side == s)
                dd = d_valid[group][s].copy()
                up, lo = geo.upper_lid[s], geo.lower_lid[s]
                if group == "eyes" and len(up) and len(lo):
                    k = float(f[up].mean())  # change of the gap per mm of offset, in mm
                    if k > 0:
                        gap = (pts[:, up].mean(axis=1) - pts[:, lo].mean(axis=1)) @ geo.y
                        low = (_MIN_LID_GAP_M - gap) / (k * 1e-3)  # lowest mm that keeps the gap
                        dd = np.maximum(dd, np.minimum(0.0, low))
                if np.any(dd):
                    pts += (dd * 1e-3)[:, None, None] * f[None, :, None] * geo.y[None, None, :]
                    moved = True
        gaze = draw["gaze_deg"]
        yaw, pitch = float(gaze["yaw"]), float(gaze["pitch"])
        if yaw != 0.0 or pitch != 0.0:
            # axes chosen so +pitch turns the gaze (z) towards +y (up) and +yaw towards +x,
            # whatever the handedness of (x, y, z)
            rot = _rotation(np.cross(geo.z, geo.y), np.radians(pitch)) @ _rotation(
                np.cross(geo.z, geo.x) / np.linalg.norm(np.cross(geo.z, geo.x)), np.radians(yaw)
            )
            for s in range(2):
                idx = geo.iris[s]
                if not len(idx):
                    continue
                centre = pts[:, idx].mean(axis=1) - _EYEBALL_DEPTH_M * geo.z[None, :]
                rel = pts[:, idx] - centre[:, None, :]
                pts[:, idx] = centre[:, None, :] + rel @ rot.T
            moved = True
        scale = float(draw["mouth_scale"])
        if scale != 1.0:
            med = np.median(pts[:, geo.lips], axis=0)
            pts[:, geo.lips] = med[None] + scale * (pts[:, geo.lips] - med[None])
            moved = True
        changes: Dict[str, Any] = {}
        if moved:
            face[valid] = pts
            changes["face_local"] = face
        scores = self._score_changes(target, draw, delta, valid)
        if scores is not None:
            changes["blendshapes"] = scores
        return target.replace(**changes) if changes else target

    @staticmethod
    def _score_changes(target, draw, delta, valid) -> Optional[np.ndarray]:
        """New blendshape scores for the valid frames (clipped to [0, 1]), or None if unchanged."""
        names = list(target.blendshape_names)
        old = np.asarray(target.blendshapes, dtype=np.float64)
        add = np.zeros_like(old)

        def put(prefix_or_names, amount, sign=1.0):
            for j, name in enumerate(names):
                if name in prefix_or_names or any(
                    isinstance(p, str) and p.endswith("*") and name.startswith(p[:-1])
                    for p in prefix_or_names
                ):
                    add[:, j] += sign * amount

        brows = delta["brows"].mean(axis=0) / 8.0
        eyes = delta["eyes"].mean(axis=0) / 4.0
        cheeks = delta["cheeks_nose"].mean(axis=0) / 4.0
        put(("browInnerUp", "browOuterUp*"), brows)
        put(("browDown*",), brows, -1.0)
        put(("eyeWide*",), eyes)
        put(("eyeSquint*", "eyeBlink*"), eyes, -1.0)
        put(("cheekSquint*",), cheeks)
        gaze = draw["gaze_deg"]
        pitch = np.full(old.shape[0], float(gaze["pitch"]) / 30.0)
        yaw = np.full(old.shape[0], float(gaze["yaw"]) / 30.0)
        put(("eyeLookUp*",), pitch)
        put(("eyeLookDown*",), pitch, -1.0)
        put(("eyeLookOutLeft", "eyeLookInRight"), yaw)
        put(("eyeLookInLeft", "eyeLookOutRight"), yaw, -1.0)
        if not add[valid].any():
            return None
        new = old.copy()
        new[valid] = np.clip(old[valid] + add[valid], 0.0, 1.0)
        return new

    def identity_draw(self) -> Dict[str, Any]:
        zero = {s: 0.0 for s in SIDES}
        return {
            "brows_mm": dict(zero),
            "eyes_mm": dict(zero),
            "cheeks_mm": dict(zero),
            "gaze_deg": {"yaw": 0.0, "pitch": 0.0},
            "mouth_scale": 1.0,
            "noise_mm": None,
        }


@AugmentationRegistry.register("face.blinks")
class BlinkInsertion(ClipAugmentation):
    """Insert 0 to 2 blinks: the upper eyelids close onto the lower lids and back, per clip."""

    key = "blinks"
    regions = ("face",)
    DEFAULT_RANGES = {
        "count": [0, 2],
        "duration_ms": [100, 300],
        "min_gap_ms": 300,
    }

    def __init__(self, ranges: Optional[Dict[str, Any]] = None, probability: float = 1.0):
        super().__init__(ranges=ranges, probability=probability)
        count = self.ranges["count"]
        if (
            not isinstance(count, (list, tuple))
            or len(count) != 2
            or not all(isinstance(c, (int, np.integer)) and not isinstance(c, bool) for c in count)
            or not 0 <= count[0] <= count[1]
        ):
            raise ValueError(f"count must be [lo, hi] with 0 <= lo <= hi integers, got {count!r}")
        spec = parse_range(self.ranges["duration_ms"])
        if spec.lo <= 0:
            raise ValueError(f"duration_ms must be > 0, got {spec.lo!r}")
        if float(self.ranges["min_gap_ms"]) < 0:
            raise ValueError(f"min_gap_ms must be >= 0, got {self.ranges['min_gap_ms']!r}")

    def sample(self, rng: np.random.Generator, clip: ClipData, ctx: Any) -> Dict[str, Any]:
        valid = np.asarray(clip.face_valid, dtype=bool)
        lo, hi = (int(c) for c in self.ranges["count"])
        n = int(rng.integers(lo, hi + 1))
        spec = parse_range(self.ranges["duration_ms"])
        fps = float(clip.fps)
        gap = int(np.ceil(float(self.ranges["min_gap_ms"]) * fps / 1000.0))
        total = len(valid)
        placed: list = []
        for _ in range(n):
            length = max(3, int(round(spec.draw(rng) * fps / 1000.0)))
            ok = np.zeros(max(total - length + 1, 0), dtype=bool)
            for s in range(len(ok)):
                ok[s] = bool(valid[s : s + length].all())
            for s0, l0 in placed:
                for s in range(len(ok)):
                    if s < s0 + l0 + gap and s0 < s + length + gap:
                        ok[s] = False
            starts = np.flatnonzero(ok)
            if len(starts) == 0:
                continue  # does not fit: skip
            placed.append((int(rng.choice(starts)), length))
        draw: Dict[str, Any] = {"blinks": [[s, l] for s, l in sorted(placed)]}
        if not valid.any():
            draw["fallback"] = "no_face_frames"
        return draw

    def apply(self, target: ClipData, draw: Dict[str, Any], ctx: ChainContext) -> ClipData:
        valid = np.asarray(target.face_valid, dtype=bool)
        if not valid.any():
            draw.setdefault("fallback", "no_face_frames")
            return target
        blinks = draw.get("blinks") or []
        if not blinks:
            return target
        geo = face_geometry(target.face_local, valid)
        fields, lids = [], []
        for s in range(2):
            f = geo.field(geo.upper_lid[s], _LID_RADIUS_M)
            f[geo.lower_lid[s]] = 0.0  # the lower lid stays put
            f = f * (geo.side == s)
            fields.append(f)
            lids.append(geo.upper_lid[s][f[geo.upper_lid[s]] > 0])  # non-rigid upper-lid points
        near = [np.flatnonzero((f > 0) & (f < 1)) for f in fields]  # skin the lid field reaches
        face = np.array(target.face_local, dtype=np.float64, copy=True)
        scores = np.array(target.blendshapes, dtype=np.float64, copy=True)
        names = list(target.blendshape_names)
        cols = [names.index(n) for n in ("eyeBlinkLeft", "eyeBlinkRight") if n in names]
        n_frames = face.shape[0]
        for start, length in blinks:
            start, length = int(start), int(length)
            t = np.arange(length)
            closure = 0.5 - 0.5 * np.cos(2.0 * np.pi * t / (length - 1))
            for k in range(length):
                fr = start + k
                if fr >= n_frames or not valid[fr]:
                    continue
                c = float(closure[k])
                for s in range(2):
                    up, lo = lids[s], geo.lower_lid[s]
                    if not len(up) or not len(lo):
                        continue
                    # lower-lid curve: its y at each x, from this eye's lower-lid points
                    lx, ly = face[fr, lo] @ geo.x, face[fr, lo] @ geo.y
                    order = np.argsort(lx)
                    pu = face[fr, up]
                    height = np.maximum(
                        pu @ geo.y - np.interp(pu @ geo.x, lx[order], ly[order]), 0.0
                    )
                    if len(near[s]):
                        pn = face[fr, near[s]]
                        above = pn @ geo.y > np.interp(pn @ geo.x, lx[order], ly[order])
                        idx = near[s][above]  # only skin above the lower-lid curve moves
                        face[fr, idx] += -c * fields[s][idx, None] * height.max() * geo.y[None, :]
                    face[fr, up] += -c * height[:, None] * geo.y[None, :]
                for j in cols:
                    scores[fr, j] = max(scores[fr, j], c)
        return target.replace(face_local=face, blendshapes=scores)

    def identity_draw(self) -> Dict[str, Any]:
        return {"blinks": []}


@AugmentationRegistry.register("face.head_pose")
class HeadPose(ClipAugmentation):
    """
    A small head rotation (yaw, pitch, roll), one draw per clip, applied on top of the signed motion.

    The offset `R_off = Rotation.from_euler("YXZ", [yaw, pitch, roll])` is a rotation in SMPL-X
    world axes (y up) applied to the head joint's world orientation, so `R_new_world = R_off @
    R_old_world`. It is stored in the local rotation (`R_local_new = P^T R_off P R_old`, with `P`
    the neck's world rotation), which equals `R_off @ R_old` when the neck is unrotated. The face
    rides on the head joint, so `face_local` is not edited. Frames with a non-finite head rotation
    are left alone.
    """

    key = "head_pose"
    regions = ("face",)
    DEFAULT_RANGES = {
        "yaw_sigma_deg": 2.5,
        "yaw_truncate_deg": 5.0,
        "pitch_sigma_deg": 2.5,
        "pitch_truncate_deg": 5.0,
        "roll_sigma_deg": 1.5,
        "roll_truncate_deg": 3.0,
    }
    _AXES = ("yaw", "pitch", "roll")

    def __init__(self, ranges: Optional[Dict[str, Any]] = None, probability: float = 1.0):
        super().__init__(ranges=ranges, probability=probability)
        for axis in self._AXES:
            check_truncation(
                self.ranges[f"{axis}_sigma_deg"], self.ranges[f"{axis}_truncate_deg"], axis
            )

    def sample(self, rng: np.random.Generator, clip: Any, ctx: Any) -> Dict[str, Any]:
        draw: Dict[str, Any] = {}
        for axis in self._AXES:
            sigma = float(self.ranges[f"{axis}_sigma_deg"])
            limit = float(self.ranges[f"{axis}_truncate_deg"])
            draw[f"{axis}_deg"] = float(truncated_normal(rng, sigma, limit))
        return draw

    def apply(self, target: Any, draw: Dict[str, Any], ctx: Any) -> Any:
        angles = [float(draw[f"{a}_deg"]) for a in self._AXES]
        if not any(angles):
            return target
        rotations = np.array(target.rotations, dtype=np.float64, copy=True)
        ok = np.isfinite(rotations[:, HEAD]).all(axis=1)
        if not ok.any():
            return target
        off = Rotation.from_euler("YXZ", angles, degrees=True).as_matrix()
        parents = np.asarray(ctx.parents)
        for t in np.flatnonzero(ok):
            parent_world = global_rotations(rotations[t], parents)[parents[HEAD]]
            old = Rotation.from_rotvec(rotations[t, HEAD]).as_matrix()
            new = parent_world.T @ off @ parent_world @ old
            rotations[t, HEAD] = Rotation.from_matrix(new).as_rotvec()
        return target.replace(rotations=rotations)

    def identity_draw(self) -> Dict[str, Any]:
        return {"yaw_deg": 0.0, "pitch_deg": 0.0, "roll_deg": 0.0}
