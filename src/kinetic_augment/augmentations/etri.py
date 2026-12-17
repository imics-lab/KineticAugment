"""
ETRI-Activity3D clips through the full-body round trip: loader, cache and report.

`load_etri_inputs` reads one clip's hand (with pose), face and Hands23 files; `build_etri_clip`
fits it (`run_clip`), attaches the contact track with its windows and the per-frame camera;
`round_trip_errors` measures the read-back against the input per body group in metres (world)
and pixels (image); `save_cache` / `load_cache` keep the result; `write_report` writes the
per-clip comparison of full mode and arms mode.

Conventions: frames are 0-based source frames; with `frames=None` (the default everywhere) clip
rows equal source frames, so contact windows (clip rows, `end` inclusive) and hand labels (source
frames) agree. With a frame subset, `result.frames` maps rows to source frames. Hands23 boxes
stay normalised to [0, 1].
"""

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..body_model.face_observations import FaceClip, load_face_clip
from ..body_model.face_pipeline import ClipFaceResult, FaceModels, run_clip
from ..body_model.hand_observations import HandClip, load_hand_clip
from . import tier1
from .clip import ClipData, SceneTransform, clip_from_result
from .contact import ContactComparison, build_track, contact_windows
from .outputs import ClipOutputs, build_outputs
from .scene import fit_clip_camera

DEFAULT_LANDMARKS = Path("data/etri_activity3d/landmarks")
DEFAULT_HANDS23 = Path("data/etri_activity3d/hands23")
DEFAULT_CACHE = Path("data/etri_activity3d/cache")
DEFAULT_LABELS = Path("data/etri_activity3d/contact_labels")
DEFAULT_REPORT = Path("data/etri_activity3d/report")

GROUPS = {
    "head": tuple(range(11)),
    "torso": (11, 12, 23, 24),
    "arms": (13, 14, 15, 16),
    "legs": tuple(range(25, 33)),
}
ARM_BAR_ROWS = (11, 12, 13, 14, 15, 16)
ARM_BAR_M = 0.01
LIMBS = {
    "left arm": (11, 13, 15),
    "right arm": (12, 14, 16),
    "left leg": (23, 25, 27),
    "right leg": (24, 26, 28),
}
ARM_JOINTS = {"shoulder": (11, 12), "elbow": (13, 14), "wrist": (15, 16)}
HAND_ROWS = tuple(range(17, 23))  # pose pinky, index, thumb of each hand: set by the hand fit
VISIBILITY = 0.5
HEAD_GROUP = "head"  # reported over coarse rows only; the head is never fitted from input
NO_LABELS_TEXT = "contact: unverified (no labels)"


@dataclass
class EtriInputs:
    clip_id: str
    hands: HandClip
    face: FaceClip
    hands23: Optional[dict]


def etri_clip_ids(landmarks_dir=DEFAULT_LANDMARKS) -> List[str]:
    """Clip ids that have a hands file, sorted by (length, text) so 2 comes before 10."""
    ids = [p.name.split("_")[0] for p in Path(landmarks_dir).glob("*_RGB_hands.npz")]
    return sorted(ids, key=lambda s: (len(s), s))


def load_etri_inputs(
    clip_id, landmarks_dir=DEFAULT_LANDMARKS, hands23_dir=DEFAULT_HANDS23
) -> EtriInputs:
    """One clip's inputs; ``hands23`` is None when its JSON file is absent."""
    clip_id = str(clip_id)
    hands = load_hand_clip(Path(landmarks_dir) / f"{clip_id}_RGB_hands.npz")
    face = load_face_clip(Path(landmarks_dir) / f"{clip_id}_RGB_face.npz")
    path = Path(hands23_dir) / f"{clip_id}_RGB_hands23.json"
    hands23 = json.loads(path.read_text()) if path.exists() else None
    return EtriInputs(clip_id, hands, face, hands23)


def build_etri_clip(
    inputs: EtriInputs, models: FaceModels, body: str = "full", frames=None
) -> Tuple[ClipData, ClipFaceResult]:
    """
    Fit a clip (`run_clip(body_mode=body)`) and return it with its result.

    The clip carries the Hands23 contact track (rows sliced to ``frames`` first) with windows
    computed from the input pose's wrists and nose, and the weak camera fitted per
    `fit_clip_camera`.
    """
    hands = inputs.hands
    result = run_clip(hands, inputs.face, models, frames=frames, body_mode=body)
    rows = np.asarray(result.frames)
    hands23 = inputs.hands23
    if hands23 is not None:
        listed = list(hands23["frames"])
        hands23 = {"frames": [listed[i] if i < len(listed) else None for i in rows]}
    track = build_track(
        hands23,
        np.asarray(hands.pose_image)[rows],
        np.asarray(hands.pose_visibility)[rows],
        hands.width,
        hands.height,
        len(rows),
    )
    world = np.asarray(hands.pose_world, dtype=np.float64)[rows]
    track = dataclasses.replace(
        track,
        windows=contact_windows(track, world[:, [15, 16]], world[:, 0], float(hands.fps)),
    )
    clip = clip_from_result(inputs.clip_id, result, hands, inputs.face, models.skeleton, track)
    camera = fit_clip_camera(clip, hands, models.skeleton, frames=rows)
    return clip.replace(camera=camera), result


@dataclass
class GroupError:
    world_median_m: float
    image_median_px: float
    points: int


def median(values: np.ndarray) -> float:
    return float(np.median(values)) if len(values) else float("nan")


def row_mask(outputs: ClipOutputs, inputs: EtriInputs, rows, frames, groups_coarse=False):
    """(T, len(rows)) bool: rows the readback places (or, coarse, the coarse head rows)
    whose input is finite and visible. Arms mode places rows 11-16 of fitted frames."""
    frames = np.asarray(frames)
    rows = list(rows)
    if groups_coarse:
        placed = (
            np.zeros((len(frames), len(rows)), bool)
            if outputs.pose_coarse is None
            else outputs.pose_coarse[:, rows]
        )
    elif outputs.pose_observed is not None:
        placed = outputs.pose_observed[:, rows]
    else:
        placed = np.isfinite(outputs.pose_world[:, rows]).all(-1) & outputs.body_ok[:, None]
    seen = np.isfinite(np.asarray(inputs.hands.pose_world)[frames][:, rows]).all(-1)
    visible = np.asarray(inputs.hands.pose_visibility)[frames][:, rows] >= VISIBILITY
    return placed & seen & visible


def _world_errors(outputs, inputs, frames, rows, mask) -> np.ndarray:
    ref = np.asarray(inputs.hands.pose_world, dtype=np.float64)[np.asarray(frames)][:, list(rows)]
    return np.linalg.norm(outputs.pose_world[:, list(rows)] - ref, axis=-1)[mask]


def _image_errors(outputs, inputs, frames, rows, mask) -> np.ndarray:
    if outputs.pose_image is None:
        return np.full(int(mask.sum()), np.nan)
    size = np.array([inputs.hands.width, inputs.hands.height], dtype=np.float64)
    ref = np.asarray(inputs.hands.pose_image, dtype=np.float64)[np.asarray(frames)][:, list(rows)]
    return np.linalg.norm((outputs.pose_image[:, list(rows)] - ref[..., :2]) * size, axis=-1)[mask]


def arm_world_errors(outputs, inputs, frames, rows=ARM_BAR_ROWS, extra_mask=None) -> np.ndarray:
    """Pooled world errors (m) of the given pose rows, on placed, visible rows (and
    ``extra_mask``, (T, len(rows)), to compare two modes on the same rows)."""
    mask = row_mask(outputs, inputs, rows, frames)
    if extra_mask is not None:
        mask = mask & extra_mask
    return _world_errors(outputs, inputs, frames, rows, mask)


def round_trip_errors(
    outputs: ClipOutputs, inputs: EtriInputs, frames, body: str
) -> Dict[str, GroupError]:
    """
    Read-back against input per group (`GROUPS`, plus "hands"), medians over frames and rows.

    ``frames`` are the source frames of the outputs' rows. Pose groups use rows the readback
    places (full mode: `pose_observed`; arms mode: rows 11-16 of fitted frames) with input
    visibility >= 0.5; the head is never observed, so it is reported over coarse rows only
    (full mode). A group with no points is left out. "hands": world error after subtracting each
    hand's wrist from both, image error against `hands.image`, on `hand_valid` frames.
    """
    out: Dict[str, GroupError] = {}
    for name, rows in GROUPS.items():
        if body != "full" and name == HEAD_GROUP:
            continue
        mask = row_mask(outputs, inputs, rows, frames, groups_coarse=name == HEAD_GROUP)
        if not mask.any():
            continue
        out[name] = GroupError(
            median(_world_errors(outputs, inputs, frames, rows, mask)),
            median(_image_errors(outputs, inputs, frames, rows, mask)),
            int(mask.sum()),
        )
    frames = np.asarray(frames)
    valid = outputs.hand_valid & np.asarray(inputs.hands.present)[frames]
    world_err, image_err = [], []
    size = np.array([inputs.hands.width, inputs.hands.height], dtype=np.float64)
    for s in range(2):
        t = np.flatnonzero(valid[:, s])
        if not len(t):
            continue
        got = outputs.hands_world[t, s]
        ref = np.asarray(inputs.hands.world, dtype=np.float64)[frames[t], s]
        got, ref = got - got[:, :1], ref - ref[:, :1]
        fin = np.isfinite(ref).all(-1)
        world_err.append(np.linalg.norm(got - ref, axis=-1)[fin])
        if outputs.hands_image is not None:
            ref_px = np.asarray(inputs.hands.image, dtype=np.float64)[frames[t], s, :, :2] * size
            image_err.append(
                np.linalg.norm(outputs.hands_image[t, s] * size - ref_px, axis=-1)[fin]
            )
    if world_err:
        world = np.concatenate(world_err)
        image = np.concatenate(image_err) if image_err else np.full(len(world), np.nan)
        out["hands"] = GroupError(median(world), median(image), len(world))
    return out


def observed_frames(outputs: ClipOutputs) -> Dict[str, int]:
    """Frames with every row of each `LIMBS` entry observed, each hand valid, and pelvis rooted
    (both hips observed: that is what the pelvis-rooted fit places)."""
    if outputs.pose_observed is not None:
        seen = outputs.pose_observed
    else:
        seen = np.isfinite(outputs.pose_world).all(-1) & outputs.body_ok[:, None]
    counts = {name: int(seen[:, list(rows)].all(axis=1).sum()) for name, rows in LIMBS.items()}
    counts["left hand"] = int(outputs.hand_valid[:, 0].sum())
    counts["right hand"] = int(outputs.hand_valid[:, 1].sum())
    counts["pelvis rooted"] = int((seen[:, 23] & seen[:, 24]).sum())
    return counts


def camera_hand_row_effect(clip: ClipData, hands, skeleton, frames) -> Dict[str, float]:
    """
    Whether pose rows 17-22 (pinky, index, thumb, set by the hand fit) bias the full-mode camera.

    Refits the per-frame camera without those rows and reports, for both cameras, the median
    image error (px) of the other observed rows against `hands.pose_image`, plus the residual of
    rows 17-22 and of the other rows under the camera as fitted (rows included).
    """
    frames = np.asarray(frames, dtype=int)
    bare = clip.replace(camera=None, scene=SceneTransform())
    outputs = build_outputs(bare, skeleton)
    n = clip.frames
    keep = np.setdiff1d(np.arange(33), HAND_ROWS)
    seen = outputs.pose_observed & (np.asarray(hands.pose_visibility)[frames] >= VISIBILITY)
    world = np.where(seen[..., None], outputs.pose_world, np.nan)
    hand_world = np.where(outputs.hand_valid[:, :, None, None], outputs.hands_world, np.nan)
    image = np.asarray(hands.pose_image)[frames][..., :2].astype(np.float64)
    image = np.where(seen[..., None], image, np.nan)
    hand_image = np.asarray(hands.image)[frames][..., :2].astype(np.float64).reshape(n, 42, 2)
    size = (hands.width, hands.height)
    without_rows = world.copy()
    without_rows[:, list(HAND_ROWS)] = np.nan
    cams = {
        "with": clip.camera,
        "without": tier1.fit_weak_camera(
            np.concatenate([without_rows, hand_world.reshape(n, 42, 3)], axis=1),
            np.concatenate([image, hand_image], axis=1),
            pixel_size=size,
            per_frame=True,
        ),
    }
    px = np.array(size, dtype=np.float64)
    ref = np.asarray(hands.pose_image)[frames][..., :2].astype(np.float64)

    def err(camera, rows):
        got = camera.project(outputs.pose_world[:, rows])
        d = np.linalg.norm((got - ref[:, rows]) * px, axis=-1)
        return median(d[seen[:, rows]])

    return {
        "other_rows_px_camera_with_hand_rows": err(cams["with"], keep),
        "other_rows_px_camera_without_hand_rows": err(cams["without"], keep),
        "hand_rows_px_camera_with_hand_rows": err(cams["with"], list(HAND_ROWS)),
        "hand_rows_px_camera_without_hand_rows": err(cams["without"], list(HAND_ROWS)),
    }


# --------------------------------------------------------------------------- cache


def save_cache(path, clip: ClipData, outputs: ClipOutputs, result) -> None:
    """One ``<n>_full.npz``: the fitted clip, its readback, the per-frame camera and contact."""
    camera = clip.camera
    track = clip.contact
    windows = [] if track is None else [w.to_json() for w in track.windows]
    raw = [] if track is None else list(track.raw)
    empty = np.zeros(0)
    arrays = dict(
        rotations=clip.rotations,
        transl=clip.transl,
        betas=clip.betas,
        rest_joints=clip.rest_joints,
        body_ok=clip.body_ok,
        hand_valid=clip.hand_valid,
        times_s=clip.times_s,
        fps=np.array(clip.fps),
        pose_observed=outputs.pose_observed if outputs.pose_observed is not None else empty,
        pose_coarse=outputs.pose_coarse if outputs.pose_coarse is not None else empty,
        camera_scale=np.array(camera.scale) if camera is not None else empty,
        camera_offset=np.asarray(camera.offset) if camera is not None else empty,
        camera_frame_scale=(
            np.asarray(camera.frame_scale)
            if camera is not None and camera.frame_scale is not None
            else empty
        ),
        pose_world=outputs.pose_world,
        pose_image=outputs.pose_image if outputs.pose_image is not None else empty,
        hands_world=outputs.hands_world,
        hands_image=outputs.hands_image if outputs.hands_image is not None else empty,
        frames=np.asarray(result.frames),
        contact_windows_json=np.array(json.dumps(windows)),
        contact_raw_json=np.array(json.dumps(raw)),
    )
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def load_cache(path) -> Dict[str, Any]:
    """The arrays of a `save_cache` file; the two JSON entries come back as strings."""
    with np.load(path) as data:
        out = {key: data[key] for key in data.files}
    for key in ("contact_windows_json", "contact_raw_json"):
        out[key] = str(out[key])
    return out


# --------------------------------------------------------------------------- report


def _num(value) -> Optional[float]:
    return None if value is None or not np.isfinite(value) else float(value)


def _cell(value, fmt) -> str:
    return "n/a" if _num(value) is None else fmt % value


def _group_table(groups: Dict[str, dict]) -> List[str]:
    lines = ["| group | world median (mm) | image median (px) | points |", "|---|---|---|---|"]
    for name, g in groups.items():
        label = "head (coarse)" if name == HEAD_GROUP else name
        world = None if _num(g["world_median_m"]) is None else g["world_median_m"] * 1000.0
        lines.append(
            "| %s | %s | %s | %d |"
            % (label, _cell(world, "%.1f"), _cell(g["image_median_px"], "%.1f"), g["points"])
        )
    return lines


def write_report(rows: List[dict], out_dir) -> Tuple[Path, Path]:
    """
    Write ``round_trip_report.md`` and ``.json`` into ``out_dir``.

    Each row is a dict with ``clip_id``, ``full`` and ``arms`` (group -> GroupError as dict),
    ``arm_bar_delta_m`` (full minus arms median on `ARM_BAR_ROWS`), ``observed_frames``,
    ``contact_windows`` (count) and ``contact`` (a `ContactComparison` as dict, or None).
    Optional: ``arm_joint_world_median_m`` and ``camera_hand_rows``. The JSON adds
    ``arm_bar`` ("PASS" or "EXCEEDS" against `ARM_BAR_M`) to each clip.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    clips = []
    md = ["# ETRI full-body round trip", ""]
    for row in rows:
        row = dict(row)
        delta = _num(row.get("arm_bar_delta_m"))
        row["arm_bar"] = "PASS" if delta is not None and delta <= ARM_BAR_M else "EXCEEDS"
        clips.append(row)
        md += ["## Clip %s" % row["clip_id"], ""]
        for mode in ("full", "arms"):
            md += ["### %s mode" % mode, ""] + _group_table(row[mode]) + [""]
        md.append(
            "Arm bar (median shoulder/elbow/wrist world error, full minus arms, limit %.0f mm): "
            "%s mm, **%s**"
            % (
                ARM_BAR_M * 1000,
                _cell(None if delta is None else delta * 1000, "%+.1f"),
                row["arm_bar"],
            )
        )
        joints = row.get("arm_joint_world_median_m")
        if joints:
            for mode in ("full", "arms"):
                md.append(
                    "- %s: " % mode
                    + ", ".join("%s %.1f mm" % (k, v * 1000) for k, v in joints[mode].items())
                )
        md += [
            "",
            "Observed frames: " + ", ".join("%s %d" % kv for kv in row["observed_frames"].items()),
        ]
        cam = row.get("camera_hand_rows")
        if cam:
            md.append(
                "Camera, rows 17-22 in the fit (px): "
                + ", ".join("%s %s" % (k, _cell(v, "%.2f")) for k, v in cam.items())
            )
        md.append("Contact windows: %d" % row["contact_windows"])
        contact = row.get("contact")
        if not contact or not contact.get("verified"):
            md.append(NO_LABELS_TEXT)
        else:
            md.append(
                "contact: %d labels, %d rule, %d matched, %d missed, %d false, %d kind mismatch, "
                "start error %s s, end error %s s"
                % (
                    contact["labels"],
                    contact["rule"],
                    contact["matched"],
                    contact["missed"],
                    contact["false_contacts"],
                    contact["kind_mismatch"],
                    [round(v, 3) for v in contact["start_error_s"]],
                    [round(v, 3) for v in contact["end_error_s"]],
                )
            )
        md.append("")
    md_path, json_path = out_dir / "round_trip_report.md", out_dir / "round_trip_report.json"
    md_path.write_text("\n".join(md))
    json_path.write_text(json.dumps(_clean({"clips": clips}), indent=2))
    return md_path, json_path


def _clean(value):
    """JSON-safe copy: NaN and inf become None, numpy scalars and arrays become Python values."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value
