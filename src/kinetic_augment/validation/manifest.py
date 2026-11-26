"""
Run directories: sample ids, source/sample snapshot files, the manifest and `generate_run`.

A run directory holds `sources/<clip_id>.npz` (every `ClipData` field, camera included, so replay
never re-fits), `samples/<sample_id>.npz` (every `ClipOutputs` array except the vertices, which
are licensed-model output and never written) and `manifest.jsonl` (one `ManifestRecord` per
sample). Arrays are stored as they are; strings, tuples and dicts go in a JSON `meta` entry, so
files load with `allow_pickle=False`.
"""

import copy
import dataclasses
import hashlib
import json
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ..augmentations.chain import AugmentationChain
from ..augmentations.clip import ClipData, SceneTransform
from ..augmentations.outputs import ClipOutputs
from ..augmentations.profile import Profile, profile_to_dict
from ..augmentations.tier1 import WeakCamera
from .results import to_jsonable
from .snapshots import fingerprint

SCHEMA_VERSION = 1


def sample_id(clip_id: str, profile_name: str, base_seed: int, variant: int) -> str:
    """`<clip_id>__<profile_name>__b<base_seed>__v<variant>`."""
    return f"{clip_id}__{profile_name}__b{base_seed}__v{variant}"


def derive_seed(base_seed: int, variant: int) -> int:
    """The chain seed of one variant of a run."""
    return int(np.random.SeedSequence([base_seed, variant]).generate_state(1)[0])


def _meta(data) -> Dict[str, Any]:
    return json.loads(str(data["meta"]))


def _tuple_or_none(value):
    return None if value is None else tuple(value)


def save_source(clip: ClipData, path: Path) -> str:
    """Write `clip` (camera included) to `path`; returns `fingerprint(clip)`."""
    cam = clip.camera
    meta = {
        "clip_id": clip.clip_id,
        "fps": float(clip.fps),
        "gloss": clip.gloss,
        "blendshape_names": list(clip.blendshape_names),
        "scene_mirror": bool(clip.scene.mirror),
        "scene_scale": float(clip.scene.scale),
        "camera": (
            None
            if cam is None
            else {
                "scale": [float(v) for v in cam.scale],
                "residual": float(cam.residual),
                "frame_size": None if cam.frame_size is None else [int(v) for v in cam.frame_size],
                "depth_scales": (
                    None
                    if cam.depth_scales is None
                    else {str(k): float(v) for k, v in cam.depth_scales.items()}
                ),
                "depth_fallback": list(cam.depth_fallback),
            }
        ),
    }
    arrays = {
        "rotations": clip.rotations,
        "transl": clip.transl,
        "betas": clip.betas,
        "rest_joints": clip.rest_joints,
        "face_local": clip.face_local,
        "face_valid": clip.face_valid,
        "blendshapes": clip.blendshapes,
        "body_ok": clip.body_ok,
        "hand_valid": clip.hand_valid,
        "times_s": clip.times_s,
        "scene_rotation": clip.scene.rotation,
        "scene_shift": clip.scene.shift,
        "scene_pivot": clip.scene.pivot,
    }
    if cam is not None:
        arrays["camera_offset"] = cam.offset
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        np.savez(fh, meta=np.array(json.dumps(meta, allow_nan=False)), **arrays)
    return fingerprint(clip)


def load_source(path: Path) -> ClipData:
    """The `ClipData` `save_source` wrote (same fingerprint)."""
    with np.load(Path(path), allow_pickle=False) as data:
        meta = _meta(data)
        cam_meta = meta["camera"]
        camera = None
        if cam_meta is not None:
            camera = WeakCamera(
                scale=tuple(cam_meta["scale"]),
                offset=data["camera_offset"],
                residual=cam_meta["residual"],
                frame_size=_tuple_or_none(cam_meta["frame_size"]),
                depth_scales=cam_meta["depth_scales"],
                depth_fallback=tuple(cam_meta["depth_fallback"]),
            )
        scene = SceneTransform(
            mirror=meta["scene_mirror"],
            rotation=data["scene_rotation"],
            scale=meta["scene_scale"],
            shift=data["scene_shift"],
            pivot=data["scene_pivot"],
        )
        return ClipData(
            clip_id=meta["clip_id"],
            rotations=data["rotations"],
            transl=data["transl"],
            betas=data["betas"],
            rest_joints=data["rest_joints"],
            face_local=data["face_local"],
            face_valid=data["face_valid"],
            blendshapes=data["blendshapes"],
            blendshape_names=tuple(meta["blendshape_names"]),
            body_ok=data["body_ok"],
            hand_valid=data["hand_valid"],
            times_s=data["times_s"],
            fps=meta["fps"],
            camera=camera,
            scene=scene,
            gloss=meta["gloss"],
        )


_OUTPUT_ARRAYS = (
    "pose_world",
    "hands_world",
    "face_world",
    "head_world",
    "blendshapes",
    "pose_image",
    "hands_image",
    "face_image",
    "hand_valid",
    "face_valid",
    "body_ok",
    "times_s",
    "hip_centre_world",
)


def save_sample(outputs: ClipOutputs, path: Path) -> None:
    """Write every `ClipOutputs` field but `vertices` to `path`."""
    arrays = {n: getattr(outputs, n) for n in _OUTPUT_ARRAYS if getattr(outputs, n) is not None}
    meta = {
        "blendshape_names": list(outputs.blendshape_names),
        "frame_size": None if outputs.frame_size is None else [int(v) for v in outputs.frame_size],
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        np.savez(fh, meta=np.array(json.dumps(meta, allow_nan=False)), **arrays)


def load_sample(path: Path) -> ClipOutputs:
    """The `ClipOutputs` `save_sample` wrote (`vertices` is None)."""
    with np.load(Path(path), allow_pickle=False) as data:
        meta = _meta(data)
        fields = {n: (data[n] if n in data.files else None) for n in _OUTPUT_ARRAYS}
    return ClipOutputs(
        blendshape_names=tuple(meta["blendshape_names"]),
        vertices=None,
        frame_size=_tuple_or_none(meta["frame_size"]),
        **fields,
    )


@dataclass
class ManifestRecord:
    """One line of `manifest.jsonl` (spec section 5.1)."""

    sample_id: str
    source: Dict[str, Any]
    profile: Dict[str, Any]
    base_seed: int
    variant: int
    seed: int
    pivot: List[float]
    sampled: Dict[str, Any]
    draws: Dict[str, Any]
    applied: List[str]
    fallbacks: Dict[str, str]
    code_revision: Optional[str]
    created: str
    schema_version: int = SCHEMA_VERSION

    def to_json(self) -> str:
        """A single JSON line (no NaN or Infinity)."""
        return json.dumps(to_jsonable(dataclasses.asdict(self)), allow_nan=False)

    @classmethod
    def from_json(cls, line: str) -> "ManifestRecord":
        return cls(**json.loads(line))


def read_manifest(run_dir: Path) -> Dict[str, ManifestRecord]:
    """The run's records by sample id, in file order."""
    records: Dict[str, ManifestRecord] = {}
    with open(Path(run_dir) / "manifest.jsonl", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = ManifestRecord.from_json(line)
                records[rec.sample_id] = rec
    return records


def _code_revision() -> Optional[str]:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(Path(__file__).resolve().parent),
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None if out.returncode == 0 else None


def generate_run(
    clips: Sequence[ClipData],
    profile: Profile,
    skeleton,
    run_dir: Path,
    base_seed: int,
    variants: int,
    profile_path: Optional[Path] = None,
    landmarks_dir: Optional[str] = None,
) -> List[ManifestRecord]:
    """
    Write `variants` samples of every clip into `run_dir` and return their manifest records.

    The profile is copied per variant with its seed set to `derive_seed(base_seed, variant)`;
    the caller's profile is not changed.

    Raises:
        FileExistsError: a sample id of this run already has a `samples/<id>.npz`; nothing is
            written then, or a different clip already sits at `sources/<clip_id>.npz`.
        ValueError: two clips share a `clip_id`.
    """
    run_dir = Path(run_dir)
    clip_ids = [c.clip_id for c in clips]
    duplicates = sorted({c for c in clip_ids if clip_ids.count(c) > 1})
    if duplicates:
        raise ValueError(f"duplicate clip_id in one run: {duplicates}")
    ids = {
        (c.clip_id, v): sample_id(c.clip_id, profile.name, base_seed, v)
        for c in clips
        for v in range(variants)
    }
    for sid in ids.values():
        if (run_dir / "samples" / f"{sid}.npz").exists():
            raise FileExistsError(f"sample {sid} already exists in {run_dir}")
    clip_shas = {}
    for clip in clips:
        clip_shas[clip.clip_id] = fingerprint(clip)
        source_path = run_dir / "sources" / f"{clip.clip_id}.npz"
        if source_path.exists() and fingerprint(load_source(source_path)) != clip_shas[clip.clip_id]:
            raise FileExistsError(f"{source_path} holds a different clip with the same clip_id")
    profile_sha = None
    if profile_path is not None:
        profile_sha = hashlib.sha256(Path(profile_path).read_bytes()).hexdigest()
    revision = _code_revision()
    records: List[ManifestRecord] = []
    for clip in clips:
        source_path = run_dir / "sources" / f"{clip.clip_id}.npz"
        clip_sha = clip_shas[clip.clip_id]
        if not source_path.exists():
            save_source(clip, source_path)
        for variant in range(variants):
            seed = derive_seed(base_seed, variant)
            run_profile = dataclasses.replace(profile, seed=seed)
            sampled: Dict[str, Any] = {}

            def draw_hook(name, draw, aug):
                sampled[name] = copy.deepcopy(draw)
                return draw

            def step_hook(name, before, after, draw):
                if draw is None:
                    sampled[name] = {"skipped": "no_camera"}
                elif draw.get("gated") is True and len(draw) == 1:
                    sampled[name] = {"gated": True}

            chain = AugmentationChain(
                run_profile, skeleton, draw_hook=draw_hook, step_hook=step_hook
            )
            result = chain.run(clip)
            sid = ids[(clip.clip_id, variant)]
            save_sample(result.outputs, run_dir / "samples" / f"{sid}.npz")
            record = ManifestRecord(
                sample_id=sid,
                source={
                    "clip_id": clip.clip_id,
                    "landmarks_dir": landmarks_dir,
                    "clip_path": str(Path("sources") / f"{clip.clip_id}.npz"),
                    "clip_sha256": clip_sha,
                },
                profile={
                    "name": profile.name,
                    "path": None if profile_path is None else str(profile_path),
                    "sha256": profile_sha,
                    "resolved": to_jsonable(profile_to_dict(run_profile)),
                },
                base_seed=int(base_seed),
                variant=int(variant),
                seed=seed,
                pivot=[float(v) for v in chain.last_context.pivot],
                sampled=to_jsonable(sampled),
                draws=to_jsonable(result.draws),
                applied=list(result.applied),
                fallbacks=dict(result.fallbacks),
                code_revision=revision,
                created=datetime.now(timezone.utc).isoformat(),
            )
            with open(run_dir / "manifest.jsonl", "a", encoding="utf-8") as fh:
                fh.write(record.to_json() + "\n")
            records.append(record)
    return records
