#!/usr/bin/env python3
"""
Export ETRI-Activity3D sample clips for the side-by-side landmark viewer.

For each `<n>_RGB_hands.npz` in the landmark folder, writes `<out>/clips/<n>.json` with the
MediaPipe image landmarks per frame (pose 33, left and right hand 21 each, face 478; missing
detections as null) and any Hands23 hand-object results from `scripts/run_hands23.py`, and
read-back landmarks and contact windows from the round-trip cache (`<cache>/<n>_full.npz`, see
`scripts/run_etri_round_trip.py`), and copies the clip's RGB video and Kinect depth/skeleton render
next to it.
`<out>/clips/index.json` lists the exported clips. The viewer is `demo/etri_viewer/index.html`.

Usage:
    python scripts/export_etri_viewer.py
    python3 -m http.server 8790 --directory demo/etri_viewer
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

DEFAULT_LANDMARKS = Path("data/etri_activity3d/landmarks")
DEFAULT_VIDEOS = Path("data/etri_activity3d/raw/sample/videos")
DEFAULT_HANDS23 = Path("data/etri_activity3d/hands23")
DEFAULT_CACHE = Path("data/etri_activity3d/cache")
DEFAULT_OUT = Path("demo/etri_viewer")
DECIMALS = 4


def _points(arr):
    """(K, 3) float array -> nested list rounded to DECIMALS, or None when any value is NaN."""
    if np.isnan(arr).any():
        return None
    return np.round(arr.astype(np.float64), DECIMALS).tolist()


def build_clip(hands_npz, face_npz=None):
    """Return the viewer JSON dict for one clip from its hands (with pose) and face archives."""
    d = np.load(hands_npz)
    n_frames = d["present"].shape[0]
    face = np.load(face_npz) if face_npz is not None and Path(face_npz).exists() else None
    if face is not None and face["valid"].shape[0] != n_frames:
        raise ValueError(f"{face_npz}: {face['valid'].shape[0]} frames, hands file has {n_frames}")

    frames = []
    for t in range(n_frames):
        hands = {}
        for s, side in enumerate(("left", "right")):
            hands[side] = _points(d["image"][t, s]) if d["present"][t, s] else None
        face_pts = None
        if face is not None and face["valid"][t]:
            face_pts = _points(face["landmarks"][t])
        frames.append(
            {
                "pose": _points(d["pose_image"][t]),
                "pose_vis": np.round(d["pose_visibility"][t].astype(np.float64), 3).tolist(),
                "left": hands["left"],
                "right": hands["right"],
                "face": face_pts,
            }
        )

    present = d["present"]
    pose_found = [f["pose"] is not None for f in frames]
    face_found = [f["face"] is not None for f in frames]
    return {
        "width": int(d["width"]),
        "height": int(d["height"]),
        "fps": float(d["fps"]),
        "n_frames": int(n_frames),
        "coverage": {
            "pose": float(np.mean(pose_found)),
            "left": float(present[:, 0].mean()),
            "right": float(present[:, 1].mean()),
            "face": float(np.mean(face_found)),
        },
        "frames": frames,
    }


def load_hands23(hands23_json, n_frames):
    """Per-frame Hands23 hands from scripts/run_hands23.py (null = frame skipped), or None."""
    if hands23_json is None or not Path(hands23_json).exists():
        return None
    data = json.loads(Path(hands23_json).read_text())
    frames = [None if f is None else f["hands"] for f in data["frames"]]
    frames += [None for _ in range(n_frames - len(frames))]
    meta = dict(
        data.get("meta", {}), stride=data.get("stride"), sec_per_frame=data.get("sec_per_frame")
    )
    return {"meta": meta, "frames": frames[:n_frames]}


def _array(data, key):
    """A cache array, or None when absent (the cache stores absent arrays as empty ones)."""
    if key not in data.files or data[key].size == 0:
        return None
    return data[key]


def load_readback(cache_npz, n_frames):
    """
    Read-back landmarks and contact windows from a `<n>_full.npz` cache, or None without one.

    Returns {"frames": [...], "windows": [...]}; frames are placed at their source index (others
    null, as is a frame whose pose is entirely non-finite; window start/end are mapped from
    clip rows to source frames). Each frame has "pose" (33 x [x, y] image coordinates, null for a
    non-finite row), "obs" (0 not observed,
    1 observed, 2 coarse) and "left"/"right" hands (21 x [x, y], null when not fitted).
    """
    if cache_npz is None or not Path(cache_npz).exists():
        return None
    with np.load(cache_npz) as data:
        source = np.asarray(data["frames"]).astype(int)
        pose = _array(data, "pose_image")
        observed = _array(data, "pose_observed")
        coarse = _array(data, "pose_coarse")
        hands = _array(data, "hands_image")
        valid = _array(data, "hand_valid")
        windows = json.loads(str(data["contact_windows_json"]))
    if pose is None:
        return None
    frames = [None] * n_frames
    for row, t in enumerate(source):
        if not 0 <= t < n_frames:
            continue
        rows_ok = np.isfinite(pose[row]).all(axis=-1)
        if not rows_ok.any():
            continue
        obs = np.ones(33, dtype=int) if observed is None else observed[row].astype(int)
        if coarse is not None:
            obs = np.where(coarse[row], 2, obs)
        obs = np.where(rows_ok, obs, 0)
        points = [
            np.round(pose[row, i].astype(np.float64), DECIMALS).tolist() if rows_ok[i] else None
            for i in range(33)
        ]
        frame = {"pose": points, "obs": obs.tolist(), "left": None, "right": None}
        if hands is not None:
            for s, side in enumerate(("left", "right")):
                if valid is None or valid[row, s]:
                    frame[side] = _points(hands[row, s])
        frames[t] = frame
    # Contact windows index clip rows (end inclusive); the viewer wants source frames.
    for w in windows:
        last = len(source) - 1
        w["start"] = int(source[min(max(int(w["start"]), 0), last)])
        w["end"] = int(source[min(max(int(w["end"]), 0), last)])
    return {"frames": frames, "windows": windows}


def export(landmarks_dir, videos_dir, out_dir, hands23_dir=None, cache_dir=None):
    """Export every clip found in landmarks_dir; return the list of clip ids written."""
    cache_dir = Path(cache_dir) if cache_dir is not None else None
    landmarks_dir, videos_dir, out_dir = Path(landmarks_dir), Path(videos_dir), Path(out_dir)
    hands23_dir = Path(hands23_dir) if hands23_dir is not None else None
    clips_dir = out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    ids = sorted(
        (p.name[: -len("_RGB_hands.npz")] for p in landmarks_dir.glob("*_RGB_hands.npz")),
        key=lambda s: (len(s), s),
    )
    index = []
    for cid in ids:
        clip = build_clip(
            landmarks_dir / f"{cid}_RGB_hands.npz", landmarks_dir / f"{cid}_RGB_face.npz"
        )
        if hands23_dir is not None:
            h23 = load_hands23(hands23_dir / f"{cid}_RGB_hands23.json", clip["n_frames"])
            if h23 is not None:
                clip["hands23"] = h23
        if cache_dir is not None:
            readback = load_readback(cache_dir / f"{cid}_full.npz", clip["n_frames"])
            if readback is not None:
                clip["readback"] = readback
        entry = {"id": cid, "n_frames": clip["n_frames"], "coverage": clip["coverage"]}
        entry["hands23"] = "hands23" in clip
        entry["readback"] = "readback" in clip
        for kind in ("RGB", "DS"):
            src = videos_dir / f"{cid}_{kind}.mp4"
            if src.exists():
                shutil.copyfile(src, clips_dir / src.name)
                entry[kind.lower()] = f"clips/{src.name}"
        (clips_dir / f"{cid}.json").write_text(json.dumps(clip, separators=(",", ":")))
        entry["landmarks"] = f"clips/{cid}.json"
        index.append(entry)
    (clips_dir / "index.json").write_text(json.dumps(index, indent=1))
    return ids


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--landmarks", type=Path, default=DEFAULT_LANDMARKS)
    ap.add_argument("--videos", type=Path, default=DEFAULT_VIDEOS)
    ap.add_argument("--hands23", type=Path, default=DEFAULT_HANDS23)
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    ids = export(args.landmarks, args.videos, args.out, args.hands23, args.cache)
    print(f"Exported {len(ids)} clips to {args.out / 'clips'}: {', '.join(ids)}")


if __name__ == "__main__":
    main()
