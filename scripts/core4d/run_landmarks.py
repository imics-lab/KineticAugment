#!/usr/bin/env python3
"""
CORE4D oracle crops, MediaPipe landmarks and the wrong-person check (one run per view).

Run from the repo root (main venv):
    PYTHONPATH=src .venv/bin/python scripts/core4d/run_landmarks.py [--views ID ...] [--workers 4]
        [--root data/core4d]

Per view (``experiments/gt/views.json``), with the GT cache of its sequence:
  1. crops: the target person's GT-projected joint box (55 joints) -> `core4d.crop_track` (95th
     percentile size + 25% margin, square, capped to the frame, one size for the clip). Crop frame t
     is the camera's video frame aligned to motion frame t (a frame repeats where the alignment
     repeats it). Written to ``experiments/crops/<view>.mp4`` (>= 512 px, libx264 crf 12) with the
     per-frame boxes in ``<view>_crop.json``.
  2. landmarks: `extract_hands` (Hands + Holistic) and `extract_face` run on the crop video; image
     landmarks are mapped back to full-frame normalised coordinates (`core4d.map_landmarks_to_full`)
     and saved as ``experiments/landmarks/<view>_RGB_hands.npz`` and ``<view>_RGB_face.npz`` with
     width 1920 and height 1080, the files `etri.load_etri_inputs` reads (clip id = view id).
     MediaPipe world landmarks and face blendshapes/head matrices are unchanged by the mapping.
  3. wrong person: per frame, the mean pixel distance of the pose image landmarks (shoulders,
     elbows, wrists, hips) to the target's and to the other person's GT projection; a frame
     closer to the other person is flagged. Written to ``landmarks/<view>_wrong_person.json``;
     ``landmarks/wrong_person.json`` collects every view's rate.
"""

import argparse
import json
import subprocess
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kinetic_augment.augmentations import core4d  # noqa: E402

FRAME_SHAPE = (1080, 1920)
H, W = FRAME_SHAPE
MIN_SIZE = 512
GT_DIR = "experiments/gt"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def seq_name(seq_id):
    return seq_id.replace("/", "_")


def open_ffmpeg(path, fps, size):
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "%dx%d" % (size, size),
        "-r",
        "%.3f" % fps,
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "12",
        "-movflags",
        "+faststart",
        str(path),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def write_crop(root, view, gt, boxes, out_size, crop_path):
    """Write the crop video; returns the video frames used and the video fps."""
    c = view["camera"]
    vf = gt[f"c{c}_video_frame"]
    video = Path(root) / view["sequence"] / f"camera{c}" / "color.mp4"
    cap = cv2.VideoCapture(str(video))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 15.0
    crop_path.parent.mkdir(parents=True, exist_ok=True)
    proc = open_ffmpeg(crop_path, fps, out_size)
    pos, frame = -1, None
    for t, f in enumerate(vf):
        if f < 0:
            raise ValueError(f"{view['id']}: motion frame {t} has no video frame")
        while pos < f:
            ok, img = cap.read()
            if not ok:
                raise ValueError(f"{video}: ended at frame {pos}, need {f}")
            pos, frame = pos + 1, img
        x0, y0, x1, y1 = boxes[t]
        crop = cv2.resize(frame[y0:y1, x0:x1], (out_size, out_size), interpolation=cv2.INTER_CUBIC)
        proc.stdin.write(np.ascontiguousarray(crop).tobytes())
    cap.release()
    proc.stdin.close()
    proc.wait()
    return vf, fps


def process_view(args):
    view, root = args
    t0 = time.time()
    root = Path(root)
    exp = root / "experiments"
    vid = view["id"]
    p, c = view["person"] - 1, view["camera"]
    out_lm = exp / "landmarks"
    out_lm.mkdir(parents=True, exist_ok=True)
    if (out_lm / f"{vid}_wrong_person.json").exists():
        return json.loads((out_lm / f"{vid}_wrong_person.json").read_text())
    gt = np.load(exp / "gt" / f"{seq_name(view['sequence'])}.npz")
    uv = gt[f"c{c}_joints_uv"]  # (T, 2, 55, 2)
    centres, sizes = core4d.joint_box_track(uv[:, p])
    boxes = core4d.crop_track(centres, sizes, FRAME_SHAPE, margin=0.25)
    side = int(boxes[0, 2] - boxes[0, 0])
    out_size = core4d.crop_out_size(side, MIN_SIZE, H)
    crop_path = exp / "crops" / f"{vid}.mp4"
    vf, fps = write_crop(root, view, gt, boxes, out_size, crop_path)
    (exp / "crops" / f"{vid}_crop.json").write_text(
        json.dumps(
            {
                "view": vid,
                "frame_shape_hw": list(FRAME_SHAPE),
                "side": side,
                "out_size": out_size,
                "video_frames": vf.tolist(),
                "boxes_xyxy": boxes.tolist(),
                "fps": fps,
            }
        )
    )
    t_crop = time.time() - t0

    from extract_face_landmarks import extract_face
    from extract_hand_landmarks import HANDS_SETTINGS, HOLISTIC_SETTINGS, extract_hands
    import mediapipe as mp
    from kinetic_augment.body_model.face_observations import save_face_clip
    from kinetic_augment.body_model.hand_observations import save_hand_clip

    with (
        mp.solutions.hands.Hands(**HANDS_SETTINGS) as hands,
        mp.solutions.holistic.Holistic(**HOLISTIC_SETTINGS) as holistic,
    ):
        hc = extract_hands(crop_path, hands, holistic)
    fc = extract_face(crop_path)
    assert len(hc.present) == len(boxes) == len(fc.valid), (len(hc.present), len(boxes))

    hc.image = core4d.map_landmarks_to_full(hc.image, boxes, FRAME_SHAPE).astype(np.float32)
    hc.pose_image = core4d.map_landmarks_to_full(hc.pose_image, boxes, FRAME_SHAPE).astype(
        np.float32
    )
    fc.landmarks = core4d.map_landmarks_to_full(fc.landmarks, boxes, FRAME_SHAPE).astype(np.float32)
    hc.width = fc.width = W
    hc.height = fc.height = H
    note = {
        "crop_video": crop_path.name,
        "crop_side_px": side,
        "crop_out_size": out_size,
        "mapped_to": "full-frame normalised, 1920x1080",
        "view": vid,
    }
    hc.meta = dict(hc.meta, **note)
    fc.meta = dict(fc.meta, **note)
    save_hand_clip(out_lm / f"{vid}_RGB_hands.npz", hc)
    save_face_clip(out_lm / f"{vid}_RGB_face.npz", fc)

    # wrong-person check
    size = np.array([W, H], dtype=np.float64)
    mp_ids, gt_ids = list(core4d.CHECK_MP), [core4d.MP_TO_SMPLX[i] for i in core4d.CHECK_MP]
    pose = hc.pose_image[:, mp_ids, :2].astype(np.float64) * size
    pose[hc.pose_visibility[:, mp_ids] < 0.5] = np.nan
    own, other = uv[:, p][:, gt_ids], uv[:, 1 - p][:, gt_ids]
    flag, d_own, d_other = core4d.wrong_person_flags(pose, own, other)
    seen = np.isfinite(d_own)
    res = {
        "view": vid,
        "frames": int(len(flag)),
        "frames_with_pose": int(seen.sum()),
        "flagged": int(flag.sum()),
        "rate": float(flag.sum() / max(seen.sum(), 1)),
        "median_px_to_target": float(np.nanmedian(d_own)) if seen.any() else None,
        "median_px_to_other": float(np.nanmedian(d_other)) if seen.any() else None,
        "flagged_frames": np.flatnonzero(flag).tolist(),
        "no_pose_frames": int((~seen).sum()),
        "left_hand_frames": int(hc.present[:, 0].sum()),
        "right_hand_frames": int(hc.present[:, 1].sum()),
        "face_frames": int(fc.valid.sum()),
        "wall_s": {"crop": round(t_crop, 1), "total": round(time.time() - t0, 1)},
    }
    (out_lm / f"{vid}_wrong_person.json").write_text(json.dumps(res))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default="data/core4d")
    ap.add_argument("--views", nargs="*")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    exp = Path(args.root) / "experiments"
    views = json.loads((exp / GT_DIR.split("/")[1] / "views.json").read_text())
    if args.views:
        views = [v for v in views if v["id"] in args.views]
    t0 = time.time()
    jobs = [(v, args.root) for v in views]
    results = []
    with get_context("spawn").Pool(args.workers) as pool:
        for r in pool.imap_unordered(process_view, jobs):
            log(
                "%s: %d/%d frames flagged (%.1f%%), pose in %d, hands L/R %d/%d, face %d, %.0f s"
                % (
                    r["view"],
                    r["flagged"],
                    r["frames_with_pose"],
                    100 * r["rate"],
                    r["frames_with_pose"],
                    r["left_hand_frames"],
                    r["right_hand_frames"],
                    r["face_frames"],
                    r["wall_s"]["total"],
                )
            )
            results.append(r)
    results.sort(key=lambda r: r["view"])
    summary = {
        "views": {
            r["view"]: {k: v for k, v in r.items() if k != "flagged_frames"} for r in results
        },
        "total_wall_s": round(time.time() - t0, 1),
    }
    if not args.views:
        (exp / "landmarks" / "wrong_person.json").write_text(json.dumps(summary, indent=1))
    log("done in %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
