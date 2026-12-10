#!/usr/bin/env python3
"""
Run the Hands23 hand-object detector (Cheng, Shan & Fouhey, NeurIPS 2023; MIT code) on ETRI clips.

For each hand Hands23 returns a box, side, contact state (none / self / other person / object),
grasp type, and, when it holds or touches something, the object's box and touch type (tool or
container, touched / held / used), plus a second object the first one touches.

It runs on a square crop around the person (from the clip's MediaPipe pose, padded) and stores
every box in full-frame normalised coordinates. It is slow on CPU, so `--stride` keeps
every Nth frame; skipped frames are null.

Runs in its own environment, not the project venv (Detectron2 + the Hands23 checkout):
    .venv-hands23/bin/python scripts/run_hands23.py --stride 3
Setup: see `external/index.md`. Output: data/etri_activity3d/hands23/<clip>_RGB_hands23.json,
picked up by `scripts/export_etri_viewer.py`.
"""

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HANDS23_DIR = ROOT / "external" / "hands23_detector"
DEFAULT_WEIGHTS = HANDS23_DIR / "model_weights" / "model_hands23.pth"
DEFAULT_LANDMARKS = Path("data/etri_activity3d/landmarks")
DEFAULT_VIDEOS = Path("data/etri_activity3d/raw/sample/videos")
DEFAULT_OUT = Path("data/etri_activity3d/hands23")

VIS_MIN = 0.5
CROP_PAD = 0.25  # fraction of the body box's larger side added on every edge
CROP_MIN = 320  # px; never crop smaller than this


def person_crop(pose_xy, vis, width, height, pad=CROP_PAD, min_side=CROP_MIN):
    """Square crop (x0, y0, side) in pixels around the visible pose points, clamped to the frame.

    pose_xy: (33, 2) normalised image coordinates; vis: (33,). Returns None when no point is
    visible or the pose is missing (NaN).
    """
    keep = (vis >= VIS_MIN) & ~np.isnan(pose_xy).any(axis=1)
    if not keep.any():
        return None
    px = pose_xy[keep] * [width, height]
    x0, y0 = px.min(axis=0)
    x1, y1 = px.max(axis=0)
    side = max(x1 - x0, y1 - y0)
    side = int(round(min(max(side * (1 + 2 * pad), min_side), width, height)))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left = int(round(min(max(cx - side / 2, 0), width - side)))
    top = int(round(min(max(cy - side / 2, 0), height - side)))
    return left, top, side


def box_to_frame(box, crop, width, height, scale=1.0):
    """Map a box (x, y, w, h) in crop pixels to normalised full-frame [x0, y0, x1, y1].

    ``scale`` is full-frame pixels per crop-image pixel (1.0 when the image is the crop itself).
    """
    left, top = (crop[0], crop[1]) if crop else (0, 0)
    x, y, w, h = (v * scale for v in box)
    return [(left + x) / width, (top + y) / height, (left + x + w) / width, (top + y + h) / height]


def _cpu_only():
    """Hands23 hard-codes `.cuda()` and one `torch.arange(..., device='cuda')`; without CUDA,
    make the first a no-op and send the second to the CPU."""
    import functools

    import torch

    if torch.cuda.is_available():
        return
    torch.Tensor.cuda = lambda self, *a, **k: self
    arange = torch.arange

    @functools.wraps(arange)
    def arange_cpu(*a, **k):
        if str(k.get("device", "")).startswith("cuda"):
            k["device"] = "cpu"
        return arange(*a, **k)

    torch.arange = arange_cpu


def build_predictor(weights, hand=0.7, first=0.5, second=0.3, hand_rela=0.3, obj_rela=0.7):
    sys.path.insert(0, str(HANDS23_DIR))
    _cpu_only()
    import torch
    from detectron2.engine import DefaultPredictor

    import demo  # Hands23's demo.py: registers the custom ROI heads, has set_cfg/deal_output

    # Refuse pickled code in the checkpoint: the weights host's HTTPS certificate had expired
    # when downloaded, so load tensors only.
    torch.load(str(weights), map_location="cpu", weights_only=True)

    args = argparse.Namespace(
        config_file=str(HANDS23_DIR / "faster_rcnn_X_101_32x8d_FPN_3x_Hands23.yaml"),
        model_weights=str(weights),
        hand_thresh=hand,
        first_obj_thresh=first,
        second_obj_thresh=second,
        hand_rela=hand_rela,
        obj_rela=obj_rela,
    )
    cfg = demo.set_cfg(args)
    cfg.defrost()
    cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    cfg.freeze()
    return demo, DefaultPredictor(cfg)


def _box(b, crop, width, height, scale=1.0):
    x0, y0, x1, y1 = (float(v) for v in b)
    return [
        round(v, 4)
        for v in box_to_frame((x0, y0, x1 - x0, y1 - y0), crop, width, height, scale)
    ]


def hand_record(h, crop, width, height, scale=1.0):
    """One Hands23 `Hands` object -> JSON-ready dict in full-frame normalised coordinates."""
    rec = {
        "box": _box(h.hand_bbox, crop, width, height, scale),
        "side": "right" if h.hand_side == "right_hand" else "left",
        "score": round(float(h.pred_score), 3),
        "contact": h.contactState,
        "grasp": h.grasp,
        "obj_box": None,
        "obj_score": None,
        "touch": None,
        "second_box": None,
        "second_score": None,
    }
    if h.has_first:
        rec["obj_box"] = _box(h.obj_bbox, crop, width, height, scale)
        rec["obj_score"] = round(float(h.obj_pred_score), 3)
        rec["touch"] = h.obj_touch.replace("_,_", " ")
    if h.has_second:
        rec["second_box"] = _box(h.second_obj_bbox, crop, width, height, scale)
        rec["second_score"] = round(float(h.sec_obj_pred_score), 3)
    return rec


def run_clip(demo, predictor, video, hands_npz, stride, limit=None):
    lm = np.load(hands_npz)
    pose, vis = lm["pose_image"][..., :2], lm["pose_visibility"]
    n = pose.shape[0] if limit is None else min(limit, pose.shape[0])
    cap = cv2.VideoCapture(str(video))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames, secs = [], []
    for t in range(n):
        ok, bgr = cap.read()
        if not ok:
            break
        if t % stride:
            frames.append(None)
            continue
        crop = person_crop(pose[t], vis[t], width, height)
        img = bgr if crop is None else bgr[crop[1] : crop[1] + crop[2], crop[0] : crop[0] + crop[2]]
        start = time.perf_counter()
        hands = demo.deal_output(im=np.ascontiguousarray(img), predictor=predictor)
        secs.append(time.perf_counter() - start)
        frames.append(
            {
                "crop": list(crop) if crop else None,
                "hands": [hand_record(h, crop, width, height) for h in hands],
            }
        )
    cap.release()
    return {
        "width": width,
        "height": height,
        "n_frames": len(frames),
        "stride": stride,
        "sec_per_frame": round(float(np.mean(secs)), 2) if secs else None,
        "frames": frames,
    }


def summarize(clip):
    """Counts over processed frames: hands found, hands in object contact, hands with an object box."""
    done = [f for f in clip["frames"] if f is not None]
    out = {"processed": len(done), "frames_with_hand": 0, "frames_with_held_object": 0}
    contacts = {}
    for f in done:
        if f["hands"]:
            out["frames_with_hand"] += 1
        if any(h["obj_box"] for h in f["hands"]):
            out["frames_with_held_object"] += 1
        for h in f["hands"]:
            contacts[h["contact"]] = contacts.get(h["contact"], 0) + 1
    out["hand_contact_states"] = contacts
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    ap.add_argument("--landmarks", type=Path, default=DEFAULT_LANDMARKS)
    ap.add_argument("--videos", type=Path, default=DEFAULT_VIDEOS)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--clips", nargs="*", help="clip ids (default: every clip with landmarks)")
    ap.add_argument("--stride", type=int, default=3, help="process every Nth frame")
    ap.add_argument("--limit", type=int, help="only the first N frames of each clip (timing runs)")
    ap.add_argument("--hand-thresh", type=float, default=0.5)
    ap.add_argument("--obj-thresh", type=float, default=0.4)
    args = ap.parse_args()

    ids = args.clips or sorted(
        (p.name[: -len("_RGB_hands.npz")] for p in args.landmarks.glob("*_RGB_hands.npz")),
        key=lambda s: (len(s), s),
    )
    demo, predictor = build_predictor(args.weights, hand=args.hand_thresh, first=args.obj_thresh)
    args.out.mkdir(parents=True, exist_ok=True)
    for cid in ids:
        clip = run_clip(
            demo,
            predictor,
            args.videos / f"{cid}_RGB.mp4",
            args.landmarks / f"{cid}_RGB_hands.npz",
            args.stride,
            args.limit,
        )
        clip["meta"] = {
            "model": "Hands23 (faster_rcnn_X_101_32x8d_FPN_3x)",
            "hand_thresh": args.hand_thresh,
            "first_obj_thresh": args.obj_thresh,
            "input": "person crop",
        }
        (args.out / f"{cid}_RGB_hands23.json").write_text(json.dumps(clip, separators=(",", ":")))
        print(f"clip {cid}: {clip['sec_per_frame']} s/frame, {summarize(clip)}", flush=True)


if __name__ == "__main__":
    main()
