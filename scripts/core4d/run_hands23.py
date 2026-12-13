#!/usr/bin/env python3
"""
Hands23 on the CORE4D oracle crop videos (one JSON per view, ETRI format).

Run from the repo root in the Hands23 environment:
    .venv-hands23/bin/python scripts/core4d/run_hands23.py [--views ID ...] [--stride 1]
        [--root data/core4d] [--limit N]

Reuses the detector loading and per-frame hand records of ``scripts/run_hands23.py``. Frame t of a
view's crop video is motion frame t (``experiments/crops/<view>.mp4``); the crop box of that frame
(``<view>_crop.json``, full-frame pixels, square of ``side`` px resized to ``out_size``) maps every
box back to full-frame normalised coordinates. Output:
``experiments/hands23/<view>_RGB_hands23.json`` (width 1920, height 1080, ``frames[t]`` null when
skipped by the stride). The detector thresholds are those of the ETRI run (hand 0.5, object 0.4).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_hands23 as rh  # noqa: E402


def excluded_views(exp):
    """Views body_fit excluded (this venv has no scipy, so core4d.EXCLUDED_VIEWS is not imported)."""
    path = Path(exp) / "body" / "metrics.json"
    if not path.exists():
        raise SystemExit("run body_fit.py first: %s is missing" % path)
    return [e["view"] for e in json.loads(path.read_text())["views_excluded"]]


def run_view(demo, predictor, root, view, stride, limit=None):
    exp = Path(root) / "experiments"
    cj = json.loads((exp / "crops" / f"{view}_crop.json").read_text())
    boxes = cj["boxes_xyxy"]
    H, W = cj["frame_shape_hw"]
    scale = cj["side"] / cj["out_size"]
    cap = cv2.VideoCapture(str(exp / "crops" / f"{view}.mp4"))
    n = len(boxes) if limit is None else min(limit, len(boxes))
    frames, secs = [], []
    for t in range(n):
        ok, bgr = cap.read()
        if not ok:
            break
        if t % stride:
            frames.append(None)
            continue
        x0, y0 = boxes[t][0], boxes[t][1]
        crop = (x0, y0, cj["side"])
        start = time.perf_counter()
        hands = demo.deal_output(im=np.ascontiguousarray(bgr), predictor=predictor)
        secs.append(time.perf_counter() - start)
        frames.append(
            {
                "crop": list(crop),
                "hands": [rh.hand_record(h, crop, W, H, scale) for h in hands],
            }
        )
    cap.release()
    return {
        "width": W,
        "height": H,
        "n_frames": len(frames),
        "stride": stride,
        "sec_per_frame": round(float(np.mean(secs)), 2) if secs else None,
        "frames": frames,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default="data/core4d")
    ap.add_argument("--views", nargs="*")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--hand-thresh", type=float, default=0.5)
    ap.add_argument("--obj-thresh", type=float, default=0.4)
    args = ap.parse_args()
    exp = Path(args.root) / "experiments"
    views = [v["id"] for v in json.loads((exp / "gt" / "views.json").read_text())]
    views = [v for v in (args.views or views) if v not in excluded_views(exp)]
    demo, predictor = rh.build_predictor(
        rh.DEFAULT_WEIGHTS, hand=args.hand_thresh, first=args.obj_thresh
    )
    out = exp / "hands23"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for v in views:
        dest = out / f"{v}_RGB_hands23.json"
        if dest.exists() and args.limit is None:
            print(f"{v}: exists, skipped", flush=True)
            continue
        clip = run_view(demo, predictor, args.root, v, args.stride, args.limit)
        clip["meta"] = {
            "model": "Hands23 (faster_rcnn_X_101_32x8d_FPN_3x)",
            "hand_thresh": args.hand_thresh,
            "first_obj_thresh": args.obj_thresh,
            "input": "oracle person crop video",
        }
        if args.limit is None:
            dest.write_text(json.dumps(clip, separators=(",", ":")))
        print(
            f"{v}: {clip['sec_per_frame']} s/frame, {rh.summarize(clip)}, "
            f"elapsed {time.time() - t0:.0f} s",
            flush=True,
        )


if __name__ == "__main__":
    main()
