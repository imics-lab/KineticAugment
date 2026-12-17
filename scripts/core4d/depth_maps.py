#!/usr/bin/env python3
"""
Depth Anything V2 small on the full camera frames of every CORE4D view.

Run from the repo root in the objects environment:
    PYTHONPATH=src .venv-objects/bin/python scripts/core4d/depth_maps.py [--views ID ...] [--root data/core4d]

Reuses the model loading and prediction of ``scripts/adl_objects/depth_maps.py`` (same 480x270 raw
relative inverse depth, no per-frame normalisation). Row t is motion frame t (the camera's video
frame aligned to it, ``gt/<seq>.npz`` key ``c<c>_video_frame``; a repeated video frame is predicted
once). Output ``experiments/depth/<view>_depth.npz``: ``inv_depth`` (T, 270, 480) float16 and
``frames`` (T,) the video frame of each row; ``experiments/depth/metrics.json``.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adl_objects"))
import depth_maps as dm  # noqa: E402
from kinetic_augment.augmentations import core4d  # noqa: E402

EXCLUDED = core4d.EXCLUDED_VIEWS


def run_view(state, root, view):
    exp = Path(root) / "experiments"
    gt = np.load(exp / "gt" / f"{view['sequence'].replace('/', '_')}.npz")
    vf = gt[f"c{view['camera']}_video_frame"]
    cap = cv2.VideoCapture(
        str(Path(root) / view["sequence"] / f"camera{view['camera']}" / "color.mp4")
    )
    need = {int(f) for f in vf if f >= 0}
    done, pos, elapsed = {}, -1, 0.0
    last = max(need)
    while pos < last:
        ok, bgr = cap.read()
        if not ok:
            break
        pos += 1
        if pos not in need:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t0 = time.perf_counter()
        done[pos] = dm.predict_safe(state, rgb, pos).astype(np.float16)
        elapsed += time.perf_counter() - t0
    cap.release()
    inv = np.stack([done[int(f)] for f in vf])
    np.savez_compressed(exp / "depth" / f"{view['id']}_depth.npz", inv_depth=inv, frames=vf)
    return {
        "frames": int(len(vf)),
        "predicted": len(done),
        "seconds_per_frame": elapsed / max(len(done), 1),
        "total_seconds": elapsed,
        "temporal_stability": dm.temporal_stability(inv),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default="data/core4d")
    ap.add_argument("--views", nargs="*")
    args = ap.parse_args()
    exp = Path(args.root) / "experiments"
    (exp / "depth").mkdir(parents=True, exist_ok=True)
    views = json.loads((exp / "gt" / "views.json").read_text())
    views = [
        v for v in views if v["id"] not in EXCLUDED and (not args.views or v["id"] in args.views)
    ]
    requested = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    processor, model, device = dm.load_model(requested)
    state = {"processor": processor, "model": model, "device": device, "fallbacks": []}
    out = {}
    t0 = time.time()
    for v in views:
        if (exp / "depth" / f"{v['id']}_depth.npz").exists():
            print(f"{v['id']}: exists, skipped", flush=True)
            continue
        out[v["id"]] = run_view(state, args.root, v)
        print(f"{v['id']}: {out[v['id']]}  elapsed {time.time() - t0:.0f} s", flush=True)
    mp = exp / "depth" / "metrics.json"
    old = json.loads(mp.read_text())["views"] if mp.exists() else {}
    old.update(out)
    mp.write_text(
        json.dumps(
            {
                "model": "depth_anything_v2_small",
                "device": str(state["device"]),
                "cpu_fallback_events": state["fallbacks"],
                "excluded_views": list(EXCLUDED),
                "depth_semantics": "raw relative inverse depth (larger = nearer), 480x270",
                "views": old,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
