"""Per-frame Depth Anything V2 small inverse depth for the ETRI sample clips.

Run from the repo root: ``.venv-objects/bin/python scripts/adl_objects/depth_maps.py``.

Output (git-ignored) in ``data/etri_activity3d/experiments/depth/``: ``<n>_depth.npz`` with
``inv_depth`` (T, 270, 480) float16 and ``frames`` (T,) int, ``metrics.json`` and review JPEGs.
Depth is raw relative inverse depth (larger = nearer), with no per-frame normalisation.
"""

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import AutoImageProcessor, AutoModelForDepthEstimation  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
VIDEO_DIR = ROOT / "data/etri_activity3d/raw/sample/videos"
OUT_DIR = ROOT / "data/etri_activity3d/experiments/depth"
DEPTH_DIR = ROOT / "models/depth_anything_v2_small"
CLIPS = (1, 10, 24, 29)
OUT_W, OUT_H = 480, 270


def sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()


def load_model(device: torch.device):
    processor = AutoImageProcessor.from_pretrained(str(DEPTH_DIR))
    try:
        model = AutoModelForDepthEstimation.from_pretrained(str(DEPTH_DIR)).to(device).eval()
        probe = processor(images=Image.new("RGB", (64, 64)), return_tensors="pt").to(device)
        with torch.no_grad():
            model(**probe)
    except Exception as exc:  # fall back to CPU if MPS cannot run the model
        print(f"depth model on {device} failed ({exc}); retrying on cpu")
        device = torch.device("cpu")
        model = AutoModelForDepthEstimation.from_pretrained(str(DEPTH_DIR)).to(device).eval()
    return processor, model, device


def predict_safe(state: dict, rgb: np.ndarray, frame: int = -1) -> np.ndarray:
    """Predict one frame; on RuntimeError move the model to cpu, retry, and record the fallback."""
    try:
        return predict(state["processor"], state["model"], state["device"], rgb)
    except RuntimeError as exc:
        if state["device"].type == "cpu":
            raise
        print(f"depth predict on {state['device']} failed ({exc}); moving model to cpu")
        state["fallbacks"].append(
            {
                "stage": "frame",
                "frame": frame,
                "from": str(state["device"]),
                "error": str(exc)[:300],
            }
        )
        state["device"] = torch.device("cpu")
        state["model"] = state["model"].to(state["device"])
        return predict(state["processor"], state["model"], state["device"], rgb)


def predict(processor, model, device, rgb: np.ndarray) -> np.ndarray:
    inputs = processor(images=Image.fromarray(rgb), return_tensors="pt").to(device)
    with torch.no_grad():
        depth = model(**inputs).predicted_depth[None]  # (1, 1, h, w)
        depth = torch.nn.functional.interpolate(
            depth, size=(OUT_H, OUT_W), mode="bilinear", align_corners=False
        )
    sync(device)
    return depth[0, 0].float().cpu().numpy()


def temporal_stability(inv_depth: np.ndarray) -> dict:
    """Median abs frame-to-frame change of the per-frame median, relative to its median value."""
    med = np.median(inv_depth.reshape(len(inv_depth), -1).astype(np.float32), axis=1)
    delta = float(np.median(np.abs(np.diff(med)))) if len(med) > 1 else 0.0
    level = float(np.median(med))
    return {
        "median_abs_change": delta,
        "median_level": level,
        "relative_change": delta / level if level else None,
    }


def colorize(depth: np.ndarray) -> np.ndarray:
    lo, hi = float(depth.min()), float(depth.max())
    norm = ((depth - lo) / max(hi - lo, 1e-6) * 255).astype(np.uint8)
    return cv2.cvtColor(cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)


def save_review(n: int, frames_rgb: list, depths: list, idx: list) -> Path:
    rows = []
    for rgb, d, i in zip(frames_rgb, depths, idx):
        small = cv2.resize(rgb, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)
        row = np.concatenate([small, colorize(d)], axis=1)
        cv2.putText(
            row, f"clip {n} frame {i}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
        )
        rows.append(row)
    path = OUT_DIR / f"{n}_depth_review.jpg"
    cv2.imwrite(
        str(path),
        cv2.cvtColor(np.concatenate(rows, axis=0), cv2.COLOR_RGB2BGR),
        [cv2.IMWRITE_JPEG_QUALITY, 90],
    )
    return path


def run_clip(n: int, state: dict, max_frames: int = 0) -> dict:
    cap = cv2.VideoCapture(str(VIDEO_DIR / f"{n}_RGB.mp4"))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_frames:
        total = min(total, max_frames)
    review_idx = {total // 6, total // 2, (5 * total) // 6}
    maps, kept, review_rgb, review_depth, review_ids = [], [], [], [], []
    elapsed = 0.0
    i = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        start = time.perf_counter()
        d = predict_safe(state, rgb, i)
        elapsed += time.perf_counter() - start
        maps.append(d.astype(np.float16))
        kept.append(i)
        if i in review_idx:
            review_rgb.append(rgb)
            review_depth.append(d)
            review_ids.append(i)
        i += 1
        if max_frames and i >= max_frames:
            break
    cap.release()
    inv = np.stack(maps)
    np.savez_compressed(OUT_DIR / f"{n}_depth.npz", inv_depth=inv, frames=np.array(kept))
    review = save_review(n, review_rgb, review_depth, review_ids)
    stats = {
        "frames": len(kept),
        "seconds_per_frame": elapsed / max(len(kept), 1),
        "total_seconds": elapsed,
        "inv_depth_shape": list(inv.shape),
        "inv_depth_range": [float(inv.min()), float(inv.max())],
        "temporal_stability": temporal_stability(inv),
        "review_jpeg": str(review.relative_to(ROOT) if review.is_relative_to(ROOT) else review),
    }
    print(f"clip {n}: {stats}")
    return stats


def main() -> None:
    global OUT_DIR
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--clips", type=int, nargs="*", default=list(CLIPS))
    parser.add_argument("--max-frames", type=int, default=0, help="limit frames per clip (test)")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    OUT_DIR = args.out_dir
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    requested = device
    processor, model, device = load_model(requested)
    print(f"device: {device}")
    state = {"processor": processor, "model": model, "device": device, "fallbacks": []}
    if device != requested:
        state["fallbacks"].append(
            {"stage": "load", "frame": None, "from": str(requested), "error": "load probe failed"}
        )
    clips = {str(n): run_clip(n, state, args.max_frames) for n in args.clips}
    metrics = {
        "model": "depth_anything_v2_small",
        "device": str(state["device"]),
        "cpu_fallback_events": state["fallbacks"],
        "cpu_fallback_happened": bool(state["fallbacks"]),
        "depth_semantics": (
            "raw relative inverse depth (larger = nearer), bilinear resize to 480x270, "
            "no per-frame normalisation"
        ),
        "methods_compared": ["depth_anything_v2_small"],
        "verdict": "needs owner review",
        "verdict_reason": "depth quality judged visually; metric alignment tested in Task 5",
        "clips": clips,
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"wrote {OUT_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
