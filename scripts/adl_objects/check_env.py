"""Smoke test for ``.venv-objects``: SAM 2.1 small and Depth Anything V2 small.

Run from the repo root: ``.venv-objects/bin/python scripts/adl_objects/check_env.py``.
"""

import os
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import AutoImageProcessor, AutoModelForDepthEstimation  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
VIDEO = ROOT / "data/etri_activity3d/raw/sample/videos/1_RGB.mp4"
SAM2_CKPT = ROOT / "models/sam2/sam2.1_hiera_small.pt"
SAM2_CFG = "configs/sam2.1/sam2.1_hiera_s.yaml"
DEPTH_DIR = ROOT / "models/depth_anything_v2_small"


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def read_frame(path: Path, index: int = 0) -> Image.Image:
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, bgr = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"cannot read frame {index} of {path}")
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()


def main() -> None:
    device = pick_device()
    print(f"device: {device}")

    from sam2.build_sam import build_sam2_video_predictor

    try:
        predictor = build_sam2_video_predictor(SAM2_CFG, str(SAM2_CKPT), device=device)
        sam_device = device
    except Exception as exc:  # fall back to CPU if MPS cannot build the model
        print(f"SAM 2 on {device} failed ({exc}); retrying on cpu")
        sam_device = torch.device("cpu")
        predictor = build_sam2_video_predictor(SAM2_CFG, str(SAM2_CKPT), device=sam_device)
    print(f"SAM 2.1 small video predictor loaded on {sam_device}: {type(predictor).__name__}")

    image = read_frame(VIDEO)
    processor = AutoImageProcessor.from_pretrained(str(DEPTH_DIR))
    model = AutoModelForDepthEstimation.from_pretrained(str(DEPTH_DIR)).to(device).eval()
    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        model(**inputs)  # warm-up
        sync(device)
        start = time.perf_counter()
        depth = model(**inputs).predicted_depth
        sync(device)
        elapsed = time.perf_counter() - start
    print(f"frame size (w, h): {image.size}")
    print(f"depth map shape: {tuple(depth.shape)}")
    print(f"depth time per frame: {elapsed:.3f} s")


if __name__ == "__main__":
    main()
