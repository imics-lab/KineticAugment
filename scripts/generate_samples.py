#!/usr/bin/env python3
"""
Generate augmented samples with a manifest, for `validate_samples.py`.

Each clip is fitted the way `augment_week4_trials.py` does (signing span, V1.3 round trip, weak
camera), then `--variants` samples of it are written into the run directory with their manifest
records (`sources/`, `samples/`, `manifest.jsonl`).

Usage (from the repo root):
    .venv/bin/python scripts/generate_samples.py --profile configs/slr_week4_default.yaml \
        --clips 01991 --landmark-dir data/test_output --out runs/demo --variants 2 --base-seed 7

Reads <landmark-dir>/<clip>_hands.npz and <clip>_face.npz.
"""

import argparse
import os
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("GLOG_minloglevel", "3")

from augment_face_trials import signing_span  # noqa: E402

from kinetic_augment.augmentations.clip import clip_from_result  # noqa: E402
from kinetic_augment.augmentations.profile import load_profile  # noqa: E402
from kinetic_augment.augmentations.scene import fit_clip_camera  # noqa: E402
from kinetic_augment.body_model.face_observations import load_face_clip  # noqa: E402
from kinetic_augment.body_model.face_pipeline import load_face_models, run_clip  # noqa: E402
from kinetic_augment.body_model.hand_observations import load_hand_clip  # noqa: E402
from kinetic_augment.validation.manifest import generate_run  # noqa: E402


def fit_clip(clip_id, landmark_dir, models):
    """The clip's `ClipData` with its weak camera, or None when no frame has both arms."""
    hands = load_hand_clip(landmark_dir / f"{clip_id}_hands.npz")
    face = load_face_clip(landmark_dir / f"{clip_id}_face.npz")
    span = signing_span(hands)
    if span is None:
        return None
    result = run_clip(hands, face, models, frames=span)
    skeleton = models.skeleton
    clip = clip_from_result(clip_id, result, hands, face, skeleton)
    camera = fit_clip_camera(clip, hands, skeleton, frames=result.frames, face=face)
    return clip.replace(camera=camera)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--clips", nargs="+", required=True)
    parser.add_argument("--landmark-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="run directory")
    parser.add_argument("--variants", type=int, default=1)
    parser.add_argument("--base-seed", type=int, default=0)
    parser.add_argument("--model-dir", default="models")
    args = parser.parse_args()

    profile = load_profile(args.profile)
    models = load_face_models(args.model_dir)
    clips = []
    for clip_id in args.clips:
        clip = fit_clip(clip_id, args.landmark_dir, models)
        if clip is None:
            print(f"[{clip_id}] skipped: no frame with both arms observed")
            continue
        clips.append(clip)
    if not clips:
        raise SystemExit("no clip could be fitted")
    records = generate_run(
        clips,
        profile,
        models.skeleton,
        args.out,
        args.base_seed,
        args.variants,
        profile_path=args.profile,
        landmarks_dir=str(args.landmark_dir),
    )
    print(f"wrote {len(records)} sample(s) to {args.out}")


if __name__ == "__main__":
    main()
