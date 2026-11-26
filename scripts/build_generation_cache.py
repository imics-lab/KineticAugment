#!/usr/bin/env python3
"""
Cache MediaPipe landmarks for a folder of sign videos (generate-check-fix loop).

Writes `<out>/<clip>_hands.npz` in the `HandClip` layout
(`body_model.hand_observations.load_hand_clip`) using
`extract_hand_landmarks.extract_all`. The body comes from the file's `pose_world` and
`pose_visibility` fields, so no separate `_world.npz` is needed. Clips that already
have a cache file are skipped, so the script can be re-run to resume.

Usage:
    python scripts/build_generation_cache.py
    python scripts/build_generation_cache.py --videos <dir> --out <dir>
"""

import argparse
from pathlib import Path

VIDEO_DIR = Path("data/metsis_new_unseen_sign_videos")
OUTPUT_DIR = Path("data/generation_cache")


def missing_videos(video_dir: Path, cache_dir: Path) -> list:
    """Sorted `.mp4` files in `video_dir` with no `<stem>_hands.npz` in `cache_dir`."""
    video_dir, cache_dir = Path(video_dir), Path(cache_dir)
    return [
        video
        for video in sorted(video_dir.glob("*.mp4"))
        if not (cache_dir / f"{video.stem}_hands.npz").exists()
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--videos", type=Path, default=VIDEO_DIR)
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    import extract_hand_landmarks  # sibling script; heavy imports (cv2, mediapipe)

    todo = missing_videos(args.videos, args.out)
    if not todo:
        print(f"Nothing to do: every video in {args.videos} is cached in {args.out}")
        return
    extract_hand_landmarks.extract_all(todo, args.out)
    print(f"\nWrote {len(todo)} files to {args.out}/*_hands.npz")


if __name__ == "__main__":
    main()
