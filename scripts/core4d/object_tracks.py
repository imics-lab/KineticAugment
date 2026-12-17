#!/usr/bin/env python3
"""
Object localisation O1 to O4 on the CORE4D views (the ETRI methods, unchanged).

Run from the repo root in the objects environment:
    PYTHONPATH=src .venv-objects/bin/python scripts/core4d/object_tracks.py [--views ID ...]
        [--root data/core4d]

Needs ``experiments/hands23/<view>_RGB_hands23.json`` (`scripts/core4d/run_hands23.py`) and the
landmarks of `run_landmarks.py`. The method code is ``scripts/adl_objects/object_tracks.py``
(imported, so ETRI behaviour and settings are identical: O1 raw Hands23 box, O2 gap filling 15 and
smoothing 5, O3 SAM 2.1 small re-prompted every 10th O1 frame, O4 person-like boxes dropped plus
negative pose points). Only the inputs differ:

- frame t of every array is motion frame t; the video frame fed to SAM 2 is the camera's frame
  aligned to it (``gt/<seq>.npz`` key ``c<c>_video_frame``), via a replacement of ``dump_frames``;
- the person box and the negative points come from the full-frame MediaPipe pose; on frames flagged
  wrong-person (``landmarks/<view>_wrong_person.json``) the pose visibility is zeroed, so O4 sees no
  person there (it never prompts with the other person's body).

Output ``experiments/objects/<view>_tracks.npz`` with the arrays of the ETRI file per side
(``<side>_o1``, ``_o2``, ``_o3_box``, ``_has_mask``, ``_mask_packed``, ``_o1f``, ``_o4_box``,
``_o4_has_mask``, ``_o4_mask_packed``, track ids, prompted flags), ``person_box`` and ``flagged``.
Masks are 270x480, packed like the ETRI masks.
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adl_objects"))
import object_tracks as ot  # noqa: E402

from kinetic_augment.augmentations import objects as ob  # noqa: E402
from kinetic_augment.augmentations import core4d  # noqa: E402

EXCLUDED = core4d.EXCLUDED_VIEWS


class AlignedVideo:
    """A camera video plus the video frame aligned to each motion frame."""

    def __init__(self, path, video_frames):
        self.path, self.vf = path, np.asarray(video_frames)


def dump_aligned(video, start, end, folder, size_wh):
    """Replacement of ``object_tracks.dump_frames``: frames of motion frames [start, end)."""
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    cap = cv2.VideoCapture(str(video.path))
    pos, img = -1, None
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(video.vf[start]))
    pos = int(video.vf[start]) - 1
    for i in range(end - start):
        want = int(video.vf[start + i])
        while pos < want:
            ok, bgr = cap.read()
            if not ok:
                raise RuntimeError(f"cannot read frame {want} of {video.path}")
            pos, img = pos + 1, bgr
        cv2.imwrite(
            str(folder / f"{i:05d}.jpg"), cv2.resize(img, size_wh, interpolation=cv2.INTER_AREA)
        )
    cap.release()


def run_view(view, root, predictor):
    exp = Path(root) / "experiments"
    vid = view["id"]
    gt = np.load(exp / "gt" / f"{view['sequence'].replace('/', '_')}.npz")
    video = AlignedVideo(
        Path(root) / view["sequence"] / f"camera{view['camera']}" / "color.mp4",
        gt[f"c{view['camera']}_video_frame"],
    )
    o1s, contacts, _, _, _, (W, H) = ot.load_hands(vid)
    T = len(contacts["left"])
    flagged = np.zeros(T, bool)
    wp = exp / "landmarks" / f"{vid}_wrong_person.json"
    flagged[json.loads(wp.read_text())["flagged_frames"]] = True
    pose, vis, _ = ot.load_pose(vid, T, W, H)
    vis = np.where(flagged[:, None], 0.0, vis)  # no person on wrong-person frames
    person = np.full((T, 4), np.nan)
    for t in range(T):
        b = ob.person_box(pose[t], vis[t])
        if b is not None:
            person[t] = b
    scale = ot.LONG_SIDE / max(W, H)
    arrays = {}
    for side in ot.SIDES:
        o1 = o1s[side]
        o2, runs = ob.build_o2_runs(o1, ot.GAP, ot.SMOOTH)
        present = ~np.isnan(o1[:, 0])
        person_like = np.zeros(T, bool)
        for t in np.nonzero(present)[0]:
            pb = None if np.isnan(person[t, 0]) else person[t]
            person_like[t] = ob.is_person_like(o1[t], pb)
        o1f = o1.copy()
        o1f[person_like] = np.nan
        o2f, runs4 = ob.build_o2_runs(o1f, ot.GAP, ot.SMOOTH)
        m3, tid3 = ot.run_method(
            predictor, video, o1, o2, runs, (W, H), scale, f"{vid} {side} O3", None, None
        )
        m4, tid4 = ot.run_method(
            predictor, video, o1f, o2f, runs4, (W, H), scale, f"{vid} {side} O4", (pose, vis), None
        )
        box3, has3 = ot.mask_boxes(m3, W)
        box4, has4 = ot.mask_boxes(m4, W)
        arrays.update(
            {
                f"{side}_o1": o1.astype(np.float32),
                f"{side}_o2": o2.astype(np.float32),
                f"{side}_o3_box": box3.astype(np.float32),
                f"{side}_track_id": tid3,
                f"{side}_has_mask": has3,
                f"{side}_mask_packed": ob.pack_masks(m3),
                f"{side}_object_contact": contacts[side],
                f"{side}_o3_prompted": ot.prompted_flags(o1, runs, T),
                f"{side}_o1f": o1f.astype(np.float32),
                f"{side}_o1_person_like": person_like,
                f"{side}_o2f": o2f.astype(np.float32),
                f"{side}_o4_box": box4.astype(np.float32),
                f"{side}_o4_track_id": tid4,
                f"{side}_o4_has_mask": has4,
                f"{side}_o4_mask_packed": ob.pack_masks(m4),
                f"{side}_o4_prompted": ot.prompted_flags(o1f, runs4, T),
            }
        )
    arrays.update(
        {
            "frame_wh": np.array([W, H], np.int32),
            "mask_hw": np.array([ot.MASK_H, ot.MASK_W], np.int32),
            "person_box": person.astype(np.float32),
            "flagged": flagged,
        }
    )
    np.savez_compressed(exp / "objects" / f"{vid}_tracks.npz", **arrays)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default="data/core4d")
    ap.add_argument("--views", nargs="*")
    args = ap.parse_args()
    exp = Path(args.root) / "experiments"
    (exp / "objects").mkdir(parents=True, exist_ok=True)
    ot.HANDS_DIR = exp / "hands23"
    ot.LANDMARK_DIR = exp / "landmarks"
    ot.FRAMES_TMP = exp / "objects" / "_frames"
    ot.dump_frames = dump_aligned
    views = json.loads((exp / "gt" / "views.json").read_text())
    views = [
        v for v in views if v["id"] not in EXCLUDED and (not args.views or v["id"] in args.views)
    ]
    predictor, device = ot.build_predictor()
    print(f"SAM 2 on {device}", flush=True)
    t0 = time.time()
    for v in views:
        dest = exp / "objects" / f"{v['id']}_tracks.npz"
        if dest.exists():
            print(f"{v['id']}: exists, skipped", flush=True)
            continue
        if not (exp / "hands23" / f"{v['id']}_RGB_hands23.json").exists():
            print(f"{v['id']}: no Hands23 json yet, skipped", flush=True)
            continue
        t1 = time.time()
        run_view(v, args.root, predictor)
        print(
            f"{v['id']}: done in {time.time() - t1:.0f} s (elapsed {time.time() - t0:.0f} s)",
            flush=True,
        )
    shutil.rmtree(exp / "objects" / "_frames", ignore_errors=True)


if __name__ == "__main__":
    main()
