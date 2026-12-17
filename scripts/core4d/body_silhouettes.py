#!/usr/bin/env python3
"""
Fitted-body silhouettes of the CORE4D views, for the ETRI proxy body-leak metric.

Run from the repo root (main venv, after `body_fit.py`):
    PYTHONPATH=src .venv/bin/python scripts/core4d/body_silhouettes.py [--views ID ...]
        [--root data/core4d]

Same silhouettes as ``scripts/adl_objects/body_silhouettes.py`` (its ``project`` and ``silhouette``
functions, 480x270): the full-mode fit cache ``experiments/body/<view>_full.npz`` is posed with
``pose_mesh`` and projected with the fit's camera (normalised full-frame coordinates). Only the
mask frames (motion frame 3k) are drawn. Output ``experiments/objects/<view>_body_sil.npz``:
``sil_packed`` (M, 16200) uint8, ``valid`` (M,) bool (the fit's ``body_ok``), ``mask_frames`` (M,).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adl_objects"))
import body_silhouettes as bs  # noqa: E402

from kinetic_augment.augmentations import core4d  # noqa: E402
from kinetic_augment.augmentations.objects import pack_masks  # noqa: E402
from kinetic_augment.body_model.assembly import pose_mesh  # noqa: E402
from kinetic_augment.body_model.face_pipeline import load_face_models  # noqa: E402

EXCLUDED = core4d.EXCLUDED_VIEWS


def run_view(skeleton, root, view):
    exp = Path(root) / "experiments"
    gt = np.load(exp / "gt" / f"{view['sequence'].replace('/', '_')}.npz")
    mask_frames = gt["mask_frames"]
    z = np.load(exp / "body" / f"{view['id']}_full.npz")
    faces = np.asarray(skeleton.model.faces, np.int64)
    sil = np.zeros((len(mask_frames), bs.MASK_H, bs.MASK_W), bool)
    valid = np.zeros(len(mask_frames), bool)
    for k, t in enumerate(mask_frames):
        if t >= len(z["body_ok"]) or not z["body_ok"][t]:
            continue
        mesh = pose_mesh(skeleton, z["rotations"][t], z["betas"], z["transl"][t])
        xy = bs.project(
            mesh.vertices, z["camera_scale"], z["camera_frame_scale"][t], z["camera_offset"][t]
        )
        sil[k] = bs.silhouette(xy, faces)
        valid[k] = True
    np.savez_compressed(
        exp / "objects" / f"{view['id']}_body_sil.npz",
        sil_packed=pack_masks(sil),
        valid=valid,
        mask_frames=mask_frames,
    )
    print(
        f"{view['id']}: {int(valid.sum())}/{len(valid)} mask frames with a silhouette", flush=True
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default="data/core4d")
    ap.add_argument("--views", nargs="*")
    args = ap.parse_args()
    exp = Path(args.root) / "experiments"
    (exp / "objects").mkdir(parents=True, exist_ok=True)
    views = json.loads((exp / "gt" / "views.json").read_text())
    views = [
        v for v in views if v["id"] not in EXCLUDED and (not args.views or v["id"] in args.views)
    ]
    skeleton = load_face_models(str(Path(__file__).resolve().parents[2] / "models")).skeleton
    for v in views:
        run_view(skeleton, args.root, v)


if __name__ == "__main__":
    main()
