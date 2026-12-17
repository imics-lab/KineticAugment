"""Per-frame SMPL-X body silhouettes at 480x270, for the object-mask body-leak metric.

Run from the repo root with the main venv:
``PYTHONPATH=src .venv/bin/python scripts/adl_objects/body_silhouettes.py [--clips 1 10]``.

Reads ``data/etri_activity3d/cache/<n>_full.npz`` (the whole-body fit), poses the mesh with
``pose_mesh``, projects it with the fit's camera and fills the triangles. Writes
``data/etri_activity3d/experiments/objects/<n>_body_sil.npz`` with ``sil_packed`` (T, 16200) uint8
(packed like the object masks), ``valid`` (T,) bool (the fit's ``body_ok``) and ``mask_hw``.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from kinetic_augment.augmentations.objects import pack_masks
from kinetic_augment.body_model.assembly import pose_mesh
from kinetic_augment.body_model.face_pipeline import load_face_models

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data/etri_activity3d/cache"
OUT = ROOT / "data/etri_activity3d/experiments/objects"
MASK_W, MASK_H = 480, 270
CLIPS = (1, 10, 24, 29)


def project(vertices, camera_scale, frame_scale, offset):
    """Normalised image coordinates of mesh vertices (N, 2)."""
    return camera_scale * frame_scale * vertices[:, :2] + offset


def silhouette(xy_norm, faces):
    """Fill the projected triangles into a (MASK_H, MASK_W) bool image."""
    px = np.rint(xy_norm * np.array([MASK_W, MASK_H])).astype(np.int32)
    img = np.zeros((MASK_H, MASK_W), np.uint8)
    tri = px[faces]  # (F, 3, 2)
    cv2.fillPoly(img, list(tri), 1)
    return img.astype(bool)


def run_clip(clip, skeleton):
    z = np.load(CACHE / f"{clip}_full.npz")
    T = len(z["rotations"])
    faces = np.asarray(skeleton.model.faces, np.int64)
    sil = np.zeros((T, MASK_H, MASK_W), bool)
    for t in range(T):
        if not z["body_ok"][t]:
            continue
        mesh = pose_mesh(skeleton, z["rotations"][t], z["betas"], z["transl"][t])
        xy = project(
            mesh.vertices, z["camera_scale"], z["camera_frame_scale"][t], z["camera_offset"][t]
        )
        sil[t] = silhouette(xy, faces)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT / f"{clip}_body_sil.npz",
        sil_packed=pack_masks(sil),
        valid=z["body_ok"].astype(bool),
        mask_hw=np.array([MASK_H, MASK_W], np.int32),
    )
    print(f"clip {clip}: {int(z['body_ok'].sum())}/{T} frames with a silhouette", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", type=int, nargs="*", default=list(CLIPS))
    args = ap.parse_args()
    skeleton = load_face_models(str(ROOT / "models")).skeleton
    for clip in args.clips:
        run_clip(clip, skeleton)


if __name__ == "__main__":
    main()
