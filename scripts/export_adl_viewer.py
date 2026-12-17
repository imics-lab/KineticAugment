#!/usr/bin/env python3
"""
Export the CORE4D ground truth and every extraction method's output for the ADL viewer.

Run from the repo root:
    PYTHONPATH=src nice -n 10 .venv/bin/python scripts/export_adl_viewer.py
        [--views ID ...] [--out demo/adl_viewer/data] [--skip-video] [--force]

``--etri`` adds the four ETRI-Activity3D clips (``etri_1``, ``etri_10``, ``etri_24``, ``etri_29``: no
ground truth, full-frame 2D, MediaPipe-world 3D); see ``export_etri_clip``. CORE4D output is unchanged.

Writes ``<out>/index.json``, ``<out>/views/<id>.json`` (all 32 CORE4D views), ``<out>/objects/<name>.json``
(GT object meshes) and ``<out>/videos/<id>.mp4`` (the person crop, 540x540 H.264). The output folder
is git-ignored (dataset video, SMPL-X-derived joints).

Conventions (see ``.superpowers/sdd/2026-12-14-adl-viewer/shared-context.md`` for the schema):

- 3D is camera frame (OpenCV axes), root-relative, integer millimetres. The root is the mid-hip
  ((J1 + J2) / 2, as ``core4d.mpjpe_root_relative``) of each body's own skeleton: GT things are
  relative to the GT root, fits and estimates to the fitted root (``fit_root``), exactly as scored.
- 2D overlays are in the crop video's normalised coordinates: full-frame pixel p maps to
  ``(p - [x0, y0]) / side`` with the per-frame crop box of ``crops/<view>_crop.json``.
- GT object pose: a model-frame vertex v is at ``R @ (v - centre_model) + centre`` in the camera frame
  (``c{k}_obj_rot``, ``c{k}_obj_centre``); the exported mesh is already shifted by ``centre_model``,
  so the viewer poses it with ``R @ v + centre``. ``pose_check`` records the projected-box test.
- R1 / R2 / R3 / R4 are root-relative to the fitted root. R2 is the lifted cloud's centroid (what the
  scoring used); ``R2_gtk`` is the GT-intrinsics diagnostic lift in the true camera frame, relative to
  the GT root.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "core4d"))

FRAME_W, FRAME_H = 1920, 1080
MID_HIP = (1, 2)
SIDES = ("left", "right")
VARIANTS = ("o3", "o4fb")
CONTACT_METHODS = ("C1", "C1_any", "C2", "C3", "C3_3D", "C4", "C4_alt")
BOX_NAMES = {"O1": "o1", "O2": "o2", "O3": "o3_box", "O4": "o4_box"}
B_VARIANTS = {
    "b1_one_euro": "b1_one_euro",
    "b2_head_clamp": "b2_head_clamp",
    "b3_foot_pin": "b3_foot_pin",
}
MAX_FACES = 3000
VIDEO_SIZE = 540
ETRI_DIR = Path("data/etri_activity3d")
ETRI_VIDEO_DIR = Path("demo/etri_viewer/clips")
ETRI_FRAME_W, ETRI_FRAME_H = 1920, 1080
ETRI_VIDEO_W = 960
# Activities from docs/ETRI_Hands23_vs_MediaPipe.md ("Finding hands" table).
ETRI_CLIPS = {
    "1": "Eating at a table, seated",
    "10": "Standing at a bathroom sink",
    "24": "Wiping the floor, kneeling",
    "29": "Hanging laundry on a rack",
}
# ETRI object source -> schema key. ETRI has no "O4 with O2 fallback" variant: its O4 (mask track)
# goes under "o4fb", and the ETRI contact methods (O4 mask, O2 box where no mask) also go there.
ETRI_SOURCES = {"o3": "o3", "o4": "o4fb"}
MIN_R4_FRAMES = 5
EXCLUDED_REASON = "wrong person: the crop follows the other person (see the wrong-person flags)"

# MediaPipe pose and hand drawing edges (the standard connection lists).
MP_POSE_EDGES = [
    [0, 1], [1, 2], [2, 3], [3, 7], [0, 4], [4, 5], [5, 6], [6, 8], [9, 10], [11, 12],
    [11, 13], [13, 15], [15, 17], [15, 19], [15, 21], [17, 19], [12, 14], [14, 16], [16, 18],
    [16, 20], [16, 22], [18, 20], [11, 23], [12, 24], [23, 24], [23, 25], [24, 26], [25, 27],
    [26, 28], [27, 29], [28, 30], [29, 31], [30, 32], [27, 31], [28, 32],
]  # fmt: skip
MP_HAND_EDGES = [
    [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11],
    [11, 12], [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17], [17, 18], [18, 19],
    [19, 20],
]  # fmt: skip
HAND_JOINTS = {
    "left_wrist": 20,
    "right_wrist": 21,
    "left_hand": list(range(25, 40)),
    "right_hand": list(range(40, 55)),
}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------------------------
# Pure helpers (tested without model files)
# --------------------------------------------------------------------------------------------
def crop_norm(points_px, boxes_xyxy, side):
    """
    Full-frame pixels -> the crop video's [0, 1] coordinates, ``(p - [x0, y0]) / side``.

    ``points_px`` is (T, ..., 2) and ``boxes_xyxy`` (T, 4): each frame uses its own box.
    """
    p = np.asarray(points_px, dtype=np.float64)
    b = np.asarray(boxes_xyxy, dtype=np.float64)
    origin = b[:, :2].reshape((len(b),) + (1,) * (p.ndim - 2) + (2,))
    return (p - origin) / float(side)


def crop_norm_box(boxes_px, boxes_xyxy, side):
    """Boxes (T, 4) as x0, y0, x1, y1 in full-frame pixels -> crop-normalised (T, 4)."""
    b = np.asarray(boxes_px, dtype=np.float64)
    return crop_norm(b.reshape(len(b), 2, 2), boxes_xyxy, side).reshape(len(b), 4)


def root_of(joints):
    """Mid-hip of (..., J, 3) joints, shape (..., 1, 3)."""
    j = np.asarray(joints, dtype=np.float64)
    return j[..., list(MID_HIP), :].mean(axis=-2, keepdims=True)


def root_relative(joints, root=None):
    """Subtract the skeleton's own mid-hip (or the given root) from (..., J, 3) joints."""
    j = np.asarray(joints, dtype=np.float64)
    return j - (root_of(j) if root is None else np.asarray(root, dtype=np.float64))


def to_list(a, decimals=None, mm=False):
    """
    Nested lists with NaN / inf -> None. ``mm=True`` converts metres to integer millimetres;
    otherwise ``decimals`` rounds floats (None leaves them). Bool arrays stay bool.
    """
    a = np.asarray(a)
    if a.dtype == bool:
        return a.tolist()
    a = a.astype(np.float64)
    bad = ~np.isfinite(a)
    if mm:
        out = np.rint(np.where(bad, 0.0, a) * 1000.0).astype(np.int64).astype(object)
    elif decimals is not None:
        out = np.round(np.where(bad, 0.0, a), decimals).astype(object)
    else:
        out = np.where(bad, 0.0, a).astype(object)
    out[bad] = None
    return out.tolist()


def rows_or_null(a, decimals=4):
    """(T, k) rows as lists; a row with any non-finite entry becomes None (``(T, 4)`` boxes)."""
    a = np.asarray(a, dtype=np.float64)
    ok = np.isfinite(a).all(axis=-1)
    rows = to_list(a, decimals)
    return [r if ok[i] else None for i, r in enumerate(rows)]


def hands_or_null(hands, present):
    """(T, 2, 21, 2) hand landmarks as nested lists; ``[t][h]`` is None where the hand is absent."""
    h = np.asarray(hands, dtype=np.float64)
    p = np.asarray(present, dtype=bool)
    rows = to_list(h, 4)
    return [[rows[t][k] if p[t, k] else None for k in range(h.shape[1])] for t in range(len(h))]


def json_size_bytes(obj):
    return len(json.dumps(obj, separators=(",", ":")).encode())


def dump_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, separators=(",", ":")))
    return path.stat().st_size


def view_title(view, obj_name):
    return "%s seq %s, camera %d, person %d, %s" % (
        view["sequence"].split("/")[0],
        view["sequence"].split("/")[1],
        view["camera"],
        view["person"],
        obj_name,
    )


def index_entry(view_json):
    """The ``index.json`` row of an exported view."""
    return {
        "id": view_json["id"],
        "dataset": view_json["dataset"],
        "title": view_json["title"],
        "action": view_json["action"],
        "object": view_json["object"],
        "T": view_json["T"],
        "excluded": view_json["excluded"],
    }


def mesh_json(vertices_m, faces, centre_model=None, max_faces=MAX_FACES):
    """
    ``{"vertices": [[x, y, z] ...], "faces": [[a, b, c] ...]}`` in millimetres (0.1 mm), centred on
    the model-frame box centre when ``centre_model`` is given, decimated to ``max_faces`` triangles.
    """
    v = np.asarray(vertices_m, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if len(f) > max_faces:
        import fast_simplification

        v, f = fast_simplification.simplify(
            v.astype(np.float32), f.astype(np.int32), target_reduction=1.0 - max_faces / len(f)
        )
        v, f = np.asarray(v, dtype=np.float64), np.asarray(f, dtype=np.int64)
    if centre_model is not None:
        v = v - np.asarray(centre_model, dtype=np.float64)
    return {"vertices": np.round(v * 1000.0, 1).tolist(), "faces": f.tolist()}


def box_mesh(extents_m):
    """A 12-triangle box mesh (metres) centred on the origin, the fallback for a missing model."""
    h = np.asarray(extents_m, dtype=np.float64) / 2.0
    corners = np.array(
        [[sx * h[0], sy * h[1], sz * h[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    )
    faces = [
        [0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
        [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3],
    ]  # fmt: skip
    return corners, np.array(faces)


def project_box_norm(points_cam, K):
    """Tight 2D box of camera-frame points, normalised by the full frame: x0, y0, x1, y1."""
    p = np.asarray(points_cam, dtype=np.float64)
    u = K[0, 0] * p[:, 0] / p[:, 2] + K[0, 2]
    w = K[1, 1] * p[:, 1] / p[:, 2] + K[1, 2]
    return np.array([u.min() / FRAME_W, w.min() / FRAME_H, u.max() / FRAME_W, w.max() / FRAME_H])


def pose_candidates(verts, centre_model, rot, centre):
    """The pose conventions tried against the GT mask boxes, name -> camera-frame vertices."""
    return {
        "R(v-c_model)+t": (verts - centre_model) @ rot.T + centre,
        "R(v)+t": verts @ rot.T + centre,
        "R^T(v-c_model)+t": (verts - centre_model) @ rot + centre,
    }


def check_mesh_pose(verts, centre_model, rot, centre, mask_frames, gt_boxes, K, max_frames=12):
    """
    Project the posed GT mesh on mask frames and compare its 2D box with the GT mask box.

    Returns ``{convention: median max-abs coordinate error (normalised units)}`` over up to
    ``max_frames`` mask frames with a finite box. The mask box is tight to the visible mask, so
    occlusion makes it smaller than the full mesh box: errors of 0.01 to 0.03 are expected, a wrong
    convention gives several times that.
    """
    ks = [k for k in range(len(mask_frames)) if np.isfinite(gt_boxes[k]).all()]
    ks = ks[:: max(1, len(ks) // max_frames)][:max_frames]
    errs = {}
    for k in ks:
        t = int(mask_frames[k])
        for name, p in pose_candidates(verts, centre_model, rot[t], centre[t]).items():
            if (p[:, 2] <= 0).any():
                continue
            e = np.abs(project_box_norm(p, K) - gt_boxes[k]).max()
            errs.setdefault(name, []).append(e)
    return {n: float(np.median(v)) for n, v in errs.items()}


def frame_norm(points_px, width, height):
    """Full-frame pixels (..., 2) -> the frame's [0, 1] coordinates (ETRI has no crop)."""
    return np.asarray(points_px, dtype=np.float64) / np.array([width, height], dtype=np.float64)


def frame_norm_box(boxes_px, width, height):
    """Boxes (T, 4) as x0, y0, x1, y1 in full-frame pixels -> frame-normalised (T, 4)."""
    b = np.asarray(boxes_px, dtype=np.float64)
    return b / np.array([width, height, width, height], dtype=np.float64)


def etri_title(clip_id, action):
    return "ETRI clip %s: %s" % (clip_id, action)


def r4_world(r4_trans, track, wrist_side, valid, in_grasp, wrist_rot, wrist_pos):
    """
    World position of the R4 object (rigid in the grasping wrist's frame), per frame.

    ``object_3d.py`` stores only the per-frame wrist-frame offset (``r4_trans``); the CORE4D export
    (``scripts/core4d/object_3d.py``) instead carries the median offset of each track (in-grasp
    frames, or every valid frame when fewer than ``MIN_R4_FRAMES``) back to world through the
    wrist pose, ``offset @ R_wrist.T + p_wrist``. This does the same for ETRI. ``wrist_rot`` and
    ``wrist_pos`` are ``{0: left, 1: right}`` (T, 3, 3) / (T, 3); NaN where undefined.
    """
    T = len(r4_trans)
    out = np.full((T, 3), np.nan)
    for k in sorted(set(int(x) for x in np.unique(track)) - {-1}):
        ts = np.flatnonzero(track == k)
        sides = wrist_side[ts][wrist_side[ts] >= 0].astype(int)
        widx = int(np.bincount(sides).argmax()) if len(sides) else -1
        if widx < 0:
            continue
        sel = in_grasp[ts] & valid[ts]
        sel = sel if sel.sum() >= MIN_R4_FRAMES else valid[ts]
        if not sel.any():
            continue
        off = np.nanmedian(r4_trans[ts][sel], axis=0)
        for t in ts:
            out[t] = off @ wrist_rot[widx][t].T + wrist_pos[widx][t]
    return out


# --------------------------------------------------------------------------------------------
# Per-view assembly
# --------------------------------------------------------------------------------------------
def excluded_set():
    from kinetic_augment.augmentations import core4d

    return set(core4d.EXCLUDED_VIEWS)


def load_cache_clip(path):
    """A minimal clip (what `FitCtx` and the corrections read) from a ``body/<view>_<mode>.npz``."""
    from kinetic_augment.augmentations import etri

    c = etri.load_cache(path)
    return SimpleNamespace(
        rotations=c["rotations"],
        transl=c["transl"],
        rest_joints=c["rest_joints"],
        fps=float(c["fps"]),
        pose_world=c["pose_world"],
    )


def load_optional(path):
    """An npz, or None when the view has no such file (the wrong-person view has no tracks)."""
    return np.load(path) if Path(path).exists() else None


def body_arrays(exp, view, models, up_cam):
    """Camera-frame joint arrays of every method, root-relative mm (T x J x 3 lists)."""
    import body_fit as bfit

    full = load_cache_clip(exp / "body" / f"{view['id']}_full.npz")
    arms = load_cache_clip(exp / "body" / f"{view['id']}_arms.npz")
    ctx, ctx_a = bfit.FitCtx(models, full), bfit.FitCtx(models, arms)
    var, pos, _ = bfit.method_positions(ctx, ctx_a, up_cam, full.pose_world)
    full55 = ctx.joints(*var["full"])[0]
    out = {"full": full55}
    out["arms"] = pos["arms"]
    out["mediapipe"] = pos["mediapipe"]
    for key, method in B_VARIANTS.items():
        out[key] = pos[method]
    return out


def view_metrics(exp, vid, contact, gt_h):
    """Small per-view numbers from the four ``metrics.json`` files, each with its source key."""
    out = {}
    body = json.loads((exp / "body" / "metrics.json").read_text())
    row = next((r for r in body["views"] if r["view"] == vid), None)
    if row is not None and "groups" in row:
        med = {
            m: {
                s: row["groups"][m][s]["root"]["median"]
                for s in ("P8", "P12", "P22")
                if s in row["groups"].get(m, {})
            }
            for m in row["groups"]
        }
        out["body"] = {
            "source": "body/metrics.json views[view]",
            "frames": row["frames"],
            "flagged": row["flagged"],
            "scored": row["scored"],
            "camera_pitch_deg": row["camera_pitch_deg"],
            "root_mpjpe_median_mm": med,
        }
    objs = json.loads((exp / "objects" / "metrics.json").read_text())["views"].get(vid)
    if objs is not None and "O1" in objs:
        out["objects"] = {
            "source": "objects/metrics.json views[view]",
            "mask_frames": objs["mask_frames"],
            **{
                k: {f: objs[k].get(f) for f in ("recall", "median_iou_all", "verdict")}
                for k in ("O1", "O2", "O3", "O4")
            },
        }
    if gt_h is not None:
        out["contact"] = {
            "source": "contact/<view>_contact.npz gt_h",
            "gt_positive_rate": float(np.asarray(gt_h, dtype=bool).mean()),
        }
    return out


def export_view(view, root, models, out, skip_video, mesh_cache, quiet=False):
    """Build one view's JSON (and its mesh, video). Returns the view dict."""
    from kinetic_augment.augmentations import core4d

    vid = view["id"]
    exp = Path(root) / "experiments"
    out = Path(out)
    p, c = view["person"] - 1, view["camera"]
    date = view["sequence"].split("/")[0]
    gt = np.load(exp / "gt" / f"{view['sequence'].replace('/', '_')}.npz")
    crop = json.loads((exp / "crops" / f"{vid}_crop.json").read_text())
    boxes, side = np.asarray(crop["boxes_xyxy"], dtype=np.float64), float(crop["side"])
    lm = np.load(exp / "landmarks" / f"{vid}_RGB_hands.npz")
    tr = load_optional(exp / "objects" / f"{vid}_tracks.npz")
    o3d = load_optional(exp / "objects3d" / f"{vid}_objects3d.npz")
    ct = load_optional(exp / "contact" / f"{vid}_contact.npz")
    flagged_json = json.loads((exp / "landmarks" / f"{vid}_wrong_person.json").read_text())
    K, w2c = core4d.load_cameras(root, date)[c]

    gt_joints = gt[f"c{c}_joints_cam"][:, p]  # (T, 55, 3)
    T = len(gt_joints)
    assert len(boxes) == T, (vid, len(boxes), T)
    flagged = np.zeros(T, bool)
    flagged[flagged_json["flagged_frames"]] = True
    obj_name = str(gt["obj_name"])
    excluded = vid in excluded_set()

    def n2(a):  # full-frame pixels -> crop-normalised
        return crop_norm(a, boxes, side)

    # ---- 2D
    pose_px = lm["pose_image"][..., :2].astype(np.float64) * [FRAME_W, FRAME_H]
    hands_px = lm["image"][..., :2].astype(np.float64) * [FRAME_W, FRAME_H]
    present = lm["present"].astype(bool)
    hands_n = n2(hands_px)
    hands_n[~present] = np.nan
    mf = gt["mask_frames"]
    gt_box_n = crop_norm_box(
        gt[f"c{c}_obj_box"] * [FRAME_W, FRAME_H, FRAME_W, FRAME_H], boxes[mf], side
    )
    gt_obj_box = {
        str(int(mf[k])): to_list(gt_box_n[k], 4)
        for k in range(len(mf))
        if np.isfinite(gt_box_n[k]).all() and int(mf[k]) < T
    }
    box_tracks = None
    if tr is not None:
        box_tracks = {
            s: {
                n: rows_or_null(crop_norm_box(tr[f"{s}_{k}"], boxes, side))
                for n, k in BOX_NAMES.items()
            }
            for s in SIDES
        }
    uv = gt[f"c{c}_joints_uv"]
    two_d = {
        "mp_pose": to_list(n2(pose_px), 4),
        "mp_hands": hands_or_null(hands_n, present),
        "gt_joints": to_list(n2(uv[:, p]), 4),
        "gt_other_person": to_list(n2(uv[:, 1 - p, :22]), 4),
        "gt_obj_box": gt_obj_box or None,
        "person_box": (
            None if tr is None else rows_or_null(crop_norm_box(tr["person_box"], boxes, side))
        ),
        "boxes": box_tracks,
        "h23_class": None if ct is None else ct["h23_class"].astype(str).tolist(),
    }

    # ---- 3D bodies
    up_cam = w2c[:3, :3] @ np.array([0.0, 1.0, 0.0])
    arrs = body_arrays(exp, view, models, up_cam)
    bodies = {"gt": to_list(root_relative(gt_joints), mm=True)}
    for key in ("full", "arms", "mediapipe", "b1_one_euro", "b2_head_clamp", "b3_foot_pin"):
        bodies[key] = to_list(root_relative(arrs[key]), mm=True)
    gt_root = root_of(gt_joints)[:, 0]

    # ---- GT object
    gt_rot, gt_centre = gt[f"c{c}_obj_rot"], gt[f"c{c}_obj_centre"]
    centre_model = gt["obj_centre_model"]
    mesh_path = None
    pose_check = None
    mesh_file = core4d.object_mesh_path(root, obj_name)
    model_found = mesh_file.exists()
    if model_found:
        verts, faces = core4d.load_obj(mesh_file)
    else:
        verts, faces = box_mesh(gt["obj_extents"])
        centre_model = np.zeros(3)
    if obj_name not in mesh_cache:
        mesh_cache[obj_name] = mesh_json(verts, faces, centre_model)
        mesh_cache[obj_name]["fallback_box"] = not model_found
    mesh_path = f"objects/{obj_name}.json"
    errs = check_mesh_pose(verts, centre_model, gt_rot, gt_centre, mf, gt[f"c{c}_obj_box"], K)
    if errs:
        best = min(errs, key=errs.get)
        pose_check = {
            "convention": "R(v-c_model)+t",
            "best": best,
            "median_box_err": {k: round(v, 4) for k, v in errs.items()},
        }
    gt_object = {
        "mesh": mesh_path,
        "extents": to_list(gt["obj_extents"], mm=True),
        "centre": to_list(gt_centre - gt_root, mm=True),
        "rot": to_list(gt_rot, 5),
        "pose_check": pose_check,
    }

    # ---- object estimates
    objects = None if o3d is None else {}
    fit_root = None if o3d is None else o3d["fit_root"].astype(np.float64)
    for var in VARIANTS if o3d is not None else ():
        objects[var] = {}
        for s in SIDES:
            pre = f"{var}_{s}_"
            rel = lambda a: to_list(np.asarray(a, np.float64) - fit_root, mm=True)  # noqa: E731
            objects[var][s] = {
                "valid": o3d[pre + "valid"].astype(bool).tolist(),
                "in_grasp": o3d[pre + "in_grasp"].astype(bool).tolist(),
                "R1": rel(o3d[pre + "r1"]),
                "R2": rel(o3d[pre + "centroid"]),
                "R2_gtk": to_list(np.asarray(o3d[pre + "r2_gtk"], np.float64) - gt_root, mm=True),
                "R4": rel(o3d[pre + "r4"]),
                "R3": {
                    "center": rel(o3d[pre + "sbox_center"]),
                    "axes": to_list(o3d[pre + "sbox_axes"], 4),
                    "half": to_list(o3d[pre + "sbox_half"], mm=True),
                },
            }

    contact = (
        None
        if ct is None
        else {
            "gt": ct["gt_h"].astype(bool).tolist(),
            "gt_dist_mm": to_list(ct["gt_dist"].astype(np.float64), mm=True),
            "methods": {
                v: {m: ct[f"{v}_hyst_{m}"].astype(bool).tolist() for m in CONTACT_METHODS}
                for v in VARIANTS
            },
        }
    )

    parents = [int(x) for x in models.skeleton.parents[:55]]
    data = {
        "id": vid,
        "dataset": "core4d",
        "title": view_title(view, obj_name),
        "action": str(gt["action"]),
        "object": obj_name,
        "fps": float(crop["fps"]),
        "T": int(T),
        "excluded": bool(excluded),
        "excluded_reason": EXCLUDED_REASON if excluded else None,
        "video": f"videos/{vid}.mp4",
        "flagged": flagged.tolist(),
        "skeleton": {"parents": parents, "hand_joints": HAND_JOINTS},
        "mp_pose_edges": MP_POSE_EDGES,
        "mp_hand_edges": MP_HAND_EDGES,
        "two_d": two_d,
        "three_d": {"bodies": bodies, "gt_object": gt_object, "objects": objects},
        "contact": contact,
        "metrics": view_metrics(exp, vid, contact, None if ct is None else ct["gt_h"]),
    }
    return data


def etri_body_arrays(cache_path, models):
    """
    Root-relative-ready camera-frame joints of the ETRI full-mode fit and its corrections.

    Returns ``({name: (T, J, 3) metres}, fit_root (T, 3))``. ``full`` is the cached fit's forward
    kinematics (55 joints); ``mediapipe`` its pose world landmarks in the 22 body slots; B1 to B3 are
    ``body_corrections.apply_b*`` on the cached fit with ETRI's own defaults (floor normal
    (0, -1, 0)). ``arms`` is not cached for ETRI, so it is absent.
    """
    import body_fit as bfit

    clip = load_cache_clip(cache_path)
    ctx = bfit.FitCtx(models, clip)
    r0, t0 = clip.rotations, clip.transl
    var = {
        "full": (r0, t0),
        "b1_one_euro": bfit.bc.apply_b1(ctx, r0, t0, "one_euro"),
        "b2_head_clamp": bfit.bc.apply_b2(ctx, r0, t0)[:2],
        "b3_foot_pin": bfit.bc.apply_b3(ctx, r0, t0)[:2],
    }
    out = {}
    for key, rt in var.items():
        joints = ctx.joints(*rt)[0]
        out[key] = joints if key == "full" else bfit.to_joints(joints)
    out["mediapipe"] = bfit.mp_joints(np.asarray(clip.pose_world, dtype=np.float64))
    full = ctx.joints(r0, t0)[0]
    return out, root_of(full)[:, 0]


def etri_objects(o3d, fit_root):
    """The ``three_d.objects`` block of an ETRI clip: schema keys from the ETRI variable names."""
    objects = {}
    for src, key in ETRI_SOURCES.items():
        objects[key] = {}
        for s, side in enumerate(SIDES):
            pre = f"{side}_{src}_"
            rel = lambda a: to_list(np.asarray(a, np.float64) - fit_root, mm=True)  # noqa: E731
            valid = o3d[pre + "valid"].astype(bool)
            r4 = r4_world(
                o3d[pre + "r4_trans"].astype(np.float64),
                o3d[pre + "track"],
                o3d[pre + "wrist_side"],
                valid,
                o3d[pre + "in_grasp"].astype(bool),
                {0: o3d["left_wrist_rot"], 1: o3d["right_wrist_rot"]},
                {0: o3d["left_wrist_pos"], 1: o3d["right_wrist_pos"]},
            )
            objects[key][side] = {
                "valid": valid.tolist(),
                "in_grasp": o3d[pre + "in_grasp"].astype(bool).tolist(),
                "R1": rel(o3d[pre + "r1_pred"]),
                "R2": rel(o3d[pre + "centroid"]),
                "R4": rel(r4),
                "R3": {
                    "center": rel(o3d[pre + "sbox_center"]),
                    "axes": to_list(o3d[pre + "sbox_axes"], 4),
                    "half": to_list(o3d[pre + "sbox_half"], mm=True),
                },
            }
    return objects


def etri_h23_classes(h23, fit, T):
    """(T, 2) raw Hands23 contact string per anatomical hand (as the CORE4D contact export)."""
    from kinetic_augment.augmentations import contact as ct

    track = ct.build_track(
        h23, fit["pose_image"], fit["pose_observed"].astype(float), h23["width"], h23["height"], T
    )
    out = np.full((T, 2), "no_detection", dtype="U24")
    for t in range(T):
        for s in (0, 1):
            if track.found[t, s]:
                out[t, s] = track.label[t][s] or "none_label"
    return out


def etri_metrics(data_dir, cid, T):
    """Small per-clip numbers from the ETRI ``body/metrics.json`` (raw full-mode round trip)."""
    path = Path(data_dir) / "experiments" / "body" / "metrics.json"
    row = json.loads(path.read_text())["clips"].get(cid)
    if row is None:
        return {}
    rt = row["variants"]["raw"]["round_trip"]
    return {
        "body": {
            "source": "experiments/body/metrics.json clips[clip].variants.raw.round_trip",
            "frames": T,
            "round_trip_world_mm": {g: round(v["world_mm"], 1) for g, v in rt.items()},
        }
    }


def export_etri_clip(cid, data_dir, models, video_dir=ETRI_VIDEO_DIR):
    """One ETRI clip's view JSON: no ground truth, full-frame 2D, root-relative MediaPipe-world 3D."""
    d = Path(data_dir)
    exp = d / "experiments"
    cache = d / "cache" / f"{cid}_full.npz"
    lm = np.load(d / "landmarks" / f"{cid}_RGB_hands.npz")
    tr = np.load(exp / "objects" / f"{cid}_tracks.npz")
    o3d = np.load(exp / "objects3d" / f"{cid}_objects3d.npz")
    flags = np.load(exp / "contact" / f"{cid}_flags.npz")
    fit = np.load(cache)
    h23 = json.loads((d / "hands23" / f"{cid}_RGB_hands23.json").read_text())
    T = len(fit["rotations"])
    W, H = ETRI_FRAME_W, ETRI_FRAME_H
    assert int(lm["width"]) == W and int(lm["height"]) == H, cid
    assert len(lm["present"]) == T == len(tr["person_box"]) == len(o3d["frames"]), cid
    assert (np.asarray(fit["frames"]) == np.arange(T)).all(), cid  # clip row i == video frame i
    action = ETRI_CLIPS[cid]

    present = lm["present"].astype(bool)
    hands_n = lm["image"][..., :2].astype(np.float64)  # already full-frame normalised
    hands_n[~present] = np.nan
    two_d = {
        "mp_pose": to_list(lm["pose_image"][..., :2], 4),
        "mp_hands": hands_or_null(hands_n, present),
        "gt_joints": None,
        "gt_other_person": None,
        "gt_obj_box": None,
        "person_box": rows_or_null(frame_norm_box(tr["person_box"], W, H)),
        "boxes": {
            s: {n: rows_or_null(frame_norm_box(tr[f"{s}_{k}"], W, H)) for n, k in BOX_NAMES.items()}
            for s in SIDES
        },
        "h23_class": etri_h23_classes(h23, fit, T).astype(str).tolist(),
    }

    arrs, fit_root = etri_body_arrays(cache, models)
    bodies = {"gt": None, "arms": None}
    for key in ("full", "mediapipe", "b1_one_euro", "b2_head_clamp", "b3_foot_pin"):
        bodies[key] = to_list(root_relative(arrs[key]), mm=True)

    contact = {
        "gt": None,
        "gt_dist_mm": None,
        "methods": {"o4fb": {m: flags[f"hyst_{m}"].astype(bool).tolist() for m in CONTACT_METHODS}},
    }
    return {
        "id": f"etri_{cid}",
        "dataset": "etri",
        "title": etri_title(cid, action),
        "action": action,
        "object": "no object model",
        "fps": float(fit["fps"]),
        "T": int(T),
        "excluded": False,
        "excluded_reason": None,
        "video": f"videos/etri_{cid}.mp4",
        "video_size": [ETRI_VIDEO_W, ETRI_VIDEO_W * H // W],
        "flagged": [False] * T,
        "skeleton": {
            "parents": [int(x) for x in models.skeleton.parents[:55]],
            "hand_joints": HAND_JOINTS,
        },
        "mp_pose_edges": MP_POSE_EDGES,
        "mp_hand_edges": MP_HAND_EDGES,
        "two_d": two_d,
        "three_d": {
            "bodies": bodies,
            "gt_object": None,
            "objects": etri_objects(o3d, fit_root),
        },
        "contact": contact,
        "metrics": etri_metrics(d, cid, T),
    }


def encode_video(src, dst, size=VIDEO_SIZE, vf=None):
    """Re-encode a video to H.264 (``size`` x ``size``, or the ``vf`` filter); skipped if it exists."""
    dst = Path(dst)
    if dst.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part.mp4")
    cmd = [
        "nice", "-n", "10", "ffmpeg", "-y", "-loglevel", "error", "-threads", "2", "-i", str(src),
        "-vf", vf or f"scale={size}:{size}", "-c:v", "libx264", "-crf", "28", "-preset", "veryfast",
        "-an", "-movflags", "+faststart", "-threads", "2", str(tmp),
    ]  # fmt: skip
    subprocess.run(cmd, check=True)
    tmp.rename(dst)
    return True


def build_index(out, order):
    """Write ``index.json`` from the exported view files, in ``order``."""
    rows = []
    for vid in order:
        f = Path(out) / "views" / f"{vid}.json"
        if f.exists():
            rows.append(index_entry(json.loads(f.read_text())))
    dump_json(Path(out) / "index.json", rows)
    return rows


def main_etri(args, out, order):
    from kinetic_augment.body_model.face_pipeline import load_face_models

    models = load_face_models(args.model_dir)
    for cid in args.etri_clips:
        vid = f"etri_{cid}"
        f = out / "views" / f"{vid}.json"
        t0 = time.time()
        if f.exists() and not args.force:
            log(f"{vid}: exists, skipped")
        else:
            data = export_etri_clip(cid, args.etri_dir, models)
            size = dump_json(f, data)
            log(f"{vid}: T={data['T']} json {size / 1e6:.2f} MB in {time.time() - t0:.1f} s")
        if not args.skip_video:
            vf = f"scale={ETRI_VIDEO_W}:-2"
            if encode_video(
                ETRI_VIDEO_DIR / f"{cid}_RGB.mp4", out / "videos" / f"{vid}.mp4", vf=vf
            ):
                log(f"{vid}: video encoded")
    build_index(out, order)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default="data/core4d")
    ap.add_argument("--views", nargs="*", metavar="ID")
    ap.add_argument("--out", default="demo/adl_viewer/data")
    ap.add_argument("--skip-video", action="store_true")
    ap.add_argument("--force", action="store_true", help="re-export views that already exist")
    ap.add_argument("--model-dir", default="models")
    ap.add_argument("--etri", action="store_true", help="export the ETRI clips instead of CORE4D")
    ap.add_argument("--etri-dir", default=str(ETRI_DIR))
    ap.add_argument("--etri-clips", nargs="*", default=list(ETRI_CLIPS), metavar="N")
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    exp = root / "experiments"
    views = json.loads((exp / "gt" / "views.json").read_text())
    order = [v["id"] for v in views] + ["etri_%s" % c for c in ETRI_CLIPS]
    if args.etri:
        return main_etri(args, out, order)
    sel = [v for v in views if not args.views or v["id"] in args.views]
    if args.views and len(sel) != len(set(args.views)):
        raise SystemExit("unknown view id in --views")
    from kinetic_augment.body_model.face_pipeline import load_face_models

    models = load_face_models(args.model_dir)
    mesh_cache = {}
    sizes = []
    for v in sel:
        vid = v["id"]
        f = out / "views" / f"{vid}.json"
        t0 = time.time()
        if f.exists() and not args.force:
            log(f"{vid}: exists, skipped")
        else:
            data = export_view(v, root, models, out, args.skip_video, mesh_cache)
            size = dump_json(f, data)
            sizes.append(size)
            log(f"{vid}: T={data['T']} json {size / 1e6:.2f} MB in {time.time() - t0:.1f} s")
        for name, mesh in mesh_cache.items():
            m = out / "objects" / f"{name}.json"
            if args.force or not m.exists():
                dump_json(m, mesh)
        if not args.skip_video:
            if encode_video(exp / "crops" / f"{vid}.mp4", out / "videos" / f"{vid}.mp4"):
                log(f"{vid}: video encoded")
    build_index(out, order)
    if sizes:
        log("view json sizes: min %.2f MB, max %.2f MB" % (min(sizes) / 1e6, max(sizes) / 1e6))


if __name__ == "__main__":
    main()
