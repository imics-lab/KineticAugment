#!/usr/bin/env python3
"""
3D object representations R1 to R4 and depth alignment on CORE4D, scored against the GT object pose.

Run from the repo root (main venv, one heavy process at a time):
    PYTHONPATH=src .venv/bin/python scripts/core4d/object_3d.py [--views ID ...] [--root data/core4d]
        [--pool-only] [--media-only] [--refit]

Phases (all on by default; ``--pool-only`` / ``--media-only`` run one):

1. per view -> ``experiments/objects3d/<view>_objects3d.npz`` and ``<view>_objects3d.json``;
2. pool -> ``experiments/objects3d/metrics.json``;
3. media for the 4 views with the most GT-contact R3 frames: ``<view>_turntable.jpg`` (GT box
   green, method box red) and ``<view>_objects3d.mp4``.

The method code is the ETRI one: ``scripts/adl_objects/object_3d.py`` is imported (``process_run``,
``track_metrics``, ``align_frame``, ``zbuffer``, ``choose_wrist``, ``hands23_sides``,
``rigidity_of``), so the lifting, R1 to R4 and the ETRI settings are identical. Only the inputs are
CORE4D's: the Task 2 fit (``body/<view>_full.npz``), the Task 3 masks (``objects/<view>_tracks.npz``),
Depth Anything maps (``depth/<view>_depth.npz``).

Mask variants (the controller asked for both):

- ``o4fb``: O4 mask where the O4 track has one, else the O3 mask of the same frame (O4 primary with
  O3 as fallback, as the plan says);
- ``o3``: O3 masks only (Task 3 found O3 works on contact frames, O4 does not).

Depth alignment, per frame, on the target person's silhouette, excluding the O4 masks, the GT object
silhouette and the other person's GT silhouette (all dilated 7x7; the same exclusion for a, b, c):

- (a) fitted body: ETRI ``z_fit ~ a * inv + b`` on the fitted body's weak-camera z-buffer;
- (b) GT body: GT SMPL-X vertices in the camera frame, z-buffer at 480x270, ``z ~ a * inv + b``;
- (c) the same GT z-buffer, metric form ``z = 1 / (a * inv + b)``.

Errors: distance from each representation's centre to the GT object box centre in the camera frame
(mm). The fit has no metric root, so absolute errors include the root offset; root-relative ones
subtract the mid-hip of the fit (joints 1, 2 of the posed mesh) and of GT from each. R1 is the
hand-anchored point (offset from the first 5 valid frames), R2 the lifted cloud's centroid, R3 the
smoothed PCA box centre (cylinder centre kept as an extra), R4 the hand-relative pose carried by the
track's median in-grasp hand-relative translation (an offline rigid model, not causal). Frame sets:
``all`` (not flagged wrong-person), ``contact`` (the grasping hand, the track's wrist, within 2 cm of
the GT object) and ``no_contact``. The diagnostic ``r2_gtk`` lifts the mask with the GT intrinsics
and the (c) metric depth into the true camera frame (no fit involved).

R4 rigidity: GT hand-relative pose from the GT wrist joint position, the GT wrist rotation (forward
kinematics of the GT SMPL-X axis-angles) and the GT object pose, versus the R4 hand-relative pose of
the lifted box (wrist from the fit), on the same frames.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "adl_objects"))
import object_3d as e3  # noqa: E402

from kinetic_augment.augmentations import core4d, core4d_depth as cd  # noqa: E402
from kinetic_augment.augmentations import object3d as o3  # noqa: E402
from kinetic_augment.augmentations.objects import track_runs, unpack_masks  # noqa: E402
from kinetic_augment.body_model.assembly import global_rotations, pose_mesh  # noqa: E402
from kinetic_augment.body_model.face_pipeline import load_face_models  # noqa: E402

EXCLUDED = ("20231030_044_c2_p1",)
W, H = e3.W, e3.H
VARIANTS = ("o4fb", "o3")
SIDES = ("left", "right")
FS = ("all", "contact", "no_contact")
REPS = ("r1", "r2", "r3", "r4")
MIN_TRACK = e3.MIN_TRACK
KER = np.ones((7, 7), np.uint8)
AL = ("a", "b", "c", "bs", "cs")  # alignment variants, see the docstring


# ---------------------------------------------------------------- per view
def _sil_pixels(zb, excl):
    sil = cv2.erode((zb < 1e8).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    return sil & ~excl


def align_metric(zb, inv, excl):
    """(c): robust fit of z = 1 / (a * inv + b) on the silhouette pixels; scores in z units."""
    sil = _sil_pixels(zb, excl)
    n = int(sil.sum())
    if n < e3.MIN_SIL:
        return {"n_sil": n, "ok": False}
    x, z = inv[sil], zb[sil]
    idx = np.random.default_rng(0).choice(n, min(n, 4000), replace=False)
    a, b = cd.fit_metric_inverse(x[idx], z[idx])
    out = {"n_sil": n, "a": a, "b": b, "ok": bool(a > 0)}
    out.update(cd.alignment_scores(z, cd.predict_metric(x, a, b)))
    return out


def shift_depth(zb, dx, dy):
    """Translate a z-buffer by whole pixels (empty = 1e9)."""
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(
        zb, m, (zb.shape[1], zb.shape[0]), flags=cv2.INTER_NEAREST, borderValue=1e9
    )


def estimate_shift(root, view, seq, w2c, K, faces, n_frames=10):
    """Median (dx, dy) in 480x270 pixels that best aligns the GT body render to the GT person mask
    over a few mask frames. The GT meshes are not registered to the images (about 15 px here)."""
    p = view["person"]
    labels = core4d.load_masks(root, view["sequence"], view["camera"])
    gt = np.load(Path(root) / "experiments/gt" / f"{view['sequence'].replace('/', '_')}.npz")
    mf = gt["mask_frames"]
    ks = np.linspace(0, len(mf) - 1, n_frames).astype(int)
    out = []
    for k in ks:
        m = cv2.resize((labels[k] == p).astype(np.uint8), (W, H), interpolation=cv2.INTER_AREA) > 0
        if m.sum() < 500:
            continue
        zb = cd.zbuffer_pinhole(
            core4d.to_camera(seq["persons"][p - 1]["vertices"][mf[k]], w2c), faces, K, (H, W)
        )
        s0 = zb < 1e8
        best = max(
            (
                (np.roll(s0, (dy, dx), (0, 1)) & m).sum()
                / (np.roll(s0, (dy, dx), (0, 1)) | m).sum(),
                dx,
                dy,
            )
            for dx in range(-40, 41, 2)
            for dy in range(-24, 25, 2)
        )
        out.append(best[1:])
    return (
        (int(np.median([o[0] for o in out])), int(np.median([o[1] for o in out])))
        if out
        else (0, 0)
    )


def make_runs(has, tid):
    """Runs of >= MIN_TRACK frames with a mask, split where the track id changes (ETRI rule)."""
    runs = []
    for lo, hi in track_runs(has):
        start = lo
        for t in range(lo + 1, hi + 1):
            if t == hi or tid[t] != tid[t - 1]:
                if t - start >= MIN_TRACK:
                    runs.append((start, t - 1))
                start = t
    return runs


def variant_inputs(tr, side, variant, T):
    """(masks (T,H,W) bool, has (T,), track id (T,), source (T,) 4 / 3 / 0)."""
    m3 = unpack_masks(tr[f"{side}_mask_packed"], (H, W))
    h3 = tr[f"{side}_has_mask"].astype(bool)
    t3 = tr[f"{side}_track_id"].astype(np.int64)
    m4 = unpack_masks(tr[f"{side}_o4_mask_packed"], (H, W))
    h4 = tr[f"{side}_o4_has_mask"].astype(bool)
    t4 = tr[f"{side}_o4_track_id"].astype(np.int64)
    if variant == "o3":
        return m3, h3, t3, np.where(h3, 3, 0).astype(np.int8), m4
    has = h4 | h3
    masks = np.where(h4[:, None, None], m4, m3)
    tid = np.where(h4, t4, 100000 + t3)
    return masks, has, tid, np.where(h4, 4, np.where(h3, 3, 0)).astype(np.int8), m4


def gt_local_rotations(person):
    """(T, 55, 3) local axis-angles of the GT body (global orient and 21 body joints, rest zero)."""
    T = len(person["global_orient"])
    rot = np.zeros((T, 55, 3))
    rot[:, 0] = person["global_orient"]
    rot[:, 1:22] = np.asarray(person["body_pose"]).reshape(T, 21, 3)
    return rot


def run_view(root, view, skeleton, faces):
    exp = Path(root) / "experiments"
    vid, p, c = view["id"], view["person"], view["camera"]
    date = view["sequence"].split("/")[0]
    gt = np.load(exp / "gt" / f"{view['sequence'].replace('/', '_')}.npz")
    fit = np.load(exp / "body" / f"{vid}_full.npz")
    tr = np.load(exp / "objects" / f"{vid}_tracks.npz")
    inv = np.load(exp / "depth" / f"{vid}_depth.npz")["inv_depth"]
    seq = core4d.load_sequence(root, view["sequence"])
    K, w2c = core4d.load_cameras(root, date)[c]
    T = len(fit["rotations"])
    assert len(tr["flagged"]) == T == len(inv) == len(gt[f"c{c}_obj_centre"]), vid
    flagged = tr["flagged"].astype(bool)
    e3.DATA = exp  # hands23_sides reads DATA / hands23 / <view>_RGB_hands23.json
    match, diag, wr_px, frame_wh, side_stats = e3.hands23_sides(vid, fit, T)
    wrist_rot_nz = {
        s: np.linalg.norm(fit["rotations"][:, j], axis=1) > 1e-9 for s, j in e3.WRISTS.items()
    }
    cam = {
        "scale": fit["camera_scale"],
        "fs": fit["camera_frame_scale"],
        "off": fit["camera_offset"],
    }
    o4_any = np.zeros((T, H, W), bool)
    for s in SIDES:
        o4_any |= unpack_masks(tr[f"{s}_o4_mask_packed"], (H, W))
    # ---- per-frame body, GT renders, three depth alignments
    wrist_rot = {s: np.full((T, 3, 3), np.nan) for s in SIDES}
    wrist_pos = {s: np.full((T, 3), np.nan) for s in SIDES}
    fit_root = np.full((T, 3), np.nan)
    al = {k: [None] * T for k in AL}
    dx, dy = estimate_shift(root, view, seq, w2c, K, faces)
    others = seq["persons"][2 - p]
    me = seq["persons"][p - 1]
    obj_v, obj_f = seq["obj_vertices"], seq["obj_faces"]
    for t in range(T):
        mesh = pose_mesh(skeleton, fit["rotations"][t], fit["betas"], fit["transl"][t])
        zb_gt = cd.zbuffer_pinhole(core4d.to_camera(me["vertices"][t], w2c), faces, K, (H, W))
        zb_ot = cd.zbuffer_pinhole(core4d.to_camera(others["vertices"][t], w2c), faces, K, (H, W))
        ov = core4d.to_camera(
            obj_v @ seq["obj_poses"][t][:3, :3].T + seq["obj_poses"][t][:3, 3], w2c
        )
        zb_ob = cd.zbuffer_pinhole(ov, obj_f, K, (H, W))
        excl = (o4_any[t] | (zb_ot < 1e8) | (zb_ob < 1e8)).astype(np.uint8)
        excl = cv2.dilate(excl, KER).astype(bool)
        inv_t = inv[t].astype(np.float32)
        if not np.isfinite(mesh.vertices).all():
            al["a"][t] = {"n_sil": 0, "ok": False}
        else:
            fit_root[t] = mesh.joints[list(core4d.MID_HIP)].mean(0)
            gr = global_rotations(fit["rotations"][t], skeleton.parents)
            for s, j in e3.WRISTS.items():
                wrist_rot[s][t], wrist_pos[s][t] = gr[j], mesh.joints[j]
            zb = e3.zbuffer(mesh.vertices, faces, cam["scale"], cam["fs"][t], cam["off"][t])
            al["a"][t] = e3.align_frame(zb, inv_t, excl)[0]
        al["b"][t] = e3.align_frame(zb_gt, inv_t, excl)[0]
        al["c"][t] = align_metric(zb_gt, inv_t, excl)
        # the same with the GT scene shifted onto the image (mesh to image registration)
        zs = shift_depth(zb_gt, dx, dy)
        ex2 = (
            o4_any[t] | (shift_depth(zb_ot, dx, dy) < 1e8) | (shift_depth(zb_ob, dx, dy) < 1e8)
        ).astype(np.uint8)
        ex2 = cv2.dilate(ex2, KER).astype(bool)
        al["bs"][t] = e3.align_frame(zs, inv_t, ex2)[0]
        al["cs"][t] = align_metric(zs, inv_t, ex2)
        if t % 50 == 0:
            print(f"  {vid} frame {t}/{T}", flush=True)
    npz = {"flagged": flagged, "fit_root": fit_root, "gt_shift_px": np.array([dx, dy])}
    keys = ("a", "b", "rel", "const_rel", "abs_mm", "span_mm", "n_sil", "ok")
    for m in AL:
        for k in keys:
            npz[f"al_{m}_{'coef_a' if k == 'a' else 'coef_b' if k == 'b' else k}"] = np.array(
                [d.get(k, np.nan) for d in al[m]], float
            )
    # ---- ETRI context (fit-depth alignment (a), as ETRI)
    ok_a = np.array([bool(d["ok"]) for d in al["a"]])
    ctx = {
        "cam": cam,
        "inv": inv,
        "depth_ok": ok_a,
        "depth_a": np.array([d.get("a", np.nan) for d in al["a"]], float),
        "depth_b": np.array([d.get("b", np.nan) for d in al["a"]], float),
        "clip_a": np.nan,
        "clip_b": np.nan,
        "wrist_rot": wrist_rot,
        "wrist_pos": wrist_pos,
        "contact": {s: tr[f"{s}_object_contact"].astype(bool) for s in SIDES},
        "wrist_rot_nz": wrist_rot_nz,
        "diag": diag,
        "wr_px": wr_px,
        "frame_wh": frame_wh,
    }
    # ---- GT
    gt_centre = gt[f"c{c}_obj_centre"]
    gt_rot = gt[f"c{c}_obj_rot"]
    gt_joints = gt[f"c{c}_joints_cam"][:, p - 1]
    gt_root = gt_joints[:, list(core4d.MID_HIP)].mean(1)
    gt_contact = core4d.gt_contact(gt["contact_dist"][:, p - 1, :])  # (T, 2) left, right
    rot55, rcw = gt_local_rotations(me), w2c[:3, :3]
    gt_w_pos = {s: gt_joints[:, e3.WRISTS[s]] for s in SIDES}
    gt_w_rot = {s: np.zeros((T, 3, 3)) for s in SIDES}
    for t in range(T):
        gr = global_rotations(rot55[t], skeleton.parents)
        for s in SIDES:
            gt_w_rot[s][t] = rcw @ gr[e3.WRISTS[s]]
    gt_rel = {s: cd.relative_pose(gt_centre, gt_rot, gt_w_pos[s], gt_w_rot[s]) for s in SIDES}
    npz.update(
        gt_centre=gt_centre,
        gt_root=gt_root,
        gt_contact=gt_contact,
        obj_extents=gt["obj_extents"],
    )
    # c-fit coefficients for the GT-K lift
    ca, cb = npz["al_cs_coef_a"], npz["al_cs_coef_b"]
    c_ok = npz["al_cs_ok"].astype(bool)
    tracks_json = {}
    for var in VARIANTS:
        for side in SIDES:
            masks, has, tid, srcarr, _ = variant_inputs(tr, side, var, T)
            pre = f"{var}_{side}_"
            arr = lambda *sh: np.full((T,) + sh, np.nan, np.float32)
            nz = {
                "track": np.full(T, -1, np.int16),
                "wrist": np.full(T, -1, np.int8),
                "src": srcarr,
                "valid": np.zeros(T, bool),
                "in_grasp": np.zeros(T, bool),
                "gt_contact": np.zeros(T, bool),
                "centroid": arr(3),
                "sbox_center": arr(3),
                "sbox_axes": arr(3, 3),
                "sbox_half": arr(3),
                "cyl_center": arr(3),
                "r1": arr(3),
                "r4": arr(3),
                "r2_gtk": arr(3),
            }
            tl = []
            for k, run in enumerate(make_runs(has, tid)):
                lab = SIDES.index(side)
                widx, mis = e3.choose_wrist(match, lab, run)
                wname = SIDES[widx]
                res = e3.process_run(ctx, side, wname, var, run, "frame", masks)
                m = e3.track_metrics(res, "frame")
                ts = res["ts"]
                nz["track"][ts] = k
                nz["wrist"][ts] = widx
                nz["gt_contact"][ts] = gt_contact[ts, widx]
                entry = {"track": k, "frames": [int(run[0]), int(run[1])], "wrist": wname}
                if "r1_pred" in res:
                    v = res["valid"]
                    nz["valid"][ts] = v
                    nz["in_grasp"][ts] = res["contact"] & v
                    nz["centroid"][ts] = res["cents"]
                    nz["sbox_center"][ts] = res["sbox_center"]
                    nz["sbox_axes"][ts] = np.transpose(res["sbox_rot"], (0, 2, 1))
                    nz["sbox_half"][ts] = res["sbox_half"]
                    nz["cyl_center"][ts] = res["cyl_center"]
                    nz["r1"][ts] = res["r1_pred"]
                    r4t, r4r = res["r4_raw"]
                    sel = res["contact"] & v
                    sel = sel if sel.sum() >= MIN_TRACK else v
                    if sel.any():
                        off4 = np.nanmedian(r4t[sel], 0)
                        Rw, pw = wrist_rot[wname][ts], wrist_pos[wname][ts]
                        nz["r4"][ts] = np.array(
                            [o3.from_wrist_frame(off4, Rw[i], pw[i]) for i in range(len(ts))]
                        )
                    # drift: R4 (ETRI definition) vs GT on the same frames
                    gtr, gro = gt_rel[wname][0][ts], gt_rel[wname][1][ts]
                    gsel = gt_contact[ts, widx] & v
                    entry["r4_inhand23_grasp"] = e3.rigidity_of(res["r4_raw"], sel)
                    entry["gt_inhand23_grasp"] = cd.drift(gtr, gro, sel)
                    entry["r4_gt_contact"] = e3.rigidity_of(res["r4_raw"], gsel)
                    entry["gt_gt_contact"] = cd.drift(gtr, gro, gsel)
                    entry["n_valid"] = int(v.sum())
                    # GT-K metric lift of the mask (diagnostic, no fit involved)
                    for i, t in enumerate(ts):
                        if not (v[i] and c_ok[t]):
                            continue
                        rr, cc = np.nonzero(masks[t])
                        z = cd.predict_metric(inv[t][rr, cc].astype(np.float64), ca[t], cb[t])
                        med = np.nanmedian(z)
                        mad = max(1.4826 * np.nanmedian(np.abs(z - med)), 0.02)
                        keep = np.isfinite(z) & (np.abs(z - med) <= 3 * mad)
                        if keep.sum() < e3.MIN_POINTS:
                            continue
                        u, vv = (cc[keep] + 0.5) * 4.0, (rr[keep] + 0.5) * 4.0
                        pts = np.stack(
                            [
                                (u - K[0, 2]) / K[0, 0] * z[keep],
                                (vv - K[1, 2]) / K[1, 1] * z[keep],
                                z[keep],
                            ],
                            1,
                        )
                        nz["r2_gtk"][t] = pts.mean(0)
                tl.append(entry)
            for k2, v2 in nz.items():
                npz[pre + k2] = v2
            tracks_json[f"{var}/{side}"] = {"side_stats": side_stats, "tracks": tl}
    outd = exp / "objects3d"
    np.savez_compressed(outd / f"{vid}_objects3d.npz", **npz)
    (outd / f"{vid}_objects3d.json").write_text(json.dumps(tracks_json, default=float))


# ---------------------------------------------------------------- pooling
def _pct(x, q):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.percentile(x, q)) if len(x) else None


def stat3(x):
    """median, p10, p90 of the finite values (signed quantities)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return {"n": int(len(x)), "median": _pct(x, 50), "p10": _pct(x, 10), "p90": _pct(x, 90)}


def stat(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return {"n": int(len(x)), "median": _pct(x, 50), "p90": _pct(x, 90)}


def view_errors(z, var, side):
    """Per-frame arrays for one view/variant/side: errors by representation plus frame sets."""
    pre = f"{var}_{side}_"
    ok = ~z["flagged"] & (z[pre + "track"] >= 0)
    wr = z[pre + "wrist"].astype(int)
    cen = {
        "r1": z[pre + "r1"],
        "r2": z[pre + "centroid"],
        "r3": z[pre + "sbox_center"],
        "r3cyl": z[pre + "cyl_center"],
        "r4": z[pre + "r4"],
    }
    out = {}
    for name, pred in cen.items():
        ab, rel = cd.centre_errors(pred, z["gt_centre"], z["fit_root"], z["gt_root"])
        out[name + "_abs"], out[name + "_rel"] = ab, rel
        for k, v in cd.error_components(pred, z["gt_centre"], z["fit_root"], z["gt_root"]).items():
            out[f"{name}_{k}"] = v
    out["r2gtk_abs"], _ = cd.centre_errors(z[pre + "r2_gtk"], z["gt_centre"])
    # R3 size (needs the box half extents)
    out["r3_size"] = cd.size_error(z[pre + "sbox_half"], z["obj_extents"])
    contact = z[pre + "gt_contact"]
    valid = z[pre + "valid"] & ok
    out["valid"] = valid
    out["contact"] = contact & valid
    out["no_contact"] = ~contact & valid
    out["all"] = valid
    return out


def pool(root):
    outd = Path(root) / "experiments" / "objects3d"
    views = [
        v
        for v in json.loads((Path(root) / "experiments/gt/views.json").read_text())
        if v["id"] not in EXCLUDED and (outd / f"{v['id']}_objects3d.npz").exists()
    ]
    metrics = {"views": [v["id"] for v in views], "n_views": len(views)}
    # ---- depth alignment
    own = {m: [] for m in AL}
    com = {m: [] for m in AL}
    kept = {m: [] for m in AL}
    n_frames = 0
    shifts = []
    for v in views:
        z = np.load(outd / f"{v['id']}_objects3d.npz")
        base = ~z["flagged"]
        n_frames += int(base.sum())
        shifts.append(z["gt_shift_px"].tolist())
        ok = {m: z[f"al_{m}_ok"].astype(bool) & base for m in AL}
        common = np.logical_and.reduce([ok[m] for m in AL])
        for m in AL:
            kept[m].append(float(ok[m].sum() / max(base.sum(), 1)))
            for sel, dest in ((ok[m], own), (common, com)):
                dest[m].append(
                    np.stack(
                        [
                            z[f"al_{m}_rel"][sel],
                            z[f"al_{m}_const_rel"][sel],
                            z[f"al_{m}_abs_mm"][sel],
                        ]
                    )
                )
    names = {
        "a": "a_fit_body",
        "b": "b_gt_body_affine",
        "c": "c_gt_body_metric",
        "bs": "b_shifted_gt_body_affine",
        "cs": "c_shifted_gt_body_metric",
    }
    align = {}

    def summ(arr):
        rel, cst = np.median(arr[0]), np.median(arr[1])
        return {
            "frames": int(arr.shape[1]),
            "median_rel_resid": float(rel),
            "median_const_rel": float(cst),
            "gain_over_constant": float(1 - rel / cst),
            "median_abs_resid_mm": float(np.median(arr[2])),
        }

    for m in AL:
        align[names[m]] = {
            "kept_fraction_of_unflagged_frames": float(np.mean(kept[m])),
            "own_kept_frames": summ(np.concatenate(own[m], 1)),
            "common_frames": summ(np.concatenate(com[m], 1)),
        }
    align["gt_shift_px_median_dx_dy"] = [
        float(np.median([s[0] for s in shifts])),
        float(np.median([s[1] for s in shifts])),
    ]
    align["unflagged_frames"] = n_frames
    align["note"] = (
        "own_kept_frames: frames where that alignment has a usable fit (a<0 for affine, a>0 for"
        " metric); common_frames: all five usable. gain = 1 - median residual / median constant-depth"
        " residual (relative to the body depth span). *_shifted: the GT render translated by the"
        " per-view median shift that best aligns it to the GT person mask (480x270 px)."
    )
    metrics["depth_alignment"] = align
    # ---- representations
    metrics["variants"] = {}
    for var in VARIANTS:
        acc = {}
        per_view_med = {}
        drift = {k: [] for k in ("r4_h23", "gt_h23", "r4_gtc", "gt_gtc")}
        src_counts = {"o4": 0, "o3": 0}
        for v in views:
            z = np.load(outd / f"{v['id']}_objects3d.npz")
            tj = json.loads((outd / f"{v['id']}_objects3d.json").read_text())
            for side in SIDES:
                e = view_errors(z, var, side)
                src = z[f"{var}_{side}_src"][e["valid"]]
                src_counts["o4"] += int((src == 4).sum())
                src_counts["o3"] += int((src == 3).sum())
                for name in ("r1", "r2", "r3", "r3cyl", "r4"):
                    for fs in FS:
                        sel = e[fs]
                        for comp in ("lateral_abs", "z_abs", "lateral_rel", "z_rel"):
                            acc.setdefault((name, fs, comp), []).append(e[f"{name}_{comp}"][sel])
                        for kind in ("abs", "rel"):
                            acc.setdefault((name, fs, kind), []).append(e[f"{name}_{kind}"][sel])
                            per_view_med.setdefault((name, fs, kind), []).append(
                                (v["id"], e[f"{name}_{kind}"][sel])
                            )
                for fs in FS:
                    sel = e[fs]
                    acc.setdefault(("r2gtk", fs, "abs"), []).append(e["r2gtk_abs"][sel])
                    acc.setdefault(("r3", fs, "size"), []).append(e["r3_size"][sel])
                for t in tj[f"{var}/{side}"]["tracks"]:
                    for key, a, b in (
                        ("r4_h23", "r4_inhand23_grasp", None),
                        ("gt_h23", "gt_inhand23_grasp", None),
                        ("r4_gtc", "r4_gt_contact", None),
                        ("gt_gtc", "gt_gt_contact", None),
                    ):
                        if t.get(a):
                            drift[key].append(t[a])
        block = {"mask_source_frames": src_counts, "centre_error": {}, "r3_size_error": {}}
        for name in ("r1", "r2", "r3", "r3cyl", "r4"):
            block["centre_error"][name] = {}
            for fs in FS:
                d = {}
                for kind in ("abs", "rel"):
                    d[kind] = stat(np.concatenate(acc[(name, fs, kind)]))
                    pv = [
                        float(np.nanmedian(x))
                        for _, x in per_view_med[(name, fs, kind)]
                        if np.isfinite(x).any()
                    ]
                    d[kind]["per_view_median_of_medians"] = float(np.median(pv)) if pv else None
                block["centre_error"][name][fs] = d
        block["centre_error_decomposition"] = {
            "note": (
                "Diagnostic only (verdicts use the 3D root-relative centre error). lateral = norm of"
                " the camera-frame x,y error; z = signed camera-frame depth error (pred - GT,"
                " negative = nearer the camera than the GT box centre). The visible front surface"
                " of an object lies about half its depth in front of the GT box centre, so a"
                " negative z median is largely a definitional front-surface bias. mm."
            )
        }
        for name in ("r1", "r2", "r3", "r3cyl", "r4"):
            block["centre_error_decomposition"][name] = {
                fs: {
                    comp: (
                        stat(np.concatenate(acc[(name, fs, comp)]))
                        if comp.startswith("lateral")
                        else stat3(np.concatenate(acc[(name, fs, comp)]))
                    )
                    for comp in ("lateral_abs", "z_abs", "lateral_rel", "z_rel")
                }
                for fs in FS
            }
        block["centre_error"]["r2_gtk_camera_frame"] = {
            fs: stat(np.concatenate(acc[("r2gtk", fs, "abs")])) for fs in FS
        }
        for fs in FS:
            block["r3_size_error"][fs] = stat(np.concatenate(acc[("r3", fs, "size")]))
        pooled_drift = {}
        for tag, items in drift.items():
            pooled_drift[tag] = {
                "n_tracks": len(items),
                "trans_std_mm_median": _pct([i["trans_std_mm"] for i in items], 50),
                "rot_std_deg_median": _pct([i["rot_std_deg"] for i in items], 50),
                "trans_std_mm_p90": _pct([i["trans_std_mm"] for i in items], 90),
                "rot_std_deg_p90": _pct([i["rot_std_deg"] for i in items], 90),
            }
        block["r4_drift"] = {
            "r4_on_hands23_grasp_frames": pooled_drift["r4_h23"],
            "gt_on_the_same_frames": pooled_drift["gt_h23"],
            "r4_on_gt_contact_frames": pooled_drift["r4_gtc"],
            "gt_on_gt_contact_frames": pooled_drift["gt_gtc"],
        }
        paired = {}
        for tag, ka, kb in (
            ("hands23_grasp", "r4_inhand23_grasp", "gt_inhand23_grasp"),
            ("gt_contact", "r4_gt_contact", "gt_gt_contact"),
        ):
            pr = [
                (t[ka], t[kb])
                for v in views
                for side in SIDES
                for t in json.loads((outd / f"{v['id']}_objects3d.json").read_text())[
                    f"{var}/{side}"
                ]["tracks"]
                if t.get(ka) and t.get(kb)
            ]
            tr4 = np.array([a["trans_std_mm"] for a, _ in pr])
            tgt = np.array([b["trans_std_mm"] for _, b in pr])
            rr4 = np.array([a["rot_std_deg"] for a, _ in pr])
            rgt = np.array([b["rot_std_deg"] for _, b in pr])
            paired[tag] = {
                "n_tracks": len(pr),
                "median_frames_r4": _pct([a["n"] for a, _ in pr], 50),
                "median_frames_gt": _pct([b["n"] for _, b in pr], 50),
                "median_per_track_trans_ratio_r4_over_gt": _pct(tr4 / np.maximum(tgt, 1e-6), 50),
                "median_per_track_rot_ratio_r4_over_gt": _pct(rr4 / np.maximum(rgt, 1e-6), 50),
                "median_per_track_trans_excess_mm": _pct(tr4 - tgt, 50),
                "median_per_track_rot_excess_deg": _pct(rr4 - rgt, 50),
            }
        block["r4_drift"]["paired_tracks"] = paired
        block["r4_drift"]["note"] = (
            "R4 and GT drift use the same tracks, the same selected frames (min 5 frames) and the"
            " same statistic (std of the object translation / rotation in the wrist frame,"
            " object3d.rigidity). They are NOT identical in two ways that only inflate R4: (1) the"
            " R4 object rotation is the PCA-aligned box axes (sign/axis ambiguity) whereas GT uses"
            " the true model rotation, and (2) R4 uses the fitted wrist pose (wrist rotation is"
            " unobserved, fit z error 0.1-0.2 m) whereas GT uses the GT wrist. The R4/GT ratio is"
            " therefore an UPPER BOUND on R4's own non-rigidity. Removing (1) and (2) needs the"
            " per-frame wrist poses and box axes, which are not stored, so it would need a"
            " per-view refit."
        )
        block["r4_drift"]["ratio_is_upper_bound"] = True
        verd = {}
        for fs in ("all", "contact"):
            sz = block["r3_size_error"][fs]["median"]
            for name in ("r1", "r2", "r3", "r4"):
                med = block["centre_error"][name][fs]["rel"]["median"]
                verd.setdefault(fs, {})[name] = {
                    "verdict": cd.verdict_3d(med, sz if name == "r3" else 0.0),
                    "median_rel_centre_mm": med,
                    "median_size_error": sz if name == "r3" else None,
                }
        block["verdicts"] = verd
        metrics["variants"][var] = block
    metrics["depth_alignment"]["gt_registration_note"] = (
        "GT silhouette vs GT person mask IoU is 0.53 to 0.60 (independent re-projection, 4 views),"
        " peaking at motion-frame offset 0 (e.g. 0.534 at 0 vs 0.509 at -3 and 0.453 at +3);"
        " the GT rendering is registered, the residual is mesh-vs-mask detail (occlusion, hands,"
        " mocap error). The *_shifted variants are a sensitivity check only."
    )
    metrics["rules"] = (
        "works: median root-relative centre error <= 150 mm and (R3) median size error <= 30%; "
        "fails: median > 300 mm; else needs owner review. Verdict sets: all (not flagged) and contact "
        "(grasping hand within 2 cm of the GT object). R1, R2, R4 are judged on the centre only."
    )
    (outd / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float))
    print(json.dumps({k: metrics["variants"][k]["verdicts"] for k in VARIANTS}, indent=1))
    return metrics


# ---------------------------------------------------------------- media
def gt_box_corners(gt, c, t):
    ext, cen = gt["obj_extents"], gt[f"c{c}_obj_centre"][t]
    rot = gt[f"c{c}_obj_rot"][t]
    signs = np.array([[a, b, d] for a in (-1, 1) for b in (-1, 1) for d in (-1, 1)], float)
    return cen + (signs * ext / 2) @ rot.T


def media(root, view, skeleton, faces, var="o4fb"):
    exp = Path(root) / "experiments"
    outd = exp / "objects3d"
    vid, p, c = view["id"], view["person"], view["camera"]
    z = np.load(outd / f"{vid}_objects3d.npz")
    gt = np.load(exp / "gt" / f"{view['sequence'].replace('/', '_')}.npz")
    fit = np.load(exp / "body" / f"{vid}_full.npz")
    date = view["sequence"].split("/")[0]
    K, _ = core4d.load_cameras(root, date)[c]
    # choose the side with the most GT-contact R3 frames, and a mid frame of them
    best = None
    for side in SIDES:
        pre = f"{var}_{side}_"
        ok = z[pre + "valid"] & z[pre + "gt_contact"] & ~z["flagged"]
        ok &= np.isfinite(z[pre + "sbox_center"]).all(1)
        idx = np.nonzero(ok)[0]
        if len(idx) and (best is None or len(idx) > len(best[1])):
            best = (side, idx)
    if best is None:
        return None
    side, idx = best
    pre = f"{var}_{side}_"
    t = int(idx[len(idx) // 2])
    # ---- turntable, in the fit frame: GT shifted by the mid-hip offset
    shift = z["fit_root"][t] - z["gt_root"][t]
    mesh = pose_mesh(skeleton, fit["rotations"][t], fit["betas"], fit["transl"][t])
    box = o3.Box(
        z[pre + "sbox_center"][t].astype(float),
        z[pre + "sbox_axes"][t].astype(float),
        z[pre + "sbox_half"][t].astype(float),
    )
    red = o3.box_corners(box)
    green = gt_box_corners(gt, c, t) + shift
    centre = green.mean(0)
    half = max(
        0.6, float(np.abs(red - centre).max()) * 1.3, float(np.abs(green - centre).max()) * 1.3
    )
    P = 480
    panels = []
    for yaw in (0, 90, 180, 270):
        th = np.radians(yaw)
        rot = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
        tf = lambda q: (np.asarray(q) - centre) @ rot.T
        pts = lambda q: q[:, :2] / half * (P * 0.45) + P / 2
        vv = tf(mesh.vertices)
        img = e3.shade(np.full((P, P, 3), 255, np.uint8), pts(vv), vv[:, 2], vv, faces, 0.5)
        e3.draw_wire(img, pts(tf(green)), o3.BOX_EDGES, (0, 160, 0), 3)
        e3.draw_wire(img, pts(tf(red)), o3.BOX_EDGES, (0, 0, 220), 2)
        e3.text(img, f"{vid[-14:]} {side} t={t} yaw {yaw}", (8, 24), 0.5, (255, 255, 255))
        panels.append(img)
    tpath = outd / f"{vid}_turntable.jpg"
    cv2.imwrite(str(tpath), np.concatenate(panels, 1), [cv2.IMWRITE_JPEG_QUALITY, 88])
    # ---- video: camera frame with the GT box (green, pinhole) and the method box (red, weak camera)
    vf = gt[f"c{c}_video_frame"]
    cap = cv2.VideoCapture(str(Path(root) / view["sequence"] / f"camera{c}" / "color.mp4"))
    ow, oh = 960, 540
    vpath = outd / f"{vid}_objects3d.mp4"
    ff = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{ow}x{oh}",
            "-r",
            "7.5",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(vpath),
        ],
        stdin=subprocess.PIPE,
    )
    pos = -1
    for tt in range(0, len(vf), 2):
        want = int(vf[tt])
        if want < 0:
            continue
        if want != pos + 1:
            cap.set(cv2.CAP_PROP_POS_FRAMES, want)
            pos = want - 1
        ok, bgr = cap.read()
        pos += 1
        if not ok:
            break
        img = cv2.resize(bgr, (ow, oh))
        gc = gt_box_corners(gt, c, tt)
        uv = np.stack(
            [K[0, 0] * gc[:, 0] / gc[:, 2] + K[0, 2], K[1, 1] * gc[:, 1] / gc[:, 2] + K[1, 2]], 1
        )
        e3.draw_wire(img, uv / 2.0, o3.BOX_EDGES, (0, 200, 0), 2)
        if (
            z[pre + "valid"][tt]
            and not z["flagged"][tt]
            and np.isfinite(z[pre + "sbox_center"][tt]).all()
        ):
            b = o3.Box(
                z[pre + "sbox_center"][tt].astype(float),
                z[pre + "sbox_axes"][tt].astype(float),
                z[pre + "sbox_half"][tt].astype(float),
            )
            q = o3.project(
                o3.box_corners(b),
                fit["camera_scale"],
                fit["camera_frame_scale"][tt],
                fit["camera_offset"][tt],
            )
            e3.draw_wire(img, q * [ow, oh], o3.BOX_EDGES, (0, 0, 255), 2)
        e3.text(img, f"{vid[-14:]} t={tt} {side}  green: GT box  red: {var} R3", (10, 28), 0.6)
        ff.stdin.write(img.tobytes())
    ff.stdin.close()
    ff.wait()
    cap.release()
    return {"turntable": str(tpath), "video": str(vpath), "side": side, "frame": t}


def media_phase(root, skeleton, faces):
    outd = Path(root) / "experiments" / "objects3d"
    views = [
        v
        for v in json.loads((Path(root) / "experiments/gt/views.json").read_text())
        if v["id"] not in EXCLUDED and (outd / f"{v['id']}_objects3d.npz").exists()
    ]
    score = []
    for v in views:
        z = np.load(outd / f"{v['id']}_objects3d.npz")
        n = max(
            int(
                (
                    z[f"o4fb_{s}_valid"]
                    & z[f"o4fb_{s}_gt_contact"]
                    & ~z["flagged"]
                    & np.isfinite(z[f"o4fb_{s}_sbox_center"]).all(1)
                ).sum()
            )
            for s in SIDES
        )
        score.append((n, v))
    seen, chosen = set(), []
    for n, v in sorted(score, key=lambda x: -x[0]):
        if v["sequence"] in seen:
            continue
        seen.add(v["sequence"])
        chosen.append(v)
        if len(chosen) == 4:
            break
    info = {}
    for v in chosen:
        info[v["id"]] = media(root, v, skeleton, faces)
        print("media", v["id"], info[v["id"]], flush=True)
    m = json.loads((outd / "metrics.json").read_text())
    m["media"] = info
    (outd / "metrics.json").write_text(json.dumps(m, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default="data/core4d")
    ap.add_argument("--views", nargs="*")
    ap.add_argument("--pool-only", action="store_true")
    ap.add_argument("--media-only", action="store_true")
    ap.add_argument("--refit", action="store_true")
    args = ap.parse_args()
    root = Path(args.root)
    outd = root / "experiments" / "objects3d"
    outd.mkdir(parents=True, exist_ok=True)
    skeleton = load_face_models("models").skeleton
    faces = np.asarray(skeleton.model.faces, np.int64)
    if not (args.pool_only or args.media_only):
        views = json.loads((root / "experiments/gt/views.json").read_text())
        views = [
            v
            for v in views
            if v["id"] not in EXCLUDED and (not args.views or v["id"] in args.views)
        ]
        t0 = time.time()
        for v in views:
            dest = outd / f"{v['id']}_objects3d.npz"
            if dest.exists() and not args.refit:
                print(f"{v['id']}: exists, skipped", flush=True)
                continue
            t1 = time.time()
            run_view(root, v, skeleton, faces)
            print(
                f"{v['id']}: {time.time() - t1:.0f} s (elapsed {time.time() - t0:.0f} s)",
                flush=True,
            )
    if not args.media_only:
        pool(root)
    if not args.pool_only:
        media_phase(root, skeleton, faces)


if __name__ == "__main__":
    main()
