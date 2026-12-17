"""Task 5: lift the object masks into the body's 3D frame and compare representations R1 to R4.

Run from the repo root with the main venv:
``PYTHONPATH=src .venv/bin/python scripts/adl_objects/object_3d.py [--clips 1 10] [--no-media]``.

Reads (all under ``data/etri_activity3d``): ``cache/<n>_full.npz`` (SMPL-X fit and weak camera),
``experiments/objects/<n>_tracks.npz`` (O3/O4 masks), ``experiments/objects/<n>_body_sil.npz`` is not
needed (the z-buffer gives the silhouette), ``experiments/depth/<n>_depth.npz`` (Depth Anything V2
inverse depth) and the video. Writes ``experiments/objects3d/``: ``<n>_objects3d.npz``,
``metrics.json``, ``review/<n>_objects3d.mp4`` and ``review/<n>_turntable.jpg``.

Depth alignment fits the body's metric depth to the inverse depth as ``z_body ~ a * inv + b`` (not
``1/z_body``): the weak camera has no camera distance, so MediaPipe world z is hip-centred and can be
zero or negative. Locally 1/(D + z) is linear in z, so this is the same model. Nearer = smaller z, so
a correct fit has a < 0.
"""

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from kinetic_augment.augmentations import object3d as o3
from kinetic_augment.augmentations.contact import match_sides
from kinetic_augment.augmentations.objects import track_runs, unpack_masks
from kinetic_augment.body_model.assembly import global_rotations, pose_mesh
from kinetic_augment.body_model.face_pipeline import load_face_models

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/etri_activity3d"
OUT = DATA / "experiments/objects3d"
VIDEOS = DATA / "raw/sample/videos"
W, H = 480, 270
CLIPS = (1, 10, 24, 29)
WRISTS = {"left": 20, "right": 21}
SIDE_NAMES = ("left", "right")
POSE_WRISTS = (15, 16)  # MediaPipe pose left / right wrist
MIRROR_DIAGONALS = 3.0  # object further than this many hand-box diagonals from both wrists
MIRROR_FRACTION = 0.5
MIN_ROT_OBSERVED = 0.5
KNOWN_MIRROR_CLIPS = (10,)  # Hands23 tracks the reflection in the bathroom mirror (reviewed by eye)
MIN_TRACK = 5
MIN_SIL = 200
MIN_POINTS = 30
MAX_CLOUD = 500
SRCS = ("o4", "o3")  # O4 is the primary source (ruling); O3 is reported for comparison
THRESH = {
    "align_rel_resid": {"works": 0.15, "fails": 0.30},
    "align_kept_fraction": {"works": 0.8, "fails": 0.5},
    "align_gain_over_constant": {"works": 0.4, "fails": 0.2},
    "r1_r2_dist_mm": {"works": 50.0, "fails": 120.0},
    "r3_iou": {"works": 0.5, "fails": 0.3},
    "r4_trans_std_mm": {"works": 30.0, "fails": 60.0},
    "r4_rot_std_deg": {"works": 20.0, "fails": 45.0},
}
NOTES = [
    "Depth model z ~ a*inv + b linearises 1/(D + z): it assumes the object's depth span is small"
    " relative to the subject distance (D). Fine for a hand-sized object at a few metres, wrong"
    " for large or very near objects.",
    "Frames whose fitted slope has the wrong sign (a >= 0) are dropped. This biases the residuals"
    " of the surviving frames favourably: the reported alignment residual is for frames where the"
    " fit happened to agree with the body, not for all frames.",
    "The local rotation of wrist joints 20 and 21 is exactly zero on most grasp frames (hand_valid"
    " is about 0 to 8 percent), so the wrist frame used by R1 and R4 is mostly the elbow chain's"
    " orientation: forearm twist and hand orientation are unobserved. R1 and R4 get 'needs owner"
    " review' where the non-zero fraction of in-grasp frames is below 0.5. Cloth and garments are"
    " also not rigid, so a rigid hand-relative pose is the wrong model for them regardless.",
    "The grasping wrist of a track is the majority nearest-pose-wrist side over its frames"
    " (contact.match_sides), not the Hands23 side label; per-frame matching inside a track would"
    " make the R1 offset incoherent. Mismatch rates are reported per clip and per track.",
    "R1 is scored on in-grasp frames (Hands23 object_contact), like R4, with the all-frames"
    " numbers kept as secondary fields. Verdicts do not read 'works' when the reference R2"
    " centroid fails or the track is a mirror reflection.",
]
SKIN = np.array([150, 170, 200], float)
LIGHT = np.array([0.3, -0.5, -1.0]) / np.linalg.norm([0.3, -0.5, -1.0])
YELLOW, MAGENTA = (0, 220, 255), (255, 0, 255)


# ---------------------------------------------------------------- body depth and alignment
def zbuffer(verts, faces, scale, fs, off):
    """(H, W) float32 front-most world z per pixel (1e9 where no body), painter's order."""
    px = np.rint(o3.project(verts, scale, fs, off) * [W, H]).astype(np.int32)
    tri_z = verts[faces, 2].mean(1)
    img = np.full((H, W), 1e9, np.float32)
    zv = verts[:, 2]
    for f in np.argsort(-tri_z):
        cv2.fillConvexPoly(img, px[faces[f]], (float(zv[faces[f]].mean()),))
    return img


def align_frame(zb, inv, exclude):
    """Robust per-frame fit of body z to inverse depth on eroded silhouette pixels."""
    sil = cv2.erode((zb < 1e8).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    sil &= ~exclude
    n = int(sil.sum())
    out = {"n_sil": n, "ok": False}
    if n < MIN_SIL:
        return out, None
    x, z = inv[sil], zb[sil]
    idx = np.random.default_rng(0).choice(n, min(n, 4000), replace=False)
    a, b = o3.fit_affine(x[idx], z[idx])
    rel, ab = o3.alignment_residual(x, z, a, b)
    span = np.percentile(z, 95) - np.percentile(z, 5)
    out.update(
        a=a,
        b=b,
        rel=rel,
        abs_mm=ab * 1000,
        span_mm=span * 1000,
        const_rel=float(np.median(np.abs(z - np.median(z)))) / max(span, 1e-9),
        ok=bool(a < 0),
    )
    return out, (x[idx], z[idx])


# ---------------------------------------------------------------- per-track processing
def cloud_for_frame(mask, inv, a, b, cam, t):
    rr, cc = np.nonzero(mask)
    if len(rr) < MIN_POINTS:
        return None
    z = a * inv[rr, cc] + b
    med = np.median(z)
    mad = max(1.4826 * np.median(np.abs(z - med)), 0.02)
    keep = np.abs(z - med) <= 3 * mad
    if keep.sum() < MIN_POINTS:
        return None
    uv = np.stack([cc, rr], 1)[keep] / np.array([W, H])
    return o3.backproject(uv, z[keep], cam["scale"], cam["fs"][t], cam["off"][t])


def smooth_cylinder(cyls):
    c = o3.moving_average(np.array([x.center if x else [np.nan] * 3 for x in cyls]))
    axes = np.array([x.axis if x else [np.nan] * 3 for x in cyls])
    prev = None
    for i in range(len(axes)):
        if np.isfinite(axes[i]).all():
            if prev is not None and axes[i] @ prev < 0:
                axes[i] = -axes[i]
            prev = axes[i]
    ax = o3.moving_average(axes)
    ax = ax / np.linalg.norm(ax, axis=1, keepdims=True)
    rad = o3.moving_average(np.array([[x.radius if x else np.nan] for x in cyls]))[:, 0]
    hl = o3.moving_average(np.array([[x.half_length if x else np.nan] for x in cyls]))[:, 0]
    return c, ax, rad, hl


def hands23_sides(clip, fit, T):
    """Per frame and Hands23 label side: the anatomical side by nearest pose wrist.

    Reuses ``contact.match_sides`` (greedy box-centre to wrist distance, as ``contact.py`` does).
    Returns (match (T, 2) int, -1 where unmatched; box diagonal in px (T, 2); wrist px (T, 2, 2);
    frame size; clip-level mismatch stats).
    """
    j = json.loads((DATA / f"hands23/{clip}_RGB_hands23.json").read_text())
    size = (float(j["width"]), float(j["height"]))
    wr = np.asarray(fit["pose_image"][:, list(POSE_WRISTS), :2], float) * size
    ok = np.asarray(fit["pose_observed"][:, list(POSE_WRISTS)], bool) & np.isfinite(wr).all(2)
    match = np.full((T, 2), -1, int)
    diag = np.full((T, 2), np.nan)
    n_match = n_mis = 0
    for t, fr in enumerate(j["frames"][:T]):
        if not fr or not fr.get("hands"):
            continue
        hands = fr["hands"]
        for h, sd in zip(hands, match_sides(hands, wr[t], ok[t], size)):
            if h.get("side") not in SIDE_NAMES:
                continue
            lab = SIDE_NAMES.index(h["side"])
            x0, y0, x1, y1 = h["box"]
            if np.isnan(diag[t, lab]):
                diag[t, lab] = np.hypot((x1 - x0) * size[0], (y1 - y0) * size[1])
            if sd is None:
                continue
            n_match += 1
            n_mis += int(sd != lab)
            if match[t, lab] < 0:
                match[t, lab] = sd
    stats = {
        "matched_detections": n_match,
        "mismatched_detections": n_mis,
        "mismatch_rate": n_mis / n_match if n_match else None,
    }
    return match, diag, np.where(ok[..., None], wr, np.nan), size, stats


def choose_wrist(match, lab, run):
    """Grasping wrist for a track: majority nearest-wrist side over its frames (label side if none)."""
    m = match[run[0] : run[1] + 1, lab]
    m = m[m >= 0]
    if len(m) == 0:
        return lab, 0.0
    wside = int(np.bincount(m, minlength=2).argmax())
    return wside, float((m != wside).mean())


def process_run(ctx, side, wside, src, run, fit_mode, masks):
    """Everything for one track (frames run[0]..run[1]) under one depth-fit mode."""
    t0, t1 = run
    ts = np.arange(t0, t1 + 1)
    n = len(ts)
    cam = ctx["cam"]
    Rw, pw = ctx["wrist_rot"][wside], ctx["wrist_pos"][wside]
    cents = np.full((n, 3), np.nan)
    clouds, boxes, cyls = [None] * n, [None] * n, [None] * n
    for i, t in enumerate(ts):
        if not np.isfinite(pw[t]).all():
            continue
        if fit_mode == "frame":
            if not ctx["depth_ok"][t]:
                continue
            a, b = ctx["depth_a"][t], ctx["depth_b"][t]
        else:
            a, b = ctx["clip_a"], ctx["clip_b"]
        pts = cloud_for_frame(masks[t], ctx["inv"][t].astype(np.float32), a, b, cam, t)
        if pts is None:
            continue
        clouds[i] = pts
        cents[i] = pts.mean(0)
        boxes[i] = o3.pca_box(pts)
        cyls[i] = o3.fit_cylinder(pts)
    valid = np.isfinite(cents).all(1)
    res = {"ts": ts, "valid": valid, "cents": cents, "clouds": clouds, "boxes": boxes}
    # is the local wrist rotation in the fit non-zero (observed)? exactly zero means unobserved
    lab = SIDE_NAMES.index(side)
    res["rot_obs"] = ctx["wrist_rot_nz"][wside][ts]
    # mirror-reflection test: object centroid in the image further than MIRROR_DIAGONALS
    # hand-box diagonals from BOTH pose wrists
    far = np.full(n, np.nan)
    fw, fh = ctx["frame_wh"]
    for i, t in enumerate(ts):
        rr, cc = np.nonzero(masks[t])
        d = ctx["diag"][t, lab]
        if len(rr) == 0 or not np.isfinite(d) or d <= 0:
            continue
        c = np.array([cc.mean() * fw / W, rr.mean() * fh / H])
        dist = np.linalg.norm(ctx["wr_px"][t] - c, axis=1)
        if np.isfinite(dist).any():
            far[i] = float(np.nanmin(dist) > MIRROR_DIAGONALS * d)
    res["mirror_frac"] = float(np.nanmean(far)) if np.isfinite(far).any() else float("nan")
    if valid.sum() < 1:
        return res
    # R1: offset in the wrist frame from the first 5 valid frames of the track
    vi = np.nonzero(valid)[0]
    first = vi[:MIN_TRACK]
    local = np.array([o3.to_wrist_frame(cents[i], Rw[ts[i]], pw[ts[i]]) for i in first])
    offset = np.median(local, 0)
    pred = np.array([o3.from_wrist_frame(offset, Rw[t], pw[t]) for t in ts])
    static = np.median(cents[first], 0)
    # diagnostic: carry only the wrist position (no wrist rotation)
    off_t = np.median(cents[first] - pw[ts[first]], 0)
    dt = (pw[ts] + off_t) - cents
    # diagnostic: the same rigid carry anchored to the OTHER wrist (tests the left/right mapping)
    ow = "right" if wside == "left" else "left"
    Ro, po = ctx["wrist_rot"][ow], ctx["wrist_pos"][ow]
    loc_o = np.array([o3.to_wrist_frame(cents[i], Ro[ts[i]], po[ts[i]]) for i in first])
    off_o = np.nanmedian(loc_o, 0)
    pred_o = np.array([o3.from_wrist_frame(off_o, Ro[t], po[t]) for t in ts])
    do = pred_o - cents
    d = pred - cents
    res.update(
        r1_offset=offset,
        r1_pred=pred,
        r1_delayed=bool(first[0] != 0),
        r1_dist_mm=np.linalg.norm(d, axis=1) * 1000,
        r1_xy_mm=np.linalg.norm(d[:, :2], axis=1) * 1000,
        r1_z_mm=np.abs(d[:, 2]) * 1000,
        static_dist_mm=np.linalg.norm(static - cents, axis=1) * 1000,
        r1t_dist_mm=np.linalg.norm(dt, axis=1) * 1000,
        r1o_dist_mm=np.linalg.norm(do, axis=1) * 1000,
    )
    # R3: raw boxes -> aligned axes -> smoothed
    rots = np.array([b.rot if b else np.full((3, 3), np.nan) for b in boxes])
    rots = o3.align_axes(rots)
    centres = np.array([b.center if b else [np.nan] * 3 for b in boxes])
    halves = np.array([b.half if b else [np.nan] * 3 for b in boxes])
    sc, sr, sh = o3.smooth_track(centres, rots, 5, extra=halves)
    cc, ca, cr, ch = smooth_cylinder(cyls)
    res.update(
        box_rot=rots,
        box_center=centres,
        box_half=halves,
        sbox_center=sc,
        sbox_rot=sr,
        sbox_half=sh,
        cyl_center=cc,
        cyl_axis=ca,
        cyl_radius=cr,
        cyl_half=ch,
    )
    iou_b, iou_c, ceil = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    for i, t in enumerate(ts):
        if not valid[i] or not np.isfinite(sc[i]).all():
            continue
        m = masks[t]
        pr = lambda p: o3.project(p, cam["scale"], cam["fs"][t], cam["off"][t])
        iou_b[i] = o3.hull_iou(pr(o3.box_corners(o3.Box(sc[i], sr[i].T, sh[i]))), m)
        cyl = o3.Cylinder(cc[i], ca[i], cr[i], ch[i])
        iou_c[i] = o3.hull_iou(pr(o3.cylinder_outline(cyl)), m)
        rr, c_ = np.nonzero(m)
        ceil[i] = o3.hull_iou(np.stack([c_, rr], 1) / np.array([W, H]), m)
    res.update(iou_box=iou_b, iou_cyl=iou_c, iou_ceiling=ceil)

    # R4: pose relative to the wrist
    def rel(cen, rot):
        tr = np.full((n, 3), np.nan)
        ro = np.full((n, 3, 3), np.nan)
        for i, t in enumerate(ts):
            if np.isfinite(cen[i]).all() and np.isfinite(rot[i]).all():
                tr[i] = o3.to_wrist_frame(cen[i], Rw[t], pw[t])
                ro[i] = Rw[t].T @ rot[i]
        return tr, ro

    res["r4_raw"] = rel(cents, rots)
    res["r4_smooth"] = rel(sc, sr)
    contact = ctx["contact"][side][ts]
    res["contact"] = contact
    return res


def rigidity_of(tr_ro, sel):
    tr, ro = tr_ro
    ok = sel & np.isfinite(tr).all(1) & np.isfinite(ro).all((1, 2))
    if ok.sum() < MIN_TRACK:
        return None
    s = o3.rigidity(tr[ok], ro[ok])
    ax = o3.align_axes(list(ro[ok]))[:, :, 0]  # first principal axis in wrist frame
    ax = np.array([a if a @ ax[0] >= 0 else -a for a in ax])
    mean = ax.mean(0)
    mean /= np.linalg.norm(mean)
    s["axis1_std_deg"] = float(
        np.degrees(np.sqrt((np.arccos(np.clip(ax @ mean, -1, 1)) ** 2).mean()))
    )
    s["n"] = int(ok.sum())
    return s


def track_metrics(res, fit_mode):
    """Scalar metrics for one processed run (None if nothing valid)."""
    if "r1_pred" not in res:
        return None
    v = res["valid"]
    sel = res["contact"] & v
    used = "contact"
    if sel.sum() < MIN_TRACK:
        sel, used = v.copy(), "track"
    m = {
        "n_frames": int(len(v)),
        "n_valid": int(v.sum()),
        "r1_delayed": res["r1_delayed"],
        "r4_frames_used": used,
    }
    # R1 (carried along during contact) is scored on the in-grasp frames `sel`, like R4; the
    # all-valid-frames numbers are kept as secondary `_all` fields.
    for k in ("r1_dist_mm", "r1_xy_mm", "r1_z_mm", "static_dist_mm", "r1t_dist_mm", "r1o_dist_mm"):
        x = res[k][sel]
        m[k + "_median"] = float(np.nanmedian(x)) if len(x) else None
    for k in ("r1_dist_mm", "r1_xy_mm", "r1_z_mm"):
        x = res[k][v]
        m[k + "_all_median"] = float(np.nanmedian(x)) if len(x) else None
    for k in ("iou_box", "iou_cyl", "iou_ceiling"):
        x = res[k][v]
        m[k + "_median"] = float(np.nanmedian(x)) if len(x) else None
    m["n_sel"] = int(sel.sum())
    m["wrist_rot_observed_fraction"] = float(res["rot_obs"][sel].mean()) if sel.any() else None
    m["mirror_fraction"] = res["mirror_frac"]
    m["r4_raw"] = rigidity_of(res["r4_raw"], sel)
    m["r4_smooth"] = rigidity_of(res["r4_smooth"], sel)
    cw = res["cents"][sel]
    m["world_std_mm"] = float(np.sqrt(np.nanvar(cw, 0).sum()) * 1000) if len(cw) else None
    m["jitter"] = {
        "r1_mm": o3.jitter_mm(res["r1_pred"]),
        "r2_mm": o3.jitter_mm(res["cents"]),
        "r3_mm": o3.jitter_mm(res["sbox_center"]),
        "r4_mm": o3.jitter_mm(res["r4_raw"][0]),
        "r2_rot_deg": o3.rot_jitter_deg(res["box_rot"]),
        "r3_rot_deg": o3.rot_jitter_deg(res["sbox_rot"]),
    }
    # z extent of the cloud relative to its in-plane size: a sanity check on the lifted shape
    zr = []
    for pts in res["clouds"]:
        if pts is not None:
            ext = np.percentile(pts, 95, 0) - np.percentile(pts, 5, 0)
            zr.append(ext[2] / max(ext[0], ext[1], 1e-6))
    m["z_to_plane_extent"] = float(np.median(zr)) if zr else None
    return m


# ---------------------------------------------------------------- verdicts
def label(value, key, higher_is_better=False):
    t = THRESH[key]
    if higher_is_better:
        return (
            "works"
            if value >= t["works"]
            else "fails" if value < t["fails"] else "needs owner review"
        )
    return (
        "works" if value <= t["works"] else "fails" if value > t["fails"] else "needs owner review"
    )


def med(vals):
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    return float(np.median(vals)) if vals else None


def wavg(vals, weights):
    pairs = [(v, w) for v, w in zip(vals, weights) if v is not None and np.isfinite(v) and w > 0]
    if not pairs:
        return None
    return float(np.average([p[0] for p in pairs], weights=[p[1] for p in pairs]))


def summarise(tm_list, runs_res):
    """Pool per-track metrics into one (clip, side, src) summary."""
    tms = [m for m in tm_list if m]
    if not tms:
        return None
    w = np.array([m["n_valid"] for m in tms], float)
    pooled = lambda k: float(np.average([m[k] for m in tms], weights=w))
    s = {
        "n_tracks": len(tms),
        "n_valid_frames": int(w.sum()),
        "r1_frames_used": (lambda u: u.pop() if len(u) == 1 else "mixed")(
            {m["r4_frames_used"] for m in tms}
        ),
        "r1_r2_dist_mm_median": med([m["r1_dist_mm_median"] for m in tms]),
        "r1_r2_xy_mm_median": med([m["r1_xy_mm_median"] for m in tms]),
        "r1_r2_z_mm_median": med([m["r1_z_mm_median"] for m in tms]),
        "r1_r2_dist_all_frames_mm_median": med([m["r1_dist_mm_all_median"] for m in tms]),
        "wrist_rotation_observed_fraction": wavg(
            [m["wrist_rot_observed_fraction"] for m in tms], [m["n_sel"] for m in tms]
        ),
        "mirror_fraction": wavg([m["mirror_fraction"] for m in tms], w),
        "side_mismatch_rate": wavg([m["side_mismatch"] for m in tms], [m["n_frames"] for m in tms]),
        "static_dist_mm_median": med([m["static_dist_mm_median"] for m in tms]),
        "r1_other_wrist_dist_mm_median": med([m["r1o_dist_mm_median"] for m in tms]),
        "r1_trans_only_dist_mm_median": med([m["r1t_dist_mm_median"] for m in tms]),
        "r3_iou_box_median": med([m["iou_box_median"] for m in tms]),
        "r3_iou_cyl_median": med([m["iou_cyl_median"] for m in tms]),
        "mask_hull_ceiling_median": med([m["iou_ceiling_median"] for m in tms]),
        "z_to_plane_extent_median": med([m["z_to_plane_extent"] for m in tms]),
        "world_std_mm_median": med([m["world_std_mm"] for m in tms]),
    }
    for k in ("r4_raw", "r4_smooth"):
        ok = [m[k] for m in tms if m[k]]
        s[k] = {
            x: med([o[x] for o in ok]) for x in ("trans_std_mm", "rot_std_deg", "axis1_std_deg")
        }
        s[k]["n_tracks"] = len(ok)
    s["jitter"] = {k: med([m["jitter"][k] for m in tms]) for k in tms[0]["jitter"]}
    return s


def _caveat(out, key, summ, r2_label, needs_rot, needs_r2):
    """Carry the mirror, unobserved-wrist-rotation and failed-reference caveats into a verdict."""
    v = out[key]
    notes = []
    if summ.get("mirror_clip_flag"):
        notes.append(
            "mirror-reflection clip (flagged explicitly: the tracks follow the reflection)"
        )
        if v["label"] == "works":
            v["label"] = "needs owner review"
    elif summ["mirror_fraction"] is not None and summ["mirror_fraction"] > MIRROR_FRACTION:
        notes.append(
            f"mirror-reflection track ({summ['mirror_fraction']:.0%} of frames the object is more"
            f" than {MIRROR_DIAGONALS:g} hand-box diagonals from both wrists)"
        )
        if v["label"] == "works":
            v["label"] = "needs owner review"
    rot = summ["wrist_rotation_observed_fraction"]
    if needs_rot and rot is not None and rot < MIN_ROT_OBSERVED:
        notes.append(
            f"wrist rotation unobserved ({rot:.0%} of in-grasp frames have a non-zero wrist"
            " rotation; the orientation is only the elbow chain)"
        )
        v["label"] = "needs owner review"
    if needs_r2 and r2_label == "fails":
        notes.append("its reference quantity, the R2 centroid, fails the depth alignment")
        if v["label"] == "works":
            v["label"] = "needs owner review"
    if notes:
        v["caveats"] = notes
        v["reason"] += "; caveats: " + "; ".join(notes)


def r3_verdict(summ):
    """R3 is only a 2D consistency check: the PCA box is fitted to the back-projection of the
    mask it is re-projected onto, so a high IoU is expected by construction. It never reads
    'works' (owner item R-1 is the real test); the 2D label is kept as `label_2d`."""
    box, cyl = summ["r3_iou_box_median"], summ["r3_iou_cyl_median"]
    primitive = "box" if box >= cyl else "cylinder"
    best = max(box, cyl)
    n = summ["n_valid_frames"]
    reason = (
        "2D consistency check only (box fitted to the mask it is scored against); "
        f"median reprojection IoU box {box:.2f}, cylinder {cyl:.2f}, best primitive {primitive}"
        f" (mask-hull ceiling {summ['mask_hull_ceiling_median']:.2f}), {n} valid frames"
    )
    if n < MIN_TRACK:
        reason += f"; only {n} valid frames, below the minimum of {MIN_TRACK}"
    return {
        "label": "needs owner review",
        "label_2d": label(best, "r3_iou", True),
        "primitive": primitive,
        "reason": reason,
    }


def verdicts(summ, align):
    out = {}
    if summ is None:
        return {
            k: {"label": "needs owner review", "reason": "no valid track"}
            for k in ("R1", "R2", "R3", "R4")
        }
    d = summ["r1_r2_dist_mm_median"]
    used = {
        "contact": "in-grasp frames",
        "track": "all track frames (fewer than 5 in-grasp frames)",
        "mixed": "in-grasp frames where a track had 5 or more, else all its track frames",
    }[summ.get("r1_frames_used", "contact")]
    out["R1"] = {
        "label": label(d, "r1_r2_dist_mm"),
        "reason": f"median R1 to R2 centroid distance {d:.0f} mm on {used} (xy"
        f" {summ['r1_r2_xy_mm_median']:.0f}, z {summ['r1_r2_z_mm_median']:.0f}; all track frames"
        f" {summ['r1_r2_dist_all_frames_mm_median']:.0f}); a fixed world point would be"
        f" {summ['static_dist_mm_median']:.0f} mm off, wrist translation only"
        f" {summ['r1_trans_only_dist_mm_median']:.0f} mm",
    }
    out["R2"] = dict(align["verdict"])
    out["R2"]["reason"] = (
        "R2 inherits depth alignment: "
        + align["verdict"]["reason"]
        + (f"; cloud z extent / in-plane extent {summ['z_to_plane_extent_median']:.2f}")
    )
    out["R3"] = r3_verdict(summ)
    r4 = summ["r4_raw"]
    if r4["trans_std_mm"] is None:
        out["R4"] = {"label": "needs owner review", "reason": "no track with 5+ in-grasp frames"}
    else:
        lt, lr = label(r4["trans_std_mm"], "r4_trans_std_mm"), label(
            r4["rot_std_deg"], "r4_rot_std_deg"
        )
        order = ["works", "needs owner review", "fails"]
        lab = order[max(order.index(lt), order.index(lr))]
        out["R4"] = {
            "label": lab,
            "reason": f"median in-grasp translation std {r4['trans_std_mm']:.0f} mm (world"
            f" std {summ['world_std_mm_median']:.0f} mm), rotation std"
            f" {r4['rot_std_deg']:.0f} deg (first axis {r4['axis1_std_deg']:.0f} deg)",
        }
    r2 = out["R2"]["label"]
    _caveat(out, "R1", summ, r2, needs_rot=True, needs_r2=True)
    _caveat(out, "R4", summ, r2, needs_rot=True, needs_r2=True)
    _caveat(out, "R3", summ, r2, needs_rot=False, needs_r2=False)
    _caveat(out, "R2", summ, r2, needs_rot=False, needs_r2=False)
    return out


# ---------------------------------------------------------------- clip driver
def run_clip(clip, skeleton):
    fit = np.load(DATA / f"cache/{clip}_full.npz")
    tr = np.load(DATA / f"experiments/objects/{clip}_tracks.npz")
    dz = np.load(DATA / f"experiments/depth/{clip}_depth.npz")
    inv = dz["inv_depth"]
    T = len(fit["rotations"])
    match, diag, wr_px, frame_wh, side_stats = hands23_sides(clip, fit, T)
    wrist_rot_nz = {
        s: np.linalg.norm(fit["rotations"][:, j], axis=1) > 1e-9 for s, j in WRISTS.items()
    }
    faces = np.asarray(skeleton.model.faces, np.int64)
    parents = skeleton.parents
    cam = {
        "scale": fit["camera_scale"],
        "fs": fit["camera_frame_scale"],
        "off": fit["camera_offset"],
    }
    masks = {
        src: {
            s: unpack_masks(tr[f"{s}_{'o4_' if src == 'o4' else ''}mask_packed"], (H, W))
            for s in WRISTS
        }
        for src in SRCS
    }
    # the O4 masks (both hands), dilated, are kept out of the body fit. O3 masks are not: they
    # often cover the whole person, which would empty the fit.
    allm = np.zeros((T, H, W), bool)
    for s in WRISTS:
        allm |= masks["o4"][s]
    ker = np.ones((7, 7), np.uint8)
    # body pose, z-buffer, wrist frames, per-frame depth fit
    verts = (
        np.zeros((T, len(skeleton.model.v_template), 3), np.float32)
        if hasattr(skeleton.model, "v_template")
        else None
    )
    wrist_rot = {s: np.zeros((T, 3, 3)) for s in WRISTS}
    wrist_pos = {s: np.zeros((T, 3)) for s in WRISTS}
    fits = [None] * T
    pool_x, pool_z = [], []
    for t in range(T):
        mesh = pose_mesh(skeleton, fit["rotations"][t], fit["betas"], fit["transl"][t])
        if not np.isfinite(mesh.vertices).all():  # a frame with a non-finite fit
            verts[t] = np.nan
            wrist_rot_nan = np.full((3, 3), np.nan)
            for s in WRISTS:
                wrist_rot[s][t], wrist_pos[s][t] = wrist_rot_nan, np.nan
            fits[t] = {"n_sil": 0, "ok": False}
            continue
        if verts is None:
            verts = np.zeros((T,) + mesh.vertices.shape, np.float32)
        verts[t] = mesh.vertices
        gr = global_rotations(fit["rotations"][t], parents)
        for s, j in WRISTS.items():
            wrist_rot[s][t], wrist_pos[s][t] = gr[j], mesh.joints[j]
        zb = zbuffer(mesh.vertices, faces, cam["scale"], cam["fs"][t], cam["off"][t])
        excl = cv2.dilate(allm[t].astype(np.uint8), ker).astype(bool)
        f, pool = align_frame(zb, inv[t].astype(np.float32), excl)
        fits[t] = f
        if pool is not None and f["ok"]:
            pool_x.append(pool[0][:800])
            pool_z.append(pool[1][:800])
    ok = np.array([bool(f["ok"]) for f in fits])
    a_arr = np.array([f.get("a", np.nan) for f in fits])
    b_arr = np.array([f.get("b", np.nan) for f in fits])
    clip_a, clip_b = o3.fit_affine(np.concatenate(pool_x), np.concatenate(pool_z))
    # per-clip fit evaluated on each kept frame (re-rasterising is not needed: reuse the pools)
    rel_frame = np.array([f.get("rel", np.nan) for f in fits])
    clip_rel = []
    for x, z in zip(pool_x, pool_z):
        clip_rel.append(o3.alignment_residual(x, z, clip_a, clip_b)[0])
    align = {
        "frames": T,
        "kept": int(ok.sum()),
        "kept_fraction": float(ok.mean()),
        "dropped_small_sil": int(sum(f["n_sil"] < MIN_SIL for f in fits)),
        "dropped_wrong_sign": int(sum(f["n_sil"] >= MIN_SIL and not f["ok"] for f in fits)),
        "per_frame": {
            "median_rel_resid": float(np.nanmedian(rel_frame[ok])),
            "median_abs_resid_mm": float(np.nanmedian([f["abs_mm"] for f in fits if f["ok"]])),
            "median_const_baseline_rel": float(
                np.nanmedian([f["const_rel"] for f in fits if f["ok"]])
            ),
            "median_body_depth_span_mm": float(
                np.nanmedian([f["span_mm"] for f in fits if f["ok"]])
            ),
            "a_median": float(np.nanmedian(a_arr[ok])),
            "a_cv": float(
                np.nanmedian(np.abs(a_arr[ok] - np.nanmedian(a_arr[ok])))
                * 1.4826
                / abs(np.nanmedian(a_arr[ok]))
            ),
        },
        "per_clip": {"a": clip_a, "b": clip_b, "median_rel_resid": float(np.median(clip_rel))},
    }
    pf = align["per_frame"]
    gain = 1 - pf["median_rel_resid"] / max(pf["median_const_baseline_rel"], 1e-9)
    align["per_frame"]["gain_over_constant"] = float(gain)
    order = ["works", "needs owner review", "fails"]
    parts = [
        label(pf["median_rel_resid"], "align_rel_resid"),
        label(align["kept_fraction"], "align_kept_fraction", True),
        label(gain, "align_gain_over_constant", True),
    ]
    align["verdict"] = {
        "label": order[max(order.index(p) for p in parts)],
        "reason": f"per-frame median residual {pf['median_rel_resid']:.2f} of the body depth span"
        f" ({pf['median_abs_resid_mm']:.0f} mm), a constant depth leaves"
        f" {pf['median_const_baseline_rel']:.2f} (gain {gain:.0%}), per-clip fit"
        f" {align['per_clip']['median_rel_resid']:.2f}, kept {align['kept_fraction']:.2f} of frames,"
        f" slope CV {pf['a_cv']:.2f}",
    }
    ctx = {
        "cam": cam,
        "inv": inv,
        "depth_ok": ok,
        "depth_a": a_arr,
        "depth_b": b_arr,
        "clip_a": clip_a,
        "clip_b": clip_b,
        "wrist_rot": wrist_rot,
        "wrist_pos": wrist_pos,
        "contact": {s: tr[f"{s}_object_contact"].astype(bool) for s in WRISTS},
        "wrist_rot_nz": wrist_rot_nz,
        "diag": diag,
        "wr_px": wr_px,
        "frame_wh": frame_wh,
    }

    npz = {
        "depth_a": a_arr,
        "depth_b": b_arr,
        "depth_ok": ok,
        "clip_ab": np.array([clip_a, clip_b]),
        "depth_rel_resid": rel_frame,
        "frames": fit["frames"],
    }
    for s in WRISTS:
        npz[f"{s}_wrist_pos"] = wrist_pos[s]
        npz[f"{s}_wrist_rot"] = wrist_rot[s]
    metrics = {
        "depth_alignment": align,
        "hands23_side_mismatch": side_stats,
        "wrist_rotation": {
            s: {
                "nonzero_fraction_all_frames": float(wrist_rot_nz[s].mean()),
                "hand_valid_fraction": float(fit["hand_valid"][:, SIDE_NAMES.index(s)].mean()),
            }
            for s in WRISTS
        },
        "tracks": {},
        "summary": {},
        "verdicts": {},
    }
    primary = {}
    for src in SRCS:
        for s in WRISTS:
            tid = tr[f"{s}_{'o4_' if src == 'o4' else ''}track_id"]
            has = tr[f"{s}_{'o4_' if src == 'o4' else ''}has_mask"].astype(bool)
            runs = []
            for lo, hi in track_runs(has):
                # split a run where the source track id changes
                start = lo
                for t in range(lo + 1, hi + 1):
                    if t == hi or tid[t] != tid[t - 1]:
                        if t - start >= MIN_TRACK:
                            runs.append((start, t - 1))
                        start = t
            pre = f"{s}_{src}_"
            arr = lambda *sh: np.full((T,) + sh, np.nan, np.float32)
            nz = {
                "track": np.full(T, -1, np.int16),
                "wrist_side": np.full(T, -1, np.int8),
                "match_side": np.full(T, -1, np.int8),
                "valid": np.zeros(T, bool),
                "in_grasp": np.zeros(T, bool),
                "centroid": arr(3),
                "centroid_clipfit": arr(3),
                "box_center": arr(3),
                "box_axes": arr(3, 3),
                "box_half": arr(3),
                "sbox_center": arr(3),
                "sbox_axes": arr(3, 3),
                "sbox_half": arr(3),
                "cyl_center": arr(3),
                "cyl_axis": arr(3),
                "cyl_radius": arr(),
                "cyl_half_length": arr(),
                "cloud": arr(MAX_CLOUD, 3),
                "cloud_n": np.zeros(T, np.int16),
                "r1_pred": arr(3),
                "r1_offset": arr(3),
                "r4_trans": arr(3),
                "r4_rot": arr(3, 3),
                "r4_trans_smooth": arr(3),
                "r4_rot_smooth": arr(3, 3),
            }
            tms, tmc, tlist = [], [], []
            for k, run in enumerate(runs):
                lab = SIDE_NAMES.index(s)
                widx, mis = choose_wrist(match, lab, run)
                wname = SIDE_NAMES[widx]
                res = process_run(ctx, s, wname, src, run, "frame", masks[src][s])
                resc = process_run(ctx, s, wname, src, run, "clip", masks[src][s])
                m = track_metrics(res, "frame")
                mc = track_metrics(resc, "clip")
                for x in (m, mc):
                    if x:
                        x["wrist"], x["side_mismatch"] = wname, mis
                tms.append(m)
                tmc.append(mc)
                tlist.append(
                    {
                        "track": k,
                        "frames": [int(run[0]), int(run[1])],
                        "grasping_wrist": wname,
                        "side_mismatch_rate": mis,
                        "per_frame_fit": m,
                        "per_clip_fit": mc,
                    }
                )
                ts = res["ts"]
                nz["track"][ts] = k
                nz["wrist_side"][ts] = widx
                nz["match_side"][ts] = match[ts, lab]
                if "r1_pred" not in res:
                    continue
                nz["valid"][ts] = res["valid"]
                nz["centroid"][ts] = res["cents"]
                nz["centroid_clipfit"][ts] = resc["cents"]
                for key, name in (
                    ("box_center", "box_center"),
                    ("box_half", "box_half"),
                    ("sbox_center", "sbox_center"),
                    ("sbox_half", "sbox_half"),
                    ("cyl_center", "cyl_center"),
                    ("cyl_axis", "cyl_axis"),
                    ("r1_pred", "r1_pred"),
                ):
                    nz[name][ts] = res[key]
                nz["box_axes"][ts] = np.transpose(res["box_rot"], (0, 2, 1))
                nz["sbox_axes"][ts] = np.transpose(res["sbox_rot"], (0, 2, 1))
                nz["cyl_radius"][ts] = res["cyl_radius"]
                nz["cyl_half_length"][ts] = res["cyl_half"]
                nz["r1_offset"][ts] = res["r1_offset"]
                nz["r4_trans"][ts], nz["r4_rot"][ts] = res["r4_raw"]
                nz["r4_trans_smooth"][ts], nz["r4_rot_smooth"][ts] = res["r4_smooth"]
                nz["in_grasp"][ts] = res["contact"] & res["valid"]
                for i, pts in enumerate(res["clouds"]):
                    if pts is not None:
                        nz["cloud"][ts[i]], nz["cloud_n"][ts[i]] = o3.subsample_cloud(
                            pts, MAX_CLOUD, int(ts[i])
                        )
                if src == "o4":
                    primary.setdefault(s, []).append((k, res))
            for k, v in nz.items():
                npz[pre + k] = v
            sm, smc = summarise(tms, None), summarise(tmc, None)
            for x in (sm, smc):
                if x:
                    x["mirror_clip_flag"] = clip in KNOWN_MIRROR_CLIPS
            key = f"{src}/{s}"
            metrics["tracks"][key] = tlist
            metrics["summary"][key] = {
                "per_frame_fit": sm,
                "per_clip_fit": smc,
                "n_runs_ge5": len(runs),
            }
            metrics["verdicts"][key] = verdicts(sm, align)
            print(
                f"clip {clip} {key}: {len(runs)} tracks, valid frames "
                f"{sm['n_valid_frames'] if sm else 0}",
                flush=True,
            )
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{clip}_objects3d.npz", **npz)
    return metrics, dict(
        ctx=ctx,
        verts=verts,
        faces=faces,
        fit=fit,
        tr=tr,
        primary=primary,
        masks=masks["o4"],
        npz=npz,
    )


# ---------------------------------------------------------------- review media
def shade(img, pts2d, depth, tri3, faces, alpha):
    t = tri3[faces]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    keep = n[:, 2] < 0
    order = np.argsort(-depth[faces].mean(1)[keep])
    f = faces[keep][order]
    col = (0.35 + 0.65 * np.clip(n[keep][order] @ LIGHT, 0, 1))[:, None] * SKIN
    layer = img.copy()
    p = np.round(pts2d * 4).astype(np.int32)
    for tri, c in zip(p[f], col):
        cv2.fillConvexPoly(layer, tri, c.tolist(), lineType=cv2.LINE_AA, shift=2)
    return cv2.addWeighted(layer, alpha, img, 1 - alpha, 0)


def text(img, s, xy, scale=0.8, col=(255, 255, 255)):
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, col, 2, cv2.LINE_AA)


def draw_wire(img, pts, edges, col, th=2):
    for a, b in edges:
        cv2.line(
            img,
            tuple(np.rint(pts[a]).astype(int)),
            tuple(np.rint(pts[b]).astype(int)),
            col,
            th,
            cv2.LINE_AA,
        )


def write_video(clip, st, fps):
    fit, verts, faces, cam = st["fit"], st["verts"], st["faces"], st["ctx"]["cam"]
    T = len(verts)
    cap = cv2.VideoCapture(str(VIDEOS / f"{clip}_RGB.mp4"))
    fw, fh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    allp = o3.project(
        verts[:, ::7], cam["scale"], cam["fs"][:, None, None], cam["off"][:, None]
    ) * [fw, fh]
    lo, hi = np.nanpercentile(allp.reshape(-1, 2), 0.5, 0), np.nanpercentile(
        allp.reshape(-1, 2), 99.5, 0
    )
    c, w = (lo + hi) / 2, max((hi - lo)[0], (hi - lo)[1] * 16 / 9) * 1.15
    h = w * 9 / 16
    x0 = int(np.clip(c[0] - w / 2, 0, fw - w))
    y0 = int(np.clip(c[1] - h / 2, 0, fh - h))
    cw, ch = int(min(w, fw - x0)), int(min(h, fh - y0))
    s = 1280 / cw
    ow, oh = 1280, int(round(ch * s / 2) * 2)
    step = 1 if T / fps <= 18 else 2
    out = OUT / "review" / f"{clip}_objects3d.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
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
            f"{fps:g}",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out),
        ],
        stdin=subprocess.PIPE,
    )
    npz = st["npz"]
    to_px = lambda uv: (uv * [fw, fh] - [x0, y0]) * s
    for t in range(0, T, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, t) if t and step > 1 else None
        ok, frame = cap.read()
        if step > 1:
            cap.read()
        if not ok:
            break
        img = cv2.resize(frame[y0 : y0 + ch, x0 : x0 + cw], (ow, oh))
        uv = o3.project(verts[t], cam["scale"], cam["fs"][t], cam["off"][t])
        if np.isfinite(verts[t]).all():
            img = shade(img, to_px(uv), verts[t][:, 2], verts[t], faces, 0.5)
        for side, tag in (("left", "L"), ("right", "R")):
            pre = f"{side}_o4_"
            m = st["masks"][side][t]
            if m.any():
                cnt, _ = cv2.findContours(
                    m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                for cn in cnt:
                    pts = to_px(cn[:, 0, :] / np.array([W, H]))
                    cv2.polylines(
                        img, [np.rint(pts).astype(np.int32)], True, (0, 200, 0), 1, cv2.LINE_AA
                    )
            if npz[pre + "track"][t] < 0 or not np.isfinite(npz[pre + "r1_pred"][t]).all():
                continue
            p = to_px(
                o3.project(npz[pre + "r1_pred"][t], cam["scale"], cam["fs"][t], cam["off"][t])
            )
            cv2.circle(img, tuple(np.rint(p).astype(int)), 10, MAGENTA, -1, cv2.LINE_AA)
            text(img, tag, (int(p[0]) + 12, int(p[1]) - 8), 0.7, MAGENTA)
            if np.isfinite(npz[pre + "sbox_center"][t]).all():
                box = o3.Box(
                    npz[pre + "sbox_center"][t],
                    npz[pre + "sbox_axes"][t],
                    npz[pre + "sbox_half"][t],
                )
                cp = to_px(
                    o3.project(o3.box_corners(box), cam["scale"], cam["fs"][t], cam["off"][t])
                )
                draw_wire(img, cp, o3.BOX_EDGES, YELLOW)
        text(img, f"clip {clip}  frame {t}", (14, 34))
        text(img, "magenta: R1 point   yellow: R3 box   green: O4 mask", (14, oh - 16), 0.65)
        ff.stdin.write(img.tobytes())
    ff.stdin.close()
    ff.wait()
    cap.release()
    print("wrote", out, flush=True)
    return out


def turntable(clip, st):
    npz, verts, faces, cam = st["npz"], st["verts"], st["faces"], st["ctx"]["cam"]
    best = None
    for side in WRISTS:
        v = npz[f"{side}_o4_valid"]
        for k in np.unique(npz[f"{side}_o4_track"][v]):
            idx = np.nonzero(
                (npz[f"{side}_o4_track"] == k)
                & v
                & np.isfinite(npz[f"{side}_o4_sbox_center"]).all(1)
            )[0]
            if len(idx) and (best is None or len(idx) > len(best[2])):
                best = (side, k, idx)
    if best is None:
        return None
    side, k, idx = best
    t = int(idx[len(idx) // 2])
    pre = f"{side}_o4_"
    centre = npz[pre + "sbox_center"][t].astype(float)
    cloud = npz[pre + "cloud"][t][: npz[pre + "cloud_n"][t]].astype(float)
    box = o3.Box(
        centre, npz[pre + "sbox_axes"][t].astype(float), npz[pre + "sbox_half"][t].astype(float)
    )
    corners = o3.box_corners(box)
    v = verts[t].astype(float)
    wrist = npz[f"{SIDE_NAMES[int(npz[pre + 'wrist_side'][t])]}_wrist_pos"][t]
    half = max(
        0.45,
        float(np.abs(corners - centre).max()) * 1.6,
        float(np.linalg.norm(wrist - centre)) * 1.3,
    )
    P = 480
    panels = []
    for yaw in (0, 90, 180, 270):
        th = np.radians(yaw)
        rot = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
        tf = lambda p: (np.asarray(p) - centre) @ rot.T
        vv = tf(v)
        pts = lambda q: q[:, :2] / half * (P * 0.45) + P / 2
        img = shade(np.full((P, P, 3), 255, np.uint8), pts(vv), vv[:, 2], vv, faces, 0.55)
        for q in tf(cloud):
            cv2.circle(
                img, tuple(np.rint(pts(q[None])[0]).astype(int)), 2, (40, 40, 220), -1, cv2.LINE_AA
            )
        cp = pts(tf(corners))
        draw_wire(img, cp, o3.BOX_EDGES, (0, 0, 0), 3)
        draw_wire(img, cp, o3.BOX_EDGES, YELLOW, 2)
        cv2.circle(
            img, tuple(np.rint(pts(tf(wrist)[None])[0]).astype(int)), 5, MAGENTA, -1, cv2.LINE_AA
        )
        text(img, f"clip {clip} {side} t={t} yaw {yaw}", (8, 24), 0.55, (255, 255, 255))
        panels.append(img)
    out = OUT / "review" / f"{clip}_turntable.jpg"
    cv2.imwrite(str(out), np.concatenate(panels, 1), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("wrote", out, flush=True)
    return {"side": side, "track": int(k), "frame": t, "path": str(out.relative_to(ROOT))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", type=int, nargs="*", default=list(CLIPS))
    ap.add_argument("--no-media", action="store_true")
    args = ap.parse_args()
    skeleton = load_face_models(str(ROOT / "models")).skeleton
    path = OUT / "metrics.json"
    allm = json.loads(path.read_text())["clips"] if path.exists() else {}
    for clip in args.clips:
        m, st = run_clip(clip, skeleton)
        if not args.no_media:
            fps = float(st["fit"]["fps"])
            m["media"] = {
                "video": str(write_video(clip, st, fps).relative_to(ROOT)),
                "turntable": turntable(clip, st),
            }
        if args.no_media and "media" in allm.get(str(clip), {}):
            m["media"] = allm[str(clip)]["media"]  # keep the media paths from an earlier run
        allm[str(clip)] = m
        OUT.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "methods_compared": ["depth_alignment", "R1", "R2", "R3", "R4"],
                    "primary_source": "o4",
                    "notes": NOTES,
                    "comparison_source": "o3",
                    "thresholds": THRESH,
                    "min_track_frames": MIN_TRACK,
                    "clips": allm,
                },
                indent=1,
                default=float,
            )
        )


if __name__ == "__main__":
    main()
