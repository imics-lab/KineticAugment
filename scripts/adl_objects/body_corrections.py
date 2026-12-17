#!/usr/bin/env python3
"""
ETRI body error corrections (experiment B1 to B3): smoothing, head clamp, foot pinning.

Starts from the full-body fit of each sample clip (rebuilt with `etri.build_etri_clip`; checked
against the cached fit and the published round-trip numbers), applies each correction and the
three stacked, and scores every variant:

- pose-landmark round-trip error against the input pose (head, torso, arms, legs; world mm and
  image px), through `build_outputs` + `etri.round_trip_errors`;
- jitter: mean acceleration (m/s^2) of the 22 body joints;
- foot skate (mm/frame on stance frames), floor penetration, height of the stance feet;
- head above the shoulders along spine3's up axis (the B2 test), and the frames the clamp touched.

Writes ``<out>/metrics.json`` (methods compared, numbers, a verdict per method), one review MP4
per clip (raw fit left, corrected fit right, meshes over the video) and a JPEG of the worst head
frame of clip 24 before and after B2. Run from the repo root with the main venv:

    PYTHONPATH=src .venv/bin/python scripts/adl_objects/body_corrections.py
    PYTHONPATH=src .venv/bin/python scripts/adl_objects/body_corrections.py --clips 10 --no-media
"""

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from kinetic_augment.augmentations import body_fix as bf
from kinetic_augment.augmentations import etri
from kinetic_augment.augmentations.outputs import build_outputs, pose_mesh_rest
from kinetic_augment.body_model.face_pipeline import load_face_models

VIDEOS = Path("data/etri_activity3d/raw/sample/videos")
DEFAULT_OUT = Path("data/etri_activity3d/experiments/body")
CLIPS = ["1", "10", "24", "29"]
PANEL = 640
LIGHT = np.array([0.3, -0.5, -1.0]) / np.linalg.norm([0.3, -0.5, -1.0])

# Published full-mode round trip (docs/ETRI_Full_Body_Round_Trip.md), world mm.
PUBLISHED = {
    "1": {"head": 23.1, "torso": 23.8, "arms": 19.2, "legs": 102.1},
    "10": {"head": 22.2, "torso": 14.3, "arms": 18.9, "legs": 43.9},
    "24": {"head": 28.5, "torso": 38.6, "arms": 43.0, "legs": 110.7},
    "29": {"head": 31.5, "torso": 38.2, "arms": 45.2, "legs": 83.1},
}
METHODS = [
    "b1_one_euro",
    "b1_savgol",
    "b2_head_clamp",
    "b3_foot_pin",
    "b3_snap_to_floor",
    "b3_smooth_correction",
    "stacked",
]

# Verdict thresholds (per clip, then combined per method).
JITTER_WORKS = 0.30  # B1 works when jitter falls at least this fraction
JITTER_FAILS = 0.10  # ... and fails when it falls less than this
ERR_WORKS_MM = 5.0  # a correction may raise a group's world error by at most this and still work
ERR_FAILS_MM = 15.0  # ... and fails above this
SKATE_WORKS = 0.5  # B3 works when stance skate falls at least this fraction
SOFT_SINK = 0.5  # a head below this fraction of its rest height above the shoulders has sunk


# --------------------------------------------------------------------------- clip context


class Ctx:
    """One clip: inputs, the fitted clip, kinematics helpers and the reference floor."""

    def __init__(self, clip_id, models, cache_dir):
        self.id = clip_id
        self.models = models
        self.skeleton = models.skeleton
        self.parents = np.asarray(models.skeleton.parents)[:55].astype(int)
        self.inputs = etri.load_etri_inputs(clip_id)
        self.clip, self.result = etri.build_etri_clip(self.inputs, models, "full")
        self.frames = np.asarray(self.result.frames)
        self.fps = float(self.clip.fps)
        cached = np.load(Path(cache_dir) / ("%s_full.npz" % clip_id))
        self.matches_cache = bool(
            np.allclose(np.nan_to_num(cached["rotations"]), np.nan_to_num(self.clip.rotations))
            and np.allclose(np.nan_to_num(cached["transl"]), np.nan_to_num(self.clip.transl))
        )
        self.consecutive = bool(np.all(np.diff(self.frames) == 1))
        rest = np.zeros((1, 55, 3))
        pos, rotm = bf.forward_kinematics(
            rest, self.clip.rest_joints, self.parents, np.zeros((1, 3))
        )
        self.rest_head_above = float(bf.head_above_shoulders(pos, rotm)[0])
        raw = self.joints(self.clip.rotations, self.clip.transl)[0]
        self.floor = bf.fit_floor(bf.lowest_points(raw))
        self.stance_ref = self.stance(raw, *self.floor)

    def joints(self, rot, transl):
        return bf.forward_kinematics(rot, self.clip.rest_joints, self.parents, transl)

    def stance(self, pos, n, d):
        feet = pos[:, list(bf.FOOT_BALLS)]
        return np.stack(
            [bf.stance_mask(feet[:, s], bf.heights(feet[:, s], n, d), self.fps) for s in range(2)],
            axis=1,
        )


# --------------------------------------------------------------------------- the corrections


def apply_b1(ctx, rot, transl, method):
    return bf.smooth_pose(rot, transl, ctx.fps, method)


def apply_b2(ctx, rot, transl):
    new, touched = bf.clamp_head(rot, ctx.clip.rest_joints)
    return new, transl, touched


def apply_b3(ctx, rot, transl, snap_to_floor=False, correction_sigma=0.0):
    """Floor from the lowest foot joints of this variant, stance on its feet, pin by transl."""
    pos, _ = ctx.joints(rot, transl)
    n, d = bf.fit_floor(bf.lowest_points(pos))
    stance = ctx.stance(pos, n, d)
    feet = pos[:, list(bf.FOOT_BALLS)]
    return (
        rot,
        bf.pin_feet(
            transl,
            feet,
            stance,
            n,
            d,
            snap_to_floor=snap_to_floor,
            correction_sigma=correction_sigma,
        ),
        stance,
    )


# --------------------------------------------------------------------------- scoring


def _num(x):
    if x is None:
        return None
    x = float(x)
    return x if np.isfinite(x) else None


def score(ctx, rot, transl):
    clip = ctx.clip.replace(rotations=rot, transl=transl)
    out = build_outputs(clip, ctx.skeleton)
    errors = etri.round_trip_errors(out, ctx.inputs, ctx.frames, "full")
    err = {
        k: {"world_mm": _num(v.world_median_m * 1000.0), "image_px": _num(v.image_median_px)}
        for k, v in errors.items()
    }
    pos, rotm = ctx.joints(rot, transl)
    n, d = ctx.floor
    feet = pos[:, list(bf.FOOT_BALLS)]
    own = ctx.stance(pos, *bf.fit_floor(bf.lowest_points(pos)))
    ref = ctx.stance_ref
    h_ref = np.concatenate([bf.heights(feet[:, s], n, d)[ref[:, s]] for s in range(2)])
    above = bf.head_above_shoulders(pos, rotm)
    fin = above[np.isfinite(above)]
    return {
        "round_trip": err,
        "jitter_m_s2": _num(bf.mean_acceleration(pos[:, :22], ctx.fps)),
        "skate_mm_per_frame_ref_stance": _num(bf.foot_skate_mm(feet, ref, n)),
        "skate_mm_per_frame_own_stance": _num(bf.foot_skate_mm(feet, own, n)),
        "stance_frames_ref": int(ref.sum()),
        "stance_frames_own": int(own.sum()),
        "stance_height_mm_ref": _num(h_ref.mean() * 1000.0) if len(h_ref) else None,
        "penetration": bf.floor_penetration_mm(pos[:, list(bf.FOOT_JOINTS)], n, d),
        "head_above_mm": {
            "min": _num(fin.min() * 1000.0),
            "median": _num(np.median(fin) * 1000.0),
            "frames_at_or_below_0": int((fin <= 0).sum()),
            "frames_below_half_rest": int((fin < SOFT_SINK * ctx.rest_head_above).sum()),
        },
    }


def head_angles(ctx, rot):
    """Neck angle and head-relative-to-spine3 angle (deg) per frame, NaN where unfitted."""
    from scipy.spatial.transform import Rotation

    ok = np.isfinite(rot).all(axis=(1, 2))
    neck = np.full(len(rot), np.nan)
    head = np.full(len(rot), np.nan)
    if ok.any():
        n = Rotation.from_rotvec(rot[ok, 12])
        h = n * Rotation.from_rotvec(rot[ok, 15])
        neck[ok], head[ok] = np.degrees(n.magnitude()), np.degrees(h.magnitude())
    return neck, head


# --------------------------------------------------------------------------- verdicts


def _rise(base, var, group, key="world_mm"):
    a = base["round_trip"].get(group, {}).get(key)
    b = var["round_trip"].get(group, {}).get(key)
    return None if a is None or b is None else b - a


def _worst_rise(base, var, groups):
    rises = [_rise(base, var, g) for g in groups]
    rises = [r for r in rises if r is not None]
    return max(rises) if rises else 0.0


def clip_verdict(method, base, var, extra):
    """(verdict, reason) for one method on one clip, or ("n/a", reason) when nothing to fix."""
    groups = ["head", "torso", "arms", "legs", "hands"]
    worst = _worst_rise(base, var, groups)
    if method.startswith("b1"):
        drop = 1.0 - var["jitter_m_s2"] / base["jitter_m_s2"]
        txt = "jitter %.1f -> %.1f m/s2 (%.0f%% lower); worst group error %+.1f mm" % (
            base["jitter_m_s2"],
            var["jitter_m_s2"],
            drop * 100,
            worst,
        )
        if drop >= JITTER_WORKS and worst <= ERR_WORKS_MM:
            return "works", txt
        if drop < JITTER_FAILS or worst > ERR_FAILS_MM:
            return "fails", txt
        return "needs owner review", txt
    if method == "b2_head_clamp":
        b, v = base["head_above_mm"], var["head_above_mm"]
        if extra["touched"] == 0:
            return "n/a", "the clamp touched no frame (nothing beyond the cones)"
        if b["frames_below_half_rest"] == 0 and b["min"] >= SOFT_SINK * extra["rest_mm"]:
            return "n/a", (
                "the head never sank (min %.0f mm above the shoulders, rest %.0f); the clamp "
                "touched %d frames, worst group error %+.1f mm"
                % (b["min"], extra["rest_mm"], extra["touched"], worst)
            )
        txt = (
            "%d frames touched; head above shoulders min %.0f -> %.0f mm (rest %.0f); frames "
            "below half of rest (an arbitrary threshold) %d -> %d; at or below 0 (the literal test) "
            "%d -> %d; worst group error %+.1f mm"
            % (
                extra["touched"],
                b["min"],
                v["min"],
                extra["rest_mm"],
                b["frames_below_half_rest"],
                v["frames_below_half_rest"],
                b["frames_at_or_below_0"],
                v["frames_at_or_below_0"],
                worst,
            )
        )
        better = v["frames_below_half_rest"] < b["frames_below_half_rest"] or v["min"] > b["min"]
        if worst > ERR_FAILS_MM or not better:
            return "fails", txt
        if (
            worst <= ERR_WORKS_MM
            and v["frames_below_half_rest"] == 0
            and v["frames_at_or_below_0"] == 0
        ):
            return "works", txt
        return "needs owner review", txt
    if method.startswith("b3_"):
        if base["stance_frames_ref"] == 0 or base["skate_mm_per_frame_ref_stance"] is None:
            return "n/a", "no stance frame at speed < 0.1 m/s and height < 3 cm on this fit"
        # Headline skate: fresh stance detection on each fit. The ref-stance number (the raw
        # fit's stance frames) is shown too, but those are the frames pinned to a constant.
        o0, o1 = base["skate_mm_per_frame_own_stance"], var["skate_mm_per_frame_own_stance"]
        r0, r1 = base["skate_mm_per_frame_ref_stance"], var["skate_mm_per_frame_ref_stance"]
        p0, p1 = base["penetration"]["mean_mm"], var["penetration"]["mean_mm"]
        j0, j1 = base["jitter_m_s2"], var["jitter_m_s2"]
        txt = (
            "own-stance skate %s -> %s mm/frame (ref-stance %.2f -> %.2f); jitter %.2f -> %.2f "
            "m/s2 (%+.0f%%); penetration mean %.1f -> %.1f mm; worst group %+.1f mm;  "
            "%s"
            % (
                "%.2f" % o0 if o0 is not None else "-",
                "%.2f" % o1 if o1 is not None else "-",
                r0,
                r1,
                j0,
                j1,
                (j1 / j0 - 1) * 100,
                p0,
                p1,
                worst,
                (
                    "the foot is snapped vertically onto the floor plane (moves the whole body)"
                    if method == "b3_snap_to_floor"
                    else "no vertical snap to the floor"
                ),
            )
        )
        if o0 is None or o1 is None:
            return "needs owner review", txt
        if worst > ERR_FAILS_MM or o1 > o0:
            return "fails", txt
        if (
            o1 <= (1 - SKATE_WORKS) * o0
            and p1 <= p0
            and j1 <= 1.05 * j0
            and worst <= ERR_FAILS_MM / 1.5
        ):
            return "works", txt
        return "needs owner review", txt
    # stacked
    drop = 1.0 - var["jitter_m_s2"] / base["jitter_m_s2"]
    txt = "jitter %.0f%% lower; worst group error %+.1f mm" % (drop * 100, worst)
    s0, s1 = base["skate_mm_per_frame_own_stance"], var["skate_mm_per_frame_own_stance"]
    r0, r1 = base["skate_mm_per_frame_ref_stance"], var["skate_mm_per_frame_ref_stance"]
    if s0 is not None and s1 is not None:
        txt += "; own-stance skate %.2f -> %.2f mm/frame" % (s0, s1)
    if r0 is not None and r1 is not None:
        txt += " (ref-stance %.2f -> %.2f)" % (r0, r1)
    if worst > 2 * ERR_FAILS_MM or drop < JITTER_FAILS:
        return "fails", txt
    if drop >= JITTER_WORKS and worst <= 2 * ERR_WORKS_MM:
        return "works", txt
    return "needs owner review", txt


def method_verdict(per_clip):
    rated = {k: v for k, v in per_clip.items() if v["verdict"] != "n/a"}
    if not rated:
        return "needs owner review", "nothing to correct on any clip, so no evidence either way"
    kinds = {v["verdict"] for v in rated.values()}
    skipped = sorted(set(per_clip) - set(rated))
    suffix = "" if not skipped else " (n/a on clips %s)" % ", ".join(skipped)
    if kinds == {"works"}:
        if len(rated) == 1:  # one clip is not enough evidence to call a method working
            ((cid, v),) = rated.items()
            return "needs owner review", "single-clip evidence (clip %s): %s%s" % (
                cid,
                v["reason"],
                suffix,
            )
        return "works", "works on every clip it applies to (evidence: %d clips)%s" % (
            len(rated),
            suffix,
        )
    if kinds == {"fails"}:
        return "fails", "fails on every clip it applies to" + suffix
    bad = sorted(k for k, v in rated.items() if v["verdict"] != "works")
    return "needs owner review", "mixed: not clean on clips %s%s" % (", ".join(bad), suffix)


# --------------------------------------------------------------------------- drawing


def shade(img, pts2d, verts, faces, alpha, skin):
    """Painter's-order Lambert triangles (back faces culled by the 3-D normal) over ``img``."""
    t = verts[faces]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    keep = n[:, 2] < 0
    order = np.argsort(-verts[faces][keep][:, :, 2].mean(1))
    f = faces[keep][order]
    cols = (0.35 + 0.65 * np.clip(n[keep][order] @ LIGHT, 0, 1))[:, None] * np.asarray(skin, float)
    layer = img.copy()
    p = np.round(pts2d * 4).astype(np.int32)
    for tri, col in zip(p[f], cols):
        cv2.fillConvexPoly(layer, tri, col.tolist(), lineType=cv2.LINE_AA, shift=2)
    return cv2.addWeighted(layer, alpha, img, 1 - alpha, 0)


def label(img, text, y=28, scale=0.65):
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(
        img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA
    )
    return img


def image_points(ctx, verts, t, size):
    cam = ctx.clip.camera
    scale = np.asarray(cam.scale, float)
    if cam.frame_scale is not None:
        scale = scale * float(cam.frame_scale[t])
    return (scale * verts[:, :2] + cam.offset[t]) * size


def mesh(ctx, rot, transl, t):
    return pose_mesh_rest(
        ctx.skeleton, rot[t], ctx.clip.betas, transl[t], ctx.clip.rest_joints
    ).vertices


def crop_box(ctx, outs, size, margin=1.35):
    """One fixed square crop (x0, y0, side) holding the person in every frame of the variants."""
    w, h = size
    pts = []
    for out in outs:
        p = np.asarray(out.pose_image, float).reshape(-1, 2) * size
        pts.append(p[np.isfinite(p).all(1)])
    pts = np.concatenate(pts)
    lo, hi = np.percentile(pts, 1, axis=0), np.percentile(pts, 99, axis=0)
    side = min(max(hi - lo) * margin, h)
    cx, cy = (lo + hi) / 2
    x0 = float(np.clip(cx - side / 2, 0, w - side))
    y0 = float(np.clip(cy - side / 2, 0, h - side))
    return x0, y0, float(side)


def panel(ctx, frame, rot, transl, t, box, title, skin, above_mm, faces):
    x0, y0, side = box
    k = PANEL / side
    crop = cv2.resize(frame[int(y0) : int(y0 + side), int(x0) : int(x0 + side)], (PANEL, PANEL))
    if np.isfinite(rot[t]).all() and np.isfinite(transl[t]).all():
        v = mesh(ctx, rot, transl, t)
        h, w = frame.shape[:2]
        pts = (image_points(ctx, v, t, (w, h)) - [x0, y0]) * k
        crop = shade(crop, pts, v, faces, 0.55, skin)
    label(crop, title)
    if above_mm is not None and np.isfinite(above_mm):
        label(crop, "head above shoulders %3.0f mm" % above_mm, y=PANEL - 12, scale=0.55)
    return crop


def open_ffmpeg(path, fps, size):
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "%dx%d" % size,
        "-r",
        "%.3f" % fps,
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "22",
        "-movflags",
        "+faststart",
        str(path),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def render_video(ctx, raw, fixed, out_path, outs, above):
    cap = cv2.VideoCapture(str(VIDEOS / ("%s_RGB.mp4" % ctx.id)))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    box = crop_box(ctx, outs, (w, h))
    faces = ctx.skeleton.model.faces.astype(np.int64)
    proc = open_ffmpeg(out_path, ctx.fps, (2 * PANEL, PANEL))
    want = {int(f): t for t, f in enumerate(ctx.frames)}
    idx = 0
    while want:
        ok, frame = cap.read()
        if not ok:
            break
        t = want.pop(idx, None)
        idx += 1
        if t is None:
            continue
        left = panel(
            ctx,
            frame,
            raw[0],
            raw[1],
            t,
            box,
            "raw fit",
            (150, 170, 200),
            above[0][t] * 1000,
            faces,
        )
        right = panel(
            ctx,
            frame,
            fixed[0],
            fixed[1],
            t,
            box,
            "corrected (B1+B2+B3)",
            (170, 205, 130),
            above[1][t] * 1000,
            faces,
        )
        proc.stdin.write(np.concatenate([left, right], axis=1).tobytes())
    cap.release()
    proc.stdin.close()
    proc.wait()
    return want  # frames never read


def side_panel(ctx, rot, transl, t, centre, half, faces, title, skin):
    v = mesh(ctx, rot, transl, t)
    s = np.stack([v[:, 2], v[:, 1], -v[:, 0]], 1)  # camera looks along +x: depth = -x
    img = np.full((PANEL, PANEL, 3), 255, np.uint8)
    pts = (s[:, :2] - centre) / half * (PANEL * 0.45) + PANEL / 2
    img = shade(img, pts, s, faces, 1.0, skin)
    pos, rotm = ctx.joints(rot[t : t + 1], transl[t : t + 1])
    pos = pos[0]
    j = np.stack([pos[:, 2], pos[:, 1]], 1)
    to_px = lambda p: tuple(int(round(c)) for c in (p - centre) / half * (PANEL * 0.45) + PANEL / 2)
    mid = 0.5 * (j[bf.L_SHOULDER] + j[bf.R_SHOULDER])
    cv2.line(img, to_px(mid), to_px(j[bf.HEAD]), (0, 0, 200), 2, cv2.LINE_AA)
    cv2.circle(img, to_px(j[bf.HEAD]), 6, (0, 0, 220), -1, cv2.LINE_AA)
    cv2.circle(img, to_px(mid), 6, (200, 0, 0), -1, cv2.LINE_AA)
    return label(img, title)


def render_head_jpeg(ctx, raw, clamped, out_path, above_raw, above_fix):
    t = int(np.nanargmin(above_raw))
    cap = cv2.VideoCapture(str(VIDEOS / ("%s_RGB.mp4" % ctx.id)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(ctx.frames[t]))
    ok, frame = cap.read()
    cap.release()
    h, w = frame.shape[:2]
    faces = ctx.skeleton.model.faces.astype(np.int64)
    joints = ctx.joints(raw[0][t : t + 1], raw[1][t : t + 1])[0][0]
    upper = [3, 9, 12, 15, 16, 17]
    pix = image_points(ctx, joints[upper], t, (w, h))
    centre = pix.mean(0)
    side = float(np.clip(np.ptp(pix, axis=0).max() * 2.4, 240, h))
    box = (
        float(np.clip(centre[0] - side / 2, 0, w - side)),
        float(np.clip(centre[1] - side / 2, 0, h - side)),
        side,
    )
    top = [
        panel(
            ctx,
            frame,
            raw[0],
            raw[1],
            t,
            box,
            "raw, frame %d" % ctx.frames[t],
            (150, 170, 200),
            above_raw[t] * 1000,
            faces,
        ),
        panel(
            ctx,
            frame,
            clamped[0],
            clamped[1],
            t,
            box,
            "after B2 head clamp",
            (170, 205, 130),
            above_fix[t] * 1000,
            faces,
        ),
    ]
    cen = joints[upper][:, [2, 1]].mean(0)
    bottom = [
        side_panel(ctx, raw[0], raw[1], t, cen, 0.5, faces, "raw, side view", (150, 170, 200)),
        side_panel(
            ctx, clamped[0], clamped[1], t, cen, 0.5, faces, "after B2, side view", (170, 205, 130)
        ),
    ]
    img = np.concatenate([np.concatenate(top, 1), np.concatenate(bottom, 1)], 0)
    cv2.imwrite(str(out_path), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return t


# --------------------------------------------------------------------------- main


def pick_b1(clips):
    """The B1 filter for the stack: more jitter removed among those within the error limit."""
    stats = {}
    for m in ("b1_one_euro", "b1_savgol"):
        drops, rises = [], []
        for c in clips.values():
            base, var = c["variants"]["raw"], c["variants"][m]
            drops.append(1.0 - var["jitter_m_s2"] / base["jitter_m_s2"])
            rises.append(_worst_rise(base, var, ["arms", "legs"]))
        stats[m] = (float(np.mean(drops)), float(np.mean(rises)))
    ok = [m for m, (_, r) in stats.items() if r <= ERR_WORKS_MM]
    if ok:
        return max(ok, key=lambda m: stats[m][0]), stats
    return min(stats, key=lambda m: stats[m][1]), stats


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--clips", nargs="*", default=CLIPS)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--cache", default=etri.DEFAULT_CACHE)
    ap.add_argument("--model-dir", default="models")
    ap.add_argument("--no-media", action="store_true", help="metrics only")
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    models = load_face_models(args.model_dir)

    ctxs, variants, extras = {}, {}, {}
    result = {"clips": {}}
    for cid in args.clips:
        ctx = Ctx(cid, models, args.cache)
        ctxs[cid] = ctx
        r0, t0 = ctx.clip.rotations, ctx.clip.transl
        v = {"raw": (r0, t0)}
        v["b1_one_euro"] = apply_b1(ctx, r0, t0, "one_euro")
        v["b1_savgol"] = apply_b1(ctx, r0, t0, "savgol")
        r2, tr2, touched = apply_b2(ctx, r0, t0)
        v["b2_head_clamp"] = (r2, tr2)
        v["b3_foot_pin"] = apply_b3(ctx, r0, t0)[:2]
        v["b3_snap_to_floor"] = apply_b3(ctx, r0, t0, snap_to_floor=True)[:2]
        v["b3_smooth_correction"] = apply_b3(ctx, r0, t0, correction_sigma=4.0)[:2]
        variants[cid] = v
        extras[cid] = {
            "touched": int(touched.sum()),
            "touched_mask": touched,
            "rest_mm": ctx.rest_head_above * 1000,
        }
        scored = {name: score(ctx, *rt) for name, rt in v.items()}
        raw_err = {g: scored["raw"]["round_trip"][g]["world_mm"] for g in PUBLISHED[cid]}
        result["clips"][cid] = {
            "frames": int(len(ctx.frames)),
            "fps": ctx.fps,
            "fit_matches_cache": ctx.matches_cache,
            "frames_consecutive": ctx.consecutive,
            "reproduces_published": bool(
                all(abs(raw_err[g] - PUBLISHED[cid][g]) <= 0.06 for g in PUBLISHED[cid])
            ),
            "floor_normal": [float(x) for x in ctx.floor[0]],
            "floor_offset": float(ctx.floor[1]),
            "variants": scored,
        }
        print(
            "clip %s scored (raw arms %.1f mm, reproduces published: %s)"
            % (cid, raw_err["arms"], result["clips"][cid]["reproduces_published"]),
            flush=True,
        )

    b1, b1_stats = pick_b1(result["clips"])
    for cid, ctx in ctxs.items():
        r0, t0 = ctx.clip.rotations, ctx.clip.transl
        r, t = variants[cid][b1]
        r, t, _ = apply_b2(ctx, r, t)
        r, t, stance = apply_b3(ctx, r, t)
        variants[cid]["stacked"] = (r, t)
        result["clips"][cid]["variants"]["stacked"] = score(ctx, r, t)
        # head clamp detail on the raw fit
        nk0, hd0 = head_angles(ctx, r0)
        nk1, hd1 = head_angles(ctx, variants[cid]["b2_head_clamp"][0])
        raw_pos, raw_rotm = ctx.joints(r0, t0)
        fix_pos, fix_rotm = ctx.joints(*variants[cid]["b2_head_clamp"])
        result["clips"][cid]["head_clamp"] = {
            "frames_touched": extras[cid]["touched"],
            "neck_deg_max_before_after": [_num(np.nanmax(nk0)), _num(np.nanmax(nk1))],
            "head_vs_spine3_deg_max_before_after": [_num(np.nanmax(hd0)), _num(np.nanmax(hd1))],
            "rest_head_above_mm": extras[cid]["rest_mm"],
            "head_above_mm_min_before_after": [
                _num(np.nanmin(bf.head_above_shoulders(raw_pos, raw_rotm)) * 1000),
                _num(np.nanmin(bf.head_above_shoulders(fix_pos, fix_rotm)) * 1000),
            ],
            "head_left_chest": (
                result["clips"][cid]["variants"]["b2_head_clamp"]["head_above_mm"][
                    "frames_below_half_rest"
                ]
                == 0
            ),
        }
        result["clips"][cid]["stance_frames_b3_input_to_stack"] = int(stance.sum())

    verdicts = {}
    for m in METHODS:
        per_clip = {}
        for cid, c in result["clips"].items():
            vv, reason = clip_verdict(m, c["variants"]["raw"], c["variants"][m], extras[cid])
            per_clip[cid] = {"verdict": vv, "reason": reason}
        overall, why = method_verdict(per_clip)
        verdicts[m] = {"verdict": overall, "reason": why, "per_clip": per_clip}
    result.update(
        {
            "methods_compared": ["raw"] + METHODS,
            "stacked_order": "%s -> b2_head_clamp -> b3_foot_pin" % b1,
            "b1_choice": {"chosen": b1, "mean_jitter_drop_and_arms_legs_rise_mm": b1_stats},
            "settings": {
                "one_euro": {"min_cutoff_hz": bf.MIN_CUTOFF_HZ, "beta": bf.BETA},
                "savgol": {"window": bf.SG_WINDOW, "order": bf.SG_ORDER},
                "head_clamp_deg": {"neck": bf.NECK_MAX_DEG, "head_vs_spine3": bf.HEAD_MAX_DEG},
                "stance": {"speed_m_s": bf.STANCE_SPEED_MS, "height_m": bf.STANCE_HEIGHT_M},
                "verdict_thresholds": {
                    "b1_jitter_works_drop": JITTER_WORKS,
                    "b1_jitter_fails_drop": JITTER_FAILS,
                    "error_rise_works_mm": ERR_WORKS_MM,
                    "error_rise_fails_mm": ERR_FAILS_MM,
                    "b3_skate_works_drop": SKATE_WORKS,
                    "soft_sink_fraction_of_rest": SOFT_SINK,
                },
            },
            "verdicts": verdicts,
            "notes": [
                "World frame is MediaPipe world, y down. The floor is a RANSAC plane through the "
                "lowest of the ankle and foot joints (7, 8, 10, 11) per frame, so it is the plane "
                "of those joint centres, not of the soles.",
                "Skate and penetration use the floor and stance frames of the RAW fit for every "
                "variant (ref); *_own_stance re-detects stance on each variant.",
                "Jitter is the mean acceleration of the 22 body joints in world space.",
                "pin_feet can snap each stance foot vertically onto the floor plane (the target is "
                "moved to height 0, which moves the whole body); b3_snap_to_floor is that variant. "
                "On clip 1 it raised penetration (mean 4.2 -> 6.5 mm) and error for no skate gain, "
                "so the default b3_foot_pin does NOT snap (floating feet stay floating). The pin "
                "target is the foot position low-passed over the run (Gaussian sigma 8 frames) "
                "with a 15-frame ramp.",
                "B3 raises jitter (about +6 to +7% on clips 1 and 10) because the correction is "
                "the target minus the jittery foot, so the foot's jitter is copied into the whole "
                "body. b3_smooth_correction low-passes the correction (sigma 4 frames): jitter "
                "returns to the raw value but the skate gain disappears, since stance skate is "
                "mostly that jitter.",
                "Headline B3 skate in the verdict is own-stance (fresh stance detection on the "
                "corrected fit); the ref-stance number is the raw fit's stance frames, which are "
                "the frames pinned, so it is partly circular.",
                "B3 moves the whole body by translation, so every pose group's world error can "
                "change; the legs are the group it trades against.",
            ],
        }
    )

    if not args.no_media:
        media = {}
        for cid, ctx in ctxs.items():
            raw, fixed = variants[cid]["raw"], variants[cid]["stacked"]
            above = []
            outs = []
            for rt in (raw, fixed):
                p, rm = ctx.joints(*rt)
                above.append(bf.head_above_shoulders(p, rm))
                outs.append(
                    build_outputs(ctx.clip.replace(rotations=rt[0], transl=rt[1]), ctx.skeleton)
                )
            path = out_dir / ("clip%s_raw_vs_corrected.mp4" % cid)
            missing = render_video(ctx, raw, fixed, path, outs, above)
            media["clip%s_video" % cid] = {"path": str(path), "frames_without_video": len(missing)}
            print("wrote", path, flush=True)
            if cid == "24":
                b2 = variants[cid]["b2_head_clamp"]
                p, rm = ctx.joints(*b2)
                jpg = out_dir / "clip24_head_before_after_b2.jpg"
                t = render_head_jpeg(ctx, raw, b2, jpg, above[0], bf.head_above_shoulders(p, rm))
                media["clip24_head_jpeg"] = {
                    "path": str(jpg),
                    "frame_index": int(t),
                    "source_frame": int(ctx.frames[t]),
                }
                print("wrote", jpg, flush=True)
        result["media"] = media

    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    print("wrote", out_dir / "metrics.json")
    for m, v in verdicts.items():
        print("%-14s %-19s %s" % (m, v["verdict"], v["reason"]))


if __name__ == "__main__":
    main()
