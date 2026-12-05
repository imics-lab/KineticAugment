"""Object localisation experiment: O1 raw Hands23 box, O2 filled box track, O3 SAM 2 masks and
O4 (SAM 2 on person-filtered boxes with negative pose-landmark points).

Run from the repo root: ``PYTHONPATH=src .venv-objects/bin/python scripts/adl_objects/object_tracks.py
[--clips 1 10] [--no-reuse] [--render-only]``. Needs ``<n>_body_sil.npz`` from ``body_silhouettes.py``
for the leak metric.

Hands23 boxes in the JSON are already full-frame normalised (``scripts/run_hands23.py`` converts
them; the ``crop`` field is metadata only), so pixel boxes are ``b * (W, H)``.

Methods:
- O1: the raw Hands23 ``obj_box`` of a hand.
- O2: O1 with gaps of at most 15 frames filled (not across jumps) and smoothed (5 frames).
- O3: SAM 2.1 small masks prompted with the O1 box (re-prompt every 10th O1 frame) along the O2
  tracks. Tracks unchanged since the previous run reuse its masks (``_v1/``); changed ones rerun.
- O4: like O3, but from the O1 boxes that are not person-like (IoU with the visible pose bounding
  box above 0.5, or area above 40% of it), with negative point prompts at visible shoulder, elbow,
  hip, knee and ankle landmarks that fall outside the prompt box.

Outputs (under ``data/etri_activity3d/experiments/objects/``): ``<n>_tracks.npz``,
``metrics.json`` and ``review/<n>_objects.mp4``. See the Task 2 report for the npz layout.
"""

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from kinetic_augment.augmentations import objects as ob  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
VIDEO_DIR = ROOT / "data/etri_activity3d/raw/sample/videos"
HANDS_DIR = ROOT / "data/etri_activity3d/hands23"
LANDMARK_DIR = ROOT / "data/etri_activity3d/landmarks"
OUT = ROOT / "data/etri_activity3d/experiments/objects"
PREV = OUT / "_v1"
FRAMES_TMP = OUT / "_frames"
SAM2_CKPT = ROOT / "models/sam2/sam2.1_hiera_small.pt"
SAM2_CFG = "configs/sam2.1/sam2.1_hiera_s.yaml"
CLIPS = (1, 10, 24, 29)
KNOWN_MIRROR_CLIPS = (10,)  # Hands23 tracks the reflection in the bathroom mirror (reviewed by eye)
MIRROR_CAVEAT = "mirror reflection: leak trivially 0"
SIDES = ("left", "right")
LONG_SIDE = 1024
MASK_W, MASK_H = 480, 270
GAP, SMOOTH, REPROMPT, CHUNK = 15, 5, 10, 250
NEG_ROWS = (11, 12, 13, 14, 23, 24, 25, 26, 27, 28)  # shoulders, elbows, hips, knees, ankles
# verdict thresholds
COV_OK, IOU_OK, IOU_BAD, CV_OK, LEAK_OK, LEAK_BAD, PERSON_OK, PERSON_BAD = (
    0.9,
    0.5,
    0.3,
    0.6,
    0.2,
    0.5,
    0.1,
    0.3,
)
METHODS = ["O1", "O2", "O3", "O4"]


# ---------------------------------------------------------------- Hands23 -> pixel boxes
def load_hands(clip: int):
    """Per-side O1 boxes (T, 4) px, contact flags (T,), the object_contact entry count per side,
    all hand and object boxes per frame (for the review crop), hand boxes per frame (for the leak
    exclusion) and the frame size."""
    d = json.load(open(HANDS_DIR / f"{clip}_RGB_hands23.json"))
    W, H = d["width"], d["height"]
    frames = d["frames"]
    T = len(frames)
    o1 = {s: np.full((T, 4), np.nan) for s in SIDES}
    contact = {s: np.zeros(T, bool) for s in SIDES}
    entries = {s: 0 for s in SIDES}  # object_contact hand entries (a frame can hold two per side)
    union = [[] for _ in range(T)]  # pixel boxes of everything seen on that frame
    hands = [[] for _ in range(T)]  # pixel boxes of the hands only
    to_px = lambda b: [b[0] * W, b[1] * H, b[2] * W, b[3] * H]
    for t, f in enumerate(frames):
        if not f:
            continue
        best = {}  # side -> (rank, box); a frame can hold two detections with the same side label
        for h in f["hands"]:
            side = h["side"]
            if side in SIDES and h["contact"] == "object_contact":
                contact[side][t] = True
                entries[side] += 1
            union[t].append(to_px(h["box"]))
            hands[t].append(to_px(h["box"]))
            if side in SIDES and h.get("obj_box") is not None:
                px = np.array(to_px(h["obj_box"]), float)
                px[[0, 2]] = px[[0, 2]].clip(0, W)
                px[[1, 3]] = px[[1, 3]].clip(0, H)
                union[t].append(px.tolist())
                # prefer an object_contact entry, then the higher object score
                rank = (h["contact"] == "object_contact", h.get("obj_score") or 0.0)
                if side not in best or rank > best[side][0]:
                    best[side] = (rank, px)
        for side, (_, px) in best.items():
            o1[side][t] = px
    return o1, contact, entries, union, hands, (W, H)


def load_pose(clip: int, T: int, W: int, H: int):
    """Pose landmarks in pixels (T, 33, 2), visibility (T, 33) and the per-frame person box (T, 4)."""
    z = np.load(LANDMARK_DIR / f"{clip}_RGB_hands.npz")
    pose = z["pose_image"][:, :, :2].astype(float) * np.array([W, H])
    vis = z["pose_visibility"].astype(float)
    assert len(pose) == T, f"pose frames {len(pose)} != hands23 frames {T}"
    person = np.full((T, 4), np.nan)
    for t in range(T):
        b = ob.person_box(pose[t], vis[t])
        if b is not None:
            person[t] = b
    return pose, vis, person


# ---------------------------------------------------------------- SAM 2
def build_predictor():
    import torch
    from sam2.build_sam import build_sam2_video_predictor

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    try:
        return build_sam2_video_predictor(SAM2_CFG, str(SAM2_CKPT), device=dev), dev
    except Exception as exc:  # pragma: no cover
        print(f"SAM 2 on {dev} failed ({exc}); retrying on cpu")
        dev = torch.device("cpu")
        return build_sam2_video_predictor(SAM2_CFG, str(SAM2_CKPT), device=dev), dev


def dump_frames(video: Path, start: int, end: int, folder: Path, size_wh):
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    for i in range(end - start):
        ok, bgr = cap.read()
        if not ok:
            raise RuntimeError(f"cannot read frame {start + i} of {video}")
        cv2.imwrite(
            str(folder / f"{i:05d}.jpg"), cv2.resize(bgr, size_wh, interpolation=cv2.INTER_AREA)
        )
    cap.release()


def segment_track(predictor, video, start, end, o1, o2, frame_wh, scale, tmp, pose=None):
    """SAM 2 masks for frames [start, end) of one track; returns (end-start, MASK_H, MASK_W) bool.

    ``pose`` is ``(pose_px, visibility)``: when given, every prompt also carries negative points at
    the visible landmarks of ``NEG_ROWS`` that fall outside the prompt box (method O4).
    """
    import torch

    out = np.zeros((end - start, MASK_H, MASK_W), bool)
    present = ~np.isnan(o1[:, 0])
    prompts = {t: uses for t, uses in ob.prompt_frames(present, start, end, CHUNK, REPROMPT)}
    for c0 in range(start, end, CHUNK):
        c1 = min(end, c0 + CHUNK)
        dump_frames(video, c0, c1, tmp, (round(frame_wh[0] * scale), round(frame_wh[1] * scale)))
        state = predictor.init_state(
            video_path=str(tmp), offload_video_to_cpu=True, offload_state_to_cpu=True
        )
        for t in range(c0, c1):
            if t not in prompts:
                continue
            box = o1[t] if prompts[t] else o2[t]
            kw = {}
            if pose is not None:
                neg = ob.negative_points(pose[0][t], pose[1][t], box, NEG_ROWS)
                if len(neg):
                    kw = {
                        "points": (neg * scale).astype(np.float32),
                        "labels": np.zeros(len(neg), np.int32),
                    }
            predictor.add_new_points_or_box(
                state, frame_idx=t - c0, obj_id=1, box=np.asarray(box * scale, np.float32), **kw
            )
        for fi, _, logits in predictor.propagate_in_video(state):
            m = (logits[0, 0] > 0).cpu().numpy().astype(np.uint8)
            m = cv2.resize(m, (MASK_W, MASK_H), interpolation=cv2.INTER_NEAREST)
            out[c0 - start + fi] = m.astype(bool)
        predictor.reset_state(state)
        del state
        shutil.rmtree(tmp, ignore_errors=True)
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    return out


def prompted_flags(o1, runs, T):
    """Frames where the SAM 2 prompt was the O1 box itself (the IoU there is not an agreement)."""
    flags = np.zeros(T, bool)
    present = ~np.isnan(o1[:, 0])
    for s, e in runs:
        for t, uses_o1 in ob.prompt_frames(present, s, e, CHUNK, REPROMPT):
            flags[t] = uses_o1
    return flags


def old_runs(track_id):
    return {
        (int(np.nonzero(track_id == k)[0].min()), int(np.nonzero(track_id == k)[0].max()) + 1)
        for k in np.unique(track_id)
        if k >= 0
    }


def run_method(predictor, video, o1, o2, runs, frame_wh, scale, tag, pose=None, prev=None):
    """Masks (T, MASK_H, MASK_W) and track ids for one method; reuses unchanged previous tracks."""
    T = len(o1)
    masks = np.zeros((T, MASK_H, MASK_W), bool)
    track_id = np.full(T, -1, np.int16)
    reusable = old_runs(prev["track_id"]) if prev is not None else set()
    for k, (s, e) in enumerate(runs):
        track_id[s:e] = k
        if (s, e) in reusable:
            masks[s:e] = ob.unpack_masks(prev["mask_packed"][s:e], (MASK_H, MASK_W))
            print(f"  {tag} track {k}: frames {s}-{e - 1} ({e - s}) reused", flush=True)
            continue
        print(f"  {tag} track {k}: frames {s}-{e - 1} ({e - s})", flush=True)
        masks[s:e] = segment_track(
            predictor,
            video,
            s,
            e,
            o1,
            o2,
            frame_wh,
            scale,
            FRAMES_TMP / tag.replace(" ", "_"),
            pose,
        )
    return masks, track_id


# ---------------------------------------------------------------- metrics
def num(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)


def mean_or_none(v):
    v = [x for x in v if not np.isnan(x)]
    return float(np.mean(v)) if v else None


def mask_boxes(masks, W):
    """Tight pixel boxes (T, 4) of the masks (NaN rows where empty) and the has-mask flags."""
    T = len(masks)
    box = np.full((T, 4), np.nan)
    has = masks.reshape(T, -1).any(axis=1)
    for t in np.nonzero(has)[0]:
        box[t] = np.array(ob.mask_to_box(masks[t])) * (W / MASK_W)
    return box, has


def method_block(name, located, contact, box, runs, masks, has, ref, prompted):
    """Coverage, jitter, IoU against the reference O1 boxes and area CV of one method."""
    n = int(contact.sum())
    res = {
        "located_frames": int(located.sum()),
        "coverage": float((located & contact).sum() / n) if n else None,
        "located_over_contact": float(located.sum() / n) if n else None,
        "jitter_px_per_frame2": num(ob.center_jitter(box)),
    }
    if masks is not None:
        on = np.nonzero(has & ~np.isnan(ref[:, 0]))[0]
        ious = {t: ob.box_iou(box[t], ref[t]) for t in on}
        res["iou_vs_o1_all"] = mean_or_none(ious.values())
        un = [v for t, v in ious.items() if not prompted[t]]
        res["iou_vs_o1_unprompted"] = mean_or_none(un)
        res["iou_frames_all"], res["iou_frames_unprompted"] = len(ious), len(un)
        areas = masks.reshape(len(masks), -1).sum(axis=1)
        cvs = [ob.area_cv(areas[s:e][has[s:e]]) for s, e in runs]
        res["area_cv_mean"] = mean_or_none(cvs)
        res["area_cv_median"] = float(np.nanmedian(cvs)) if len(cvs) else None
    return res


def leak_blocks(m3, h3, m4, h4, sil, valid, hands, W):
    """Body-leak numbers for O3 and O4 (mask pixels in the silhouette but outside hand boxes)."""
    out = {k: {"frames": 0, "num": 0.0, "den": 0.0, "mean_sum": 0.0} for k in ("o3", "o4")}
    out["common"] = {"frames": 0, "o3_sum": 0.0, "o4_sum": 0.0}
    for t in range(len(m3)):
        if not valid[t] or not sil[t].any():
            continue
        ex = ob.boxes_to_mask(np.array(hands[t]).reshape(-1, 4), (MASK_H, MASK_W), MASK_W / W)
        vals = {}
        for key, masks, has in (("o3", m3, h3), ("o4", m4, h4)):
            if has[t]:
                f = ob.leak_fraction(masks[t], sil[t], ex)
                n = int(masks[t].sum())
                out[key]["frames"] += 1
                out[key]["num"] += f * n
                out[key]["den"] += n
                out[key]["mean_sum"] += f
                vals[key] = f
        if len(vals) == 2:
            out["common"]["frames"] += 1
            out["common"]["o3_sum"] += vals["o3"]
            out["common"]["o4_sum"] += vals["o4"]
    return out


def finish_leak(lk):
    res = {}
    for k in ("o3", "o4"):
        a = lk[k]
        res[k] = {
            "frames": a["frames"],
            "mean": a["mean_sum"] / a["frames"] if a["frames"] else None,
            "pooled": a["num"] / a["den"] if a["den"] else None,
            "num": a["num"],
            "den": a["den"],
        }
    c = lk["common"]
    res["common_frames"] = {
        "frames": c["frames"],
        "o3_mean": c["o3_sum"] / c["frames"] if c["frames"] else None,
        "o4_mean": c["o4_sum"] / c["frames"] if c["frames"] else None,
    }
    return res


def fmt(x, d=2):
    return "n/a" if x is None else f"{x:.{d}f}"


def apply_mirror_rule(v, clip):
    """On a known mirror clip the mask sits on the reflection, outside the body silhouette, so
    the leak is trivially 0 and no object verdict can be trusted: force owner review."""
    if clip not in KNOWN_MIRROR_CLIPS:
        return v
    for k, x in v.items():
        if MIRROR_CAVEAT not in x["reason"]:
            x["reason"] += f"; {MIRROR_CAVEAT}"
        x["label"] = "needs owner review"
        x["mirror_clip"] = True
    return v


def reverdict_only(mpath):
    """Re-apply the mirror rule to an existing metrics.json (no SAM 2, no video)."""
    all_m = json.load(open(mpath))
    for clip in KNOWN_MIRROR_CLIPS:
        for side in SIDES:
            m = all_m.get(str(clip), {}).get(side)
            if m and "verdicts" in m:
                apply_mirror_rule(m["verdicts"], clip)
    json.dump(all_m, open(mpath, "w"), indent=2)
    return all_m


def method_verdicts(m, clip=None):
    """One line per method: label (works / fails / needs owner review) and a reason from numbers."""
    v = _method_verdicts(m)
    return apply_mirror_rule(v, clip)


def _method_verdicts(m):
    v = {}
    n = m["object_contact_frames"]
    pl = m["person_like_fraction"]
    j1, j2 = m["o1"]["jitter_px_per_frame2"], m["o2"]["jitter_px_per_frame2"]
    if not n:
        return {
            k: {"label": "needs owner review", "reason": "no object_contact frames"}
            for k in METHODS
        }
    cov1 = m["o1"]["coverage"]
    reason = f"coverage {fmt(cov1)}, person-like boxes {fmt(pl)} of O1 frames"
    if pl > PERSON_BAD or cov1 < 0.5:
        v["O1"] = {"label": "fails", "reason": reason}
    elif pl <= PERSON_OK and cov1 >= COV_OK:
        v["O1"] = {"label": "works", "reason": reason}
    else:
        v["O1"] = {"label": "needs owner review", "reason": reason}
    smoother = j1 is not None and j2 is not None and j2 < j1
    cov2 = m["o2"]["coverage"]
    reason = (
        f"coverage {fmt(cov2)}, jitter {fmt(j2)} vs O1 {fmt(j1)} px/frame^2, "
        f"person-like boxes {fmt(pl)}, {m['tracks_o2']} tracks"
    )
    if pl > PERSON_BAD or cov2 < 0.5:
        v["O2"] = {"label": "fails", "reason": reason}
    elif pl <= PERSON_OK and cov2 >= COV_OK and smoother:
        v["O2"] = {"label": "works", "reason": reason}
    else:
        v["O2"] = {"label": "needs owner review", "reason": reason}
    for name, key, lk in (("O3", "o3", m["leak"]["o3"]), ("O4", "o4", m["leak"]["o4"])):
        b = m[key]
        iou, cv, cov, leak = b["iou_vs_o1_unprompted"], b["area_cv_mean"], b["coverage"], lk["mean"]
        reason = (
            f"coverage {fmt(cov)}, unprompted IoU vs O1 {fmt(iou)}, area CV {fmt(cv)}, "
            f"body leak {fmt(leak)}"
        )
        bad = (
            (cov is not None and cov < 0.5)
            or (iou is not None and iou < IOU_BAD)
            or (leak is not None and leak > LEAK_BAD)
        )
        good = (
            cov is not None
            and cov >= COV_OK
            and iou is not None
            and iou >= IOU_OK
            and cv is not None
            and cv <= CV_OK
            and leak is not None
            and leak <= LEAK_OK
        )
        v[name] = {
            "label": "fails" if bad else "works" if good else "needs owner review",
            "reason": reason,
        }
    return v


# ---------------------------------------------------------------- review video
def smooth_crops(union, W, H, window=15, pad=0.6, min_w=480):
    T = len(union)
    raw = np.full((T, 4), np.nan)
    for t, bs in enumerate(union):
        if bs:
            b = np.array(bs)
            x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            w = max((x1 - x0) * (1 + pad), (y1 - y0) * (1 + pad) * 16 / 9, min_w)
            raw[t] = [cx, cy, w, 0]
    if np.isnan(raw[:, 0]).all():
        raw[:] = [W / 2, H / 2, W, 0]
    for t in range(T):  # hold previous; back-fill the head
        if np.isnan(raw[t, 0]) and t:
            raw[t] = raw[t - 1]
    first = np.nonzero(~np.isnan(raw[:, 0]))[0][0]
    raw[:first] = raw[first]
    k = np.ones(window) / window
    pad_ = window // 2
    sm = np.stack(
        [np.convolve(np.pad(raw[:, i], pad_, mode="edge"), k, mode="valid") for i in range(3)],
        axis=1,
    )
    crops = []
    for cx, cy, w in sm:
        w = min(w, W, H * 16 / 9)
        h = w * 9 / 16
        x0 = float(np.clip(cx - w / 2, 0, W - w))
        y0 = float(np.clip(cy - h / 2, 0, H - h))
        crops.append((x0, y0, w, h))
    return crops


def draw_mask(view, packed_row, color, x0, y0, w, h, sx, alpha=0.4):
    OH, OW = view.shape[:2]
    m = ob.unpack_masks(packed_row[None], (MASK_H, MASK_W))[0]
    q = 4.0
    mx0, my0 = int(x0 / q), int(y0 / q)
    sub = m[my0 : int((y0 + h) / q) + 1, mx0 : int((x0 + w) / q) + 1].astype(np.uint8)
    if not sub.size:
        return view
    sub = cv2.resize(
        sub,
        (int(sub.shape[1] * q * sx), int(sub.shape[0] * q * sx)),
        interpolation=cv2.INTER_NEAREST,
    )
    off_x, off_y = int((mx0 * q - x0) * sx), int((my0 * q - y0) * sx)
    ys, xs = np.nonzero(sub)
    ys, xs = ys + off_y, xs + off_x
    keep = (ys >= 0) & (ys < OH) & (xs >= 0) & (xs < OW)
    ov = view.copy()
    ov[ys[keep], xs[keep]] = color
    return cv2.addWeighted(ov, alpha, view, 1 - alpha, 0)


def render_review(clip, video, crops, tracks, frame_wh, fps, dest):
    """Review MP4: O1 box (red), O3 mask (green), O4 mask and prompt box (cyan). O2 is not drawn."""
    T = len(crops)
    step = 1 if T / fps <= 20 else 2
    OW, OH = 1280, 720
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{OW}x{OH}", "-r", f"{fps}", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", "-crf", "23", str(dest),
    ]  # fmt: skip
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    cap = cv2.VideoCapture(str(video))
    RED, GREEN, CYAN = (0, 0, 255), (0, 255, 0), (255, 255, 0)
    legend = [
        ("O1 raw Hands23 box", RED),
        ("O3 SAM 2 mask", GREEN),
        ("O4 filtered + negatives", CYAN),
    ]
    for t in range(T):
        ok, im = cap.read()
        if not ok:
            break
        if t % step:
            continue
        x0, y0, w, h = crops[t]
        sx = OW / w
        view = cv2.resize(im[int(y0) : int(y0 + h), int(x0) : int(x0 + w)], (OW, OH))

        def to(b):
            return (
                (int((b[0] - x0) * sx), int((b[1] - y0) * sx)),
                (int((b[2] - x0) * sx), int((b[3] - y0) * sx)),
            )

        for side in SIDES:
            tr = tracks[side]
            for key, color in (("o3", GREEN), ("o4", CYAN)):
                if tr[f"{key}_has_mask"][t]:
                    view = draw_mask(view, tr[f"{key}_mask_packed"][t], color, x0, y0, w, h, sx)
            for key, col in (("o1", RED), ("o1f", CYAN)):
                b = tr[key][t]
                if not np.isnan(b[0]):
                    p = to(b)
                    cv2.rectangle(view, p[0], p[1], col, 2)
                    if key == "o1":
                        cv2.putText(view, side[0].upper(), (p[0][0], max(12, p[0][1] - 4)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)  # fmt: skip
        cv2.rectangle(view, (8, 8), (290, 86), (0, 0, 0), -1)
        for i, (txt, col) in enumerate(legend):
            cv2.rectangle(view, (16, 18 + i * 22), (32, 32 + i * 22), col, -1)
            cv2.putText(view, txt, (40, 31 + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 255, 255), 1, cv2.LINE_AA)  # fmt: skip
        cv2.putText(view, f"clip {clip}  frame {t}", (OW - 210, 24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 2, cv2.LINE_AA)  # fmt: skip
        proc.stdin.write(view.tobytes())
    proc.stdin.close()
    proc.wait()
    cap.release()


# ---------------------------------------------------------------- per clip
def load_sil(clip, T):
    p = OUT / f"{clip}_body_sil.npz"
    if not p.exists():
        raise SystemExit(f"{p} missing: run scripts/adl_objects/body_silhouettes.py first")
    z = np.load(p)
    return ob.unpack_masks(z["sil_packed"], (MASK_H, MASK_W)), z["valid"]


def tracks_from_npz(path):
    z = np.load(path)
    tr = {}
    for side in SIDES:
        tr[side] = {
            "o1": z[f"{side}_o1"],
            "o1f": z[f"{side}_o1f"],
            "o3_has_mask": z[f"{side}_has_mask"],
            "o3_mask_packed": z[f"{side}_mask_packed"],
            "o4_has_mask": z[f"{side}_o4_has_mask"],
            "o4_mask_packed": z[f"{side}_o4_mask_packed"],
        }
    return tr, tuple(int(v) for v in z["frame_wh"]), float(z["fps"])


def run_clip(clip, predictor, device, reuse=True):
    t_start = time.perf_counter()
    video = VIDEO_DIR / f"{clip}_RGB.mp4"
    o1s, contacts, entries, union, hands, (W, H) = load_hands(clip)
    T = len(contacts["left"])
    pose, vis, person = load_pose(clip, T, W, H)
    sil, sil_valid = load_sil(clip, T)
    cap = cv2.VideoCapture(str(video))
    nv, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    scale = LONG_SIDE / max(W, H)
    prev_path = PREV / f"{clip}_tracks.npz"
    prev_all = np.load(prev_path) if (reuse and prev_path.exists()) else None
    tracks, metrics, arrays = {}, {}, {}
    for side in SIDES:
        o1, contact = o1s[side], contacts[side]
        o2, runs = ob.build_o2_runs(o1, GAP, SMOOTH)
        # O4 inputs: O1 without person-like boxes
        present = ~np.isnan(o1[:, 0])
        person_like = np.zeros(T, bool)
        for t in np.nonzero(present)[0]:
            pb = None if np.isnan(person[t, 0]) else person[t]
            person_like[t] = ob.is_person_like(o1[t], pb)
        o1f = o1.copy()
        o1f[person_like] = np.nan
        o2f, runs4 = ob.build_o2_runs(o1f, GAP, SMOOTH)
        prev = (
            {
                "track_id": prev_all[f"{side}_track_id"],
                "mask_packed": prev_all[f"{side}_mask_packed"],
            }
            if prev_all is not None
            else None
        )
        m3, tid3 = run_method(
            predictor, video, o1, o2, runs, (W, H), scale, f"clip {clip} {side} O3", None, prev
        )
        m4, tid4 = run_method(
            predictor, video, o1f, o2f, runs4, (W, H), scale, f"clip {clip} {side} O4", (pose, vis)
        )
        box3, has3 = mask_boxes(m3, W)
        box4, has4 = mask_boxes(m4, W)
        pr3, pr4 = prompted_flags(o1, runs, T), prompted_flags(o1f, runs4, T)
        loc = lambda b: ~np.isnan(b[:, 0])
        n_o1 = int(present.sum())
        m = {
            "object_contact_frames": int(contact.sum()),
            "object_contact_hand_entries": entries[side],
            "tracks_o2": len(runs),
            "tracks_o4": len(runs4),
            "o1_frames": n_o1,
            "person_like_dropped": int(person_like.sum()),
            "person_like_fraction": float(person_like.sum() / n_o1) if n_o1 else 0.0,
            "o1_without_person_box": int((present & np.isnan(person[:, 0])).sum()),
            "o1": method_block("o1", loc(o1), contact, o1, [], None, None, o1, None),
            "o2": method_block("o2", loc(o2), contact, o2, [], None, None, o1, None),
            "o3": method_block("o3", has3, contact, box3, runs, m3, has3, o1, pr3),
            "o4": method_block("o4", has4, contact, box4, runs4, m4, has4, o1f, pr4),
            "o1f": method_block("o1f", loc(o1f), contact, o1f, [], None, None, o1, None),
        }
        m["leak"] = finish_leak(leak_blocks(m3, has3, m4, has4, sil, sil_valid, hands, W))
        m["verdicts"] = method_verdicts(m, clip)
        metrics[side] = m
        tracks[side] = {
            "o1": o1, "o1f": o1f, "o3_has_mask": has3, "o3_mask_packed": ob.pack_masks(m3),
            "o4_has_mask": has4, "o4_mask_packed": ob.pack_masks(m4),
        }  # fmt: skip
        arrays.update({
            f"{side}_o1": o1.astype(np.float32),
            f"{side}_o2": o2.astype(np.float32),
            f"{side}_o3_box": box3.astype(np.float32),
            f"{side}_track_id": tid3,
            f"{side}_has_mask": has3,
            f"{side}_mask_packed": ob.pack_masks(m3),
            f"{side}_object_contact": contact,
            f"{side}_o3_prompted": pr3,
            f"{side}_o1f": o1f.astype(np.float32),
            f"{side}_o1_person_like": person_like,
            f"{side}_o2f": o2f.astype(np.float32),
            f"{side}_o4_box": box4.astype(np.float32),
            f"{side}_o4_track_id": tid4,
            f"{side}_o4_has_mask": has4,
            f"{side}_o4_mask_packed": ob.pack_masks(m4),
            f"{side}_o4_prompted": pr4,
        })  # fmt: skip
    arrays.update({
        "fps": np.float32(fps),
        "frame_wh": np.array([W, H], np.int32),
        "mask_hw": np.array([MASK_H, MASK_W], np.int32),
        "person_box": person.astype(np.float32),
    })  # fmt: skip
    np.savez_compressed(OUT / f"{clip}_tracks.npz", **arrays)
    (OUT / "review").mkdir(exist_ok=True)
    render_review(
        clip, video, smooth_crops(union, W, H), tracks, (W, H), fps,
        OUT / "review" / f"{clip}_objects.mp4",
    )  # fmt: skip
    return {
        "methods_compared": METHODS,
        "frames": T,
        "video_frames": nv,
        "fps": float(fps),
        "device": str(device),
        "runtime_s": time.perf_counter() - t_start,
        **metrics,
    }


def headline(all_m):
    """Pooled O3 vs O4 comparison over every clip and hand in ``all_m``."""
    agg = {"o3": [0.0, 0.0], "o4": [0.0, 0.0]}
    cov = {"o3": [0, 0], "o4": [0, 0]}
    common = [0, 0.0, 0.0]
    for c in CLIPS:
        for side in SIDES:
            m = all_m.get(str(c), {}).get(side)
            if not m or "leak" not in m:  # skip clips not yet rerun
                continue
            for k in agg:
                agg[k][0] += m["leak"][k]["num"]
                agg[k][1] += m["leak"][k]["den"]
                n = m["object_contact_frames"]
                cov[k][0] += round((m[k]["coverage"] or 0) * n)
                cov[k][1] += n
            cf = m["leak"]["common_frames"]
            if cf["frames"]:
                common[0] += cf["frames"]
                common[1] += cf["o3_mean"] * cf["frames"]
                common[2] += cf["o4_mean"] * cf["frames"]
    r = lambda a: a[0] / a[1] if a[1] else None
    out = {
        "leak_pooled_o3": r(agg["o3"]),
        "leak_pooled_o4": r(agg["o4"]),
        "coverage_pooled_o3": r(cov["o3"]),
        "coverage_pooled_o4": r(cov["o4"]),
        "common_frames": common[0],
        "leak_mean_common_o3": common[1] / common[0] if common[0] else None,
        "leak_mean_common_o4": common[2] / common[0] if common[0] else None,
    }
    lo3, lo4 = out["leak_pooled_o3"], out["leak_pooled_o4"]
    c3, c4 = out["coverage_pooled_o3"], out["coverage_pooled_o4"]
    out["o4_reduces_leak_without_losing_coverage"] = bool(
        lo3 is not None and lo4 is not None and lo4 < lo3 and c4 >= c3 - 0.02
    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", type=int, nargs="*", default=list(CLIPS))
    ap.add_argument("--no-reuse", action="store_true", help="rerun SAM 2 for every O3 track")
    ap.add_argument("--render-only", action="store_true", help="redraw review MP4s from the npz")
    ap.add_argument(
        "--reverdict-only", action="store_true", help="re-apply the mirror rule to metrics.json"
    )
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.reverdict_only:
        reverdict_only(OUT / "metrics.json")
        return
    if args.render_only:
        for clip in args.clips:
            tr, wh, fps = tracks_from_npz(OUT / f"{clip}_tracks.npz")
            _, _, _, union, _, _ = load_hands(clip)
            (OUT / "review").mkdir(exist_ok=True)
            render_review(
                clip, VIDEO_DIR / f"{clip}_RGB.mp4", smooth_crops(union, *wh), tr, wh, fps,
                OUT / "review" / f"{clip}_objects.mp4",
            )  # fmt: skip
        return
    predictor, device = build_predictor()
    print(f"SAM 2 on {device}", flush=True)
    mpath = OUT / "metrics.json"
    all_m = json.load(open(mpath)) if mpath.exists() else {}
    all_m["methods_compared"] = METHODS
    all_m["thresholds"] = {
        "gap": GAP, "smooth": SMOOTH, "reprompt_every": REPROMPT, "chunk": CHUNK,
        "split_centre_jump_x_diagonal": 1.5, "split_area_ratio": 4.0,
        "person_filter": {"iou_gt": 0.5, "area_gt_fraction_of_person_box": 0.4},
        "negative_pose_rows": list(NEG_ROWS),
        "verdict": {"coverage_ok": COV_OK, "iou_ok": IOU_OK, "iou_bad": IOU_BAD,
                    "area_cv_ok": CV_OK, "leak_ok": LEAK_OK, "leak_bad": LEAK_BAD,
                    "person_like_ok": PERSON_OK, "person_like_bad": PERSON_BAD},
    }  # fmt: skip
    for clip in args.clips:
        print(f"clip {clip}", flush=True)
        all_m[str(clip)] = run_clip(clip, predictor, device, reuse=not args.no_reuse)
        all_m["headline"] = headline(all_m)
        json.dump(all_m, open(mpath, "w"), indent=2)
        print(f"clip {clip} done in {all_m[str(clip)]['runtime_s']:.0f} s", flush=True)
    shutil.rmtree(FRAMES_TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
