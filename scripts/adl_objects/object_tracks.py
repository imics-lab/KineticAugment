"""Object localisation experiment: O1 raw Hands23 box, O2 filled box track, O3 SAM 2 masks.

Run from the repo root: ``.venv-objects/bin/python scripts/adl_objects/object_tracks.py [--clips 1 10]``.

Hands23 boxes in the JSON are already full-frame normalised (``scripts/run_hands23.py`` converts
them; the ``crop`` field is metadata only), so pixel boxes are ``b * (W, H)``. Outputs (under ``data/etri_activity3d/experiments/objects/``):
``<n>_tracks.npz``, ``metrics.json`` and ``review/<n>_objects.mp4``. See the Task 2 report for the
npz layout.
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
OUT = ROOT / "data/etri_activity3d/experiments/objects"
FRAMES_TMP = OUT / "_frames"
SAM2_CKPT = ROOT / "models/sam2/sam2.1_hiera_small.pt"
SAM2_CFG = "configs/sam2.1/sam2.1_hiera_s.yaml"
CLIPS = (1, 10, 24, 29)
SIDES = ("left", "right")
LONG_SIDE = 1024
MASK_W, MASK_H = 480, 270
GAP, SMOOTH, REPROMPT, CHUNK = 15, 5, 10, 250
IOU_OK, CV_OK = 0.5, 0.6  # verdict thresholds


# ---------------------------------------------------------------- Hands23 -> pixel boxes
def load_hands(clip: int):
    """Return per-side O1 boxes (T, 4) px, contact flags (T,) and all hand/object boxes per frame."""
    d = json.load(open(HANDS_DIR / f"{clip}_RGB_hands23.json"))
    W, H = d["width"], d["height"]
    frames = d["frames"]
    T = len(frames)
    o1 = {s: np.full((T, 4), np.nan) for s in SIDES}
    contact = {s: np.zeros(T, bool) for s in SIDES}
    entries = {s: 0 for s in SIDES}  # object_contact hand entries (a frame can hold two per side)
    union = [[] for _ in range(T)]  # pixel boxes of everything seen on that frame
    for t, f in enumerate(frames):
        if not f:
            continue
        best = {}  # side -> (rank, box); a frame can hold two detections with the same side label
        for h in f["hands"]:
            side = h["side"]
            if side in SIDES and h["contact"] == "object_contact":
                contact[side][t] = True
                entries[side] += 1
            to_px = lambda b: [b[0] * W, b[1] * H, b[2] * W, b[3] * H]
            union[t].append(to_px(h["box"]))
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
    load_hands.entries = entries
    return o1, contact, union, (W, H)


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


def segment_track(predictor, video, start, end, o1, o2, frame_wh, scale, tmp):
    """SAM 2 masks for frames [start, end) of one track; returns (end-start, MASK_H, MASK_W) bool."""
    import torch

    out = np.zeros((end - start, MASK_H, MASK_W), bool)
    for c0 in range(start, end, CHUNK):
        c1 = min(end, c0 + CHUNK)
        dump_frames(video, c0, c1, tmp, (round(frame_wh[0] * scale), round(frame_wh[1] * scale)))
        state = predictor.init_state(
            video_path=str(tmp), offload_video_to_cpu=True, offload_state_to_cpu=True
        )
        k = 0
        for t in range(c0, c1):
            has = not np.isnan(o1[t, 0])
            first = t == c0
            if first or (has and k % REPROMPT == 0):
                box = o1[t] if has else o2[t]
                predictor.add_new_points_or_box(
                    state, frame_idx=t - c0, obj_id=1, box=np.asarray(box * scale, np.float32)
                )
            if has:
                k += 1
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


# ---------------------------------------------------------------- metrics
def med_cv(vals):
    v = [x for x in vals if not np.isnan(x)]
    return (float(np.mean(v)), float(np.median(v))) if v else (None, None)


def num(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)


def hand_metrics(o1, o2, o3box, masks, contact, runs, entries):
    n_contact = int(contact.sum())
    loc = lambda b: ~np.isnan(b[:, 0])
    has_mask = masks.reshape(len(masks), -1).any(axis=1)
    o1_frames = np.nonzero(loc(o1) & has_mask)[0]
    ious = [ob.box_iou(o3box[t], o1[t]) for t in o1_frames]
    res = {"object_contact_frames": n_contact, "tracks": len(runs)}
    res["object_contact_hand_entries"] = entries
    for name, located in (("o1", loc(o1)), ("o2", loc(o2)), ("o3", has_mask)):
        res[f"{name}_located_frames"] = int(located.sum())
        res[f"{name}_coverage"] = (
            float((located & contact).sum() / n_contact) if n_contact else None
        )
        res[f"{name}_located_over_contact"] = (
            float(located.sum() / n_contact) if n_contact else None
        )
    res["jitter_px_per_frame2"] = {
        "o1": num(ob.center_jitter(o1)),
        "o2": num(ob.center_jitter(o2)),
        "o3": num(ob.center_jitter(o3box)),
    }
    res["o3_vs_o1_mean_iou"] = float(np.mean(ious)) if ious else None
    res["o3_vs_o1_frames"] = len(ious)
    areas = masks.reshape(len(masks), -1).sum(axis=1)
    cvs = [ob.area_cv(areas[s:e][has_mask[s:e]]) for s, e in runs]
    res["o3_mask_area_cv_mean"], res["o3_mask_area_cv_median"] = med_cv(cvs)
    return res


def verdict(m):
    if not m["object_contact_frames"]:
        return {"verdict": "no object_contact frames for this hand"}
    j = m["jitter_px_per_frame2"]
    iou, cv = m["o3_vs_o1_mean_iou"], m["o3_mask_area_cv_mean"]
    cov = {k: m[f"{k}_coverage"] for k in ("o1", "o2", "o3")}
    o3_ok = iou is not None and iou >= IOU_OK and cv is not None and cv <= CV_OK
    return {
        "best_coverage": max(cov, key=lambda k: cov[k] or 0),
        "o2_smoother_than_o1": bool(
            j["o1"] is not None and j["o2"] is not None and j["o2"] < j["o1"]
        ),
        "o3_agrees_with_o1": bool(iou is not None and iou >= IOU_OK),
        "o3_stable_area": bool(cv is not None and cv <= CV_OK),
        "recommend": "O3" if o3_ok else "O2",
    }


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


def render_review(clip, video, crops, tracks, frame_wh, fps, dest):
    W, H = frame_wh
    T = len(crops)
    step = 1 if T / fps <= 20 else 2
    OW, OH = 1280, 720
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
        f"{OW}x{OH}",
        "-r",
        f"{fps}",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-crf",
        "23",
        str(dest),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    cap = cv2.VideoCapture(str(video))
    legend = [
        ("O1 raw Hands23 box", (0, 0, 255)),
        ("O2 filled box", (0, 255, 255)),
        ("O3 SAM 2 mask", (0, 255, 0)),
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
            if tr["has_mask"][t]:
                m = ob.unpack_masks(tr["mask_packed"][t : t + 1], (MASK_H, MASK_W))[0]
                q = 4.0
                mx0, my0 = int(x0 / q), int(y0 / q)
                sub = m[my0 : int((y0 + h) / q) + 1, mx0 : int((x0 + w) / q) + 1].astype(np.uint8)
                if sub.size:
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
                    ov[ys[keep], xs[keep]] = (0, 255, 0)
                    view = cv2.addWeighted(ov, 0.4, view, 0.6, 0)
            for key, col in (("o1", (0, 0, 255)), ("o2", (0, 255, 255))):
                b = tr[key][t]
                if not np.isnan(b[0]):
                    p = to(b)
                    cv2.rectangle(view, p[0], p[1], col, 2)
                    cv2.putText(
                        view,
                        side[0].upper(),
                        (p[0][0], max(12, p[0][1] - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        col,
                        1,
                        cv2.LINE_AA,
                    )
        cv2.rectangle(view, (8, 8), (250, 86), (0, 0, 0), -1)
        for i, (txt, col) in enumerate(legend):
            cv2.rectangle(view, (16, 18 + i * 22), (32, 32 + i * 22), col, -1)
            cv2.putText(
                view,
                txt,
                (40, 31 + i * 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        cv2.putText(
            view,
            f"clip {clip}  frame {t}",
            (OW - 210, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        proc.stdin.write(view.tobytes())
    proc.stdin.close()
    proc.wait()
    cap.release()


# ---------------------------------------------------------------- per clip
def run_clip(clip, predictor, device):
    t_start = time.perf_counter()
    video = VIDEO_DIR / f"{clip}_RGB.mp4"
    o1s, contacts, union, (W, H) = load_hands(clip)
    T = len(contacts["left"])
    cap = cv2.VideoCapture(str(video))
    nv, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    scale = LONG_SIDE / max(W, H)
    tracks, metrics = {}, {}
    for side in SIDES:
        o1 = o1s[side]
        o2 = ob.build_o2(o1, GAP, SMOOTH)
        runs = ob.track_runs(~np.isnan(o2[:, 0]))
        masks = np.zeros((T, MASK_H, MASK_W), bool)
        track_id = np.full(T, -1, np.int16)
        for k, (s, e) in enumerate(runs):
            track_id[s:e] = k
            print(f"  clip {clip} {side} track {k}: frames {s}-{e - 1} ({e - s})", flush=True)
            masks[s:e] = segment_track(
                predictor, video, s, e, o1, o2, (W, H), scale, FRAMES_TMP / f"{clip}_{side}"
            )
        o3box = np.full((T, 4), np.nan)
        for t in np.nonzero(masks.reshape(T, -1).any(axis=1))[0]:
            o3box[t] = np.array(ob.mask_to_box(masks[t])) * (W / MASK_W)
        metrics[side] = hand_metrics(
            o1, o2, o3box, masks, contacts[side], runs, load_hands.entries[side]
        )
        metrics[side].update(verdict(metrics[side]))
        tracks[side] = {
            "o1": o1,
            "o2": o2,
            "o3_box": o3box,
            "track_id": track_id,
            "has_mask": masks.reshape(T, -1).any(axis=1),
            "mask_packed": ob.pack_masks(masks),
            "contact": contacts[side],
        }
    arrays = {
        "fps": np.float32(fps),
        "frame_wh": np.array([W, H], np.int32),
        "mask_hw": np.array([MASK_H, MASK_W], np.int32),
    }
    for side, tr in tracks.items():
        arrays[f"{side}_o1"] = tr["o1"].astype(np.float32)
        arrays[f"{side}_o2"] = tr["o2"].astype(np.float32)
        arrays[f"{side}_o3_box"] = tr["o3_box"].astype(np.float32)
        arrays[f"{side}_track_id"] = tr["track_id"]
        arrays[f"{side}_has_mask"] = tr["has_mask"]
        arrays[f"{side}_mask_packed"] = tr["mask_packed"]
        arrays[f"{side}_object_contact"] = tr["contact"]
    np.savez_compressed(OUT / f"{clip}_tracks.npz", **arrays)
    (OUT / "review").mkdir(exist_ok=True)
    crops = smooth_crops(union, W, H)
    render_review(clip, video, crops, tracks, (W, H), fps, OUT / "review" / f"{clip}_objects.mp4")
    return {
        "frames": T,
        "video_frames": nv,
        "fps": float(fps),
        "device": str(device),
        "runtime_s": time.perf_counter() - t_start,
        **metrics,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", type=int, nargs="*", default=list(CLIPS))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    predictor, device = build_predictor()
    print(f"SAM 2 on {device}", flush=True)
    mpath = OUT / "metrics.json"
    all_m = json.load(open(mpath)) if mpath.exists() else {}
    all_m["thresholds"] = {
        "iou_ok": IOU_OK,
        "area_cv_ok": CV_OK,
        "gap": GAP,
        "smooth": SMOOTH,
        "reprompt_every": REPROMPT,
        "chunk": CHUNK,
    }
    for clip in args.clips:
        print(f"clip {clip}", flush=True)
        all_m[str(clip)] = run_clip(clip, predictor, device)
        json.dump(all_m, open(mpath, "w"), indent=2)
        print(f"clip {clip} done in {all_m[str(clip)]['runtime_s']:.0f} s", flush=True)
    shutil.rmtree(FRAMES_TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
