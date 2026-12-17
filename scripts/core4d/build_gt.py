#!/usr/bin/env python3
"""
CORE4D ground-truth cache: frame-alignment check, GT npz per sequence, view selection, overlays.

Run from the repo root (main venv):
    PYTHONPATH=src .venv/bin/python scripts/core4d/build_gt.py [--stage align|gt|views|all]
        [--sequences 20231108/108 ...] [--root data/core4d]

Stages (each resumable; outputs under <root>/experiments/gt/):
  align  per sequence and camera, a median-background foreground mask (240x135, threshold 25 grey
         levels) is scored against the GT person+object mask for every alignment column 0..5 at
         offsets -40..40 (mean IoU over mask frames). Results go to alignment.json.
  gt     evaluates the alignment rule over all sequences in alignment.json and writes one
         <date>_<seq>.npz per sequence plus metrics.json (alignment section).
  views  picks 2 views per sequence (distinct cameras), writes views.json and one <view>.jpg
         overlay per view (3 frames: GT mask, projected joints 0-21, GT object box).

Alignment rule: the hypothesis (column c-1, offset 0) holds for a (sequence, camera) pair if its
frame mapping is within 2 frames (mean absolute index difference over mask frames) of the best
(column, offset) and its IoU is within 0.02 of the best. It holds overall if at least 56/64 pairs
(7/8 of them) pass. If it holds, the hypothesis is the mapping and failing pairs are dropped. If it
fails, each pair uses its own best (column, offset) when that match is clear (IoU >= 0.2 and 0.1
above the median of its scan), else the camera is dropped for that sequence. Dropped cameras get
video_frame = -1 and are never selected as views.

GT npz keys (T motion frames, M mask frames, P=2 people, mask frame k is motion frame 3k):
  obj_extents (3,)            model-frame box dimensions of the object mesh, metres
  obj_centre_model (3,)       model-frame box centre
  obj_name                    e.g. "Box001"
  action                      action label string ("" if missing)
  mask_frames (M,)            motion frame index of each mask (3k)
  contact_dist (T,2,2)        min distance, metres, GT hand vertices -> object surface (5 mm
                              densified) for [person, hand] with hand 0 = left, 1 = right
  per camera c in 1..4 (prefix "c<c>_"):
    dropped ()                bool, True if the camera failed the alignment check
    align_col (), align_offset ()   mapping used: frame = table[t, col] + offset
    video_frame (T,)          color.mp4 frame index per motion frame, -1 if unavailable
    joints_cam (T,2,55,3)     GT joints in the camera frame (OpenCV axes), metres
    joints_uv (T,2,55,2)      projected joints, 1920x1080 pixels
    obj_centre (T,3)          object box centre in the camera frame, metres
    obj_rot (T,3,3)           object model-to-camera rotation
    obj_box (M,4)             tight box of mask label 3 (x0,y0,x1,y1) normalised, NaN if < 100 px
    mask_area (M,3)           pixels of labels 1, 2, 3 at 1080p
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from kinetic_augment.augmentations import core4d

SMALL = (240, 135)
FG_THRESHOLD = 25
OFFSETS = np.arange(-40, 41)
RULE_MIN_PAIRS_FRACTION = 56 / 64
FRAME_TOL = 2.0
IOU_TOL = 0.02
MIN_VALID_FRAMES = 20
CLEAR_IOU = 0.2
CLEAR_MARGIN = 0.1
IMG_W, IMG_H = 1920, 1080


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def seq_name(seq_id):
    return seq_id.replace("/", "_")


def decode_small(video):
    cap = cv2.VideoCapture(str(video))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(
            cv2.cvtColor(cv2.resize(f, SMALL, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        )
    cap.release()
    return np.stack(frames)


def read_frames(video, wanted):
    wanted, out = set(wanted), {}
    cap = cv2.VideoCapture(str(video))
    i = 0
    while wanted:
        ok, f = cap.read()
        if not ok:
            break
        if i in wanted:
            out[i] = f
            wanted.discard(i)
        i += 1
    cap.release()
    return out


def small_gt_fg(masks):
    fg = np.zeros((len(masks),) + SMALL[::-1], bool)
    for k, m in enumerate(masks):
        fg[k] = cv2.resize((m > 0).astype(np.float32), SMALL, interpolation=cv2.INTER_AREA) > 0.5
    return fg


def align_scores(frames, gt_fg, table):
    """Mean IoU (6, len(OFFSETS)) of foreground vs GT mask per column and offset (NaN if few)."""
    n = len(frames)
    bg = np.median(frames, axis=0)
    fg = (np.abs(frames.astype(np.float32) - bg) > FG_THRESHOLD).reshape(n, -1)
    gt = gt_fg.reshape(len(gt_fg), -1)
    ks = np.arange(len(gt))
    scores = np.full((table.shape[1], len(OFFSETS)), np.nan)
    gt_area = gt.sum(1)
    for col in range(table.shape[1]):
        base = table[np.minimum(3 * ks, len(table) - 1), col]
        for j, off in enumerate(OFFSETS):
            idx = base + off
            ok = (idx >= 0) & (idx < n)
            if ok.sum() < MIN_VALID_FRAMES:
                continue
            f = fg[idx[ok]]
            inter = (f & gt[ok]).sum(1)
            union = f.sum(1) + gt_area[ok] - inter
            scores[col, j] = np.mean(inter / np.maximum(union, 1))
    return scores


def map_frames(table, col, off, n_video):
    """Video frame per motion frame for a (column, offset), -1 where outside the video."""
    idx = table[:, col] + off
    return np.where((idx >= 0) & (idx < n_video), idx, -1)


def missing_masks(root, seq_id):
    """Camera mask files that are absent for a sequence (empty list if complete)."""
    date, seq = seq_id.split("/")
    base = root / "human_object_segmentations" / date / seq
    return [c for c in range(1, 5) if not (base / f"camera{c}_mask.npz").exists()]


def split_by_masks(root, seqs):
    """(usable, skipped) sequence ids; skipped ones lack at least one camera mask file."""
    usable, skipped = [], []
    for s in seqs:
        miss = missing_masks(root, s)
        if miss:
            log(f"WARNING skipping {s}: no mask file for camera(s) {miss}")
            skipped.append(s)
        else:
            usable.append(s)
    return usable, skipped


def stage_align(root, seqs, out_dir):
    path = out_dir / "alignment.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    seqs, _ = split_by_masks(root, seqs)
    for seq_id in seqs:
        if seq_id in data:
            continue
        t0 = time.time()
        date, seq = seq_id.split("/")
        table = np.loadtxt(
            root / "human_object_motions" / date / seq / "aligned_frame_ids.txt",
            delimiter=",",
            dtype=np.int64,
        ).reshape(-1, 6)
        data[seq_id] = {}
        for c in range(1, 5):
            frames = decode_small(root / date / seq / f"camera{c}" / "color.mp4")
            masks = core4d.load_masks(root, seq_id, c)
            m = min(len(masks), (len(table) + 2) // 3)
            if len(masks) < (len(table) + 2) // 3:
                log(
                    f"WARNING {seq_id} c{c}: {len(masks)} masks for {(len(table) + 2) // 3} "
                    "mask frames; truncating"
                )
            scores = align_scores(frames, small_gt_fg(masks[:m]), table)
            hyp = scores[c - 1, list(OFFSETS).index(0)]
            col, j = np.unravel_index(np.nanargmax(scores), scores.shape)
            best, off = scores[col, j], int(OFFSETS[j])
            ks = np.minimum(3 * np.arange(m), len(table) - 1)
            diff = float(np.mean(np.abs(table[ks, col] + off - table[ks, c - 1])))
            data[seq_id][str(c)] = {
                "n_video_frames": int(len(frames)),
                "hyp_iou": float(hyp),
                "best_col": int(col),
                "best_offset": off,
                "best_iou": float(best),
                "median_iou": float(np.nanmedian(scores)),
                "frame_diff_to_hyp": diff,
                "hyp_ok": bool(diff <= FRAME_TOL and hyp >= best - IOU_TOL),
            }
            log(
                f"{seq_id} c{c}: best col {col} off {off:+d} iou {best:.3f}; hyp {hyp:.3f} "
                f"diff {diff:.1f} ok={data[seq_id][str(c)]['hyp_ok']}"
            )
        path.write_text(json.dumps(data, indent=1))
        log(f"{seq_id} aligned in {time.time() - t0:.0f}s")
    return data


def decide_mapping(align, seqs):
    """Apply the rule over all sequences. Returns (summary dict, {(seq, c): (col, off) or None})."""
    pairs = [(s, int(c)) for s in seqs for c in align[s]]
    ok = [p for p in pairs if align[p[0]][str(p[1])]["hyp_ok"]]
    need = int(np.ceil(RULE_MIN_PAIRS_FRACTION * len(pairs)))
    holds = len(ok) >= need
    mapping = {}
    for s, c in pairs:
        a = align[s][str(c)]
        if holds:
            mapping[(s, c)] = (c - 1, 0) if a["hyp_ok"] else None
        else:
            clear = a["best_iou"] >= CLEAR_IOU and a["best_iou"] - a["median_iou"] >= CLEAR_MARGIN
            mapping[(s, c)] = (a["best_col"], a["best_offset"]) if clear else None
    best_modes = {}
    for s, c in pairs:
        a = align[s][str(c)]
        key = f"c{c}: col {a['best_col']} off {a['best_offset']:+d}"
        best_modes[key] = best_modes.get(key, 0) + 1
    summary = {
        "n_pairs": len(pairs),
        "n_hyp_ok": len(ok),
        "required": need,
        "rule": "column c-1 offset 0 within 2 frames and 0.02 IoU of best on >= 56/64 pairs",
        "hypothesis_holds": bool(holds),
        "mapping_used": (
            "hypothesis (column c-1, offset 0)" if holds else "per-pair best, clear only"
        ),
        "dropped_pairs": [f"{s} c{c}" for (s, c), m in mapping.items() if m is None],
        "best_mapping_counts": best_modes,
    }
    return summary, mapping


def smplx_hand_ids(model_dir):
    w = np.load(Path(model_dir) / "SMPLX_NEUTRAL.npz", allow_pickle=True)["weights"]
    return core4d.hand_vertex_ids(w)


def build_gt_one(root, seq_id, align, mapping, hand_ids, out_dir):
    t0 = time.time()
    seq = core4d.load_sequence(root, seq_id)
    cams = core4d.load_cameras(root, seq["date"])
    poses = seq["obj_poses"]
    T = len(poses)
    table = seq["alignment"]
    joints = np.stack(
        [p["joints"][:, : core4d.NUM_JOINTS] for p in seq["persons"]], axis=1
    )  # (T,2,55,3)
    centre_m, dims = core4d.oriented_box_extents(seq["obj_vertices"])
    R_obj, t_obj = poses[:, :3, :3], poses[:, :3, 3]

    dense = core4d.densify_surface(seq["obj_vertices"], seq["obj_faces"], 0.005)
    from scipy.spatial import cKDTree

    tree = cKDTree(dense)
    contact = np.full((T, 2, 2), np.nan)
    for p in range(2):
        verts = seq["persons"][p]["vertices"]
        for h, side in enumerate(("left", "right")):
            hv = verts[:, hand_ids[side]]  # (T,N,3) world
            in_obj = np.einsum("tnd,tdk->tnk", hv - t_obj[:, None], R_obj)  # R^T (v - t)
            contact[:, p, h] = core4d.contact_distance(in_obj, tree)
    centre_w = np.einsum("tij,j->ti", R_obj, centre_m) + t_obj

    out = {
        "obj_extents": dims,
        "obj_centre_model": centre_m,
        "obj_name": np.array(seq["obj_name"]),
        "action": np.array(seq["action"] or ""),
        "mask_frames": core4d.MASK_STRIDE * np.arange((T + 2) // 3),
        "contact_dist": contact,
    }
    m_min = len(out["mask_frames"])
    for c in range(1, 5):
        K, w2c = cams[c]
        pre = f"c{c}_"
        a = align[seq_id][str(c)]
        mp = mapping[(seq_id, c)]
        out[pre + "dropped"] = np.array(mp is None)
        col, off = mp if mp is not None else (c - 1, 0)
        out[pre + "align_col"], out[pre + "align_offset"] = np.array(col), np.array(off)
        out[pre + "video_frame"] = (
            map_frames(table, col, off, a["n_video_frames"]) if mp is not None else np.full(T, -1)
        )
        out[pre + "joints_cam"] = core4d.to_camera(joints, w2c)
        out[pre + "joints_uv"] = core4d.project(joints, K, w2c)[0]
        out[pre + "obj_centre"] = core4d.to_camera(centre_w, w2c)
        out[pre + "obj_rot"] = np.einsum("ij,tjk->tik", w2c[:3, :3], R_obj)
        masks = core4d.load_masks(root, seq_id, c)
        M = len(out["mask_frames"])
        if len(masks) < M:
            log(f"WARNING {seq_id} c{c}: {len(masks)} masks for {M} mask frames; truncating")
            M = len(masks)
        masks = masks[:M]
        m_min = min(m_min, M)
        area = np.zeros((M, 3))
        box = np.full((M, 4), np.nan)
        for k, m in enumerate(masks):
            area[k] = np.bincount(m.ravel(), minlength=4)[1:4]
            b = core4d.mask_box_norm(m, 3, min_pixels=100)
            if b is not None:
                box[k] = b
        out[pre + "mask_area"], out[pre + "obj_box"] = area, box
    out["mask_frames"] = out["mask_frames"][:m_min]
    for c in range(1, 5):
        out[f"c{c}_mask_area"] = out[f"c{c}_mask_area"][:m_min]
        out[f"c{c}_obj_box"] = out[f"c{c}_obj_box"][:m_min]
    np.savez_compressed(out_dir / f"{seq_name(seq_id)}.npz", **out)
    log(f"{seq_id}: GT cache written in {time.time() - t0:.0f}s (T={T}, M={M}, {seq['obj_name']})")


def stage_gt(root, seqs, out_dir, model_dir):
    seqs, skipped = split_by_masks(root, seqs)
    align = json.loads((out_dir / "alignment.json").read_text())
    summary, mapping = decide_mapping(align, seqs)
    log(
        f"alignment rule: {summary['n_hyp_ok']}/{summary['n_pairs']} pairs "
        f"(need {summary['required']}) -> holds={summary['hypothesis_holds']}"
    )
    hand_ids = smplx_hand_ids(model_dir)
    for seq_id in seqs:
        if not (out_dir / f"{seq_name(seq_id)}.npz").exists():
            build_gt_one(root, seq_id, align, mapping, hand_ids, out_dir)
    metrics_path = out_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    metrics["alignment"] = {
        **summary,
        "sequences": seqs,
        "skipped_no_masks": skipped,
        "caveat": "Several pairs' best offsets sit at the +-40 scan edge, so passes rely partly "
        "on the 0.02 IoU tolerance.",
        "per_pair": {s: align[s] for s in seqs},
    }
    metrics_path.write_text(json.dumps(metrics, indent=1))


def view_candidates(npz, seq_id):
    cands = []
    for c in range(1, 5):
        if bool(npz[f"c{c}_dropped"]):
            continue
        uv = npz[f"c{c}_joints_uv"]  # (T,2,55,2)
        area = npz[f"c{c}_mask_area"]
        mf = npz["mask_frames"]
        for p in (1, 2):
            j = uv[mf, p - 1, :22]
            inside = (
                (j[..., 0] >= 0) & (j[..., 0] < IMG_W) & (j[..., 1] >= 0) & (j[..., 1] < IMG_H)
            ).mean(1)
            cam_z = npz[f"c{c}_joints_cam"][mf, p - 1, :22, 2]
            good = (inside * 22 >= 0.9 * 22) & (cam_z > 0).all(1)
            mean_area = np.mean((area[:, p - 1] + area[:, 2]) / (IMG_W * IMG_H))
            cands.append(
                {
                    "id": f"{seq_name(seq_id)}_c{c}_p{p}",
                    "sequence": seq_id,
                    "camera": c,
                    "person": p,
                    "score": float(mean_area * good.mean()),
                    "mean_mask_area_frac": float(mean_area),
                    "frac_joints_inside": float(good.mean()),
                    "n_mask_frames": int(len(mf)),
                    "n_mask_frames_inside": int(good.sum()),
                    "n_motion_frames": int(len(npz[f"c{c}_video_frame"])),
                    "n_video_frames_mapped": int((npz[f"c{c}_video_frame"] >= 0).sum()),
                }
            )
    return cands


def pick_views(cands):
    cands = sorted(cands, key=lambda v: -v["score"])
    if not cands:
        return []
    picked = cands[:1]
    rest = [v for v in cands[1:] if v["camera"] != picked[0]["camera"]] or cands[1:]
    return picked + rest[:1]


def draw_overlay(root, view, npz, out_path):
    c, p = view["camera"], view["person"]
    mf = npz["mask_frames"]
    vf = npz[f"c{c}_video_frame"]
    uv = npz[f"c{c}_joints_uv"][:, p - 1, :22]
    ok = [
        k for k in range(len(mf)) if vf[mf[k]] >= 0 and np.isfinite(npz[f"c{c}_obj_box"][k]).all()
    ]
    ok = ok or [k for k in range(len(mf)) if vf[mf[k]] >= 0]
    picks = [ok[int(q * (len(ok) - 1))] for q in (0.15, 0.5, 0.85)]
    seq_id = view["sequence"]
    date, seq = seq_id.split("/")
    frames = read_frames(root / date / seq / f"camera{c}" / "color.mp4", [vf[mf[k]] for k in picks])
    masks = core4d.load_masks(root, seq_id, c)
    panels = []
    for k in picks:
        img = cv2.resize(frames[vf[mf[k]]], (640, 360), interpolation=cv2.INTER_AREA)
        m = cv2.resize(masks[k], (640, 360), interpolation=cv2.INTER_NEAREST)
        colour = np.zeros_like(img)
        colour[m == p] = (0, 0, 255)
        colour[m == 3 - p] = (255, 120, 0)
        colour[m == 3] = (0, 220, 0)
        img = np.where(m[..., None] > 0, cv2.addWeighted(img, 0.55, colour, 0.45, 0), img)
        for x, y in uv[mf[k]] / 3.0:
            if 0 <= x < 640 and 0 <= y < 360:
                cv2.circle(img, (int(x), int(y)), 3, (0, 255, 255), -1)
        b = npz[f"c{c}_obj_box"][k]
        if np.isfinite(b).all():
            cv2.rectangle(
                img,
                (int(b[0] * 640), int(b[1] * 360)),
                (int(b[2] * 640), int(b[3] * 360)),
                (0, 255, 0),
                2,
            )
        cv2.putText(
            img,
            f"{view['id']} mask {k}",
            (6, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
        )
        panels.append(img)
    cv2.imwrite(str(out_path), np.concatenate(panels, axis=1), [cv2.IMWRITE_JPEG_QUALITY, 85])


def stage_views(root, seqs, out_dir):
    views = []
    for seq_id in seqs:
        npz_path = out_dir / f"{seq_name(seq_id)}.npz"
        if not npz_path.exists():
            log(f"WARNING no GT cache for {seq_id}; no views")
            continue
        picked = pick_views(view_candidates(np.load(npz_path), seq_id))
        if not picked:
            log(f"WARNING no candidate views for {seq_id} (all cameras dropped)")
        views += picked
    (out_dir / "views.json").write_text(json.dumps(views, indent=1))
    log(f"{len(views)} views for {len(seqs)} sequences")
    for v in views:
        npz = np.load(out_dir / f"{seq_name(v['sequence'])}.npz")
        draw_overlay(root, v, npz, out_dir / f"{v['id']}.jpg")
    metrics_path = out_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    metrics["views"] = {
        "n_views": len(views),
        "n_sequences": len(seqs),
        "scores": {v["id"]: v["score"] for v in views},
    }
    metrics_path.write_text(json.dumps(metrics, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/core4d")
    ap.add_argument("--stage", default="all", choices=["align", "gt", "views", "all"])
    ap.add_argument("--sequences", nargs="*", help='e.g. "20231108/108"; default: sequences.json')
    ap.add_argument("--model-dir", default="models/smplx")
    args = ap.parse_args()
    root = Path(args.root)
    out_dir = root / "experiments" / "gt"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.sequences:
        seqs = args.sequences
    else:
        seqs = json.loads((root / "sequences.json").read_text())
    t0 = time.time()
    if args.stage in ("align", "all"):
        stage_align(root, seqs, out_dir)
    if args.stage in ("gt", "all"):
        stage_gt(root, seqs, out_dir, args.model_dir)
    if args.stage in ("views", "all"):
        stage_views(root, seqs, out_dir)
    log(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    sys.exit(main())
