"""Task 6: four ways to decide per frame and hand whether the hand touches an object.

Run from the repo root with the main venv:
``PYTHONPATH=src .venv/bin/python scripts/adl_objects/contact_methods.py [--clips 1 10] [--no-media]``.

Methods (per anatomical hand, per frame; hands are matched by nearest pose wrist for every method):
- C1: Hands23 object contact only (C1-any adds body contact as a secondary row). Raw = the
  per-frame kind from ``contact.build_track``; hysteresis = the OBJECT windows in the cache.
- C2: share of the Hands23 hand box covered by the O4 mask of that hand's track (the O2 box where
  the frame has no mask), above 0.2.
- C3 (primary): minimum image-plane (world x, y) distance between the SMPL-X hand vertices and the
  object's mask points, below 3 cm. The depth alignment failed (Task 5), so z is not used.
- C3-3D (secondary): the same with the full 3D distance to the stored R2 cloud.
- C4: strict majority of C1 (object), C2 and C3, then the window hysteresis of ``contact.py``.
  C4-alt votes C1 (object), C2 and C3-3D, because C2 and C3 share the O4 masks.
- Kappa is computed on raw per-frame flags (primary, ``kappa``) and on post-hysteresis flags
  (``kappa_hysteresis``); a constant series gives null. ``c3_sensitivity`` has the C3 threshold
  sweep (0, 1, 3, 5 cm) and an overlap-only baseline.

Writes ``data/etri_activity3d/experiments/contact/``: ``metrics.json``, ``<n>_timeline.png`` and
``<n>_disputed.mp4`` (the 6 s with the most C1/C2/C3 disagreement).
"""

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from kinetic_augment.augmentations import contact as ct
from kinetic_augment.augmentations import object3d as o3
from kinetic_augment.augmentations import objects as ob
from kinetic_augment.body_model.assembly import pose_mesh
from kinetic_augment.body_model.face_pipeline import load_face_models

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/etri_activity3d"
OUT = DATA / "experiments/contact"
VIDEOS = DATA / "raw/sample/videos"
W, H = 480, 270
CLIPS = (1, 10, 24, 29)
HANDS = ct.HANDS  # ("left", "right"); index = anatomical side
METHODS = ("C1", "C1-any", "C2", "C3", "C3-3D", "C4", "C4-alt")
OBJECT_METHODS = ("C2", "C3", "C3-3D", "C4", "C4-alt")
THRESH_CM = (1, 3, 5)  # C3 threshold sensitivity; the 0 cm case is the overlap baseline
REDUNDANT_SPREAD = 0.05  # positive-rate spread over 1 to 5 cm below this: threshold barely matters
MIN_TRACK = 5  # ruling R7: O4 tracks shorter than this are dropped
COVER_THRESH = 0.2
DIST_THRESH_M = 0.03
MAX_POINTS = 500
DISPUTE_S = 6.0
MIRROR_CLIPS = (10,)
HAND_JOINTS = {0: [20] + list(range(25, 40)), 1: [21] + list(range(40, 55))}
POSE_WRISTS = (15, 16)
LABEL_ORDER = ("left", "right")  # Hands23 label side order in the tracks npz
STRONG_KAPPA = 0.6
WEAK_KAPPA = 0.2
CAVEATS = {
    "mirror": "clip 10 object tracks are mirror reflections: object-based contact is not meaningful",
    "c3": "image-plane distance only (world x, y); the depth alignment failed in Task 5",
    "c3_3d": "uses the R2 z, which is untrusted (depth alignment failed); secondary method",
    "c1": "Hands23 contact also counts hand-to-body contact, which object methods cannot see",
    "c4": "vote of C1 (object), C2 and C3: C2 and C3 share the O4 masks and are correlated, so this"
    " is not an independent fusion; C4-alt (C1, C2, C3-3D) is the alternative",
    "corr": "C2 and C3 are correlated: both are computed from the same O4 masks",
}


# ---------------------------------------------------------------- loading and matching
def load_hands23(clip, fit, T):
    """Per anatomical side and frame: Hands23 box (normalised) and its label side index.

    Matching reuses ``contact.match_sides``, as ``contact.build_track`` does, so every method agrees
    on which hand is which. Returns box (T, 2, 4) NaN where absent, label (T, 2) int (-1 none),
    match (T, 2 labels) anatomical side of each label's first detection (-1 none) and the frame size.
    """
    j = json.loads((DATA / f"hands23/{clip}_RGB_hands23.json").read_text())
    size = (float(j["width"]), float(j["height"]))
    wr = np.asarray(fit["pose_image"][:, list(POSE_WRISTS), :2], float) * size
    ok = np.asarray(fit["pose_observed"][:, list(POSE_WRISTS)], bool) & np.isfinite(wr).all(2)
    box = np.full((T, 2, 4), np.nan)
    label = np.full((T, 2), -1, int)
    match = np.full((T, 2), -1, int)
    for t, fr in enumerate(j["frames"][:T]):
        if not fr or not fr.get("hands"):
            continue
        hands = fr["hands"]
        for h, sd in zip(hands, ct.match_sides(hands, wr[t], ok[t], size)):
            lab = LABEL_ORDER.index(h["side"]) if h.get("side") in LABEL_ORDER else -1
            if sd is None or not np.isnan(box[t, sd]).all():
                continue
            box[t, sd] = h["box"]
            label[t, sd] = lab
            if lab >= 0 and match[t, lab] < 0:
                match[t, lab] = sd
    return box, label, match, size


def hand_vertex_ids(skeleton):
    dom = skeleton.model.lbs_weights.argmax(1).cpu().numpy()
    return {s: np.flatnonzero(np.isin(dom, HAND_JOINTS[s])) for s in (0, 1)}


# ---------------------------------------------------------------- the methods
def make_windows(flags, wrist_world, nose_world, fps):
    """Windows from (T, 2) bool flags with the contact.py hysteresis (any contact kind OBJECT)."""
    T = len(flags)
    kind = np.where(flags, ct.OBJECT, ct.NONE).astype(int)
    nan4 = np.full((T, 2, 4), np.nan)
    track = ct.ContactTrack(
        raw=(None,) * T,
        found=np.ones((T, 2), bool),
        kind=kind,
        label=((None, None),) * T,
        score=np.ones((T, 2)),
        box=nan4,
        obj_box=nan4,
        obj_score=np.full((T, 2), np.nan),
        wrist_gap=np.full((T, 2), np.nan),
    )
    return ct.contact_windows(track, wrist_world, nose_world, fps)


def anatomical_labels(match, wrist_side, label_has, t):
    """Labels (0 left, 1 right) whose track belongs to each anatomical side on frame t."""
    out = {0: [], 1: []}
    for lab in (0, 1):
        if not label_has[lab][t]:
            continue
        s = match[t, lab] if match[t, lab] >= 0 else wrist_side[lab][t]
        if s in (0, 1):
            out[int(s)].append(lab)
    return out


def hand_vertices(fit, skeleton, vids):
    """{side: (T, n_verts, 3)} SMPL-X hand vertices of the fit, per frame."""
    T = len(fit["rotations"])
    hand_v = {s: np.full((T, len(vids[s]), 3), np.nan, np.float32) for s in (0, 1)}
    for t in range(T):
        mesh = pose_mesh(skeleton, fit["rotations"][t], fit["betas"], fit["transl"][t])
        v = np.asarray(mesh.vertices, np.float32)
        for s in (0, 1):
            hand_v[s][t] = v[vids[s]]
    return hand_v


def run_clip(clip, skeleton, vids):
    fit = np.load(DATA / f"cache/{clip}_full.npz")
    tr = np.load(DATA / f"experiments/objects/{clip}_tracks.npz")
    o3d = np.load(DATA / f"experiments/objects3d/{clip}_objects3d.npz")
    T = len(fit["rotations"])
    box, lab_of, match, (fw, fh) = load_hands23(clip, fit, T)
    h23 = json.loads((DATA / f"hands23/{clip}_RGB_hands23.json").read_text())
    hand_v = hand_vertices(fit, skeleton, vids)
    return compute_methods(fit, tr, o3d, h23, hand_v, box, lab_of, match, (fw, fh))


def compute_methods(fit, tr, o3d, h23, hand_v, box, lab_of, match, frame_wh):
    """The per-frame C1 to C4-alt flags from already loaded inputs (shared with scripts/core4d).

    ``tr`` needs ``<side>_o4_{has_mask,track_id,mask_packed}`` and ``<side>_o2f``; ``o3d`` needs
    ``<side>_o4_{wrist_side,valid,cloud}``; ``h23`` is the Hands23 JSON; ``hand_v`` is from
    ``hand_vertices``.
    """
    T = len(fit["rotations"])
    fps = float(fit["fps"])
    fw, fh = frame_wh
    cam_s, cam_fs, cam_off = fit["camera_scale"], fit["camera_frame_scale"], fit["camera_offset"]
    # O4 masks and O2 boxes per Hands23 label, short tracks dropped (R7)
    masks, mask_ok, o2_ok, o2 = {}, {}, {}, {}
    wrist_side = {}
    for lab, name in enumerate(LABEL_ORDER):
        has = tr[f"{name}_o4_has_mask"].astype(bool)
        tid = tr[f"{name}_o4_track_id"]
        mask_ok[lab] = ob.valid_track_frames(has, tid, MIN_TRACK)
        masks[lab] = ob.unpack_masks(tr[f"{name}_o4_mask_packed"], (H, W))
        b2 = np.asarray(tr[f"{name}_o2f"], float)
        o2[lab] = b2
        o2_ok[lab] = ob.valid_track_frames(np.isfinite(b2).all(1), np.zeros(T, int), MIN_TRACK)
        wrist_side[lab] = o3d[f"{name}_o4_wrist_side"].astype(int)
    # per frame: which label tracks have a usable mask, and the mesh hand vertices
    has_mask = {lab: mask_ok[lab] & masks[lab].any(axis=(1, 2)) for lab in (0, 1)}

    raw = {m: np.zeros((T, 2), bool) for m in METHODS}
    overlap = np.zeros((T, 2), bool)  # baseline: a hand vertex projects onto a mask pixel
    cover = np.full((T, 2), np.nan)
    c2_src = np.full((T, 2), "", dtype="U4")  # o4, o2, none
    dist2d = np.full((T, 2), np.nan)
    dist3d = np.full((T, 2), np.nan)
    c3_label = np.full((T, 2), -1, int)
    for t in range(T):
        # C2: hand box coverage by the track of that box's own Hands23 label
        for s in (0, 1):
            if np.isnan(box[t, s]).any():
                continue
            lab = lab_of[t, s]
            if lab < 0:
                c2_src[t, s] = "none"
                continue
            if has_mask[lab][t]:
                cover[t, s] = ob.mask_coverage(masks[lab][t], box[t, s])
                c2_src[t, s] = "o4"
            elif o2_ok[lab][t]:
                hb = box[t, s] * [fw, fh, fw, fh]
                cover[t, s] = ob.box_coverage(o2[lab][t], hb)
                c2_src[t, s] = "o2"
            else:
                c2_src[t, s] = "none"
        # C3: distance from hand vertices to the track(s) assigned to that anatomical side
        assign = anatomical_labels(match, wrist_side, has_mask, t)
        for s in (0, 1):
            hv = hand_v[s][t]
            if not np.isfinite(hv).all() or not assign[s]:
                continue
            d2, d3 = [], []
            for lab in assign[s]:
                px = o3.project(hv, cam_s, cam_fs[t], cam_off[t]) * np.array([W, H])
                ix, iy = np.floor(px[:, 0]).astype(int), np.floor(px[:, 1]).astype(int)
                inb = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
                overlap[t, s] |= bool(masks[lab][t][iy[inb], ix[inb]].any())
                rr, cc = np.nonzero(masks[lab][t])
                step = max(1, len(rr) // MAX_POINTS)
                uv = (np.stack([cc, rr], 1)[::step] + 0.5) / np.array([W, H])
                pts = o3.backproject(uv, np.zeros(len(uv)), cam_s, cam_fs[t], cam_off[t])
                dxy = np.linalg.norm(hv[:, None, :2] - pts[None, :, :2], axis=2)
                d2.append(dxy.min())
                c3_label[t, s] = lab
                if o3d[f"{LABEL_ORDER[lab]}_o4_valid"][t]:
                    cl = o3d[f"{LABEL_ORDER[lab]}_o4_cloud"][t]
                    cl = cl[np.isfinite(cl).all(1)]
                    if len(cl):
                        d3.append(np.linalg.norm(hv[:, None] - cl[None], axis=2).min())
            dist2d[t, s] = min(d2)
            if d3:
                dist3d[t, s] = min(d3)
    raw["C2"] = np.nan_to_num(cover, nan=0.0) > COVER_THRESH
    raw["C3"] = np.nan_to_num(dist2d, nan=np.inf) < DIST_THRESH_M
    raw["C3-3D"] = np.nan_to_num(dist3d, nan=np.inf) < DIST_THRESH_M
    wins1 = tuple(
        ct.ContactWindow.from_json(d) for d in json.loads(str(fit["contact_windows_json"]))
    )
    wins1_obj = tuple(w for w in wins1 if w.kind == "object")
    wrist_world = np.asarray(fit["pose_world"][:, list(POSE_WRISTS)], float)
    nose = np.asarray(fit["pose_world"][:, 0], float)
    # raw per-frame C1: the Hands23 contact kind per frame (what the windows are built from)
    track = ct.build_track(
        h23,
        fit["pose_image"],
        fit["pose_observed"].astype(float),
        int(h23["width"]),
        int(h23["height"]),
        T,
    )
    raw["C1"] = track.kind == ct.OBJECT
    raw["C1-any"] = (track.kind == ct.OBJECT) | (track.kind == ct.BODY)
    rebuilt = ct.contact_windows(track, wrist_world, nose, fps)
    # the rebuild has only pose_observed (not MediaPipe visibility), so it can differ from the
    # cache windows: report the per-frame agreement of the rebuilt windows with the cached ones
    rebuild_agree = float(
        np.mean(
            [ob.windows_to_flags(rebuilt, h, T) == ob.windows_to_flags(wins1, h, T) for h in HANDS]
        )
    )
    raw["C4"] = np.stack(
        [ob.majority_vote(raw["C1"][:, s], raw["C2"][:, s], raw["C3"][:, s]) for s in (0, 1)], 1
    )
    raw["C4-alt"] = np.stack(
        [ob.majority_vote(raw["C1"][:, s], raw["C2"][:, s], raw["C3-3D"][:, s]) for s in (0, 1)],
        1,
    )
    # post-hysteresis versions: every method as the flags of its windows
    wins = {"C1": wins1_obj, "C1-any": wins1}
    for m in ("C2", "C3", "C3-3D"):
        wins[m] = make_windows(raw[m], wrist_world, nose, fps)
    c1h = np.stack([ob.windows_to_flags(wins1_obj, h, T) for h in HANDS], 1)
    for m, third in (("C4", "C3"), ("C4-alt", "C3-3D")):
        vote = np.stack(
            [ob.majority_vote(c1h[:, s], raw["C2"][:, s], raw[third][:, s]) for s in (0, 1)], 1
        )
        wins[m] = make_windows(vote, wrist_world, nose, fps)
    hyst = {m: np.stack([ob.windows_to_flags(wins[m], h, T) for h in HANDS], 1) for m in METHODS}
    return {
        "T": T,
        "fps": fps,
        "flags": raw,
        "hflags": hyst,
        "wins": wins,
        "overlap": overlap,
        "rebuild_agree": rebuild_agree,
        "box": box,
        "cover": cover,
        "c2_src": c2_src,
        "dist2d": dist2d,
        "dist3d": dist3d,
        "masks": masks,
        "has_mask": has_mask,
        "lab_of": lab_of,
        "c3_label": c3_label,
        "frame_wh": (fw, fh),
        "assign_match": match,
    }


# ---------------------------------------------------------------- metrics
def frac(x):
    return float(np.mean(x)) if len(x) else None


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def clip_metrics(clip, res):
    T, fps, flags = res["T"], res["fps"], res["flags"]
    out = {"frames": T, "fps": fps, "hands": {}}
    labels = ct.load_labels(DATA / "contact_labels" / ct.labels_filename(clip))
    out["labels_present"] = labels is not None
    for s, hand in enumerate(HANDS):
        f = {m: flags[m][:, s] for m in METHODS}
        hf = {m: res["hflags"][m][:, s] for m in METHODS}
        kappa = {a: {b: ob.cohens_kappa(f[a], f[b]) for b in METHODS} for a in METHODS}
        kappa_h = {a: {b: ob.cohens_kappa(hf[a], hf[b]) for b in METHODS} for a in METHODS}
        d2 = np.nan_to_num(res["dist2d"][:, s], nan=np.inf)
        pos = {}
        for cm_ in THRESH_CM:
            ft = d2 < cm_ / 100.0
            pos[str(cm_)] = {
                "positive_rate": float(ft.mean()),
                "kappa_vs_c2": ob.cohens_kappa(ft, f["C2"]),
            }
        ov = res["overlap"][:, s]
        spread = pos["5"]["positive_rate"] - pos["1"]["positive_rate"]
        k32 = kappa["C3"]["C2"]
        sens = {
            "thresholds_cm": pos,
            "overlap_baseline": {
                "positive_rate": float(ov.mean()),
                "kappa_vs_c2": ob.cohens_kappa(ov, f["C2"]),
                "kappa_vs_c3": ob.cohens_kappa(ov, f["C3"]),
            },
            "positive_rate_spread_1_to_5cm": float(spread),
            "kappa_c3_c2": k32,
            "largely_redundant_with_c2": bool(
                np.isfinite(k32) and k32 >= STRONG_KAPPA and spread < REDUNDANT_SPREAD
            ),
        }
        wstats = {}
        for m in METHODS:
            ws = [w for w in res["wins"][m] if w.hand == hand]
            lens = [w.end - w.start + 1 for w in ws]
            wstats[m] = {
                "windows": len(ws),
                "mean_length_frames": float(np.mean(lens)) if lens else None,
                "mean_length_s": float(np.mean(lens)) / fps if lens else None,
                "total_frames": int(f[m].sum()),
                "positive_fraction": float(f[m].mean()),
                "positive_fraction_hysteresis": float(hf[m].mean()),
            }
        src = res["c2_src"][:, s]
        detected = int(np.sum(src != ""))
        entry = {
            "kappa": kappa,
            "kappa_hysteresis": kappa_h,
            "c3_sensitivity": sens,
            "windows": wstats,
            "disagreement_fraction": {
                "C1_C2_C3": ob.disagreement_fraction(f["C1"], f["C2"], f["C3"]),
                "C1any_C2_C3": ob.disagreement_fraction(f["C1-any"], f["C2"], f["C3"]),
                "C1_C2": ob.disagreement_fraction(f["C1"], f["C2"]),
                "C1_C3": ob.disagreement_fraction(f["C1"], f["C3"]),
                "C2_C3": ob.disagreement_fraction(f["C2"], f["C3"]),
                "C3_C3-3D": ob.disagreement_fraction(f["C3"], f["C3-3D"]),
                "all_methods": ob.disagreement_fraction(*[f[m] for m in METHODS]),
            },
            "c2_sources": {
                "hand_box_frames": detected,
                "o4_mask": int(np.sum(src == "o4")),
                "o2_box_fallback": int(np.sum(src == "o2")),
                "no_object": int(np.sum(src == "none")),
                "o2_fallback_fraction": (
                    (float(np.sum(src == "o2")) / detected) if detected else None
                ),
            },
            "c3_frames_with_points": int(np.isfinite(res["dist2d"][:, s]).sum()),
            "c3_3d_frames_with_cloud": int(np.isfinite(res["dist3d"][:, s]).sum()),
            "c1_body_window_fraction": frac(
                [w.kind != "object" for w in res["wins"]["C1-any"] if w.hand == hand]
            ),
            "median_min_dist_2d_mm": (
                float(np.nanmedian(res["dist2d"][:, s]) * 1000)
                if np.isfinite(res["dist2d"][:, s]).any()
                else None
            ),
        }
        if labels is not None:
            truth = ob.windows_to_flags(labels, hand, T)
            entry["labels"] = {
                m: dict(zip(("precision", "recall", "f1"), ob.precision_recall_f1(f[m], truth)))
                for m in METHODS
            }
            cmp_ = {
                m: ct.compare_windows(
                    [w for w in res["wins"][m] if w.hand == hand],
                    [w for w in labels if w.hand == hand],
                    fps,
                )
                for m in ("C1", "C1-any", "C4")
            }
            entry["label_window_comparison"] = {
                m: {"matched": c.matched, "missed": c.missed, "false_contacts": c.false_contacts}
                for m, c in cmp_.items()
            }
        else:
            entry["labels"] = "needs owner review"
        out["hands"][hand] = entry
    out["verdicts"] = verdicts(clip, out)
    return out


def reading(k):
    if k is None or not np.isfinite(k):
        return "kappa undefined (a constant signal)"
    if k >= STRONG_KAPPA:
        return "agrees with C1-object (kappa %.2f)" % k
    if k >= WEAK_KAPPA:
        return "weak agreement with C1-object (kappa %.2f)" % k
    return "no real agreement with C1-object (kappa %.2f)" % k


def verdicts(clip, cm):
    """Per method, per hand: no label file means 'needs owner review' with the evidence."""
    out = {}
    for m in METHODS:
        per = {}
        for hand in HANDS:
            h = cm["hands"][hand]
            w = h["windows"][m]
            reason = "%d windows, %.0f%% of frames positive" % (
                w["windows"],
                100 * w["positive_fraction"],
            )
            if m not in ("C1", "C1-any"):
                reason += "; " + reading(h["kappa"][m]["C1"])
            if m in OBJECT_METHODS:
                reason += "; C2 and C3 are correlated (same O4 masks)"
            lab = h["labels"]
            if isinstance(lab, dict):
                label = "scored against labels"
                reason += "; F1 %.2f" % (
                    lab[m]["f1"] if np.isfinite(lab[m]["f1"]) else float("nan")
                )
            else:
                label = "needs owner review"
            caveats = []
            if m == "C1":
                caveats.append(CAVEATS["c1"])
            if m == "C3":
                caveats.append(CAVEATS["c3"])
                sens = h["c3_sensitivity"]
                if sens["largely_redundant_with_c2"]:
                    label += "; largely redundant with C2"
                    reason += (
                        "; largely redundant with C2 (kappa %.2f, positive rate moves %.0f points"
                        " from 1 to 5 cm)"
                        % (sens["kappa_c3_c2"], 100 * sens["positive_rate_spread_1_to_5cm"])
                    )
            if m == "C3-3D":
                caveats.append(CAVEATS["c3_3d"])
            if m in ("C4", "C4-alt"):
                caveats.append(CAVEATS["c4"])
            if m in OBJECT_METHODS:
                caveats.append(CAVEATS["corr"])
            if clip in MIRROR_CLIPS and m in OBJECT_METHODS:
                caveats.append(CAVEATS["mirror"])
            per[hand] = {"label": label, "reason": reason, "caveats": caveats}
        out[m] = per
    return out


# ---------------------------------------------------------------- media
def runs_of(flag):
    out, start = [], None
    for t, v in enumerate(flag):
        if v and start is None:
            start = t
        if not v and start is not None:
            out.append((start, t - start))
            start = None
    if start is not None:
        out.append((start, len(flag) - start))
    return out


def disputed_window(res):
    T, fps = res["T"], res["fps"]
    f = res["flags"]
    dis = sum(
        (f["C1"][:, s] | f["C2"][:, s] | f["C3"][:, s])
        & ~(f["C1"][:, s] & f["C2"][:, s] & f["C3"][:, s])
        for s in (0, 1)
    ).astype(int)
    n = min(T, int(round(DISPUTE_S * fps)))
    cs = np.concatenate([[0], np.cumsum(dis)])
    scores = cs[n:] - cs[:-n] if T >= n else np.array([cs[-1]])
    start = int(np.argmax(scores))
    return start, start + n, int(scores[start])


def timeline_png(clip, res, path, window):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    T, fps, f = res["T"], res["fps"], res["flags"]
    colors = {
        "C1": "#1b6ca8",
        "C1-any": "#7fb2d9",
        "C2": "#d9822b",
        "C3": "#2a9d6f",
        "C3-3D": "#8e6bbf",
        "C4": "#c0392b",
        "C4-alt": "#e58c82",
    }
    fig, axes = plt.subplots(2, 1, figsize=(15, 12), dpi=100, sharex=True)
    for s, ax in enumerate(axes):
        for r, m in enumerate(METHODS):
            y = len(METHODS) - 1 - r
            ax.broken_barh(
                [(a / fps, n / fps) for a, n in runs_of(f[m][:, s])],
                (y + 0.1, 0.8),
                color=colors[m],
            )
            ax.axhline(y, color="#dddddd", lw=0.6, zorder=0)
        ax.axvspan(window[0] / fps, window[1] / fps, color="#999999", alpha=0.18, zorder=0)
        ax.set_yticks([len(METHODS) - 1 - r + 0.5 for r in range(len(METHODS))])
        ax.set_yticklabels(METHODS, fontsize=20)
        ax.set_ylim(0, len(METHODS))
        ax.set_xlim(0, T / fps)
        ax.set_title("%s hand" % HANDS[s].capitalize(), fontsize=22, loc="left")
        ax.tick_params(axis="x", labelsize=18)
    axes[1].set_xlabel("time (s)", fontsize=20)
    title = "Clip %d contact, per-frame flags (grey: disputed 6 s)" % clip
    if clip in MIRROR_CLIPS:
        title += "\nmirror-reflection tracks: C2, C3, C3-3D, C4 not meaningful"
    fig.suptitle(title, fontsize=22)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def disputed_mp4(clip, res, path, window):
    a, b, _ = window
    fps, fw, fh = res["fps"], *res["frame_wh"]
    cap = cv2.VideoCapture(str(VIDEOS / f"{clip}_RGB.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, a)
    ow, oh = 1280, int(round(1280 * fh / fw / 2) * 2)
    sc = ow / fw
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
            str(path),
        ],
        stdin=subprocess.PIPE,
    )
    col = {0: (255, 160, 40), 1: (60, 160, 255)}  # BGR: left blue-ish, right orange-ish
    f = res["flags"]
    for t in range(a, b):
        ok, frame = cap.read()
        if not ok:
            break
        img = cv2.resize(frame, (ow, oh))
        for s in (0, 1):
            labs = [res["c3_label"][t, s]] if res["c3_label"][t, s] >= 0 else []
            if res["lab_of"][t, s] >= 0:
                labs.append(res["lab_of"][t, s])
            for lab in set(labs):
                if res["has_mask"][lab][t]:
                    m = cv2.resize(res["masks"][lab][t].astype(np.uint8), (ow, oh)) > 0
                    img[m] = (0.55 * img[m] + 0.45 * np.array([0, 255, 0])).astype(np.uint8)
            if not np.isnan(res["box"][t, s]).any():
                x0, y0, x1, y1 = (res["box"][t, s] * [fw, fh, fw, fh] * sc).astype(int)
                cv2.rectangle(img, (x0, y0), (x1, y1), col[s], 3)
                cv2.putText(
                    img,
                    HANDS[s][0].upper(),
                    (x0, max(y0 - 6, 24)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    col[s],
                    2,
                    cv2.LINE_AA,
                )
        for s in (0, 1):
            yn = lambda v: "yes" if v else "no"
            line = "%s  " % HANDS[s][0].upper() + "  ".join(
                "%s %s" % (m, yn(f[m][t, s])) for m in METHODS
            )
            y = 36 + 40 * s
            (tw, th), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
            cv2.rectangle(img, (8, y - th - 8), (16 + tw, y + 10), (0, 0, 0), -1)
            cv2.putText(img, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, col[s], 2, cv2.LINE_AA)
        cv2.putText(
            img,
            "clip %d  frame %d  %.1f s%s"
            % (clip, t, t / fps, "  (mirror clip)" if clip in MIRROR_CLIPS else ""),
            (12, oh - 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        ff.stdin.write(img.tobytes())
    ff.stdin.close()
    ff.wait()
    cap.release()


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", type=int, nargs="*", default=list(CLIPS))
    ap.add_argument("--no-media", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    skeleton = load_face_models(str(ROOT / "models")).skeleton
    vids = hand_vertex_ids(skeleton)
    path = OUT / "metrics.json"
    metrics = json.loads(path.read_text()) if path.exists() else {}
    metrics.update(
        {
            "methods_compared": list(METHODS),
            "definitions": {
                "C1": "Hands23 object contact: raw per-frame kind OBJECT (raw), OBJECT windows of the cache"
                " (hysteresis); the like-for-like reference for the object methods",
                "C1-any": "as C1 but object or body contact (secondary row)",
                "C2": "hand box covered > %.2f by the O4 mask (O2 box where no mask)"
                % COVER_THRESH,
                "C3": "min image-plane (world xy) hand-vertex to mask-point distance < %.0f cm"
                % (DIST_THRESH_M * 100),
                "C3-3D": "min full 3D hand-vertex to R2 cloud distance < %.0f cm (secondary)"
                % (DIST_THRESH_M * 100),
                "C4": "majority of C1 (object), C2, C3; raw = the vote, hysteresis = vote then contact.py"
                " windows. C2 and C3 share the O4 masks, so not independent",
                "C4-alt": "as C4 but votes C1 (object), C2, C3-3D",
            },
            "min_track_frames": MIN_TRACK,
            "clips": metrics.get("clips", {}),
        }
    )
    for clip in args.clips:
        print("clip", clip, flush=True)
        res = run_clip(clip, skeleton, vids)
        cm = clip_metrics(clip, res)
        window = disputed_window(res)
        cm["disputed_window"] = {
            "start_frame": window[0],
            "end_frame": window[1],
            "disagreement_frames": window[2],
            "start_s": window[0] / res["fps"],
            "end_s": window[1] / res["fps"],
        }
        cm["c1_rebuild_window_agreement"] = res["rebuild_agree"]
        if clip in MIRROR_CLIPS:
            cm["caveat"] = CAVEATS["mirror"]
        if not args.no_media:
            timeline_png(clip, res, OUT / f"{clip}_timeline.png", window)
            disputed_mp4(clip, res, OUT / f"{clip}_disputed.mp4", window)
            cm["media"] = {
                "timeline": f"{clip}_timeline.png",
                "disputed": f"{clip}_disputed.mp4",
            }
        metrics["clips"][str(clip)] = cm
        path.write_text(json.dumps(clean(metrics), indent=2))
        np.savez_compressed(
            OUT / f"{clip}_flags.npz",
            **{m.replace("-", "_"): res["flags"][m] for m in METHODS},
            **{"hyst_" + m.replace("-", "_"): res["hflags"][m] for m in METHODS},
        )
    metrics["comparison"] = (
        "needs owner review"
        if not all(c.get("labels_present") for c in metrics["clips"].values())
        else "scored against labels"
    )
    path.write_text(json.dumps(clean(metrics), indent=2))


if __name__ == "__main__":
    main()
