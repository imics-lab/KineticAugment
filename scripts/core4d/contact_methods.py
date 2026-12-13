#!/usr/bin/env python3
"""
Contact methods C1 to C4 (ETRI Task 6) scored against CORE4D GT hand-to-object contact.

Run from the repo root (main venv, one heavy process at a time):
    PYTHONPATH=src .venv/bin/python scripts/core4d/contact_methods.py [--views ID ...] [--root data/core4d]
        [--pool-only] [--media-only] [--refit]

Phases (all on by default): per view -> ``experiments/contact/<view>_contact.npz`` (flags, distances,
Hands23 classes); pool -> ``experiments/contact/metrics.json``; media -> ``<view>_timeline.png`` for
every view and ``<view>_disputed.mp4`` (6 s) for the 4 most disputed views.

The method code is the ETRI one: ``scripts/adl_objects/contact_methods.py`` is imported
(``compute_methods``, ``load_hands23``, ``hand_vertices``, ``make_windows``), so C1, C1-any, C2, C3
(3 cm image-plane), C3-3D (3 cm), C4 and C4-alt (and their hysteresis) are identical. Only the
inputs are CORE4D's (Task 2 fit, Task 3 masks, Task 4 wrist side, validity and depth fit).

Mask variants (the controller asked for both, as Task 4): ``o4fb`` is the O4 mask where the O4 track
has one, else the O3 mask; ``o3`` is O3 masks only. C1 and C1-any do not use masks, so they are the
same in both.

GT: the target person's hand (left, right) within ``GT_THR`` (2 cm) of the GT object surface
(``core4d.gt_contact`` on ``contact_dist``, the Task 3 / Task 4 definition). Frames flagged
wrong-person (Task 2) are excluded from every score and from window matching. Windows are built three
ways: ``like_for_like`` (GT flags and each method's raw flags both through ``make_windows``),
``raw_runs`` (runs of the raw flags, both sides) and ``native_hysteresis`` (C1 / C1-any use the
``contact.py`` track windows, which bridge Hands23 unknown gaps and pad the windows, so their timing
is not comparable to GT). Windows more than half on flagged frames are dropped (both sides) before
matching (greedy, temporal IoU >= 0.3, one to one).

Scores are pooled over views and both hands (micro: counts summed, then P, R, F1, kappa). Raw
per-frame flags are the primary; post-hysteresis flags are also reported. Verdict:
``core4d_contact.verdict`` (works F1 >= 0.7 and kappa >= 0.5; fails F1 < 0.4; else owner review).
Sweeps: the C3 image threshold (1, 2, 3, 5, 8 cm and the mask-overlap baseline) and the GT
threshold (1, 2, 3, 5 cm) for every method. Hands23 classes: the raw ``contact`` string of the
detection matched to each of the target's hands, against GT contact.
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
import contact_methods as cm  # noqa: E402
import object_3d as e3  # noqa: E402

from kinetic_augment.augmentations import contact as ct  # noqa: E402
from kinetic_augment.augmentations import core4d, core4d_contact as cc  # noqa: E402
from kinetic_augment.augmentations import object3d as o3  # noqa: E402
from kinetic_augment.augmentations import objects as ob  # noqa: E402
from kinetic_augment.body_model.face_pipeline import load_face_models  # noqa: E402

EXCLUDED = ("20231030_044_c2_p1",)
VARIANTS = ("o4fb", "o3")
SIDES = ("left", "right")
METHODS = cm.METHODS
MASK_METHODS = cm.OBJECT_METHODS  # use masks or the lifted cloud
GT_THR = 0.02
GT_SWEEP_CM = (1, 2, 3, 5)
C3_SWEEP_CM = (1, 2, 3, 5, 8)
CLASSES = (
    "no_detection",
    "no_contact",
    "self_contact",
    "other_person_contact",
    "object_contact",
    "obj_to_obj_contact",
)
MIN_FLAGGED_WINDOW = 0.5
N_DISPUTED = 4
DISPUTE_S = 6.0
TIMELINE_ROWS = [(m, "o4fb") for m in METHODS] + [(m, "o3") for m in MASK_METHODS]


# ---------------------------------------------------------------- per view
def build_variant_inputs(o3mod, tr, z, inv, fit, var, T):
    """(tr_like, o3d_like) for ``compute_methods`` with the variant's masks as the O4 slots."""
    tr_like, o3d_like = {}, {}
    cam = {
        "scale": fit["camera_scale"],
        "fs": fit["camera_frame_scale"],
        "off": fit["camera_offset"],
    }
    for side in SIDES:
        masks, has, tid, _src, _ = o3mod.variant_inputs(tr, side, var, T)
        tr_like[f"{side}_o4_has_mask"] = has
        tr_like[f"{side}_o4_track_id"] = tid
        tr_like[f"{side}_o4_mask_packed"] = ob.pack_masks(masks)
        tr_like[f"{side}_o2f"] = tr[f"{side}_o2f"]
        pre = f"{var}_{side}_"
        valid = z[pre + "valid"].astype(bool)
        o3d_like[f"{side}_o4_wrist_side"] = z[pre + "wrist"].astype(int)
        o3d_like[f"{side}_o4_valid"] = valid
        cloud = np.full((T, e3.MAX_CLOUD, 3), np.nan, np.float32)
        for t in np.flatnonzero(valid):
            if not z["al_a_ok"][t]:
                continue
            pts = e3.cloud_for_frame(
                masks[t],
                inv[t].astype(np.float32),
                z["al_a_coef_a"][t],
                z["al_a_coef_b"][t],
                cam,
                t,
            )
            if pts is not None:
                cloud[t] = o3.subsample_cloud(pts, e3.MAX_CLOUD, int(t))[0]
        o3d_like[f"{side}_o4_cloud"] = cloud
    return tr_like, o3d_like


def hands23_classes(h23, fit, T):
    """(T, 2) raw Hands23 contact string of the detection matched to each anatomical hand."""
    track = ct.build_track(
        h23, fit["pose_image"], fit["pose_observed"].astype(float), h23["width"], h23["height"], T
    )
    out = np.full((T, 2), "no_detection", dtype="U24")
    for t in range(T):
        for s in (0, 1):
            if track.found[t, s]:
                out[t, s] = track.label[t][s] or "none_label"
    return out


def run_view(root, view, skeleton, vids, o3mod):
    exp = Path(root) / "experiments"
    vid, p = view["id"], view["person"]
    gt = np.load(exp / "gt" / f"{view['sequence'].replace('/', '_')}.npz")
    fit = np.load(exp / "body" / f"{vid}_full.npz")
    tr = np.load(exp / "objects" / f"{vid}_tracks.npz")
    z = np.load(exp / "objects3d" / f"{vid}_objects3d.npz")
    inv = np.load(exp / "depth" / f"{vid}_depth.npz")["inv_depth"]
    T = len(fit["rotations"])
    assert len(tr["flagged"]) == T == len(gt[f"c{view['camera']}_obj_centre"]), vid
    cm.DATA = exp  # load_hands23 reads DATA / hands23 / <view>_RGB_hands23.json
    box, lab_of, match, size = cm.load_hands23(vid, fit, T)
    h23 = json.loads((exp / "hands23" / f"{vid}_RGB_hands23.json").read_text())
    hand_v = cm.hand_vertices(fit, skeleton, vids)
    gt_dist = gt["contact_dist"][:, p - 1, :]  # (T, 2) left, right
    wrist_world = np.asarray(fit["pose_world"][:, list(cm.POSE_WRISTS)], float)
    nose = np.asarray(fit["pose_world"][:, 0], float)
    fps = float(fit["fps"])
    # the Task 2 fit has no contact windows, so rebuild them as ETRI's cache did (contact.py)
    track = ct.build_track(
        h23, fit["pose_image"], fit["pose_observed"].astype(float), h23["width"], h23["height"], T
    )
    wins = ct.contact_windows(track, wrist_world, nose, fps)
    fit = dict(fit)
    fit["contact_windows_json"] = np.array(json.dumps([w.to_json() for w in wins]))
    out = {
        "flagged": tr["flagged"].astype(bool),
        "gt_dist": gt_dist.astype(np.float32),
        "fps": np.array(fps),
        "h23_class": hands23_classes(h23, fit, T),
    }
    gt_flags = core4d.gt_contact(gt_dist, GT_THR)
    out["gt_h"] = np.stack(
        [
            ob.windows_to_flags(cm.make_windows(gt_flags, wrist_world, nose, fps), h, T)
            for h in cm.HANDS
        ],
        1,
    )
    for var in VARIANTS:
        tr_l, o3_l = build_variant_inputs(o3mod, tr, z, inv, fit, var, T)
        res = cm.compute_methods(fit, tr_l, o3_l, h23, hand_v, box, lab_of, match, size)
        for m in METHODS:
            k = m.replace("-", "_")
            out[f"{var}_raw_{k}"] = res["flags"][m]
            out[f"{var}_hyst_{k}"] = res["hflags"][m]
        out[f"{var}_dist2d"] = res["dist2d"].astype(np.float32)
        out[f"{var}_dist3d"] = res["dist3d"].astype(np.float32)
        out[f"{var}_overlap"] = res["overlap"]
        out[f"{var}_cover"] = res["cover"].astype(np.float32)
    np.savez_compressed(exp / "contact" / f"{vid}_contact.npz", **out)


# ---------------------------------------------------------------- pooling
def load_view(exp, vid):
    d = dict(np.load(exp / "contact" / f"{vid}_contact.npz"))
    fit = np.load(exp / "body" / f"{vid}_full.npz")  # wrist / nose for the like-for-like windows
    d["wrist_world"] = np.asarray(fit["pose_world"][:, list(cm.POSE_WRISTS)], float)
    d["nose"] = np.asarray(fit["pose_world"][:, 0], float)
    return d


def like_for_like_flags(d, flags):
    """(T, 2) flags after ``make_windows`` (contact.py hysteresis), the same call for GT and methods."""
    T, fps = len(flags), float(d["fps"])
    wins = cm.make_windows(np.asarray(flags, bool), d["wrist_world"], d["nose"], fps)
    return np.stack([ob.windows_to_flags(wins, h, T) for h in cm.HANDS], 1)


def flag(d, var, kind, m):
    return d[f"{var}_{kind}_{m.replace('-', '_')}"]


def drop_flagged_windows(runs, flagged):
    return [r for r in runs if flagged[r[0] : r[1] + 1].mean() <= MIN_FLAGGED_WINDOW]


def pooled_scores(cache, pred_fn, truth_fn):
    c = cc.add_counts(
        *[
            cc.confusion(pred_fn(d)[:, s], truth_fn(d)[:, s], ~d["flagged"])
            for d in cache
            for s in (0, 1)
        ]
    )
    return c, cc.scores(c)


def stat_block(x):
    x = np.asarray(x, float)
    if not len(x):
        return {"n": 0}
    return {
        "n": int(len(x)),
        "median": float(np.median(x)),
        "mean": float(np.mean(x)),
        "p10": float(np.percentile(x, 10)),
        "p90": float(np.percentile(x, 90)),
    }


def window_scores(cache, pred_fn, gt_fn):
    """Window match scores; ``pred_fn(d)`` and ``gt_fn(d)`` give (T, 2) flags whose runs are windows."""
    pairs, n_gt, n_pred, missed, false = [], 0, 0, 0, 0
    for d in cache:
        pf, gf = pred_fn(d), gt_fn(d)
        for s in (0, 1):
            gw = drop_flagged_windows(cc.flag_runs(gf[:, s]), d["flagged"])
            pw = drop_flagged_windows(cc.flag_runs(pf[:, s]), d["flagged"])
            r = cc.match_windows(pw, gw)
            pairs += r["pairs"]
            n_gt += len(gw)
            n_pred += len(pw)
            missed += len(r["missed"])
            false += len(r["false"])
    on = np.array([p["onset_error"] for p in pairs], float)
    off = np.array([p["offset_error"] for p in pairs], float)
    return {
        "gt_windows": n_gt,
        "method_windows": n_pred,
        "matched": len(pairs),
        "missed_gt_windows": missed,
        "false_windows": false,
        "window_recall": len(pairs) / n_gt if n_gt else None,
        "window_precision": len(pairs) / n_pred if n_pred else None,
        "matched_iou": stat_block([p["iou"] for p in pairs]),
        "onset_error_frames": {
            **stat_block(on),
            "median_abs": float(np.median(np.abs(on))) if len(on) else None,
            "within_5_frames": float(np.mean(np.abs(on) <= 5)) if len(on) else None,
        },
        "offset_error_frames": {
            **stat_block(off),
            "median_abs": float(np.median(np.abs(off))) if len(off) else None,
            "within_5_frames": float(np.mean(np.abs(off) <= 5)) if len(off) else None,
        },
    }


def all_window_scores(cache, var, m):
    """Three window constructions. like_for_like is the one to compare methods and GT on."""
    gt_raw = lambda d: core4d.gt_contact(d["gt_dist"], GT_THR)
    return {
        "like_for_like": window_scores(
            cache,
            lambda d: like_for_like_flags(d, flag(d, var, "raw", m)),
            lambda d: like_for_like_flags(d, gt_raw(d)),
        ),
        "raw_runs": window_scores(cache, lambda d: flag(d, var, "raw", m), gt_raw),
        "native_hysteresis": window_scores(
            cache, lambda d: flag(d, var, "hyst", m), lambda d: d["gt_h"]
        ),
    }


def method_block(cache, var, m):
    truth = lambda d: core4d.gt_contact(d["gt_dist"], GT_THR)
    raw_c, raw_s = pooled_scores(cache, lambda d: flag(d, var, "raw", m), truth)
    hys_c, hys_s = pooled_scores(cache, lambda d: flag(d, var, "hyst", m), lambda d: d["gt_h"])
    per_view = []
    for d in cache:
        c = cc.add_counts(
            *[
                cc.confusion(flag(d, var, "raw", m)[:, s], truth(d)[:, s], ~d["flagged"])
                for s in (0, 1)
            ]
        )
        per_view.append(cc.scores(c)["f1"])
    pv = np.array(per_view, float)
    hys_iou = hys_c["tp"] / max(hys_c["tp"] + hys_c["fp"] + hys_c["fn"], 1)
    return {
        "raw": {
            "counts": raw_c,
            **raw_s,
            "verdict": cc.verdict(raw_s["f1"], raw_s["kappa"]),
            "low_kappa_warning": cc.low_kappa_warning(raw_s["f1"], raw_s["kappa"]),
        },
        "hysteresis": {
            "counts": hys_c,
            **hys_s,
            "frame_iou_vs_gt_hysteresis": hys_iou,
            "verdict": cc.verdict(hys_s["f1"], hys_s["kappa"]),
            "low_kappa_warning": cc.low_kappa_warning(hys_s["f1"], hys_s["kappa"]),
            "note": "native contact.py windows for C1 and C1-any (bridge Hands23 unknown gaps, up to 15"
            " frames) against GT windows without unknowns: not like-for-like, see windows.like_for_like",
        },
        "windows": all_window_scores(cache, var, m),
        "per_view_f1": {
            "n_defined": int(np.isfinite(pv).sum()),
            "median": float(np.nanmedian(pv)) if np.isfinite(pv).any() else None,
        },
    }


def gt_sweep(cache, var, m):
    out = {}
    for cmv in GT_SWEEP_CM:
        c, s = pooled_scores(
            cache,
            lambda d: flag(d, var, "raw", m),
            lambda d, cmv=cmv: core4d.gt_contact(d["gt_dist"], cmv / 100.0),
        )
        out[str(cmv)] = {**s, "gt_positive_rate": (c["tp"] + c["fn"]) / sum(c.values())}
    return out


def c3_sweep(cache, var):
    out = {}
    for cmv in C3_SWEEP_CM:
        row = {}
        for gcm in GT_SWEEP_CM:
            _, s = pooled_scores(
                cache,
                lambda d, cmv=cmv: np.nan_to_num(d[f"{var}_dist2d"], nan=np.inf) < cmv / 100.0,
                lambda d, gcm=gcm: core4d.gt_contact(d["gt_dist"], gcm / 100.0),
            )
            row[f"gt_{gcm}cm"] = s
        out[f"c3_{cmv}cm"] = row
    c, s = pooled_scores(
        cache, lambda d: d[f"{var}_overlap"], lambda d: core4d.gt_contact(d["gt_dist"])
    )
    out["overlap_baseline"] = {"gt_2cm": s}
    return out


def hands23_confusion(cache):
    """Counts of Hands23 class (rows) by GT contact (columns) on unflagged frames, both hands."""
    tab = {c: {"gt_contact": 0, "gt_no_contact": 0} for c in CLASSES}
    other = {}
    for d in cache:
        gtc = core4d.gt_contact(d["gt_dist"], GT_THR)
        for s in (0, 1):
            keep = ~d["flagged"]
            for cls, g in zip(d["h23_class"][keep, s], gtc[keep, s]):
                cls = str(cls)
                if cls not in tab:
                    other[cls] = other.get(cls, 0) + 1
                    continue
                tab[cls]["gt_contact" if g else "gt_no_contact"] += 1
    n_gt = sum(v["gt_contact"] for v in tab.values())
    n_no = sum(v["gt_no_contact"] for v in tab.values())
    rows = {}
    for cls, v in tab.items():
        tot = v["gt_contact"] + v["gt_no_contact"]
        rows[cls] = {
            **v,
            "frames": tot,
            "p_gt_contact_given_class": v["gt_contact"] / tot if tot else None,
            "share_of_gt_contact_frames": v["gt_contact"] / n_gt if n_gt else None,
            "share_of_gt_no_contact_frames": v["gt_no_contact"] / n_no if n_no else None,
        }
    obj = tab["object_contact"]
    oth = tab["other_person_contact"]
    return {
        "classes": rows,
        "unexpected_classes": other,
        "gt_contact_frames": n_gt,
        "gt_no_contact_frames": n_no,
        "object_contact_recall_of_gt_contact": obj["gt_contact"] / n_gt if n_gt else None,
        "other_person_contact_share_of_gt_contact": oth["gt_contact"] / n_gt if n_gt else None,
        "object_contact_precision": (
            obj["gt_contact"] / (obj["gt_contact"] + obj["gt_no_contact"])
            if obj["gt_contact"] + obj["gt_no_contact"]
            else None
        ),
        "note": "rows: raw Hands23 contact string of the detection matched to the target's hand"
        " (ETRI matching); no_detection = no matched detection",
    }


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


def pool(root, views):
    exp = Path(root) / "experiments"
    ids = [v["id"] for v in views]
    cache = [load_view(exp, i) for i in ids]
    keep = [(i, d) for i, d in zip(ids, cache) if (~d["flagged"]).any()]
    ids, cache = [k[0] for k in keep], [k[1] for k in keep]
    gt_rate = np.mean(
        np.concatenate(
            [core4d.gt_contact(d["gt_dist"], GT_THR)[~d["flagged"]].ravel() for d in cache]
        )
    )
    n_frames = int(sum((~d["flagged"]).sum() for d in cache))
    metrics = {
        "views": ids,
        "n_views": len(ids),
        "unflagged_frames": n_frames,
        "gt_threshold_m": GT_THR,
        "gt_positive_rate": float(gt_rate),
        "verdict_rule": "works: F1 >= 0.7 and kappa >= 0.5; fails: F1 < 0.4; else needs owner review"
        " (pooled over views and both hands, raw per-frame flags)",
        "window_rule": "windows.like_for_like (use this): GT flags and each method's RAW flags both go"
        " through cm.make_windows (contact.py hysteresis, no unknown frames); windows.raw_runs: runs of"
        " the raw flags, no hysteresis, for both; windows.native_hysteresis: C1 and C1-any use the"
        " contact.py windows of the Hands23 track, which bridge unknown gaps (up to 15 frames) and pad"
        " the windows relative to GT, so its onset/offset errors are NOT a timing result. Greedy"
        " one-to-one match at IoU >= 0.3; windows over 50% on wrong-person frames dropped; errors are"
        " method minus GT in frames",
        "definitions": {k: v for k, v in _definitions().items()},
        "variants": {},
    }
    for var in VARIANTS:
        block = {m: method_block(cache, var, m) for m in METHODS}
        metrics["variants"][var] = {
            "methods": block,
            "gt_threshold_sweep": {m: gt_sweep(cache, var, m) for m in METHODS},
            "c3_threshold_sweep": c3_sweep(cache, var),
        }
    metrics["low_kappa_warnings"] = [
        {"variant": var, "method": m, "kappa": blk["raw"]["kappa"], "f1": blk["raw"]["f1"]}
        for var in VARIANTS
        for m, blk in metrics["variants"][var]["methods"].items()
        if blk["raw"]["low_kappa_warning"]
    ]
    metrics["low_kappa_warning_rule"] = (
        "verdict is needs owner review from F1 alone but kappa < 0.5; thresholds are unchanged"
    )
    metrics["hand_side_check"] = hand_side_check(ids, cache)
    metrics["hands23_classes"] = hands23_confusion(cache)
    # the two variants share C1 and C1-any: they must score identically
    metrics["variants_c1_identical"] = bool(
        metrics["variants"]["o4fb"]["methods"]["C1"]["raw"]["counts"]
        == metrics["variants"]["o3"]["methods"]["C1"]["raw"]["counts"]
    )
    (exp / "contact" / "metrics.json").write_text(json.dumps(clean(metrics), indent=2))
    return ids, cache


def hand_side_check(ids, cache, var="o4fb", m="C1"):
    """Per view kappa of a method with the GT hands as is vs left/right swapped (side-bug probe)."""

    def counts(d, swap):
        g = core4d.gt_contact(d["gt_dist"], GT_THR)
        g = g[:, ::-1] if swap else g
        return cc.add_counts(
            *[cc.confusion(flag(d, var, "raw", m)[:, s], g[:, s], ~d["flagged"]) for s in (0, 1)]
        )

    rows = {}
    for vid, d in zip(ids, cache):
        a, b = cc.scores(counts(d, False))["kappa"], cc.scores(counts(d, True))["kappa"]
        rows[vid] = {"kappa": a, "kappa_gt_swapped": b}
    better = [
        v
        for v, r in rows.items()
        if np.isfinite(r["kappa_gt_swapped"])
        and (not np.isfinite(r["kappa"]) or r["kappa_gt_swapped"] > r["kappa"] + 0.1)
    ]
    pooled = lambda swap, skip=(): cc.scores(
        cc.add_counts(*[counts(d, swap) for v, d in zip(ids, cache) if v not in skip])
    )["kappa"]
    return {
        "method": f"{m} raw, {var}",
        "per_view": rows,
        "views_better_swapped_by_0.1": better,
        "pooled_kappa": pooled(False),
        "pooled_kappa_gt_swapped": pooled(True),
        "pooled_kappa_without_those_views": pooled(False, better),
    }


def _definitions():
    return {
        "gt": "target person's hand within 2 cm of the GT object surface (core4d.gt_contact)",
        "o4fb": "O4 mask where the O4 track has one, else the O3 mask",
        "o3": "O3 masks only",
        "C1": "Hands23 object_contact (obj_to_obj too) on the detection matched to the hand",
        "C1-any": "C1 or body contact (self or other_person)",
        "C2": "hand box covered > 0.2 by the mask (O2 box where none)",
        "C3": "min image-plane hand-vertex to mask-point distance < 3 cm",
        "C3-3D": "min 3D hand-vertex to lifted-cloud distance < 3 cm (cloud from the Task 4 depth fit a)",
        "C4": "majority of C1, C2, C3",
        "C4-alt": "majority of C1, C2, C3-3D",
    }


# ---------------------------------------------------------------- media
def timeline_png(d, vid, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fps = float(d["fps"])
    T = len(d["flagged"])
    gt = core4d.gt_contact(d["gt_dist"], GT_THR)
    rows = [("GT 2 cm", gt, "#000000")] + [
        (
            f"{m}" + ("" if v == "o4fb" else " (O3)"),
            flag(d, v, "raw", m),
            "#1b6ca8" if v == "o4fb" else "#d9822b",
        )
        for m, v in TIMELINE_ROWS
    ]
    fig, axes = plt.subplots(2, 1, figsize=(15, 10), dpi=100, sharex=True)
    for s, ax in enumerate(axes):
        n = len(rows)
        for r, (name, f, col) in enumerate(rows):
            y = n - 1 - r
            ax.broken_barh(
                [(a / fps, (b - a + 1) / fps) for a, b in cc.flag_runs(f[:, s])],
                (y + 0.1, 0.8),
                color=col,
            )
            ax.axhline(y, color="#dddddd", lw=0.6, zorder=0)
        fl = d["flagged"]
        ax.broken_barh(
            [(a / fps, (b - a + 1) / fps) for a, b in cc.flag_runs(fl)],
            (0, n),
            color="#cc0000",
            alpha=0.12,
            zorder=0,
        )
        ax.set_yticks([n - 1 - r + 0.5 for r in range(n)])
        ax.set_yticklabels([r[0] for r in rows], fontsize=13)
        ax.set_ylim(0, n)
        ax.set_xlim(0, T / fps)
        ax.set_title("%s hand (red: wrong-person frames)" % SIDES[s], loc="left", fontsize=15)
    axes[1].set_xlabel("time (s)")
    fig.suptitle("%s contact flags vs GT (blue: O4 with O3 fallback masks, orange: O3 masks)" % vid)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def dispute_window(d):
    """(start, end, score) of the DISPUTE_S window with most C1/C2/C3 vs GT disagreements."""
    fps, T = float(d["fps"]), len(d["flagged"])
    gt = core4d.gt_contact(d["gt_dist"], GT_THR)
    dis = np.zeros(T, int)
    for m in ("C1", "C2", "C3"):
        dis += (flag(d, "o4fb", "raw", m) != gt).sum(1)
    dis[d["flagged"]] = 0
    n = min(T, int(round(DISPUTE_S * fps)))
    cs = np.concatenate([[0], np.cumsum(dis)])
    sc = cs[n:] - cs[:-n] if T > n else np.array([cs[-1]])
    a = int(np.argmax(sc))
    return a, a + n, int(sc[a])


def disputed_mp4(root, view, d, win, path):
    exp = Path(root) / "experiments"
    gt = np.load(exp / "gt" / f"{view['sequence'].replace('/', '_')}.npz")
    c, p = view["camera"], view["person"]
    vf = gt[f"c{c}_video_frame"]
    uv = gt[f"c{c}_joints_uv"][:, p - 1]
    a, b, _ = win
    fps = float(d["fps"])
    seq = view["sequence"]
    cap = cv2.VideoCapture(str(Path(root) / seq / f"camera{c}" / "color.mp4"))
    pts = uv[a:b].reshape(-1, 2)
    pts = pts[np.isfinite(pts).all(1)]
    x0, y0 = np.maximum(pts.min(0) - 150, 0)
    x1, y1 = np.minimum(pts.max(0) + 150, [1920, 1080])
    cw, ch = int(x1 - x0), int(y1 - y0)
    ow = 1280
    oh = int(round(ow * ch / cw / 2) * 2)
    sc = ow / cw
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{ow}x{oh}", "-r", f"{fps:g}", "-i", "-", "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
        stdin=subprocess.PIPE,
    )  # fmt: skip
    gtf = core4d.gt_contact(d["gt_dist"], GT_THR)
    col = {0: (255, 160, 40), 1: (60, 160, 255)}
    for t in range(a, b):
        if vf[t] < 0:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(vf[t]))
        ok, frame = cap.read()
        if not ok:
            break
        img = cv2.resize(frame[int(y0) : int(y1), int(x0) : int(x1)], (ow, oh))
        for s, j in enumerate((20, 21)):
            u = ((uv[t, j] - [x0, y0]) * sc).astype(int)
            cv2.circle(img, tuple(u), 16, col[s], 4 if not gtf[t, s] else -1)
        for s in (0, 1):
            ys = 34 + 36 * s
            line = "%s GT %s | " % (SIDES[s][0].upper(), "YES" if gtf[t, s] else "no") + " ".join(
                "%s %s" % (m, "Y" if flag(d, "o4fb", "raw", m)[t, s] else "n") for m in METHODS
            )
            (tw, th), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(img, (6, ys - th - 8), (16 + tw, ys + 10), (0, 0, 0), -1)
            cv2.putText(img, line, (10, ys), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col[s], 2, cv2.LINE_AA)
        note = "%s  frame %d  %.1f s%s  (filled circle = GT contact)" % (
            view["id"],
            t,
            t / fps,
            "  WRONG-PERSON" if d["flagged"][t] else "",
        )
        cv2.putText(
            img, note, (10, oh - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA
        )
        ff.stdin.write(img.tobytes())
    ff.stdin.close()
    ff.wait()
    cap.release()


def media_phase(root, views, ids, cache):
    exp = Path(root) / "experiments" / "contact"
    by_id = {v["id"]: v for v in views}
    wins = {}
    for vid, d in zip(ids, cache):
        timeline_png(d, vid, exp / f"{vid}_timeline.png")
        wins[vid] = dispute_window(d)
    top = sorted(ids, key=lambda i: -wins[i][2])[:N_DISPUTED]
    for vid in top:
        d = cache[ids.index(vid)]
        disputed_mp4(root, by_id[vid], d, wins[vid], exp / f"{vid}_disputed.mp4")
    m = json.loads((exp / "metrics.json").read_text())
    m["media"] = {
        "timelines": [f"{i}_timeline.png" for i in ids],
        "disputed_videos": [
            {
                "file": f"{i}_disputed.mp4",
                "start_frame": wins[i][0],
                "end_frame": wins[i][1],
                "disagreements_with_gt_c1_c2_c3": wins[i][2],
            }
            for i in top
        ],
    }
    (exp / "metrics.json").write_text(json.dumps(m, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default="data/core4d")
    ap.add_argument("--views", nargs="*")
    ap.add_argument("--pool-only", action="store_true")
    ap.add_argument("--media-only", action="store_true")
    ap.add_argument("--refit", action="store_true")
    ap.add_argument("--views-only", action="store_true", help="per-view phase only")
    args = ap.parse_args()
    root = Path(args.root)
    exp = root / "experiments"
    (exp / "contact").mkdir(parents=True, exist_ok=True)
    all_views = [
        v for v in json.loads((exp / "gt/views.json").read_text()) if v["id"] not in EXCLUDED
    ]
    views = [v for v in all_views if not args.views or v["id"] in args.views]
    if not (args.pool_only or args.media_only):
        skeleton = load_face_models("models").skeleton
        vids = cm.hand_vertex_ids(skeleton)
        o3mod = _load_object3d_module()
        t0 = time.time()
        for v in views:
            dest = exp / "contact" / f"{v['id']}_contact.npz"
            if dest.exists() and not args.refit:
                print(f"{v['id']}: exists, skipped", flush=True)
                continue
            t1 = time.time()
            run_view(root, v, skeleton, vids, o3mod)
            print(
                f"{v['id']}: {time.time() - t1:.0f} s (elapsed {time.time() - t0:.0f} s)",
                flush=True,
            )
    if args.views_only:
        return
    if args.media_only:
        ids = [v["id"] for v in all_views]
        cache = [load_view(exp, i) for i in ids]
        keep = [(i, d) for i, d in zip(ids, cache) if (~d["flagged"]).any()]
        ids, cache = [k[0] for k in keep], [k[1] for k in keep]
    else:
        ids, cache = pool(root, all_views)
    if not args.pool_only:
        media_phase(root, all_views, ids, cache)


def _load_object3d_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("core4d_object_3d", HERE / "object_3d.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


if __name__ == "__main__":
    main()
