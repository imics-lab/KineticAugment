#!/usr/bin/env python3
"""
Score the ETRI object localisation methods O1 to O4 against CORE4D GT masks, and the proxy leak.

Run from the repo root (main venv, after `body_silhouettes.py` and `object_tracks.py`):
    PYTHONPATH=src .venv/bin/python scripts/core4d/object_scores.py [--root data/core4d] [--no-video]

Frames: the mask frames (mask k is motion frame 3k) of every view except the excluded one
(``body/metrics.json`` ``views_excluded``). Both hands' outputs are combined per frame: O1 and O2
are the enclosing box of the left and right boxes, O3 and O4 the union of the left and right masks.
Scores are on the 480x270 grid of the SAM 2 masks (the GT labels are shrunk with nearest-neighbour);
O1/O2 boxes are compared with the GT object box (tight box of label 3, ``c<c>_obj_box``).

- ``visible``: GT object has more than 500 pixels at 1080p (``c<c>_mask_area``).
- IoU: median and fraction >= 0.5 over visible frames where the method has an output
  (``*_all``: over all visible frames, a missing output counting as IoU 0).
- recall: visible frames with an output / visible frames; false output: invisible frames with an
  output / invisible frames.
- GT body leak (O3, O4): mask pixels on GT person pixels of either person / mask pixels, pooled
  over frames (and the mean per frame).
- O4 depends on the target person's pose, so frames flagged wrong-person are excluded from O4's
  scores (``*_unflagged``: every method on the unflagged frames only).
- Proxy leak: the ETRI metric (`objects.leak_fraction`: mask pixels inside the fitted silhouette
  of the target outside the Hands23 hand boxes) against the GT leak, per frame (Pearson and
  Spearman, pooled and per view). Reference GT variants: ``gt_any`` (either person, no
  exclusion), ``gt_target_nohand`` (target person only, hand boxes excluded, the proxy's own
  definition).

Verdicts (``core4d.object_verdict``): works at median IoU >= 0.5 and recall >= 0.6, fails below
median IoU 0.3 or recall 0.3, else needs owner review. Outputs under ``experiments/objects/``:
``metrics.json`` and review MP4s (``review_best_<i>_<view>.mp4``, ``review_worst_<i>_<view>.mp4``,
the 3 best and 3 worst views by the mean of the O3 and O4 median IoU over visible frames, among
views with at least ``MIN_VISIBLE_FRAMES`` visible GT frames).

Frame sets (``pooled_by_set``, per view ``by_set``): ``all`` (same as ``pooled``), ``contact``
(target person's hand within 2 cm of the GT object on that frame, either hand) and ``no_contact``.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adl_objects"))
import object_tracks as ot  # noqa: E402

from kinetic_augment.augmentations import core4d  # noqa: E402
from kinetic_augment.augmentations import objects as ob  # noqa: E402

EXCLUDED = ("20231030_044_c2_p1",)
MW, MH = ot.MASK_W, ot.MASK_H
SIDES = ot.SIDES
METHODS = ("O1", "O2", "O3", "O4")
# A view needs this many visible GT frames to enter the best/worst review ranking. Mask frames are
# every 3rd motion frame (~5 per second), so 10 frames is about 2 s of visible object; below that
# a median IoU is dominated by 1 to 5 frames and the review video shows mostly no GT object.
MIN_VISIBLE_FRAMES = 10


def small(label_img, cond):
    """Nearest-neighbour shrink of a 1080p boolean condition to 480x270."""
    return cv2.resize(cond.astype(np.uint8), (MW, MH), interpolation=cv2.INTER_NEAREST).astype(bool)


def side_union_box(z, key, t):
    return core4d.union_box([z[f"{s}_{key}"][t] for s in SIDES])


def side_union_mask(z, key_has, key_packed, t):
    out = np.zeros((MH, MW), bool)
    for s in SIDES:
        if z[f"{s}_{key_has}"][t]:
            out |= ob.unpack_masks(z[f"{s}_{key_packed}"][t][None], (MH, MW))[0]
    return out


def score_view(root, view):
    exp = Path(root) / "experiments"
    vid, p = view["id"], view["person"]
    gt = np.load(exp / "gt" / f"{view['sequence'].replace('/', '_')}.npz")
    c = view["camera"]
    labels = core4d.load_masks(root, view["sequence"], c)
    z = np.load(exp / "objects" / f"{vid}_tracks.npz")
    sil_z = np.load(exp / "objects" / f"{vid}_body_sil.npz")
    sil = ob.unpack_masks(sil_z["sil_packed"], (MH, MW))
    sil_ok = sil_z["valid"]
    ot.HANDS_DIR = exp / "hands23"
    _, _, _, _, hands, (W, H) = ot.load_hands(vid)
    T = len(z["flagged"])
    mf = gt["mask_frames"]
    area = gt[f"c{c}_mask_area"][:, 2]
    gt_box = gt[f"c{c}_obj_box"] * np.array([W, H, W, H])
    # target person's hand (either hand) within 2 cm of the object in GT, on the motion frame
    contact_t = core4d.gt_contact(gt["contact_dist"][:, p - 1, :]).any(axis=1)
    rows = {
        k: [] for k in ("k", "t", "visible", "flagged", "contact", "has_box1", "has_box2")
    }  # frame-level bookkeeping
    per = {m: {"iou": [], "out": []} for m in METHODS}
    leak = {m: {"gt_any": [], "gt_target_nohand": [], "proxy": [], "k": []} for m in ("O3", "O4")}
    masks = {m: [] for m in METHODS}
    kept = []
    for k, t in enumerate(mf):
        if t >= T:
            continue
        kept.append(k)
        vis = bool(area[k] > core4d.VISIBLE_MIN_PIXELS)
        rows["k"].append(k)
        rows["t"].append(int(t))
        rows["visible"].append(vis)
        rows["flagged"].append(bool(z["flagged"][t]))
        rows["contact"].append(bool(contact_t[t]))
        lab = labels[k]
        obj_s = small(lab, lab == 3)
        any_s = small(lab, (lab == 1) | (lab == 2))
        tgt_s = small(lab, lab == p)
        hand_ex = ob.boxes_to_mask(np.array(hands[t]).reshape(-1, 4), (MH, MW), MW / W)
        for m, key in (("O1", "o1"), ("O2", "o2")):
            b = side_union_box(z, key, t)
            per[m]["out"].append(b is not None)
            per[m]["iou"].append(
                ob.box_iou(b, gt_box[k])
                if (b is not None and vis and np.isfinite(gt_box[k]).all())
                else np.nan
            )
            masks[m].append(b)
        for m, hk, pk in (
            ("O3", "has_mask", "mask_packed"),
            ("O4", "o4_has_mask", "o4_mask_packed"),
        ):
            mk = side_union_mask(z, hk, pk, t)
            has = bool(mk.any())
            per[m]["out"].append(has)
            per[m]["iou"].append(core4d.mask_iou(mk, obj_s) if (has and vis) else np.nan)
            masks[m].append(mk if has else None)
            if has:
                leak[m]["k"].append(k)
                leak[m]["gt_any"].append(core4d.mask_body_fraction(mk, any_s))
                leak[m]["gt_target_nohand"].append(core4d.mask_body_fraction(mk, tgt_s & ~hand_ex))
                if sil_ok[k] and sil[k].any():
                    leak[m]["proxy"].append(ob.leak_fraction(mk, sil[k], hand_ex))
                else:
                    leak[m]["proxy"].append(np.nan)
    arr = {m: {k: np.array(v) for k, v in d.items()} for m, d in per.items()}
    rows = {k: np.array(v) for k, v in rows.items()}
    return {
        "rows": rows,
        "per": arr,
        "leak": {m: {k: np.array(v) for k, v in d.items()} for m, d in leak.items()},
        "masks": masks,
        "gt_box": gt_box[kept],
        "labels_kept": kept,
    }


FRAME_SETS = ("all", "contact", "no_contact")


def frame_set_mask(r, fs):
    """Boolean frame selector for a frame set: all, contact (target hand within 2 cm of the GT
    object, either hand, since both hands' outputs are combined per frame) or no_contact."""
    if fs == "all":
        return np.ones(len(r["k"]), bool)
    return r["contact"] if fs == "contact" else ~r["contact"]


def method_summary(res, m, unflagged_only=False, fs="all"):
    r = res["rows"]
    sel = ~r["flagged"] if (unflagged_only or m == "O4") else np.ones(len(r["k"]), bool)
    sel = sel & frame_set_mask(r, fs)
    s = core4d.localisation_summary(
        res["per"][m]["iou"][sel], res["per"][m]["out"][sel], r["visible"][sel]
    )
    s["verdict"] = core4d.object_verdict(s["median_iou"], s["recall"])
    return s


def pool(results, m, unflagged_only=False, fs="all"):
    iou, out, vis = [], [], []
    for res in results.values():
        r = res["rows"]
        sel = ~r["flagged"] if (unflagged_only or m == "O4") else np.ones(len(r["k"]), bool)
        sel = sel & frame_set_mask(r, fs)
        iou.append(res["per"][m]["iou"][sel])
        out.append(res["per"][m]["out"][sel])
        vis.append(r["visible"][sel])
    s = core4d.localisation_summary(np.concatenate(iou), np.concatenate(out), np.concatenate(vis))
    s["verdict"] = core4d.object_verdict(s["median_iou"], s["recall"])
    return s


def leak_view(res, m, unflagged_only):
    r, L = res["rows"], res["leak"][m]
    flagged = r["flagged"][np.searchsorted(r["k"], L["k"])]
    keep = ~flagged if (unflagged_only or m == "O4") else np.ones(len(L["k"]), bool)
    return {k: v[keep] for k, v in L.items()}, int(keep.sum())


def pooled_leak(results, m, unflagged_only=False):
    """Mean per-frame leak and the correlation of the proxy with each GT variant."""
    cat = {"gt_any": [], "gt_target_nohand": [], "proxy": []}
    per_view_r = []
    for res in results.values():
        L, _ = leak_view(res, m, unflagged_only)
        for k in cat:
            cat[k].append(L[k])
        pr = core4d.pearson(L["proxy"], L["gt_any"])
        if pr is not None and len(L["proxy"]) >= 10:
            per_view_r.append(pr)
    cat = {k: np.concatenate(v) if v else np.array([]) for k, v in cat.items()}
    ok = np.isfinite(cat["proxy"])
    both = lambda a, b: (core4d.pearson(a[ok], b[ok]), core4d.spearman(a[ok], b[ok]))
    p_any, s_any = both(cat["proxy"], cat["gt_any"])
    p_t, s_t = both(cat["proxy"], cat["gt_target_nohand"])
    return {
        "frames": int(len(cat["gt_any"])),
        "frames_with_proxy": int(ok.sum()),
        "gt_leak_any_mean": float(np.mean(cat["gt_any"])) if len(cat["gt_any"]) else None,
        "gt_leak_target_nohand_mean": (
            float(np.mean(cat["gt_target_nohand"])) if len(cat["gt_any"]) else None
        ),
        "proxy_leak_mean": float(np.mean(cat["proxy"][ok])) if ok.any() else None,
        "pearson_proxy_vs_gt_any": p_any,
        "spearman_proxy_vs_gt_any": s_any,
        "pearson_proxy_vs_gt_target_nohand": p_t,
        "spearman_proxy_vs_gt_target_nohand": s_t,
        "per_view_pearson_vs_gt_any_median": float(np.median(per_view_r)) if per_view_r else None,
        "per_view_pearson_views": len(per_view_r),
        "gt_any_over_005_frames": int((cat["gt_any"][ok] > 0.05).sum()),
        "proxy_under_002_when_gt_any_over_005": int(
            ((cat["proxy"][ok] < 0.02) & (cat["gt_any"][ok] > 0.05)).sum()
        ),
    }


def pooled_pixel_leak(root, results, views, m, fs="all"):
    """Pixel-pooled GT leak (sum of mask pixels on GT person / sum of mask pixels)."""
    num = den = 0.0
    for v in views:
        res = results[v["id"]]
        r = res["rows"]
        L = res["leak"][m]
        flagged = r["flagged"][np.searchsorted(r["k"], L["k"])]
        keep = ~flagged if m == "O4" else np.ones(len(L["k"]), bool)
        keep = keep & frame_set_mask(r, fs)[np.searchsorted(r["k"], L["k"])]
        for k, f in zip(L["k"][keep], L["gt_any"][keep]):
            n = res["masks"][m][int(np.searchsorted(r["k"], k))].sum()
            num += f * n
            den += n
    return float(num / den) if den else None


def set_block(root, results, views, fs):
    """Pooled metrics of every method on one frame set, with the pixel-pooled GT body leak."""
    block = {m: pool(results, m, fs=fs) for m in METHODS}
    for m in ("O3", "O4"):
        block[m]["gt_body_leak"] = pooled_pixel_leak(root, results, views, m, fs)
    return block


def rankable_views(out_views, results, min_visible=MIN_VISIBLE_FRAMES):
    """View ids with at least ``min_visible`` visible GT frames (the others cannot be ranked)."""
    return [v for v in out_views if int(results[v]["rows"]["visible"].sum()) >= min_visible]


# ------------------------------------------------------------------ review video
def contour(view_img, mask, color, scale, th=2):
    m = cv2.resize(mask.astype(np.uint8), (MW * scale, MH * scale), interpolation=cv2.INTER_NEAREST)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(view_img, cs, -1, color, th)


def render(root, view, res, dest):
    exp = Path(root) / "experiments"
    gt = np.load(exp / "gt" / f"{view['sequence'].replace('/', '_')}.npz")
    c = view["camera"]
    vf = gt[f"c{c}_video_frame"]
    labels = core4d.load_masks(root, view["sequence"], c)
    cap = cv2.VideoCapture(str(Path(root) / view["sequence"] / f"camera{c}" / "color.mp4"))
    OW, OH = 960, 540
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s",
        f"{OW}x{OH}", "-r", "5", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", "-crf", "23", str(dest),
    ]  # fmt: skip
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    colors = {"O1": (0, 0, 255), "O2": (0, 140, 255), "O3": (0, 255, 0), "O4": (255, 255, 0)}
    r = res["rows"]
    for i, k in enumerate(r["k"]):
        t = int(r["t"][i])
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(vf[t]))
        ok, bgr = cap.read()
        if not ok:
            break
        img = cv2.resize(bgr, (OW, OH), interpolation=cv2.INTER_AREA)
        sc = OW // MW
        contour(img, small(labels[k], labels[k] == 3), (0, 255, 255), sc, 3)  # GT outline, yellow
        for m in ("O1", "O2"):
            b = res["masks"][m][i]
            if b is not None:
                cv2.rectangle(
                    img,
                    (int(b[0] / 2), int(b[1] / 2)),
                    (int(b[2] / 2), int(b[3] / 2)),
                    colors[m],
                    2,
                )
        for m in ("O3", "O4"):
            mk = res["masks"][m][i]
            if mk is not None and not (m == "O4" and r["flagged"][i]):
                contour(img, mk, colors[m], sc, 2)
        cv2.rectangle(img, (6, 6), (330, 112), (0, 0, 0), -1)
        for j, (txt, col) in enumerate(
            [("GT object outline", (0, 255, 255)), ("O1 Hands23 box", colors["O1"]),
             ("O2 filled box", colors["O2"]), ("O3 SAM 2 mask", colors["O3"]),
             ("O4 filtered+negatives", colors["O4"])]
        ):  # fmt: skip
            cv2.rectangle(img, (12, 14 + j * 19), (26, 26 + j * 19), col, -1)
            cv2.putText(
                img,
                txt,
                (34, 26 + j * 19),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        note = "GT object not visible" if not r["visible"][i] else ""
        if r["flagged"][i]:
            note += " | wrong-person frame (O4 not scored)"
        cv2.putText(
            img,
            f"{view['id']} f{t} {note}",
            (6, OH - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        proc.stdin.write(img.tobytes())
    proc.stdin.close()
    proc.wait()
    cap.release()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default="data/core4d")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--views", nargs="*", help="subset of views (testing); default all scored")
    args = ap.parse_args()
    root = args.root
    exp = Path(root) / "experiments"
    views = [
        v for v in json.loads((exp / "gt" / "views.json").read_text()) if v["id"] not in EXCLUDED
    ]
    views = [v for v in views if not args.views or v["id"] in args.views]
    results = {v["id"]: score_view(root, v) for v in views}
    out = {
        "excluded_views": list(EXCLUDED),
        "views_scored": len(views),
        "mask_frames": int(sum(len(r["rows"]["k"]) for r in results.values())),
        "verdict_rule": "works: median IoU >= 0.5 and recall >= 0.6; fails: median IoU < 0.3 or "
        "recall < 0.3; else needs owner review (median IoU over visible frames with an output)",
        "visible_min_pixels": core4d.VISIBLE_MIN_PIXELS,
        "pooled": {m: pool(results, m) for m in METHODS},
        "pooled_unflagged": {m: pool(results, m, True) for m in METHODS},
        "gt_leak_pixel_pooled": {
            m: pooled_pixel_leak(root, results, views, m) for m in ("O3", "O4")
        },
        "leak_proxy_vs_gt": {m: pooled_leak(results, m) for m in ("O3", "O4")},
        "leak_proxy_vs_gt_unflagged": {m: pooled_leak(results, m, True) for m in ("O3", "O4")},
        "owner_review": "contact-conditioned vs all-frame verdict",
        "owner_review_note": "Which frame set the plan's verdict uses is an owner decision. "
        "`pooled` (all mask frames) is unchanged; `pooled_by_set` splits the same frames into "
        "all / contact (target hand within 2 cm of the GT object, either hand) / no_contact.",
        "pooled_by_set": {fs: set_block(root, results, views, fs) for fs in FRAME_SETS},
        "views": {},
    }
    for v in views:
        res = results[v["id"]]
        out["views"][v["id"]] = {
            "flagged_mask_frames": int(res["rows"]["flagged"].sum()),
            "mask_frames": int(len(res["rows"]["k"])),
            **{m: method_summary(res, m) for m in METHODS},
            "by_set": {
                fs: {m: method_summary(res, m, fs=fs) for m in METHODS} for fs in FRAME_SETS
            },
            "leak": {m: pooled_leak({v["id"]: res}, m) for m in ("O3", "O4")},
        }
    score = {
        vid: np.nanmean([d["O3"]["median_iou_all"] or 0.0, d["O4"]["median_iou_all"] or 0.0])
        for vid, d in out["views"].items()
    }
    ok_views = set(rankable_views(out["views"], results))
    score = {v: x for v, x in score.items() if v in ok_views}
    order = sorted(score, key=score.get)
    out["min_visible_frames_for_ranking"] = MIN_VISIBLE_FRAMES
    out["views_unranked"] = sorted(set(out["views"]) - ok_views)
    out["review_views"] = {"worst": order[:3], "best": order[::-1][:3]}
    out["view_ranking_score"] = score
    dest = "metrics.json" if not args.views else "metrics_subset.json"
    (exp / "objects" / dest).write_text(json.dumps(out, indent=1))
    if not args.no_video:
        vmap = {v["id"]: v for v in views}
        for tag, ids in (("best", order[::-1][:3]), ("worst", order[:3])):
            for i, vid in enumerate(ids, 1):
                dest = exp / "objects" / f"review_{tag}_{i}_{vid}.mp4"
                render(root, vmap[vid], results[vid], dest)
                print("wrote", dest.name, flush=True)
    p = out["pooled"]
    for fs in FRAME_SETS:
        for m in METHODS:
            s = out["pooled_by_set"][fs][m]
            print(fs, m, s["verdict"], s["median_iou"], s["recall"])
    for m in METHODS:
        s = p[m]
        print(
            m, s["verdict"], {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()}
        )
    print(json.dumps(out["leak_proxy_vs_gt"], indent=1))
    print(out["gt_leak_pixel_pooled"])


if __name__ == "__main__":
    main()
