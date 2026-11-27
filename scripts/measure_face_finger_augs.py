#!/usr/bin/env python3
"""
Week-5 check of the face and finger augmentations on the cached round-trip clips.

`build` makes a `ClipData` per clip in data/round_trip_eval (V1.3 round trip on the signing span,
camera fitted) and pickles it to the cache dir. `measure` runs `fingers.joint_coupled_noise`,
`fingers.handshape_jitter` (defaults, and with the ambitious profile's drift_fraction 0.5),
`face.expression_jitter` (one group at a time), `face.blinks` and `face.head_pose` for each seed and
writes JSON: handshape failures (`handshape_preserved`, strict flip, clip-level signature change),
wrist-relative fingertip displacement in mm, handshape-jitter fallbacks, redraws, mean scale and
PIP/DIP off-axis rotation, face-point displacement in mm per expression group, blink displacement
in the head frame, head-pose displacement in the world frame, the clip's natural face-point spread.
`summary` prints the pooled numbers. Results: docs/Week5_Face_Finger_Augmentations.md.

Usage (from the repo root):
    .venv/bin/python scripts/measure_face_finger_augs.py build <cache-dir>
    .venv/bin/python scripts/measure_face_finger_augs.py measure <cache-dir> <seeds> <out.json>
    .venv/bin/python scripts/measure_face_finger_augs.py summary <out.json>
"""

import json
import os
import pickle
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("GLOG_minloglevel", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from augment_face_trials import signing_span  # noqa
from kinetic_augment.augmentations.clip import clip_from_result
from kinetic_augment.augmentations.scene import fit_clip_camera
from kinetic_augment.body_model.face_observations import load_face_clip
from kinetic_augment.body_model.face_pipeline import load_face_models, run_clip
from kinetic_augment.body_model.hand_observations import load_hand_clip


import numpy as np

warnings.filterwarnings("ignore")
from kinetic_augment.augmentations.clip import ChainContext
from kinetic_augment.augmentations.face import BlinkInsertion, ExpressionJitter, HeadPose
from kinetic_augment.augmentations.fingers import FingerCoupledNoise, HandshapeJitter
from kinetic_augment.augmentations.handshape import (
    FINGERS,
    FINGER_SLOTS,
    features_changed,
    feature_signature,
    handshape_features,
    handshape_preserved,
    selected_fingers,
)
from kinetic_augment.augmentations.outputs import build_outputs
from kinetic_augment.body_model.face_correspondence import RIGID
from kinetic_augment.body_model.skeleton import SMPLXSkeleton

SEEDS = 10


def build(out_dir):
    OUT = Path(out_dir)

    OUT.mkdir(parents=True, exist_ok=True)
    d = Path("data/round_trip_eval")
    ids = sorted(p.name.split("_")[0] for p in d.glob("*_face.npz"))
    models = load_face_models("models")
    for cid in ids:
        if (OUT / f"{cid}.pkl").exists():
            continue
        t0 = time.time()
        try:
            hands = load_hand_clip(d / f"{cid}_hands.npz")
            face = load_face_clip(d / f"{cid}_face.npz")
            span = signing_span(hands)
            if span is None:
                print(cid, "no span", flush=True)
                continue
            result = run_clip(hands, face, models, frames=span)
            clip = clip_from_result(cid, result, hands, face, models.skeleton)
            clip = clip.replace(
                camera=fit_clip_camera(clip, hands, models.skeleton, frames=result.frames)
            )
            with open(OUT / f"{cid}.pkl", "wb") as f:
                pickle.dump(clip, f)
            print(cid, "ok", clip.frames, "frames", round(time.time() - t0, 1), "s", flush=True)
        except Exception as e:  # noqa
            print(cid, "ERROR", repr(e), flush=True)


TIPS = {"thumb": 4, "index": 8, "middle": 12, "ring": 16, "pinky": 20}
SIDES = ("left", "right")
NONRIGID = np.setdiff1d(np.arange(478), np.asarray(list(RIGID)))


def ctx_for(clip):
    return ChainContext(skeleton=skel, parents=parents, pivot=np.zeros(3))


def hand_feats(clip):
    out = {}
    for i, s in enumerate(SIDES):
        start = 25 if s == "left" else 40
        fr = clip.hand_valid[:, i].astype(bool) & np.isfinite(
            clip.rotations[:, start : start + 15]
        ).all(axis=(1, 2))
        if fr.any():
            out[s] = (fr, handshape_features(clip.rotations[fr], clip.rest_joints, parents, s))
    return out


def tip_disp_mm(base, aug, clip):
    """Wrist-relative fingertip displacement, per finger, over valid hand frames (mm)."""
    res = {f: [] for f in FINGERS}
    for i, s in enumerate(SIDES):
        ok = clip.hand_valid[:, i].astype(bool) & np.isfinite(base.hands_world[:, i]).all(
            axis=(1, 2)
        )
        ok &= np.isfinite(aug.hands_world[:, i]).all(axis=(1, 2))
        if not ok.any():
            continue
        b = base.hands_world[ok, i] - base.hands_world[ok, i, :1]
        a = aug.hands_world[ok, i] - aug.hands_world[ok, i, :1]
        for f, k in TIPS.items():
            res[f].extend((np.linalg.norm(a[:, k] - b[:, k], axis=-1) * 1000).tolist())
    return res


def finger_trial(clip, base, aug_cls, name, ranges=None):
    ctx = ctx_for(clip)
    before = hand_feats(clip)
    rows = []
    for seed in range(SEEDS):
        aug = aug_cls(ranges=ranges)
        draw = aug.sample(np.random.default_rng(seed), clip, ctx)
        out = aug.apply(clip, draw, ctx)
        after = hand_feats(out)
        failed = any(
            not handshape_preserved(before[s][1], after[s][1], 5.0) for s in before if s in after
        )
        strict = any(features_changed(before[s][1], after[s][1], 0.0) for s in before if s in after)
        margin = any(features_changed(before[s][1], after[s][1], 5.0) for s in before if s in after)
        sig = any(
            feature_signature(before[s][1]) != feature_signature(after[s][1])
            for s in before
            if s in after
        )
        # fraction of hand-frames whose 5-finger state vector changed
        fr_changed = []
        for s in before:
            if s in after:
                fr_changed.append(
                    float(np.mean((before[s][1].state != after[s][1].state).any(axis=1)))
                )
        out_o = build_outputs(out, skel)
        tips = tip_disp_mm(base, out_o, clip)
        row = {
            "seed": seed,
            "strict_flip": strict,
            "margin_flip": margin,
            "signature_change": sig,
            "preserved_fail": failed,
            "frac_frames_state_changed": float(np.mean(fr_changed)) if fr_changed else None,
            "tip_mm_mean": {f: float(np.mean(v)) if v else None for f, v in tips.items()},
            "tip_mm_p95": (
                float(np.percentile(sum(tips.values(), []), 95)) if any(tips.values()) else None
            ),
            "fallback": draw.get("fallback"),
            "redraws": draw.get("redraws"),
            "scale": draw.get("scale"),
        }
        if name.startswith("handshape_jitter"):
            sel = draw.get("selected", {})
            row["selected"] = sel
            offs = [np.asarray(draw["offsets_deg"][s]) for s in before]
            if offs:
                o = np.stack(offs)
                distal = [FINGER_SLOTS[f][j] for f in FINGERS if f != "thumb" for j in (1, 2)]
                row["distal_offaxis_deg_rms"] = float(np.sqrt(np.mean(o[:, distal, 1:] ** 2)))
                row["distal_offaxis_deg_max"] = float(np.abs(o[:, distal, 1:]).max())
        rows.append(row)
    return rows


def _disp_stats(d):
    return float(d.mean()), float(np.percentile(d, 95))


def _moved_stats(d):
    """Mean / p95 over the (frame, point) entries that moved by more than 0.1 mm, else (0, 0)."""
    d = d[d > 0.1]
    return _disp_stats(d) if len(d) else (0.0, 0.0)


def face_trial(clip, base, ctx):
    valid = np.asarray(clip.face_valid, bool) & np.isfinite(clip.blendshapes).all(axis=1)
    res = {"n_face_frames": int(valid.sum()), "frames": int(clip.frames)}
    if valid.sum() < 2:
        return res
    fl = clip.face_local[valid][:, NONRIGID]
    res["natural_point_std_mm_mean"] = float(
        np.mean(np.linalg.norm(fl.std(axis=0), axis=-1)) * 1000
    )
    res["face_width_mm"] = float(np.ptp(clip.face_local[valid][:, :, 0], axis=1).mean() * 1000)
    groups = ("brows", "eyes", "cheeks_nose", "gaze")
    per_group, fallbacks = {}, 0
    for g in groups:
        cfg = {k: {"enabled": k == g} for k in groups}
        cfg["mouth_jaw"] = {"enabled": False}
        mean, p95, mmean, mp95 = [], [], [], []
        for seed in range(SEEDS):
            aug = ExpressionJitter(ranges=cfg)
            draw = aug.sample(np.random.default_rng(seed), clip, ctx)
            fallbacks += draw.get("fallback") is not None
            out = aug.apply(clip, draw, ctx)
            d = np.linalg.norm(out.face_local[valid][:, NONRIGID] - fl_all(clip, valid), axis=-1)
            m, q = _disp_stats(d * 1000)
            mean.append(m)
            p95.append(q)
            m, q = _moved_stats(d * 1000)
            mmean.append(m)
            mp95.append(q)
        per_group[g] = {
            "point_disp_mm_mean": float(np.mean(mean)),
            "point_disp_mm_p95": float(np.mean(p95)),
            "moved_mm_mean": float(np.mean(mmean)),
            "moved_mm_p95": float(np.mean(mp95)),
        }
    res["groups"] = per_group
    res["default_fallback"] = "no_face_frames" if fallbacks else None
    # blinks: head-frame displacement of non-rigid points over all valid frames, and the share of
    # valid frames that change at all
    mean, p95, changed, counts, mmean = [], [], [], [], []
    for seed in range(SEEDS):
        aug = BlinkInsertion()
        draw = aug.sample(np.random.default_rng(seed), clip, ctx)
        out = aug.apply(clip, draw, ctx)
        d = np.linalg.norm(out.face_local[valid][:, NONRIGID] - fl_all(clip, valid), axis=-1) * 1000
        m, q = _disp_stats(d)
        mean.append(m)
        p95.append(q)
        mmean.append(_moved_stats(d)[0])
        changed.append(float((d > 1e-6).any(axis=1).mean()))
        counts.append(len(draw["blinks"]))
    res["blinks"] = {
        "disp_mm_mean": float(np.mean(mean)),
        "disp_mm_p95": float(np.mean(p95)),
        "moved_mm_mean": float(np.mean(mmean)),
        "frames_changed": float(np.mean(changed)),
        "blinks_mean": float(np.mean(counts)),
    }
    # head pose: world-frame displacement of non-rigid face points
    base_w = base.face_world[valid][:, NONRIGID]
    mean, p95 = [], []
    for seed in range(SEEDS):
        aug = HeadPose()
        draw = aug.sample(np.random.default_rng(seed), clip, ctx)
        out_o = build_outputs(aug.apply(clip, draw, ctx), skel)
        w = out_o.face_world[valid][:, NONRIGID]
        d = np.linalg.norm(w - base_w, axis=-1)
        d = d[np.isfinite(d)] * 1000
        if len(d):
            m, q = _disp_stats(d)
            mean.append(m)
            p95.append(q)
    res["head_pose"] = {
        "disp_mm_mean": float(np.mean(mean)) if mean else None,
        "disp_mm_p95": float(np.mean(p95)) if p95 else None,
    }
    return res


def fl_all(clip, valid):
    return clip.face_local[valid][:, NONRIGID]


def measure(clips_dir, out_path):
    CLIPS, OUT = Path(clips_dir), Path(out_path)
    report = {}
    for p in sorted(CLIPS.glob("*.pkl")):
        t0 = time.time()
        clip = pickle.load(open(p, "rb"))
        base = build_outputs(clip, skel)
        r = {"frames": int(clip.frames), "hands_valid": clip.hand_valid.sum(axis=0).tolist()}
        bf = hand_feats(clip)
        r["selected"] = {s: list(selected_fingers(f)) for s, (_, f) in bf.items()}
        r["signature"] = {s: str(feature_signature(f)) for s, (_, f) in bf.items()}
        r["coupled_noise"] = finger_trial(clip, base, FingerCoupledNoise, "coupled")
        r["handshape_jitter"] = finger_trial(clip, base, HandshapeJitter, "handshape_jitter")
        r["handshape_jitter_drift"] = finger_trial(
            clip, base, HandshapeJitter, "handshape_jitter", {"drift_fraction": 0.5}
        )
        r["face"] = face_trial(clip, base, ctx_for(clip))
        report[p.stem] = r
        print(p.stem, round(time.time() - t0, 1), "s", flush=True)
        json.dump(report, open(OUT, "w"), indent=1)


def summary(path):
    r = json.load(open(path))

    print("clips", len(r))
    for name in ("coupled_noise", "handshape_jitter", "handshape_jitter_drift"):
        rows = [x for c in r.values() for x in c[name]]
        clips_any = [c for c, v in r.items() if any(x["margin_flip"] for x in v[name])]
        print(f"\n== {name}: {len(rows)} runs")
        for k in ("preserved_fail", "strict_flip", "margin_flip", "signature_change"):
            print(f"  {k}: {np.mean([x[k] for x in rows]):.1%}")
        fr = [
            x["frac_frames_state_changed"]
            for x in rows
            if x["frac_frames_state_changed"] is not None
        ]
        print(
            f"  mean share of hand-frames with a finger state change: {np.mean(fr):.1%} (max {np.max(fr):.1%})"
        )
        print(f"  clips with any margin flip: {len(clips_any)}/{len(r)}")
        for f in ("thumb", "index", "middle", "ring", "pinky"):
            v = [x["tip_mm_mean"][f] for x in rows if x["tip_mm_mean"][f] is not None]
            print(f"  tip {f}: mean {np.mean(v):.1f} mm")
        p = [x["tip_mm_p95"] for x in rows if x["tip_mm_p95"] is not None]
        print(f"  tip p95 (avg over runs): {np.mean(p):.1f} mm, max {np.max(p):.1f}")
        fb = np.mean([x["fallback"] is not None for x in rows])
        print(
            f"  fallback (no valid redraw): {fb:.1%}; mean redraws "
            f"{np.mean([x['redraws'] or 0 for x in rows]):.2f}; mean scale "
            f"{np.mean([x['scale'] if x['scale'] is not None else 1.0 for x in rows]):.3f}"
        )
        if name.startswith("handshape_jitter"):
            off = [x["distal_offaxis_deg_rms"] for x in rows if "distal_offaxis_deg_rms" in x]
            mx = [x["distal_offaxis_deg_max"] for x in rows if "distal_offaxis_deg_max" in x]
            print(
                f"  PIP/DIP twist+abduction: rms {np.mean(off):.1f} deg, max {np.max(mx):.1f} deg"
            )
    sigs = {}
    for c, v in r.items():
        for s, sig in v["signature"].items():
            sigs[sig] = sigs.get(sig, 0) + 1
    print("\nhandshape signatures (hand-clips):", sigs)
    print("\n== face")
    f = [v["face"] for v in r.values()]
    print("  face frames per clip:", [x["n_face_frames"] for x in f])
    ok = [x for x in f if "groups" in x]
    print("  clips with usable face frames:", len(ok), "/", len(f))
    for k in ("natural_point_std_mm_mean", "face_width_mm"):
        print(
            f"  {k}: {np.mean([x[k] for x in ok]):.3f}  (range {np.min([x[k] for x in ok]):.3f}-{np.max([x[k] for x in ok]):.3f})"
        )
    for g in ("brows", "eyes", "cheeks_nose", "gaze"):
        gs = [x["groups"][g] for x in ok]
        print(
            f"  {g}: disp mean {np.mean([q['point_disp_mm_mean'] for q in gs]):.2f} mm, "
            f"p95 {np.mean([q['point_disp_mm_p95'] for q in gs]):.2f} mm (max clip {np.max([q['point_disp_mm_p95'] for q in gs]):.2f}); "
            f"points moved > 0.1 mm: mean {np.mean([q['moved_mm_mean'] for q in gs]):.2f}, "
            f"p95 {np.mean([q['moved_mm_p95'] for q in gs]):.2f} mm"
        )
    for k, label in (("blinks", "blinks (head frame)"), ("head_pose", "head pose (world)")):
        gs = [x[k] for x in ok if x[k]["disp_mm_mean"] is not None]
        print(
            f"  {label}: disp mean {np.mean([q['disp_mm_mean'] for q in gs]):.2f} mm, "
            f"p95 {np.mean([q['disp_mm_p95'] for q in gs]):.2f} mm"
        )
    b = [x["blinks"] for x in ok]
    print(
        f"  blinks: mean count {np.mean([q['blinks_mean'] for q in b]):.2f}, "
        f"frames changed {np.mean([q['frames_changed'] for q in b]):.1%}, "
        f"mean over points moved > 0.1 mm {np.mean([q['moved_mm_mean'] for q in b]):.2f} mm"
    )


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    if step == "build":
        build(sys.argv[2])
    elif step == "measure":
        SEEDS = int(sys.argv[3])
        skel = SMPLXSkeleton("models")
        parents = np.asarray(skel.parents)
        measure(sys.argv[2], sys.argv[4])
    elif step == "summary":
        summary(sys.argv[2])
    else:
        raise SystemExit(__doc__)
