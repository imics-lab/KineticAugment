#!/usr/bin/env python3
"""
Week-5 check of the face and finger augmentations on the cached round-trip clips.

`build` makes a `ClipData` per clip in data/round_trip_eval (V1.3 round trip on the signing span,
camera fitted) and pickles it to the cache dir. `measure` runs `fingers.joint_coupled_noise`,
`fingers.handshape_jitter` and `face.expression_jitter` (one blendshape group at a time) for each
seed and writes JSON: handshape-class flips (strict, with the 5 degree margin, and the clip-level
signature), wrist-relative fingertip displacement in mm, handshape-jitter fallbacks and PIP/DIP
off-axis rotation, face-point displacement in mm, the clip's natural face-point spread, the ridge
fit, and how much of each score offset survives the [0, 1] clip. `summary` prints the pooled
numbers. Results: docs/Week5_Face_Finger_Augmentations.md.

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
from kinetic_augment.augmentations.face import (
    BLENDSHAPE_GROUPS,
    ExpressionJitter,
    fit_expression_map,
)
from kinetic_augment.augmentations.fingers import FingerCoupledNoise, HandshapeJitter
from kinetic_augment.augmentations.handshape import (
    FINGERS,
    FINGER_SLOTS,
    features_changed,
    feature_signature,
    handshape_features,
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


def finger_trial(clip, base, aug_cls, name):
    ctx = ctx_for(clip)
    before = hand_feats(clip)
    rows = []
    for seed in range(SEEDS):
        aug = aug_cls()
        draw = aug.sample(np.random.default_rng(seed), clip, ctx)
        out = aug.apply(clip, draw, ctx)
        after = hand_feats(out)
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
            "frac_frames_state_changed": float(np.mean(fr_changed)) if fr_changed else None,
            "tip_mm_mean": {f: float(np.mean(v)) if v else None for f, v in tips.items()},
            "tip_mm_p95": (
                float(np.percentile(sum(tips.values(), []), 95)) if any(tips.values()) else None
            ),
            "fallback": draw.get("fallback"),
            "redraws": draw.get("redraws"),
        }
        if name == "handshape_jitter":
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


def face_trial(clip, base):
    names = tuple(clip.blendshape_names)
    valid = np.asarray(clip.face_valid, bool) & np.isfinite(clip.blendshapes).all(axis=1)
    res = {"n_face_frames": int(valid.sum()), "frames": int(clip.frames)}
    if valid.sum() < 2:
        return res
    # natural expression amplitude: per-point std over time of non-rigid points (mm)
    fl = clip.face_local[valid][:, NONRIGID]
    res["natural_point_std_mm_mean"] = float(
        np.mean(np.linalg.norm(fl.std(axis=0), axis=-1)) * 1000
    )
    res["face_width_mm"] = float(np.ptp(clip.face_local[valid][:, :, 0], axis=1).mean() * 1000)
    # ridge fit quality (in-sample R^2 of point offsets from scores)
    w, med = fit_expression_map(clip.face_local, clip.blendshapes, clip.face_valid, 0.01)
    x = clip.blendshapes[valid, 1:] - clip.blendshapes[valid, 1:].mean(axis=0)
    y = (clip.face_local[valid] - med).reshape(int(valid.sum()), -1)
    pred = x @ w
    yc = y - y.mean(axis=0)
    cols = np.concatenate([[3 * p, 3 * p + 1, 3 * p + 2] for p in NONRIGID])
    res["ridge_r2"] = float(
        1 - ((y - y.mean(0) - (pred - pred.mean(0)))[:, cols] ** 2).sum() / (yc[:, cols] ** 2).sum()
    )
    # per-score variance in the clip and score levels
    bs = clip.blendshapes[valid, 1:]
    res["score_std_median"] = float(np.median(bs.std(axis=0)))
    res["frac_scores_near_zero"] = float(np.mean(np.median(bs, axis=0) < 0.05))
    per_group = {}
    for g in BLENDSHAPE_GROUPS:
        rng_cfg = {k: {"enabled": k == g} for k in BLENDSHAPE_GROUPS}
        if g == "mouth_jaw":
            rng_cfg[g]["sigma"] = 0.0375
        disp_mean, disp_p95, kept, requested = [], [], [], []
        for seed in range(SEEDS):
            aug = ExpressionJitter(ranges=rng_cfg)
            draw = aug.sample(np.random.default_rng(seed), clip, None)
            out = aug.apply(clip, draw, None)
            d = (
                np.linalg.norm(
                    out.face_local[valid][:, NONRIGID] - clip.face_local[valid][:, NONRIGID],
                    axis=-1,
                )
                * 1000
            )
            disp_mean.append(float(d.mean()))
            disp_p95.append(float(np.percentile(d, 95)))
            req = np.abs(np.asarray(draw["offsets"]))
            got = np.abs(out.blendshapes[valid, 1:] - clip.blendshapes[valid, 1:]).mean(axis=0)
            m = req > 0
            requested.append(float(req[m].mean()))
            kept.append(float(got[m].mean() / req[m].mean()))
        per_group[g] = {
            "point_disp_mm_mean": float(np.mean(disp_mean)),
            "point_disp_mm_p95": float(np.mean(disp_p95)),
            "score_offset_requested": float(np.mean(requested)),
            "share_of_offset_surviving_clip": float(np.mean(kept)),
        }
    res["groups"] = per_group
    # default config (brows+eyes+cheeks) full-pipeline displacement in world output
    aug = ExpressionJitter()
    draw = aug.sample(np.random.default_rng(0), clip, None)
    res["default_fallback"] = draw.get("fallback")
    return res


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
        r["face"] = face_trial(clip, base)
        report[p.stem] = r
        print(p.stem, round(time.time() - t0, 1), "s", flush=True)
        json.dump(report, open(OUT, "w"), indent=1)


def summary(path):
    r = json.load(open(path))

    print("clips", len(r))
    for name in ("coupled_noise", "handshape_jitter"):
        rows = [x for c in r.values() for x in c[name]]
        clips_any = [c for c, v in r.items() if any(x["margin_flip"] for x in v[name])]
        print(f"\n== {name}: {len(rows)} runs")
        for k in ("strict_flip", "margin_flip", "signature_change"):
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
        if name == "handshape_jitter":
            fb = np.mean([x["fallback"] is not None for x in rows])
            print(
                f"  fallback (no valid redraw): {fb:.1%}; mean redraws {np.mean([x['redraws'] or 0 for x in rows]):.2f}"
            )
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
    print(
        "  clips falling back (<30 face frames):",
        sum(x.get("default_fallback") is not None for x in f),
        "/",
        len(f),
    )
    ok = [x for x in f if "groups" in x and x.get("default_fallback") is None]
    for k in (
        "natural_point_std_mm_mean",
        "face_width_mm",
        "ridge_r2",
        "score_std_median",
        "frac_scores_near_zero",
    ):
        print(
            f"  {k}: {np.mean([x[k] for x in ok]):.3f}  (range {np.min([x[k] for x in ok]):.3f}-{np.max([x[k] for x in ok]):.3f})"
        )
    for g in ("brows", "eyes", "cheeks_nose", "mouth_jaw"):
        gs = [x["groups"][g] for x in ok]
        print(
            f"  {g}: disp mean {np.mean([q['point_disp_mm_mean'] for q in gs]):.2f} mm, "
            f"p95 {np.mean([q['point_disp_mm_p95'] for q in gs]):.2f} mm (max clip {np.max([q['point_disp_mm_p95'] for q in gs]):.2f}), "
            f"offset kept after clip {np.mean([q['share_of_offset_surviving_clip'] for q in gs]):.0%}"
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
