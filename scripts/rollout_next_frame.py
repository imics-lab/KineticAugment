#!/usr/bin/env python3
"""
Free-running rollouts of the next-frame diffusion model, run through the checks (no fixer).

For each held-out clip: seed the model with the clip's first k real frames, generate the rest of
the clip's length with the clip's gloss, fit the generated clip with `FrameFitter.fit_clip` (the
batched fits the limits were calibrated on) and run `check_frame` on every generated frame. The
real clip's own frames go through the same fit and checks, as the reference rate. Writes
`<clip>_gen_hands.npz` per clip and `rollout_report.json`.

Usage:
    python scripts/rollout_next_frame.py
    python scripts/rollout_next_frame.py --max-clips 3
"""

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_standin_loop import _clean, held_out_clip_ids, pick_clips  # noqa: E402

UPPER_ARM = ((11, 13), (12, 14))
FOREARM = ((13, 15), (14, 16))


def bone_cv(frames) -> float:
    """Mean coefficient of variation of the four arm bone lengths over a clip."""
    body = np.stack([f.body for f in frames])
    cvs = []
    for a, b in UPPER_ARM + FOREARM:
        L = np.linalg.norm(body[:, a] - body[:, b], axis=-1)
        cvs.append(np.nanstd(L) / np.nanmean(L))
    return float(np.nanmean(cvs))


def arm_growth(frames) -> float:
    """Mean upper-arm length over the last 5 frames divided by the first frame's (1.0 = steady)."""
    body = np.stack([f.body for f in frames])
    out = []
    for a, b in UPPER_ARM:
        L = np.linalg.norm(body[:, a] - body[:, b], axis=-1)
        out.append(np.nanmean(L[-5:]) / L[0])
    return float(np.nanmean(out))


def check_clip(frames, fitter, limits, dt, k):
    """(n frames flagged, n checked, Counter of violation kinds) over frames[k:]."""
    from kinetic_augment.generation.checks import check_frame

    fits = fitter.fit_clip(frames)
    flagged, checked, kinds = 0, 0, Counter()
    for t in range(k, len(frames)):
        if not fits[t].body_ok and not fits[t].hand_ok.any():
            continue
        viol = check_frame(fits[t], fits[:t], dt, limits)
        checked += 1
        flagged += bool(viol)
        kinds.update(v.kind for v in viol)
    return flagged, checked, kinds


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--cache", type=Path, default=Path("data/generation_cache"))
    ap.add_argument("--csv", type=Path, default=Path("data/wlasl/clip_glosses.csv"))
    ap.add_argument("--limits", type=Path, default=Path("configs/generation_limits.yaml"))
    ap.add_argument("--model", type=Path, default=Path("data/generation_cache/model/next_frame.pt"))
    ap.add_argument("--out", type=Path, default=Path("data/generation_cache/rollout"))
    ap.add_argument("--model-dir", default="models")
    ap.add_argument("--max-clips", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--guidance", type=float, default=1.0)
    args = ap.parse_args(argv)

    from kinetic_augment.body_model.hand_observations import load_hand_clip, save_hand_clip
    from kinetic_augment.body_model.skeleton import SMPLXSkeleton
    from kinetic_augment.generation.checks import load_limits
    from kinetic_augment.generation.diffusion import DiffusionGenerator, ModelBundle
    from kinetic_augment.generation.fitting import FrameFitter
    from kinetic_augment.generation.frames import frames_from_hand_clip, hand_clip_with_frames
    from kinetic_augment.generation.metrics import motion_jitter

    limits = load_limits(args.limits)
    bundle = ModelBundle.load(args.model)
    k = bundle.k
    with open(args.csv, newline="") as fh:
        gloss_of = {r["clip_id"]: r["gloss"] for r in csv.DictReader(fh)}
    ids = held_out_clip_ids(args.cache, args.csv, limits.meta["held_out_signers"])
    ids = pick_clips(ids, args.max_clips, args.seed)
    skeleton = SMPLXSkeleton(args.model_dir)
    args.out.mkdir(parents=True, exist_ok=True)

    per_clip: List[dict] = []
    tot = {"gen": [0, 0, Counter()], "real": [0, 0, Counter()]}
    for i, cid in enumerate(ids, 1):
        clip = load_hand_clip(args.cache / f"{cid}_hands.npz")
        real = frames_from_hand_clip(clip)
        if len(real) < k + 1:
            continue
        fps = float(clip.fps)
        gen = DiffusionGenerator(
            bundle, gloss_of[cid], seed=args.seed * 100003 + int(cid), guidance=args.guidance
        )
        t0 = time.perf_counter()
        frames = list(real[:k])
        for t in range(k, len(real)):
            frames.append(gen.propose(frames, t).frame)
        gen_s = (time.perf_counter() - t0) / (len(real) - k)
        save_hand_clip(args.out / f"{cid}_gen_hands.npz", hand_clip_with_frames(clip, frames))

        t0 = time.perf_counter()
        fitter = FrameFitter.for_frames(real[:k], model_dir=args.model_dir, skeleton=skeleton)
        res = {}
        for name, fr in (("gen", frames), ("real", real)):
            flagged, checked, kinds = check_clip(fr, fitter, limits, 1.0 / fps, k)
            tot[name][0] += flagged
            tot[name][1] += checked
            tot[name][2].update(kinds)
            res[name] = {
                "flagged": flagged,
                "checked": checked,
                "rate": flagged / checked if checked else None,
                "kinds": dict(kinds),
                "jitter": motion_jitter(fr[k:], fps),
                "bone_cv": bone_cv(fr[k:]),
                "arm_growth": arm_growth(fr[k - 1 :]),
                "hand_present": float(np.mean([f.hand_valid for f in fr[k:]])),
            }
        row = {
            "clip": cid,
            "gloss": gloss_of[cid],
            "frames": len(real),
            "fps": fps,
            "gen_seconds_per_frame": gen_s,
            "check_seconds": time.perf_counter() - t0,
            **res,
        }
        per_clip.append(row)
        print(
            f"[{i}/{len(ids)}] {cid} {gloss_of[cid]}: gen {res['gen']['rate']:.3f} "
            f"real {res['real']['rate']:.3f}  jitter {res['gen']['jitter']:.2f} vs "
            f"{res['real']['jitter']:.2f}",
            flush=True,
        )

    def pooled(name):
        f, c, kinds = tot[name]
        return {
            "flagged": f,
            "checked": c,
            "rate": f / c if c else None,
            "kinds": dict(kinds),
            "jitter_mean": float(np.nanmean([r[name]["jitter"] for r in per_clip])),
            "bone_cv_mean": float(np.nanmean([r[name]["bone_cv"] for r in per_clip])),
            "arm_growth_mean": float(np.nanmean([r[name]["arm_growth"] for r in per_clip])),
            "hand_present_mean": float(np.nanmean([r[name]["hand_present"] for r in per_clip])),
        }

    report = {
        "model": str(args.model),
        "guidance": args.guidance,
        "k": k,
        "clips": ids,
        "gen": pooled("gen"),
        "real": pooled("real"),
        "gen_seconds_per_frame": float(np.mean([r["gen_seconds_per_frame"] for r in per_clip])),
        "per_clip": per_clip,
    }
    (args.out / "rollout_report.json").write_text(json.dumps(_clean(report), indent=1))
    print(json.dumps(_clean({k2: report[k2] for k2 in ("gen", "real")}), indent=1))


if __name__ == "__main__":
    main()
