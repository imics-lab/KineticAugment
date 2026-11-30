#!/usr/bin/env python3
"""
Calibrate the generate-check-fix limits on cached real clips (Phase 0).

Splits the cached clips by signer and fits every frame like the generation loop does:
`FrameFitter.fit_window` over the frame and its preceding frames (body shape per clip). Each
clip's seed context comes from its first 16 frames. Calibrates the limits on the calibration
side with `calibrate_budget` (at most `--budget` of the frames flagged), measures the
false-positive rate on the held-out signers and writes the limits YAML plus a JSON report (false
positives by kind and joint, hand-written limit exceedances, seconds per frame).

Usage:
    python scripts/calibrate_checks.py --budget 0.01 --window 8
    python scripts/calibrate_checks.py --max-clips 3 --out /tmp/limits.yaml --report /tmp/r.json
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


SEED_FRAMES = 16


def _fit_clips(ids, cache, skeleton, model_dir, label, window):
    """Fit every frame of each clip with a window of preceding frames, as the loop does.

    Returns (fits per clip, fps per clip, seed contexts, kept ids, frames, seconds).
    """
    from kinetic_augment.body_model.hand_observations import load_hand_clip
    from kinetic_augment.generation.checks import SeedContext
    from kinetic_augment.generation.fitting import FrameFitter
    from kinetic_augment.generation.frames import frames_from_hand_clip

    fits_all, fps_all, seeds, kept, n_frames, seconds = [], [], [], [], 0, 0.0
    for i, cid in enumerate(ids, 1):
        clip = load_hand_clip(cache / f"{cid}_hands.npz")
        frames = frames_from_hand_clip(clip)
        start = time.time()
        try:
            fitter = FrameFitter.for_frames(frames, model_dir=model_dir, skeleton=skeleton)
            fits = [fitter.fit_window(frames[: t + 1], window) for t in range(len(frames))]
        except Exception as exc:  # one bad clip must not end a long run
            print(f"[{label} {i}/{len(ids)}] {cid}: FAILED {type(exc).__name__}: {exc}", flush=True)
            continue
        took = time.time() - start
        fits_all.append(fits)
        fps_all.append(float(clip.fps))
        seeds.append(SeedContext.from_frames(frames[:SEED_FRAMES]))
        kept.append(cid)
        n_frames += len(frames)
        seconds += took
        print(f"[{label} {i}/{len(ids)}] {cid}: {len(frames)} frames, {took:.1f} s", flush=True)
    return fits_all, fps_all, seeds, kept, n_frames, seconds


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cache", type=Path, default=Path("data/generation_cache"))
    ap.add_argument("--csv", type=Path, default=Path("data/wlasl/clip_glosses.csv"))
    ap.add_argument("--out", type=Path, default=Path("configs/generation_limits_v2.yaml"))
    ap.add_argument(
        "--report", type=Path, default=Path("data/generation_cache/calibration_v2_report.json")
    )
    ap.add_argument("--budget", type=float, default=0.01, help="max share of real frames flagged")
    ap.add_argument("--window", type=int, default=8, help="frames per windowed fit")
    ap.add_argument("--held-out-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model-dir", default="models")
    ap.add_argument(
        "--max-clips",
        type=int,
        default=None,
        help="subsample each side (calibration, held-out) to this many clips, seeded by --seed",
    )
    args = ap.parse_args()

    from kinetic_augment.body_model.skeleton import SMPLXSkeleton
    from kinetic_augment.generation.angles import bone_axes
    from kinetic_augment.generation.calibration import (
        calibrate_budget,
        false_positive_rate,
        handwritten_exceedances,
    )
    from kinetic_augment.generation.checks import save_limits
    from kinetic_augment.generation.frames import split_by_signer

    ids = sorted(p.name[: -len("_hands.npz")] for p in args.cache.glob("*_hands.npz"))
    calib_ids, held_ids, held_signers = split_by_signer(
        ids, args.csv, args.held_out_frac, args.seed
    )
    if args.max_clips is not None:
        rng = random.Random(args.seed)
        calib_ids = sorted(rng.sample(calib_ids, min(args.max_clips, len(calib_ids))))
        held_ids = sorted(rng.sample(held_ids, min(args.max_clips, len(held_ids))))
    print(f"{len(calib_ids)} calibration clips, {len(held_ids)} held-out clips", flush=True)

    skeleton = SMPLXSkeleton(args.model_dir)
    axes = bone_axes(skeleton.rest_joints, skeleton.parents)
    c_fits, c_fps, c_seeds, c_ids, c_n, c_s = _fit_clips(
        calib_ids, args.cache, skeleton, args.model_dir, "calib", args.window
    )
    h_fits, h_fps, h_seeds, h_ids, h_n, h_s = _fit_clips(
        held_ids, args.cache, skeleton, args.model_dir, "held", args.window
    )

    limits = calibrate_budget(c_fits, c_fps, axes, c_seeds, budget=args.budget, window=args.window)
    fp = false_positive_rate(h_fits, h_fps, limits, h_seeds) if h_fits else None
    limits.meta["fp_rate"] = None if fp is None else fp["rate"]
    limits.meta["held_out_signers"] = list(held_signers)
    limits.meta["seed"] = args.seed
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_limits(limits, args.out)

    total_frames, total_s = c_n + h_n, c_s + h_s
    report = {
        "calibration_clips": c_ids,
        "held_out_clips": h_ids,
        "held_out_signers": list(held_signers),
        "frames": {"calibration": c_n, "held_out": h_n},
        "seconds_per_frame": total_s / total_frames if total_frames else None,
        "false_positive_held_out": fp,
        "false_positive_calibration": false_positive_rate(c_fits, c_fps, limits, c_seeds),
        "budget": args.budget,
        "window": args.window,
        "p": limits.meta["p"],
        "achieved_rate": limits.meta["achieved_rate"],
        "handwritten_exceedances": {
            "calibration": handwritten_exceedances(c_fits),
            "held_out": handwritten_exceedances(h_fits),
        },
        "skipped": limits.meta["skipped"],
        "uncalibrated": limits.meta["uncalibrated"],
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2))
    print(f"fp_rate (held-out): {limits.meta['fp_rate']}", flush=True)
    print(f"wrote {args.out} and {args.report}", flush=True)


if __name__ == "__main__":
    main()
