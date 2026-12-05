#!/usr/bin/env python3
"""
Calibrate the generate-check-fix limits on cached real clips (Phase 0).

Splits the cached clips by signer and fits every frame like the generation loop does:
`FrameFitter.fit_window` over the frame and its preceding frames (body shape per clip). Each
clip's seed context comes from its first 16 frames. Fits are cached per clip (`--fits-cache`) and
can be spread over `--workers` processes. Always runs the signer-grouped cross-validation that
picks the angle margin (`--cv-target`; the v2 numbers in the Phase 2b doc reproduce with
`--cv-target 1`, where the smallest grid value passes), then calibrates the limits on the
calibration side with `calibrate_budget` (at most `--budget` of the frames flagged), measures the
false-positive rate on the held-out signers and writes the limits YAML plus a JSON report (false
positives by kind and joint, hand-written limit exceedances, seconds per frame).

Usage:
    python scripts/calibrate_checks.py --budget 0.01 --window 8
    python scripts/calibrate_checks.py --max-clips 3 --out /tmp/limits.yaml --report /tmp/r.json
"""

import argparse
import csv
import json
import os
import pickle
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


SEED_FRAMES = 16


_SKELETON = None  # per-worker SMPL-X skeleton, set by _init_worker


def _init_worker(model_dir):
    """Process-pool initializer: one torch thread and one skeleton per worker."""
    global _SKELETON
    import torch

    torch.set_num_threads(1)
    from kinetic_augment.body_model.skeleton import SMPLXSkeleton

    _SKELETON = SMPLXSkeleton(model_dir)


def _fit_one(cid, cache, skeleton, model_dir, window):
    """Fit one clip. Returns (cid, (fits, fps, seed, n_frames, seconds), error)."""
    from kinetic_augment.body_model.hand_observations import load_hand_clip
    from kinetic_augment.generation.checks import SeedContext
    from kinetic_augment.generation.fitting import FrameFitter
    from kinetic_augment.generation.frames import frames_from_hand_clip

    clip = load_hand_clip(cache / f"{cid}_hands.npz")
    frames = frames_from_hand_clip(clip)
    start = time.time()
    try:
        fitter = FrameFitter.for_frames(frames, model_dir=model_dir, skeleton=skeleton)
        fits = [fitter.fit_window(frames[: t + 1], window) for t in range(len(frames))]
    except Exception as exc:  # one bad clip must not end a long run
        return cid, None, f"FAILED {type(exc).__name__}: {exc}"
    seed = SeedContext.from_frames(frames[:SEED_FRAMES])
    return cid, (fits, float(clip.fps), seed, len(frames), time.time() - start), None


def _pool_job(job):
    cid, cache, model_dir, window = job
    return _fit_one(cid, cache, _SKELETON, model_dir, window)


def _cache_path(fits_cache, cid):
    return None if fits_cache is None else Path(fits_cache) / f"{cid}.pkl"


def _fit_clips(ids, cache, skeleton, model_dir, label, window, workers=1, fits_cache=None):
    """Fit every frame of each clip with a window of preceding frames, as the loop does.

    Clips found in ``fits_cache`` (a pickle of ``(fits, fps, seed_context)`` per clip) are not
    refitted; fresh fits are written there. With ``workers`` > 1 the missing clips are fitted in a
    process pool (one torch thread per worker); order and log lines match the serial run.
    Returns (fits per clip, fps per clip, seed contexts, kept ids, frames, fit seconds,
    frames fitted).
    """
    cached = {}
    for cid in ids:
        path = _cache_path(fits_cache, cid)
        if path is not None and path.exists():
            try:
                with open(path, "rb") as fh:
                    fits, fps, seed = pickle.load(fh)
            except Exception as exc:  # truncated by an interrupted run: refit and overwrite
                print(
                    f"[{label}] {cid}: unreadable cache ({type(exc).__name__}), refitting",
                    flush=True,
                )
                continue
            cached[cid] = (fits, fps, seed, len(fits), 0.0)
    todo = [cid for cid in ids if cid not in cached]
    if workers > 1 and len(todo) > 1:
        from concurrent.futures import ProcessPoolExecutor

        jobs = [(cid, cache, model_dir, window) for cid in todo]
        pool = ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(model_dir,))
        fitted = pool.map(_pool_job, jobs)
    else:
        pool = None
        fitted = (_fit_one(cid, cache, skeleton, model_dir, window) for cid in todo)
    fits_all, fps_all, seeds, kept, n_frames, seconds, n_fitted = [], [], [], [], 0, 0.0, 0
    try:
        for i, cid in enumerate(ids, 1):
            if cid in cached:
                res, err, fresh = cached[cid], None, False
            else:
                _, res, err = next(fitted)
                fresh = True
            if res is None:
                print(f"[{label} {i}/{len(ids)}] {cid}: {err}", flush=True)
                continue
            fits, fps, seed, n, took = res
            if fresh and fits_cache is not None:
                path = _cache_path(fits_cache, cid)
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
                with open(tmp, "wb") as fh:
                    pickle.dump((fits, fps, seed), fh)
                os.replace(tmp, path)
            fits_all.append(fits)
            fps_all.append(fps)
            seeds.append(seed)
            kept.append(cid)
            n_frames += n
            if fresh:
                seconds += took
                n_fitted += n
            note = "cached" if not fresh else f"{took:.1f} s"
            print(f"[{label} {i}/{len(ids)}] {cid}: {n} frames, {note}", flush=True)
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
    return fits_all, fps_all, seeds, kept, n_frames, seconds, n_fitted


def _signers_of(ids, csv_path):
    """Signer per clip id; a clip missing from the CSV is its own signer."""
    signer_of = {}
    with open(csv_path, newline="") as fh:
        for row in csv.DictReader(fh):
            signer_of[row["clip_id"]] = row["signer_id"]
    return [signer_of.get(c) or f"clip:{c}" for c in ids]


def build_parser():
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
    ap.add_argument("--workers", type=int, default=1, help="processes for fitting clips")
    ap.add_argument(
        "--fits-cache",
        type=Path,
        default=None,
        help="per-clip fits pickles (default: data/generation_cache/fits_w{window})",
    )
    ap.add_argument(
        "--cv-target",
        type=float,
        default=0.015,
        help="out-of-fold false-positive rate the angle margin must reach",
    )
    ap.add_argument("--folds", type=int, default=5, help="signer-grouped CV folds")
    return ap


def main() -> None:
    args = build_parser().parse_args()

    from kinetic_augment.body_model.skeleton import SMPLXSkeleton
    from kinetic_augment.generation.angles import bone_axes
    from kinetic_augment.generation.calibration import (
        calibrate_budget,
        false_positive_rate,
        handwritten_exceedances,
        select_angle_margin,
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
    fits_cache = args.fits_cache or args.cache / f"fits_w{args.window}"
    kw = dict(window=args.window, workers=args.workers, fits_cache=fits_cache)
    c_fits, c_fps, c_seeds, c_ids, c_n, c_s, c_nf = _fit_clips(
        calib_ids, args.cache, skeleton, args.model_dir, "calib", **kw
    )
    h_fits, h_fps, h_seeds, h_ids, h_n, h_s, h_nf = _fit_clips(
        held_ids, args.cache, skeleton, args.model_dir, "held", **kw
    )

    signers = _signers_of(c_ids, args.csv)
    angle_margin, cv = select_angle_margin(
        c_fits,
        c_fps,
        axes,
        c_seeds,
        signers,
        budget=args.budget,
        target=args.cv_target,
        folds=args.folds,
        window=args.window,
    )
    for g, r in cv.items():
        print(f"cv angle_margin {g}: out-of-fold rate {r['oof_rate']:.4f}", flush=True)
    print(f"chosen angle_margin: {angle_margin}", flush=True)
    limits = calibrate_budget(
        c_fits,
        c_fps,
        axes,
        c_seeds,
        budget=args.budget,
        window=args.window,
        angle_margin=angle_margin,
    )
    fp = false_positive_rate(h_fits, h_fps, limits, h_seeds) if h_fits else None
    limits.meta["fp_rate"] = None if fp is None else fp["rate"]
    limits.meta["held_out_signers"] = list(held_signers)
    limits.meta["seed"] = args.seed
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_limits(limits, args.out)

    total_frames, total_s = c_nf + h_nf, c_s + h_s  # fresh fits only; cached clips cost no time
    report = {
        "calibration_clips": c_ids,
        "held_out_clips": h_ids,
        "held_out_signers": list(held_signers),
        "frames": {"calibration": c_n, "held_out": h_n},
        "seconds_per_frame": total_s / total_frames if total_frames else None,
        "false_positive_held_out": fp,
        "angle_margin": angle_margin,
        "cv": {str(g): r for g, r in cv.items()},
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
