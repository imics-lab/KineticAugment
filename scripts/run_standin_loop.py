#!/usr/bin/env python3
"""
Run the stand-in generate-check-fix loop on held-out clips (Phase 1).

For each clip the source is fitted once (clean fits for the stand-in generator), then the loop runs
per mode (teacher, free) with fixer A. Writes `<clip>_<mode>_hands.npz` and `<clip>_<mode>_log.json`
per clip and mode, and `standin_report.json` (rewritten after every clip, so a long run is
observable and partial results survive): `summarize` over all logs per mode, motion jitter of the
output against the source, per-clip summaries and the Phase 1 target flags.

Usage:
    python scripts/run_standin_loop.py
    python scripts/run_standin_loop.py --max-clips 3 --mode teacher --seed 0
"""

import argparse
import csv
import dataclasses
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def pick_clips(ids: List[str], max_clips: Optional[int], seed: int) -> List[str]:
    """Sorted ids; with `max_clips`, the first N after a seeded shuffle of the sorted ids."""
    ids = sorted(ids)
    if max_clips is None:
        return ids
    order = np.random.default_rng(seed).permutation(len(ids))
    return [ids[i] for i in order[:max_clips]]


def held_out_clip_ids(cache: Path, csv_path: Path, signers: List[str]) -> List[str]:
    """Cached clip ids whose signer is in `signers`."""
    wanted = {str(s) for s in signers}
    with open(csv_path, newline="") as fh:
        signer_of = {r["clip_id"]: r["signer_id"] for r in csv.DictReader(fh)}
    cached = (p.name[: -len("_hands.npz")] for p in cache.glob("*_hands.npz"))
    return sorted(c for c in cached if signer_of.get(c) in wanted)


def trim_clip(clip, start: int, stop: int):
    """Copy of `clip` restricted to frames [start, stop) (arrays whose first axis is time)."""
    n = len(clip.pose_world)
    changes = {}
    for f in dataclasses.fields(clip):
        v = getattr(clip, f.name)
        if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == n:
            changes[f.name] = v[start:stop]
    return dataclasses.replace(clip, **changes)


def _clean(obj):
    """JSON-safe copy: NaN to None, numpy scalars to Python, keys to str."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def target_flags(summary: dict) -> dict:
    """Phase 1 targets for one mode's pooled summary."""
    recall = summary["recall"]
    fp = summary["fp_rate"]
    top = {k: v[max(v)] for k, v in recall.items() if v}
    mp = summary["mpjpe"]
    return {
        "fp_rate_le_0.01": bool(fp <= 0.01) if fp == fp else None,
        "recall_at_largest_magnitude": {
            k: {"value": r, "ge_0.90": bool(r >= 0.90) if r == r else None} for k, r in top.items()
        },
        "mpjpe_after_lt_before": {
            k: bool(m["after"] < m["before"]) if m["after"] == m["after"] else None
            for k, m in mp.items()
        },
    }


def _report(args, modes, clips_run, skipped, state, fit_seconds, n_fit_frames) -> dict:
    from kinetic_augment.generation.metrics import summarize

    report: Dict = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "clips_run": clips_run,
        "clips_skipped": skipped,
        "fit_seconds_per_frame": fit_seconds / n_fit_frames if n_fit_frames else None,
    }
    for mode in modes:
        st = state[mode]
        pooled = summarize(st["logs"]) if st["logs"] else None
        jit = [j for j in st["jitter"] if j == j]
        report[mode] = None if pooled is None else dict(pooled)
        if pooled is not None:
            report[mode]["seconds_per_frame"] = pooled["seconds_per_frame"]
            report[mode]["motion_jitter"] = {
                "output_mean": float(np.mean([a for a, _ in jit])) if jit else None,
                "source_mean": float(np.mean([b for _, b in jit])) if jit else None,
            }
            report[mode]["per_clip"] = st["per_clip"]
            report[mode]["targets"] = target_flags(pooled)
    return _clean(report)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cache", type=Path, default=Path("data/generation_cache"))
    ap.add_argument("--limits", type=Path, default=Path("configs/generation_limits.yaml"))
    ap.add_argument("--csv", type=Path, default=Path("data/wlasl/clip_glosses.csv"))
    ap.add_argument("--clips", nargs="+", default=None, help="default: held-out signers' clips")
    ap.add_argument("--mode", choices=("teacher", "free", "both"), default="both")
    ap.add_argument("--p", type=float, default=0.2)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("data/generation_cache/standin/"))
    ap.add_argument("--max-clips", type=int, default=None)
    ap.add_argument(
        "--max-frames", type=int, default=None, help="start at the first hand frame, keep N frames"
    )
    ap.add_argument("--model-dir", default="models")
    args = ap.parse_args(argv)

    from kinetic_augment.body_model.hand_observations import load_hand_clip, save_hand_clip
    from kinetic_augment.body_model.skeleton import SMPLXSkeleton
    from kinetic_augment.generation.checks import load_limits
    from kinetic_augment.generation.fitting import FrameFitter
    from kinetic_augment.generation.fixers import ProjectClampFixer
    from kinetic_augment.generation.frames import frames_from_hand_clip, hand_clip_with_frames
    from kinetic_augment.generation.loop import run_loop
    from kinetic_augment.generation.metrics import motion_jitter, summarize
    from kinetic_augment.generation.standin import StandInGenerator

    limits = load_limits(args.limits)
    ids = args.clips
    if ids is None:
        ids = held_out_clip_ids(args.cache, args.csv, limits.meta.get("held_out_signers", []))
    ids = pick_clips(ids, args.max_clips, args.seed)
    modes = ["teacher", "free"] if args.mode == "both" else [args.mode]
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"{len(ids)} clips, modes {modes}", flush=True)

    skeleton = SMPLXSkeleton(args.model_dir)
    state = {m: {"logs": [], "jitter": [], "per_clip": {}} for m in modes}
    clips_run, skipped, fit_seconds, n_fit_frames = [], {}, 0.0, 0
    report_path = args.out / "standin_report.json"

    for i, cid in enumerate(ids, 1):
        try:
            clip = load_hand_clip(args.cache / f"{cid}_hands.npz")
            frames = frames_from_hand_clip(clip)
            if args.max_frames is not None:
                start = next((t for t, f in enumerate(frames) if f.hand_valid.any()), 0)
                clip = trim_clip(clip, start, start + args.max_frames)
                frames = frames[start : start + args.max_frames]
            if len(frames) < args.k + 1:
                skipped[cid] = "shorter than seed"
                print(f"[{i}/{len(ids)}] {cid}: skipped (shorter than seed)", flush=True)
                continue
            fps = float(clip.fps)
            t0 = time.perf_counter()
            fitter = FrameFitter.for_frames(frames[: args.k], skeleton=skeleton)
            fits = fitter.fit_clip(frames)
            fit_seconds += time.perf_counter() - t0
            n_fit_frames += len(frames)
            fixer = ProjectClampFixer(fitter, limits)
            for mode in modes:
                t0 = time.perf_counter()
                gen = StandInGenerator(frames, fits, fitter, limits, args.seed, args.p)
                res = run_loop(gen, fitter, limits, fixer, frames, fps, k=args.k, mode=mode)
                took = time.perf_counter() - t0
                if res.skipped:
                    skipped[f"{cid}:{mode}"] = res.skipped
                    print(f"[{i}/{len(ids)}] {cid} {mode}: skipped ({res.skipped})", flush=True)
                    continue
                save_hand_clip(
                    args.out / f"{cid}_{mode}_hands.npz", hand_clip_with_frames(clip, res.frames)
                )
                (args.out / f"{cid}_{mode}_log.json").write_text(json.dumps(_clean(res.log)))
                state[mode]["logs"].extend(res.log)
                state[mode]["jitter"].append(
                    (motion_jitter(res.frames, fps), motion_jitter(frames, fps))
                )
                state[mode]["per_clip"][cid] = summarize(res.log)
                print(
                    f"[{i}/{len(ids)}] {cid} {mode}: {len(frames)} frames, {took:.1f} s",
                    flush=True,
                )
            if cid not in skipped:
                clips_run.append(cid)
        except Exception as exc:  # one bad clip must not end a long run
            skipped[cid] = f"{type(exc).__name__}: {exc}"
            print(f"[{i}/{len(ids)}] {cid}: FAILED {skipped[cid]}", flush=True)
        report = _report(args, modes, clips_run, skipped, state, fit_seconds, n_fit_frames)
        report_path.write_text(json.dumps(report, indent=2))

    report = _report(args, modes, clips_run, skipped, state, fit_seconds, n_fit_frames)
    report_path.write_text(json.dumps(report, indent=2))
    print(f"Wrote {report_path}", flush=True)


if __name__ == "__main__":
    main()
