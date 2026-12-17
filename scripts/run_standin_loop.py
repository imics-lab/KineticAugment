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

from kinetic_augment.body_model.hand_observations import load_hand_clip  # noqa: E402
from kinetic_augment.generation.frames import (  # noqa: E402
    frames_from_hand_clip,
    hand_clip_with_frames,
)
from kinetic_augment.generation.metrics import motion_jitter, summarize  # noqa: E402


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


def _num(x) -> Optional[float]:
    """`x` as a float, or None when missing or not finite."""
    return float(x) if isinstance(x, (int, float)) and math.isfinite(x) else None


def clip_seed(seed: int, cid) -> int:
    """Per-clip stand-in seed: differs between clips, identical across modes for one clip."""
    return int(seed) * 100003 + int(cid)


def target_flags(summary: dict) -> dict:
    """Phase 1 targets for one mode's pooled summary; None means "not measured"."""
    from kinetic_augment.generation.standin import DETECTABLE_FINGER_JOINTS, MAGNITUDES

    fp = _num(summary.get("fp_rate"))
    recall, mpjpe = summary.get("recall", {}), summary.get("mpjpe", {})
    top, mp = {}, {}
    for kind, mags in MAGNITUDES.items():
        mag = max(mags)
        r = _num(recall.get(kind, {}).get(mag))
        top[kind] = {"magnitude": mag, "value": r, "ge_0.90": None if r is None else r >= 0.90}
        m = mpjpe.get(kind, {})
        before, after = _num(m.get("before")), _num(m.get("after"))
        mp[kind] = None if before is None or after is None else after < before
    return {
        "fp_rate_le_0.01": None if fp is None else fp <= 0.01,
        "recall_at_largest_magnitude": top,
        "mpjpe_after_lt_before": mp,
        # Recall for these kinds is partly true by construction: the stand-in draws only
        # damage the checker can see.
        "draws_restricted": {
            "angle_violation": "swing_u/swing_v only (twist unobservable)",
            "finger_violation": (
                f"DETECTABLE_FINGER_JOINTS {list(DETECTABLE_FINGER_JOINTS)}, chosen on clip "
                "01988 with self-calibrated limits"
            ),
        },
    }


def _new_state(modes) -> dict:
    return {m: {"logs": [], "jitter": [], "per_clip": {}, "clips": []} for m in modes}


def _report(args, modes, skipped, state, fit_spf) -> dict:
    report: Dict = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "clips_skipped": skipped,
        "fit_seconds_per_frame": fit_spf,
        "jitter_weighting": "per-clip mean",
    }
    for mode in modes:
        st = state[mode]
        if not st["logs"]:
            report[mode] = None
            continue
        pooled = summarize(st["logs"])
        jit = [(a, b) for a, b in st["jitter"] if math.isfinite(a) and math.isfinite(b)]
        report[mode] = dict(pooled)
        report[mode]["clips_run"] = list(st["clips"])
        report[mode]["motion_jitter"] = {
            "output_mean": float(np.mean([a for a, _ in jit])) if jit else None,
            "source_mean": float(np.mean([b for _, b in jit])) if jit else None,
            "clips": len(jit),
        }
        report[mode]["per_clip"] = st["per_clip"]
        report[mode]["targets"] = target_flags(pooled)
    return _clean(report)


def _write_report(path: Path, report: dict) -> None:
    path.write_text(json.dumps(report, indent=2, allow_nan=False))


def rebuild_report(args, modes) -> None:
    """Recompute standin_report.json from the logs and outputs already in --out (no refit)."""
    state = _new_state(modes)
    for mode in modes:
        suffix = f"_{mode}_log.json"
        ids = sorted(p.name[: -len(suffix)] for p in args.out.glob(f"*{suffix}"))
        if args.clips is not None:
            ids = [c for c in ids if c in args.clips]
        for cid in ids:
            log = json.loads((args.out / f"{cid}{suffix}").read_text())
            out = load_hand_clip(args.out / f"{cid}_{mode}_hands.npz")
            out_frames = frames_from_hand_clip(out)
            src_frames = frames_from_hand_clip(load_hand_clip(args.cache / f"{cid}_hands.npz"))
            start = 0
            if args.max_frames is not None:
                start = next((t for t, f in enumerate(src_frames) if f.hand_valid.any()), 0)
            src_frames = src_frames[start : start + len(out_frames)]
            fps = float(out.fps)
            st = state[mode]
            st["logs"].extend(log)
            st["jitter"].append((motion_jitter(out_frames, fps), motion_jitter(src_frames, fps)))
            st["per_clip"][cid] = summarize(log)
            st["clips"].append(cid)
    report_path = args.out / "standin_report.json"
    old = json.loads(report_path.read_text()) if report_path.exists() else {}
    report = _report(
        args, modes, old.get("clips_skipped", {}), state, old.get("fit_seconds_per_frame")
    )
    _write_report(report_path, report)
    print(f"Rebuilt {report_path}", flush=True)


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
    ap.add_argument(
        "--rebuild-report",
        action="store_true",
        help="recompute standin_report.json from the logs and outputs in --out, without refitting",
    )
    args = ap.parse_args(argv)
    modes = ["teacher", "free"] if args.mode == "both" else [args.mode]

    if args.rebuild_report:
        rebuild_report(args, modes)
        return

    from kinetic_augment.body_model.hand_observations import save_hand_clip
    from kinetic_augment.body_model.skeleton import SMPLXSkeleton
    from kinetic_augment.generation.checks import load_limits
    from kinetic_augment.generation.fitting import FrameFitter
    from kinetic_augment.generation.fixers import ProjectClampFixer
    from kinetic_augment.generation.loop import run_loop
    from kinetic_augment.generation.standin import StandInGenerator

    limits = load_limits(args.limits)
    ids = args.clips
    if ids is None:
        signers = limits.meta.get("held_out_signers")
        if not signers:
            raise SystemExit(f"{args.limits} has no meta.held_out_signers; pass --clips")
        ids = held_out_clip_ids(args.cache, args.csv, signers)
    ids = pick_clips(ids, args.max_clips, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"{len(ids)} clips, modes {modes}", flush=True)

    skeleton = SMPLXSkeleton(args.model_dir)
    state = _new_state(modes)
    skipped, fit_seconds, n_fit_frames = {}, 0.0, 0
    report_path = args.out / "standin_report.json"

    def _fresh_report():
        fit_spf = fit_seconds / n_fit_frames if n_fit_frames else None
        return _report(args, modes, skipped, state, fit_spf)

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
                gen = StandInGenerator(
                    frames, fits, fitter, limits, clip_seed(args.seed, cid), args.p
                )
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
                state[mode]["clips"].append(cid)
                print(
                    f"[{i}/{len(ids)}] {cid} {mode}: {len(frames)} frames, {took:.1f} s",
                    flush=True,
                )
        except Exception as exc:  # one bad clip must not end a long run
            skipped[cid] = f"{type(exc).__name__}: {exc}"
            print(f"[{i}/{len(ids)}] {cid}: FAILED {skipped[cid]}", flush=True)
        _write_report(report_path, _fresh_report())

    _write_report(report_path, _fresh_report())
    print(f"Wrote {report_path}", flush=True)


if __name__ == "__main__":
    main()
