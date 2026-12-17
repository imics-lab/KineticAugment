#!/usr/bin/env python3
"""
Phase 2b comparison: generators x fixers on held-out signers, free-running.

Configurations (``--configs``, comma separated): old_none (next-frame model, no fixer), new_none
(chunk model, no fixer), new_A, new_Aplus (smoothed A), new_B (resample), new_C (guided).
Every clip is seeded with its first 16 real frames and generated to the clip's length in free
mode with windowed fits (``run_loop(k=16, mode="free", window=8)``). Real clips run through the same
windowed checks as the reference row.

Per clip and config this writes ``<out>/<config>/<clip>_gen_hands.npz`` and ``<clip>.json`` (a
clip with a JSON is skipped on re-run). ``comparison_report.json`` pools them per config.

Usage:
    python scripts/run_fixer_comparison.py
    python scripts/run_fixer_comparison.py --max-clips 1 --configs new_none,new_Aplus
"""

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from rollout_next_frame import arm_growth, bone_cv  # noqa: E402
from run_standin_loop import _clean, clip_seed, held_out_clip_ids, pick_clips  # noqa: E402
from train_next_frame import split_clips  # noqa: E402

ALL_CONFIGS = ["old_none", "new_none", "new_A", "new_Aplus", "new_B", "new_C"]
K = 16  # seed frames
WINDOW = 8
ARM_LANDMARKS = [11, 12, 13, 14, 15, 16]


def parse_configs(text: str) -> List[str]:
    names = [s.strip() for s in text.split(",") if s.strip()]
    bad = [n for n in names if n not in ALL_CONFIGS]
    if bad or not names:
        raise argparse.ArgumentTypeError(f"unknown configs {bad}; choose from {ALL_CONFIGS}")
    return names


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cache", type=Path, default=Path("data/generation_cache"))
    ap.add_argument("--csv", type=Path, default=Path("data/wlasl/clip_glosses.csv"))
    ap.add_argument("--limits", type=Path, default=Path("configs/generation_limits_v2.yaml"))
    ap.add_argument("--plausibility", type=Path, default=Path("configs/plausibility_limits.yaml"))
    ap.add_argument(
        "--chunk-model", type=Path, default=Path("data/generation_cache/model/chunk_model.pt")
    )
    ap.add_argument(
        "--old-model", type=Path, default=Path("data/generation_cache/model/next_frame.pt")
    )
    ap.add_argument("--out", type=Path, default=Path("data/generation_cache/phase2b"))
    ap.add_argument("--configs", type=parse_configs, default=list(ALL_CONFIGS))
    ap.add_argument("--max-clips", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--guide-scale", type=float, default=1.0)
    ap.add_argument("--model-dir", default="models")
    ap.add_argument("--left-handed", type=Path, default=Path("configs/left_handed_signers.yaml"))
    ap.add_argument(
        "--no-real",
        action="store_true",
        help="skip the real-clip reference row (lets parallel runs split the configs)",
    )
    ap.add_argument(
        "--noise-scale", type=float, default=1.0, help="chunk sampler per-step noise multiplier"
    )
    ap.add_argument(
        "--persistent-noise",
        action="store_true",
        help="chunk generator reuses one noise pattern per seed every frame",
    )
    ap.add_argument(
        "--noise-drift",
        type=float,
        default=None,
        help="chunk generator drifts its noise pattern by this fresh fraction per frame (0-1)",
    )
    return ap


def load_right_handed(path: Path, left_handed: bool) -> List:
    """Frames of a cached clip, mirrored back to a right dominant hand for left-handed signers."""
    from kinetic_augment.body_model.hand_observations import load_hand_clip
    from kinetic_augment.generation.chunk_diffusion import to_right_handed
    from kinetic_augment.generation.frames import frames_from_hand_clip

    return to_right_handed(frames_from_hand_clip(load_hand_clip(path)), left_handed)


# ---------------------------------------------------------------- metric helpers


def arm_track(frames) -> np.ndarray:
    """(T, 6, 3) landmarks 11-16 relative to the shoulder midpoint; NaN where invalid."""
    body = np.stack([f.body for f in frames]).astype(np.float64)
    valid = np.stack([f.body_valid for f in frames])
    body = np.where(valid[..., None], body, np.nan)
    mid = 0.5 * (body[:, 11] + body[:, 12])
    return body[:, ARM_LANDMARKS] - mid[:, None, :]


def dtw_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Dynamic-time-warping distance between (T, ...) sequences, normalised by T_a + T_b.

    Frame cost is the Euclidean distance over the flattened frame; NaN coordinates are zeroed
    after filling from the nearest earlier frame (zeros if none).
    """
    a, b = _fill(a), _fill(b)
    cost = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
    n, m = cost.shape
    acc = np.full((n + 1, m + 1), np.inf)
    acc[0, 0] = 0.0
    for i in range(1, n + 1):
        row, prev, c = acc[i], acc[i - 1], cost[i - 1]
        for j in range(1, m + 1):
            row[j] = c[j - 1] + min(prev[j], prev[j - 1], row[j - 1])
    return float(acc[n, m] / (n + m))


def _fill(x: np.ndarray) -> np.ndarray:
    x = np.array(x, dtype=np.float64).reshape(len(x), -1)
    last = np.zeros(x.shape[1])
    for t in range(len(x)):
        bad = ~np.isfinite(x[t])
        x[t, bad] = last[bad]
        last = x[t].copy()
    return x


def flicker_count(frames, k: int) -> int:
    """Hand presence changes (either hand) over frames[k-1:], counting the step into frame k."""
    pres = np.stack([f.hand_valid for f in frames[k - 1 :]]).astype(int)
    return int(np.abs(np.diff(pres, axis=0)).sum()) if len(pres) > 1 else 0


def nearest_training_dtw(frames, k: int, train_tracks: List[np.ndarray]) -> Optional[float]:
    """Smallest DTW between this clip's generated part (frames[k:]) and any training track."""
    if not train_tracks or len(frames) <= k:
        return None
    gen = arm_track(frames[k:])
    return float(min(dtw_distance(gen, t) for t in train_tracks))


def pool_rows(rows: List[dict]) -> dict:
    """Pool per-clip rows (see ``clip_row``) into one config's report entry."""

    def mean(key):
        v = [r[key] for r in rows if r.get(key) is not None and np.isfinite(r[key])]
        return float(np.mean(v)) if v else None

    def ratio(num, den):
        d = sum(r[den] for r in rows)
        return sum(r[num] for r in rows) / d if d else None

    fixes = sum(r["fixes"] for r in rows)
    flagged_by_kind: Counter = Counter()
    failed_by_kind: Counter = Counter()
    for r in rows:
        for e in r.get("flagged_frames") or []:
            kinds = set(e["kinds"])
            flagged_by_kind.update(kinds)
            if not e["passes_after_fix"]:
                failed_by_kind.update(kinds)
    tries_n = sum(r["tries_n"] for r in rows)
    return {
        "clips": len(rows),
        "frames_checked": sum(r["checked"] for r in rows),
        "raw_flag_rate": ratio("flagged", "checked"),
        "after_fix_failure_rate": ratio("failed_after", "checked"),
        "flagged_frames_by_kind": dict(flagged_by_kind),
        "after_fix_failures_by_kind": dict(failed_by_kind),
        "fixes_per_clip": fixes / len(rows) if rows else None,
        "jitter": mean("jitter"),
        "bone_cv": mean("bone_cv"),
        "arm_growth": mean("arm_growth"),
        "hand_present": mean("hand_present"),
        "flicker_per_clip": mean("flicker"),
        "seconds_per_frame": ratio("seconds", "n_generated"),
        "nearest_train_dtw": mean("dtw"),
        "mean_tries": (sum(r["tries_sum"] for r in rows) / tries_n) if tries_n else None,
        "fallback_share": ratio("fallbacks", "fixes") if fixes else None,
    }


def clip_row(cid, gloss, frames, k, fps, checked, flagged, failed_after, fixes, seconds, extra):
    """One per-clip result row (also the JSON written to disk)."""
    return {
        "clip": cid,
        "gloss": gloss,
        "fps": fps,
        "n_generated": len(frames) - k,
        "checked": checked,
        "flagged": flagged,
        "failed_after": failed_after,
        "fixes": fixes,
        "seconds": seconds,
        "jitter": None,
        "bone_cv": bone_cv(frames[k:]),
        "arm_growth": arm_growth(frames[k - 1 :]),
        "hand_present": float(np.mean([f.hand_valid for f in frames[k:]])),
        "flicker": flicker_count(frames, k),
        "tries_sum": 0,
        "tries_n": 0,
        "fallbacks": 0,
        **extra,
    }


def flagged_frames(log: List[dict]) -> List[dict]:
    """Per flagged frame: ``t``, violation ``kinds`` and ``joints``, and ``passes_after_fix``."""
    out = []
    for e in log:
        if e["unchecked"] or not e["violations"]:
            continue
        out.append(
            {
                "t": e["t"],
                "kinds": sorted({v["kind"] for v in e["violations"]}),
                "joints": sorted({int(v["joint"]) for v in e["violations"]}),
                "passes_after_fix": e["passes_after_fix"],
            }
        )
    return out


def log_counts(log: List[dict], track_fixes: bool):
    """(checked, flagged, failed_after, fixes, seconds) from a loop log."""
    checked = [e for e in log if not e["unchecked"]]
    flagged = [e for e in checked if e["violations"]]
    failed = [e for e in flagged if not e["passes_after_fix"]]
    fixes = len(flagged) if track_fixes else 0
    return len(checked), len(flagged), len(failed), fixes, sum(e["seconds"] for e in log)


# ---------------------------------------------------------------- run


class IdentityFixer:
    """Fixer for the no-fixer configurations: returns the frame unchanged."""

    def fix(self, frame, fit, violations, history, dt, *, frames=None, t=None):
        return frame


class RecordingFixer:
    """Delegates to ``inner`` and records its per-call ``last_tries`` / ``last_used_fallback``."""

    def __init__(self, inner):
        self.inner = inner
        self.tries: List[int] = []
        self.fallbacks: List[bool] = []

    def fix(self, frame, fit, violations, history, dt, *, frames=None, t=None):
        out = self.inner.fix(frame, fit, violations, history, dt, frames=frames, t=t)
        if hasattr(self.inner, "last_tries"):
            self.tries.append(int(self.inner.last_tries))
        if hasattr(self.inner, "last_used_fallback"):
            self.fallbacks.append(bool(self.inner.last_used_fallback))
        return out


def windowed_real_check(real, fitter, limits, fps, k, window, seed):
    """(checked, flagged) over real[k:] with the loop's windowed fits and seed context."""
    from kinetic_augment.generation.checks import check_frame

    hist = [fitter.fit_window(real[: i + 1], window) for i in range(k)]
    checked = flagged = 0
    for t in range(k, len(real)):
        fit = fitter.fit_window(real[: t + 1], window)
        if fit.body_ok or fit.hand_ok.any():
            checked += 1
            flagged += bool(check_frame(fit, hist, 1.0 / fps, limits, seed))
        hist.append(fit)
    return checked, flagged


def get_plausibility(args, train_rows, lefties=frozenset()):
    """Load the fixer-C limits, or calibrate them on the (right-handed) training clips."""
    from kinetic_augment.body_model.hand_observations import load_hand_clip
    from kinetic_augment.generation.plausibility import PlausibilityLimits, calibrate_plausibility

    if args.plausibility.exists():
        return PlausibilityLimits.load(args.plausibility)
    clips, fps = [], []
    for r in train_rows:
        path = args.cache / f"{r['clip_id']}_hands.npz"
        clips.append(load_right_handed(path, r["signer_id"] in lefties))
        fps.append(float(load_hand_clip(path).fps))
    plaus = calibrate_plausibility(clips, fps)
    plaus.meta["right_handed"] = True
    args.plausibility.parent.mkdir(parents=True, exist_ok=True)
    plaus.save(args.plausibility)
    print(f"Calibrated plausibility limits on {len(clips)} train clips -> {args.plausibility}")
    return plaus


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)

    from kinetic_augment.body_model.hand_observations import load_hand_clip, save_hand_clip
    from kinetic_augment.body_model.skeleton import SMPLXSkeleton
    from kinetic_augment.generation.checks import SeedContext, load_limits
    from kinetic_augment.generation.chunk_diffusion import (
        ChunkBundle,
        ChunkDiffusionGenerator,
    )
    from kinetic_augment.generation.diffusion import DiffusionGenerator, ModelBundle
    from kinetic_augment.generation.fitting import FrameFitter
    from kinetic_augment.generation.fixers import (
        GuidedFixer,
        ProjectClampFixer,
        ResampleFixer,
        SmoothProjectClampFixer,
    )
    from kinetic_augment.generation.frames import frames_from_hand_clip, hand_clip_with_frames
    from kinetic_augment.generation.loop import run_loop
    from kinetic_augment.generation.metrics import motion_jitter

    limits = load_limits(args.limits)
    signers = limits.meta["held_out_signers"]
    with open(args.csv, newline="") as fh:
        rows_all = list(csv.DictReader(fh))
    gloss_of = {r["clip_id"]: r["gloss"] for r in rows_all}
    signer_of = {r["clip_id"]: r["signer_id"] for r in rows_all}
    from kinetic_augment.generation.chunk_diffusion import load_left_handed_signers

    lefties = load_left_handed_signers(args.left_handed)
    roles = split_clips(args.csv, signers, args.cache)
    train_rows = roles["train"]
    ids = pick_clips(held_out_clip_ids(args.cache, args.csv, signers), args.max_clips, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    cfgs = list(args.configs)
    old = ModelBundle.load(args.old_model) if "old_none" in cfgs else None
    need_new = any(c.startswith("new_") for c in cfgs)
    new = ChunkBundle.load(args.chunk_model) if need_new else None
    plaus = get_plausibility(args, train_rows, lefties) if "new_C" in cfgs or need_new else None
    skeleton = SMPLXSkeleton(args.model_dir)

    train_tracks: Dict[str, List[np.ndarray]] = {}

    def tracks_for(gloss: str) -> List[np.ndarray]:
        if gloss not in train_tracks:
            train_tracks[gloss] = [
                arm_track(
                    load_right_handed(
                        args.cache / f"{r['clip_id']}_hands.npz", r["signer_id"] in lefties
                    )
                )
                for r in train_rows
                if r["gloss"] == gloss
            ]
        return train_tracks[gloss]

    for i, cid in enumerate(ids, 1):
        rows_to_run = cfgs if args.no_real else ["real"] + cfgs
        todo = [c for c in rows_to_run if not (args.out / c / f"{cid}.json").exists()]
        if not todo:
            continue
        clip = load_hand_clip(args.cache / f"{cid}_hands.npz")
        real = load_right_handed(args.cache / f"{cid}_hands.npz", signer_of[cid] in lefties)
        gloss = gloss_of[cid]
        if len(real) < K + 1:
            print(f"[{i}/{len(ids)}] {cid}: skipped (shorter than {K + 1} frames)", flush=True)
            continue
        fps = float(clip.fps)
        seed_ctx = SeedContext.from_frames(real[:K])
        fitter = FrameFitter.for_frames(real[:K], model_dir=args.model_dir, skeleton=skeleton)
        tracks = tracks_for(gloss)

        def write(cfg, frames, row):
            d = args.out / cfg
            d.mkdir(parents=True, exist_ok=True)
            save_hand_clip(d / f"{cid}_gen_hands.npz", hand_clip_with_frames(clip, frames))
            row["jitter"] = motion_jitter(frames[K:], fps)
            row["dtw"] = nearest_training_dtw(frames, K, tracks)
            (d / f"{cid}.json").write_text(json.dumps(_clean(row)))

        for cfg in todo:
            t0 = time.perf_counter()
            if cfg == "real":
                checked, flagged = windowed_real_check(
                    real, fitter, limits, fps, K, WINDOW, seed_ctx
                )
                row = clip_row(cid, gloss, real, K, fps, checked, flagged, flagged, 0, 0.0, {})
                write(cfg, real, row)
                print(f"[{i}/{len(ids)}] {cid} real: {flagged}/{checked} flagged", flush=True)
                continue
            seed = clip_seed(args.seed, cid)
            try:
                if cfg == "old_none":
                    gen = DiffusionGenerator(old, gloss, seed=seed)
                else:
                    gen = ChunkDiffusionGenerator(
                        new,
                        gloss,
                        len(real),
                        seed=seed,
                        noise_scale=args.noise_scale,
                        persistent_noise=args.persistent_noise,
                        noise_drift=args.noise_drift,
                    )
            except ValueError as exc:  # gloss not in the model's vocabulary
                print(f"[{i}/{len(ids)}] {cid} {cfg}: skipped ({exc})", flush=True)
                continue
            a_plus = SmoothProjectClampFixer(fitter, limits, seed_ctx)
            if cfg.endswith("_none"):
                fixer = IdentityFixer()
            elif cfg == "new_A":
                fixer = ProjectClampFixer(fitter, limits)
            elif cfg == "new_Aplus":
                fixer = a_plus
            elif cfg == "new_B":
                fixer = ResampleFixer(gen, fitter, limits, a_plus, seed=seed_ctx, window=WINDOW)
            else:
                fixer = GuidedFixer(
                    gen,
                    fitter,
                    limits,
                    plaus,
                    a_plus,
                    guide_scale=args.guide_scale,
                    seed=seed_ctx,
                    window=WINDOW,
                )
            rec = RecordingFixer(fixer)
            res = run_loop(
                gen,
                fitter,
                limits,
                rec,
                real,
                fps,
                k=K,
                mode="free",
                window=WINDOW,
                seed_context=seed_ctx,
            )
            counts = log_counts(res.log, track_fixes=not cfg.endswith("_none"))
            row = clip_row(
                cid, gloss, res.frames, K, fps, *counts, {"flagged_frames": flagged_frames(res.log)}
            )
            row["tries_sum"], row["tries_n"] = sum(rec.tries), len(rec.tries)
            row["fallbacks"] = sum(rec.fallbacks)
            write(cfg, res.frames, row)
            print(
                f"[{i}/{len(ids)}] {cid} {cfg}: flagged {counts[1]}/{counts[0]}, "
                f"failed after {counts[2]}, {counts[4] / max(len(res.log), 1):.2f} s/frame "
                f"({time.perf_counter() - t0:.0f} s)",
                flush=True,
            )

    report = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "k": K,
        "window": WINDOW,
        "clips": ids,
    }
    for cfg in ["real"] + cfgs:
        rows = [json.loads(p.read_text()) for p in sorted((args.out / cfg).glob("*.json"))]
        rows = [r for r in rows if r["clip"] in ids]
        report[cfg] = {**pool_rows(rows), "per_clip": rows} if rows else None
    (args.out / "comparison_report.json").write_text(json.dumps(_clean(report), indent=1))
    print(
        json.dumps(
            _clean(
                {
                    c: report[c] and {k2: v for k2, v in report[c].items() if k2 != "per_clip"}
                    for c in ["real"] + cfgs
                }
            ),
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
