#!/usr/bin/env python3
"""
Compare chunk diffusion models on sampling quality (no SMPL-X fitting needed).

Clip sets, loaded like scripts/train_chunk_model.py (left-handed signers mirrored back):
  val            WLASL `val` clips of signers that are not held out
  held_out_rest  clips of the held-out signers (limits file) that start and end at rest
Per model and set: noise sensitivity at steps 0/20/40 (slope of the predicted x0, the
network-only slope and the baseline sqrt(abar_s) that a network ignoring x_t would score: for
v-models the x0 slope is offset by this baseline, so judge them on the network slope), free-run
wrist path ratio generated/real (mean over clips and seeds), median first-frame jump over the
median real step, seed spread (mean pairwise right-wrist distance across seeds, metres), chunk
calibration (--seeds samples per window: error of the sample mean against the truth, mean
pairwise spread, their ratio and the energy score, in normalised space), per-signer clip counts
and the pass/fail of each criterion in
docs/superpowers/specs/2026-12-06-chunk-model-retrain-design.md. x0 models are judged on step-0
sensitivity (keeps the old model comparable); v-models on calibration (spread/error ratio).

Usage:
    python scripts/eval_chunk_model.py --models data/generation_cache/model/chunk_model.pt \\
        data/generation_cache/model/chunk_model_v2.pt --out /tmp/chunk_eval.json
"""

import argparse
import itertools
import json
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from train_next_frame import split_clips  # noqa: E402

STEPS = (0, 20, 40)
RIGHT_WRIST = 16
CRITERIA = {
    "sensitivity": "x0 models: step-0 slope >= 0.8",
    "samples": "v models: spread/error ratio 0.5-2",
    "path": "path ratio 0.8-1.2",
    "jump": "jump <= 1",
}
CALIBRATION_RANGE = (0.5, 2.0)


def _mean(xs):
    xs = [x for x in xs if np.isfinite(x)]
    return float(np.mean(xs)) if xs else float("nan")


def _fmt(x):
    return f"{x:6.2f}" if x is not None else f"{'n/a':>6s}"


def _seed_spread(runs):
    """Mean pairwise right-wrist distance between runs, over the generated frames."""
    paths = [np.asarray([f.body[RIGHT_WRIST] for f in r[1:]]) for r in runs]
    dists = [np.linalg.norm(a - b, axis=-1) for a, b in itertools.combinations(paths, 2)]
    return _mean([np.nanmean(d) for d in dists]) if dists else float("nan")


def evaluate_set(bundle, items, seeds, noise_scale=1.0, persistent_noise=False, noise_drift=None):
    """items: (gloss, frames) pairs. Returns the metrics dict for one clip set."""
    import torch

    from kinetic_augment.generation.chunk_diffusion import gather_windows, stack_clips
    from kinetic_augment.generation.chunk_eval import (
        finger_turn,
        first_frame_jump,
        free_run,
        noise_response,
        real_step,
        sample_calibration,
        wrist_path,
    )

    cfg = bundle.config
    gidx = {g: i for i, g in enumerate(bundle.glosses)}
    items = [(g, f) for g, f in items if g in gidx and len(f) >= cfg.k + cfg.horizon]
    out = {"n_clips": len(items)}
    if not items:
        return out
    data = stack_clips([f for _, f in items], [gidx[g] for g, _ in items], cfg.k, cfg.horizon)
    arr = {k: torch.as_tensor(v) for k, v in data.items()}
    starts = arr["starts"]
    if len(starts) > 256:
        starts = starts[torch.as_tensor(np.linspace(0, len(starts) - 1, 256).astype(int))]
    w = gather_windows(arr, starts, cfg.k, cfg.horizon, cfg.relative)
    idx = arr["starts"].eq(starts[:, None]).int().argmax(1)
    w["gloss"], w["progress"] = arr["gloss"][idx], arr["progress"][idx]
    resp = noise_response(bundle, w, steps=STEPS)
    sens = {k: r["x0"] for k, r in resp.items()}
    calib = sample_calibration(bundle, w, n_samples=max(2, seeds), noise_scale=noise_scale)

    ratios, spreads, jumps, steps_real, turns_gen, turns_real = [], [], [], [], [], []
    for gloss, frames in items:
        real = wrist_path(frames, cfg.k)
        runs = [
            free_run(bundle, gloss, frames, cfg.k, s, noise_scale, persistent_noise, noise_drift)
            for s in range(seeds)
        ]
        if real > 0:
            ratios += [wrist_path(r, cfg.k) / real for r in runs]
        spreads.append(_seed_spread(runs))
        jumps.append(
            first_frame_jump(
                bundle,
                gloss,
                frames,
                cfg.k,
                tuple(range(seeds)),
                noise_scale,
                persistent_noise,
                noise_drift,
            )
        )
        steps_real.append(real_step(frames, cfg.k))
        turns_real.append(finger_turn(frames, cfg.k))
        turns_gen += [finger_turn(r, cfg.k) for r in runs]
    path_ratio = _mean(ratios)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN means
        turn_real, turn_gen = float(np.nanmean(turns_real)), float(np.nanmean(turns_gen))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN medians
        jump, step = np.nanmedian(jumps), np.nanmedian(steps_real)
    jump_ratio = (
        float(jump / step) if np.isfinite(jump) and np.isfinite(step) and step > 0 else None
    )
    out.update(
        sensitivity={str(k): v for k, v in sens.items()},
        net_slope={str(k): r["net"] for k, r in resp.items()},
        baseline={str(k): r["baseline"] for k, r in resp.items()},
        calibration=calib,
        path_ratio=path_ratio,
        jump_ratio=jump_ratio,
        seed_spread=_mean(spreads),
        finger_turn={"real": turn_real, "generated": turn_gen},
        noise_scale=noise_scale,
        persistent_noise=persistent_noise,
        noise_drift=noise_drift,
    )
    lo, hi = CALIBRATION_RANGE
    first = (
        {"samples": bool(lo <= calib["ratio"] <= hi)}
        if cfg.prediction == "v"
        else {"sensitivity": bool(sens[0] >= 0.8)}
    )
    out["pass"] = {
        **first,
        "path": bool(0.8 <= path_ratio <= 1.2),
        "jump": jump_ratio is not None and jump_ratio <= 1.0,
    }
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--models", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-clips", type=int, default=40, help="per clip set (37 val clips)")
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--cache", type=Path, default=Path("data/generation_cache"))
    ap.add_argument("--csv", type=Path, default=Path("data/wlasl/clip_glosses.csv"))
    ap.add_argument("--limits", type=Path, default=Path("configs/generation_limits.yaml"))
    ap.add_argument("--left-handed", type=Path, default=Path("configs/left_handed_signers.yaml"))
    ap.add_argument(
        "--noise-scale",
        type=float,
        default=1.0,
        help="sampler per-step noise multiplier (1 = standard DDPM, 0 = starting noise only)",
    )
    ap.add_argument(
        "--persistent-noise",
        action="store_true",
        help="free runs reuse one noise pattern per seed every frame (chunk scores unaffected)",
    )
    ap.add_argument(
        "--noise-drift",
        type=float,
        default=None,
        help="free runs drift the noise pattern by this fresh fraction per frame (0-1)",
    )
    args = ap.parse_args(argv)

    from kinetic_augment.body_model.hand_observations import load_hand_clip
    from kinetic_augment.generation.checks import load_limits
    from kinetic_augment.generation.chunk_diffusion import (
        ChunkBundle,
        load_left_handed_signers,
        to_right_handed,
    )
    from kinetic_augment.generation.chunk_eval import is_rest_to_rest
    from kinetic_augment.generation.frames import frames_from_hand_clip

    held = load_limits(args.limits).meta.get("held_out_signers") or []
    roles = split_clips(args.csv, held, args.cache)
    lefties = load_left_handed_signers(args.left_handed)

    def counts(rows):
        out = {}
        for r in rows:
            out[r["signer_id"]] = out.get(r["signer_id"], 0) + 1
        return dict(sorted(out.items()))

    def load(rows):
        return [
            (
                r["gloss"],
                to_right_handed(
                    frames_from_hand_clip(load_hand_clip(args.cache / f"{r['clip_id']}_hands.npz")),
                    r["signer_id"] in lefties,
                ),
            )
            for r in rows
        ]

    val_rows = roles["val"][: args.max_clips]
    val = load(val_rows)
    rest, rest_rows = [], []
    for row in roles["test"]:  # load until enough rest-to-rest clips are found
        if len(rest) >= args.max_clips:
            break
        item = load([row])[0]
        if is_rest_to_rest(item[1]):
            rest.append(item)
            rest_rows.append(row)
    signers = {"val": counts(val_rows), "held_out_rest": counts(rest_rows)}
    sets = {"val": val, "held_out_rest": rest}

    results = {}
    for path in args.models:
        bundle = ChunkBundle.load(path)
        res = {
            name: evaluate_set(
                bundle, items, args.seeds, args.noise_scale, args.persistent_noise, args.noise_drift
            )
            for name, items in sets.items()
        }
        res["n_clips"] = {name: len(items) for name, items in sets.items()}
        res["signer_clips"] = signers
        results[str(path)] = res
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1))

    print(
        f"criteria: {CRITERIA}; sampler noise scale {args.noise_scale}, "
        f"persistent noise {args.persistent_noise}, noise drift {args.noise_drift}"
    )
    print(f"clips per signer: {signers}")
    head = f"{'model':32s} {'set':14s} {'n':>3s} {'sens0':>6s} {'sens20':>6s} {'sens40':>6s} "
    print(head + f"{'path':>6s} {'jump':>6s} {'spread':>7s}  pass")
    for path, res in results.items():
        for name in sets:
            r = res[name]
            if "sensitivity" not in r:
                print(f"{Path(path).name[:32]:32s} {name:14s} {r['n_clips']:3d}  no clips")
                continue
            s, ok = r["sensitivity"], r["pass"]
            print(
                f"{Path(path).name[:32]:32s} {name:14s} {r['n_clips']:3d} "
                f"{s['0']:6.2f} {s['20']:6.2f} {s['40']:6.2f} {r['path_ratio']:6.2f} "
                f"{_fmt(r['jump_ratio'])} {r['seed_spread']:7.4f}  "
                + " ".join(f"{k}={'ok' if v else 'FAIL'}" for k, v in ok.items())
            )
            net, base, c = r["net_slope"], r["baseline"], r["calibration"]
            print(
                f"{'':32s} {'':14s}     net slope {net['0']:.2f}/{net['20']:.2f}/{net['40']:.2f}"
                f"  baseline sqrt(abar) {base['0']:.2f}/{base['20']:.2f}/{base['40']:.2f}"
            )
            print(
                f"{'':32s} {'':14s}     chunks: mean-error {c['mean_error']:.3f} "
                f"spread {c['spread']:.3f} ratio {c['ratio']:.2f} energy {c['energy']:.3f}"
            )
            ft = r["finger_turn"]
            print(
                f"{'':32s} {'':14s}     finger turn deg/frame: generated {ft['generated']:.1f}"
                f" real {ft['real']:.1f}"
            )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
