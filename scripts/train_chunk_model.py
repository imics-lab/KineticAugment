#!/usr/bin/env python3
"""
Train the skeleton-constrained chunk diffusion model (Phase 2b generator).

Same split as scripts/train_next_frame.py: WLASL `train` minus every clip of the held-out signers
in the limits file; WLASL `val` clips of signers not held out for early stopping on validation
MSE. Clips of the left-handed signers in --left-handed are mirrored back to right-handed on load,
so every clip has a right dominant hand. Augmentation: yaw about the vertical axis, scale on the
root terms, smooth random-walk corruption of the (normalised) context, and optionally a left/right
mirror (--mirror-p, off by default: it would teach a left-handed form of every sign). Writes the
bundle (denoiser at its best validation MSE, presence head at its best validation BCE) to --out
and `chunk_train_log.json` next to it.

With --relative the context noise does not shift the relative target's reference: the decoded
frame continues from the observed (noisy) last frame, on purpose, for continuity. best_val_mse is
not comparable across x0 and v runs (different targets); compare models with
scripts/eval_chunk_model.py.

Design: docs/superpowers/specs/2026-11-30-improved-generator-checker-corrector-design.md

Usage:
    python scripts/train_chunk_model.py
    python scripts/train_chunk_model.py --steps 50 --out /tmp/chunk_smoke.pt
    python scripts/train_chunk_model.py --threads 2   # allow more CPU threads (default 1)
"""

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

# Cap the CPU thread pools before numpy and torch start them (numpy here uses OpenBLAS, which
# ignores OMP_NUM_THREADS). Default one thread each, to keep the laptop cool; set a variable in the
# environment to override it. --threads sets torch's own pools.
for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from train_next_frame import split_clips  # noqa: E402


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--cache", type=Path, default=Path("data/generation_cache"))
    ap.add_argument("--csv", type=Path, default=Path("data/wlasl/clip_glosses.csv"))
    ap.add_argument("--limits", type=Path, default=Path("configs/generation_limits.yaml"))
    ap.add_argument("--out", type=Path, default=Path("data/generation_cache/model/chunk_model.pt"))
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--horizon", type=int, default=4)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--diffusion-steps", type=int, default=50)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--p-uncond", type=float, default=0.1)
    ap.add_argument("--ctx-noise", type=float, default=0.3, help="max sigma, normalised units")
    ap.add_argument("--max-yaw", type=float, default=15.0, help="degrees, augmentation")
    ap.add_argument("--scale", type=float, nargs=2, default=(0.9, 1.1), help="root scale range")
    ap.add_argument("--mirror-p", type=float, default=0.0, help="random mirror probability")
    ap.add_argument(
        "--left-handed",
        type=Path,
        default=Path("configs/left_handed_signers.yaml"),
        help="signers whose clips are mirrored back to right-handed on load",
    )
    ap.add_argument(
        "--prediction", choices=("x0", "v"), default="x0", help="what the denoiser predicts"
    )
    ap.add_argument(
        "--relative", action="store_true", help="target directions relative to the last context"
    )
    ap.add_argument(
        "--stop-on",
        choices=("mse", "energy"),
        default="mse",
        help="criterion for the denoiser snapshot: validation MSE or sampling energy score",
    )
    ap.add_argument("--energy-windows", type=int, default=256, help="validation windows scored")
    ap.add_argument("--energy-samples", type=int, default=4, help="samples per window")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--patience", type=int, default=6, help="evaluations without improvement")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None, help="default: mps if available, else cpu")
    ap.add_argument(
        "--threads", type=int, default=1, help="torch CPU threads (intra- and inter-op)"
    )
    args = ap.parse_args(argv)

    import torch

    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(args.threads)
    except RuntimeError:  # already set in this process (e.g. a second main() call in tests)
        pass

    from kinetic_augment.body_model.hand_observations import load_hand_clip
    from kinetic_augment.generation.checks import load_limits
    from kinetic_augment.generation.chunk_diffusion import (
        ChunkBundle,
        ChunkConfig,
        ChunkDenoiser,
        augment_windows,
        chunk_loss,
        context_noise,
        fit_normalisers,
        gather_windows,
        load_left_handed_signers,
        median_lengths,
        sample_chunk,
        stack_clips,
        to_right_handed,
    )
    from kinetic_augment.generation.chunk_eval import energy_score
    from kinetic_augment.generation.diffusion import Schedule
    from kinetic_augment.generation.frames import frames_from_hand_clip

    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cfg = ChunkConfig(
        k=args.k,
        horizon=args.horizon,
        d_model=args.d_model,
        layers=args.layers,
        heads=args.heads,
        dropout=args.dropout,
        steps=args.diffusion_steps,
        prediction=args.prediction,
        relative=args.relative,
    )

    held = load_limits(args.limits).meta.get("held_out_signers") or []
    roles = split_clips(args.csv, held, args.cache)
    with open(args.csv, newline="") as fh:
        glosses = sorted({r["gloss"] for r in csv.DictReader(fh)})
    gidx = {g: i for i, g in enumerate(glosses)}

    lefties = load_left_handed_signers(args.left_handed)

    def load(rows):
        return [
            to_right_handed(
                frames_from_hand_clip(load_hand_clip(args.cache / f"{r['clip_id']}_hands.npz")),
                r["signer_id"] in lefties,
            )
            for r in rows
        ]

    train_clips, val_clips = load(roles["train"]), load(roles["val"])
    mirror = args.mirror_p > 0
    tr = stack_clips(
        train_clips, [gidx[r["gloss"]] for r in roles["train"]], cfg.k, cfg.horizon, mirror=mirror
    )
    va = stack_clips(val_clips, [gidx[r["gloss"]] for r in roles["val"]], cfg.k, cfg.horizon)
    n_frames = int(tr["n_frames"])
    # with mirroring on, normalisers see original and mirrored windows alike
    fit_view = tr
    if mirror:
        fit_view = dict(tr, starts=np.concatenate([tr["starts"], tr["starts"] + n_frames]))
    ctx_norm, tgt_norm = fit_normalisers(
        fit_view, cfg.k, cfg.horizon, seed=args.seed, relative=cfg.relative
    )
    fb_body, fb_hand = median_lengths(train_clips)

    def to_dev(d):
        return {key: torch.as_tensor(v).to(device) for key, v in d.items()}

    T, V = to_dev(tr), to_dev(va)
    cm, cs = (torch.as_tensor(a, device=device) for a in (ctx_norm.mean, ctx_norm.std))
    tm, ts = (torch.as_tensor(a, device=device) for a in (tgt_norm.mean, tgt_norm.std))
    n_train, n_val = len(tr["starts"]), len(va["starts"])
    print(
        f"train {len(roles['train'])} clips / {n_train} windows{' (+ mirrored)' if mirror else ''}, "
        f"val {len(roles['val'])} clips / {n_val} windows, device {device}"
    )

    def batch_of(D, rows, flip=None, augment=False, gen=None):
        start = D["starts"][rows]
        if flip is not None:
            start = start + flip.to(device) * n_frames
        w = gather_windows(D, start, cfg.k, cfg.horizon, cfg.relative)
        ctx, tgt = w["ctx"], w["target"]
        if augment:
            ctx, tgt = augment_windows(ctx, tgt, np.radians(args.max_yaw), tuple(args.scale), gen)
        ctx = (ctx - cm) / cs * w["ctx_mask"]
        if augment and args.ctx_noise > 0:
            ctx = ctx + context_noise(w["ctx_mask"], args.ctx_noise, gen)
        return {
            "ctx": ctx,
            "target": (tgt - tm) / ts * w["target_mask"],
            "target_mask": w["target_mask"],
            "present": w["present"],
            "gloss": D["gloss"][rows],
            "progress": D["progress"][rows],
        }

    model = ChunkDenoiser(cfg, len(glosses)).to(device)
    sched = Schedule(cfg.steps)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    lr_sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)

    @torch.no_grad()
    def evaluate(D, n, reps=2, chunk=2048):
        model.eval()
        tot_m = tot_b = 0.0
        dev_type = "cuda" if device == "cpu" else device  # fork_rng(cuda) is a no-op without CUDA
        with torch.random.fork_rng(device_type=dev_type):
            torch.manual_seed(1234)  # same noise draws at every evaluation
            for _ in range(reps):
                for lo in range(0, n, chunk):
                    rows = torch.arange(lo, min(n, lo + chunk), device=device)
                    m, b = chunk_loss(model, sched, batch_of(D, rows), p_uncond=0.0)
                    tot_m, tot_b = tot_m + m.item() * len(rows), tot_b + b.item() * len(rows)
        model.train()
        return tot_m / (reps * n), tot_b / (reps * n)

    use_energy = args.stop_on == "energy"
    e_rows = None
    if use_energy:  # fixed seeded subset of validation windows: scores compare across evaluations
        pick = np.random.default_rng(0).choice(n_val, min(args.energy_windows, n_val), False)
        e_rows = torch.as_tensor(np.sort(pick), device=device)

    @torch.no_grad()
    def energy_eval():
        b = batch_of(V, e_rows)
        gen_e = torch.Generator(device=device).manual_seed(0)
        samples = torch.stack(
            [
                sample_chunk(bundle, b["ctx"], b["gloss"], b["progress"], gen_e)[0]
                for _ in range(args.energy_samples)
            ]
        )  # sample_chunk runs the model in eval mode and restores the training mode
        return energy_score(samples, b["target"], b["target_mask"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    log_path = args.out.parent / "chunk_train_log.json"
    bundle = ChunkBundle(model, sched, ctx_norm, tgt_norm, glosses, cfg, fb_hand, fb_body)
    curve, best, best_step = [], float("inf"), -1  # best: criterion value at the snapshot
    best_mse_at_snap = float("inf")
    best_bce, best_bce_step = float("inf"), -1
    snap = {"den": None, "pres": None}
    stale = 0

    def is_pres(name):
        return name.startswith("presence.")

    def take(pres):
        return {n: v.detach().clone() for n, v in model.state_dict().items() if is_pres(n) == pres}

    def save_combined(row):
        live = model.state_dict()
        model.load_state_dict({**snap["den"], **snap["pres"]})
        bundle.save(
            args.out,
            extra={
                "denoiser_step": best_step,
                "presence_step": best_bce_step,
                "val": row,
                "prediction": args.prediction,
                "relative": args.relative,
                "stop_on": args.stop_on,
                "energy_windows": args.energy_windows,
                "energy_samples": args.energy_samples,
            },
        )
        model.load_state_dict({n: v.clone() for n, v in live.items()})

    run_m = run_b = 0.0
    t0 = time.time()
    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    model.train()
    last_step = 0
    for step in range(1, args.steps + 1):
        last_step = step
        rows = torch.randint(0, n_train, (args.batch,), generator=gen).to(device)
        flip = (torch.rand(args.batch, generator=gen) < args.mirror_p).long() if mirror else None
        batch = batch_of(T, rows, flip, augment=True, gen=gen)
        mse, bce = chunk_loss(model, sched, batch, args.p_uncond)
        loss = mse + bce
        opt.zero_grad()
        loss.backward()
        opt.step()
        lr_sched.step()
        run_m += mse.item()
        run_b += bce.item()
        if step % args.eval_every == 0 or step == args.steps:
            n = args.eval_every if step % args.eval_every == 0 else step % args.eval_every
            vm, vb = evaluate(V, n_val)
            row = {
                "step": step,
                "train_mse": run_m / n,
                "train_bce": run_b / n,
                "val_mse": vm,
                "val_bce": vb,
                "seconds": time.time() - t0,
            }
            if use_energy:
                row["energy"] = energy_eval()
            curve.append(row)
            run_m = run_b = 0.0
            mark = ""
            crit = row["energy"] if use_energy else vm
            if crit < best:
                best, best_step, best_mse_at_snap = crit, step, vm
                snap["den"], mark = take(False), "  *energy" if use_energy else "  *mse"
            if vb < best_bce:
                best_bce, best_bce_step, snap["pres"] = vb, step, take(True)
                mark += "  *bce"
            if mark:
                save_combined(row)
                stale = 0
            else:
                stale += 1
            print(
                f"step {step:6d}  train {row['train_mse']:.4f}/{row['train_bce']:.4f}  "
                f"val {vm:.4f}/{vb:.4f}  "
                + (f"energy {row['energy']:.4f}  " if use_energy else "")
                + f"{row['seconds']:.0f}s"
                + mark,
                flush=True,
            )
            if stale >= args.patience:
                print(f"early stop: no improvement in {stale} evaluations")
                break

    wall = time.time() - t0
    log = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "config": asdict(cfg),
        "device": device,
        "n_params": n_params,
        "held_out_signers": [str(s) for s in held],
        "clips": {k: [r["clip_id"] for r in v] for k, v in roles.items()},
        "windows": {"train": n_train, "val": n_val},
        "glosses": glosses,
        "best_step": best_step,
        "best_val_mse": best_mse_at_snap,
        "best_val_energy": best if use_energy else None,
        "best_bce_step": best_bce_step,
        "best_val_bce": best_bce,
        "steps_run": last_step,
        "wall_seconds": wall,
        "curve": curve,
    }
    log_path.write_text(json.dumps(log, indent=1))
    print(
        f"best val mse {best_mse_at_snap:.4f} at step {best_step}, bce {best_bce:.4f} at step "
        f"{best_bce_step}; {wall:.0f}s for {last_step} steps; {n_params} params; "
        f"wrote {args.out} and {log_path}"
    )


if __name__ == "__main__":
    main()
