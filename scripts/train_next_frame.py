#!/usr/bin/env python3
"""
Train the next-frame pose diffusion model (Phase 2, step 1).

Training clips: WLASL `train` split, minus every clip of the held-out signers in the limits file.
Validation: WLASL `val` clips of signers not held out. Writes `next_frame.pt` (denoiser at its
best validation MSE, presence head at its best validation BCE) and `train_log.json` (loss curves,
split, wall time) to --out. Defaults are the best of a small sweep (see the design doc).

Design: docs/superpowers/specs/2026-11-29-next-frame-diffusion-model-design.md

Usage:
    python scripts/train_next_frame.py
    python scripts/train_next_frame.py --steps 2000 --device cpu
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def split_clips(csv_path: Path, held_signers: List[str], cache: Path) -> Dict[str, List[dict]]:
    """Rows of cached clips by role: train, val (WLASL val, non-held signers), test (held)."""
    held = {str(s) for s in held_signers}
    out = {"train": [], "val": [], "test": []}
    with open(csv_path, newline="") as fh:
        for r in csv.DictReader(fh):
            if not (cache / f"{r['clip_id']}_hands.npz").exists():
                continue
            if r["signer_id"] in held:
                out["test"].append(r)
            elif r["split"] == "train":
                out["train"].append(r)
            elif r["split"] == "val":
                out["val"].append(r)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--cache", type=Path, default=Path("data/generation_cache"))
    ap.add_argument("--csv", type=Path, default=Path("data/wlasl/clip_glosses.csv"))
    ap.add_argument("--limits", type=Path, default=Path("configs/generation_limits.yaml"))
    ap.add_argument("--out", type=Path, default=Path("data/generation_cache/model"))
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--diffusion-steps", type=int, default=50)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--p-uncond", type=float, default=0.1)
    ap.add_argument("--ctx-noise", type=float, default=0.1, help="std, normalised units")
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--max-yaw", type=float, default=15.0, help="degrees, augmentation")
    ap.add_argument("--scale", type=float, nargs=2, default=(0.9, 1.1), help="augmentation")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None, help="default: mps if available, else cpu")
    args = ap.parse_args(argv)

    import torch

    from kinetic_augment.body_model.hand_observations import load_hand_clip
    from kinetic_augment.generation.checks import load_limits
    from kinetic_augment.generation.diffusion import (
        ModelBundle,
        NextFrameDenoiser,
        Normaliser,
        Schedule,
        augment_raw,
        build_windows,
        diffusion_loss,
    )
    from kinetic_augment.generation.frames import frames_from_hand_clip

    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    held = load_limits(args.limits).meta.get("held_out_signers") or []
    roles = split_clips(args.csv, held, args.cache)
    with open(args.csv, newline="") as fh:
        glosses = sorted({r["gloss"] for r in csv.DictReader(fh)})
    gidx = {g: i for i, g in enumerate(glosses)}

    def windows(rows):
        clips = [
            frames_from_hand_clip(load_hand_clip(args.cache / f"{r['clip_id']}_hands.npz"))
            for r in rows
        ]
        return build_windows(clips, [gidx[r["gloss"]] for r in rows], args.k)

    tr, va = windows(roles["train"]), windows(roles["val"])
    ctx_norm = Normaliser.fit(tr["ctx"], tr["ctx_mask"])
    tgt_norm = Normaliser.fit(tr["target"], tr["target_mask"])
    # presence flags are inputs, not values to standardise
    flag_start = ctx_norm.mean.shape[0] - 2 * args.k
    ctx_norm.mean[flag_start:], ctx_norm.std[flag_start:] = 0.0, 1.0

    def tensors(w):
        return {
            "ctx": torch.tensor(ctx_norm.encode(w["ctx"], w["ctx_mask"]), device=device),
            "ctx_mask": torch.tensor(w["ctx_mask"], device=device),
            "target": torch.tensor(tgt_norm.encode(w["target"], w["target_mask"]), device=device),
            "target_mask": torch.tensor(w["target_mask"], device=device),
            "present": torch.tensor(w["present"], device=device),
            "gloss": torch.tensor(w["gloss"], device=device),
        }

    T, V = tensors(tr), tensors(va)
    # raw copies for augmentation, which acts on landmark coordinates before normalisation
    T["ctx_raw"] = torch.tensor(
        np.where(tr["ctx_mask"], tr["ctx"], 0).astype(np.float32), device=device
    )
    T["target_raw"] = torch.tensor(
        np.where(tr["target_mask"], tr["target"], 0).astype(np.float32), device=device
    )
    norm_t = {
        n: (torch.tensor(o.mean, device=device), torch.tensor(o.std, device=device))
        for n, o in (("ctx", ctx_norm), ("target", tgt_norm))
    }
    n_train = T["ctx"].shape[0]
    print(
        f"train {len(roles['train'])} clips / {n_train} windows, "
        f"val {len(roles['val'])} clips / {V['ctx'].shape[0]} windows, device {device}"
    )

    model = NextFrameDenoiser(args.k, len(glosses), args.width, args.blocks, args.dropout)
    model.to(device)
    sched = Schedule(args.diffusion_steps)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    lr_sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    noise_dims = torch.ones(T["ctx"].shape[1], device=device)
    noise_dims[flag_start:] = 0.0

    @torch.no_grad()
    def evaluate(D, reps=4):
        model.eval()
        tot_m = tot_b = 0.0
        dev_type = "cuda" if device == "cpu" else device  # fork_rng(cuda) is a no-op without CUDA
        with torch.random.fork_rng(device_type=dev_type):
            torch.manual_seed(1234)  # same noise draws at every evaluation
            for _ in range(reps):
                m, b = diffusion_loss(model, sched, D, p_uncond=0.0)
                tot_m, tot_b = tot_m + m.item(), tot_b + b.item()
        model.train()
        return tot_m / reps, tot_b / reps

    args.out.mkdir(parents=True, exist_ok=True)
    bundle = ModelBundle(model, sched, ctx_norm, tgt_norm, glosses, args.k)
    # The denoiser and the presence head are snapshotted separately: the denoiser at its best
    # validation pose MSE, the presence head at its best validation BCE.
    curve, best, best_step = [], float("inf"), -1
    best_bce, best_bce_step = float("inf"), -1
    snap = {"den": None, "pres": None}

    def is_pres(name):
        return name.startswith("presence.")

    def take(pres):
        return {n: v.detach().clone() for n, v in model.state_dict().items() if is_pres(n) == pres}

    def save_combined(row):
        live = model.state_dict()
        model.load_state_dict({**snap["den"], **snap["pres"]})
        bundle.save(
            args.out / "next_frame.pt",
            extra={"denoiser_step": best_step, "presence_step": best_bce_step, "val": row},
        )
        model.load_state_dict(live)

    run_m = run_b = 0.0
    t0 = time.time()
    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    model.train()
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, n_train, (args.batch,), generator=gen).to(device)
        batch = {k: v[idx] for k, v in T.items()}
        if args.max_yaw > 0 or tuple(args.scale) != (1.0, 1.0):
            c, t = augment_raw(
                batch.pop("ctx_raw"),
                batch.pop("target_raw"),
                args.k,
                np.radians(args.max_yaw),
                tuple(args.scale),
                gen,
            )
            for name, x in (("ctx", c), ("target", t)):
                mean, std = norm_t[name]
                batch[name] = ((x - mean) / std) * batch[f"{name}_mask"]
        noise = torch.randn_like(batch["ctx"]) * args.ctx_noise * noise_dims
        batch["ctx"] = batch["ctx"] + noise * batch["ctx_mask"]
        mse, bce = diffusion_loss(model, sched, batch, args.p_uncond)
        loss = mse + bce
        opt.zero_grad()
        loss.backward()
        opt.step()
        lr_sched.step()
        run_m += mse.item()
        run_b += bce.item()
        if step % args.eval_every == 0 or step == args.steps:
            n = args.eval_every if step % args.eval_every == 0 else step % args.eval_every
            vm, vb = evaluate(V)
            row = {
                "step": step,
                "train_mse": run_m / n,
                "train_bce": run_b / n,
                "val_mse": vm,
                "val_bce": vb,
                "seconds": time.time() - t0,
            }
            curve.append(row)
            run_m = run_b = 0.0
            mark = ""
            if vm < best:
                best, best_step, snap["den"], mark = vm, step, take(False), mark + "  *mse"
            if vb < best_bce:
                best_bce, best_bce_step, snap["pres"] = vb, step, take(True)
                mark += "  *bce"
            if mark:
                save_combined(row)
            print(
                f"step {step:6d}  train {row['train_mse']:.4f}/{row['train_bce']:.4f}  "
                f"val {vm:.4f}/{vb:.4f}  {row['seconds']:.0f}s" + mark
            )

    log = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "device": device,
        "n_params": n_params,
        "held_out_signers": [str(s) for s in held],
        "clips": {k: [r["clip_id"] for r in v] for k, v in roles.items()},
        "windows": {"train": n_train, "val": int(V["ctx"].shape[0])},
        "glosses": glosses,
        "best_step": best_step,
        "best_val_mse": best,
        "best_bce_step": best_bce_step,
        "best_val_bce": best_bce,
        "wall_seconds": time.time() - t0,
        "curve": curve,
    }
    (args.out / "train_log.json").write_text(json.dumps(log, indent=1))
    print(
        f"best val mse {best:.4f} at step {best_step}, bce {best_bce:.4f} at step "
        f"{best_bce_step}; {log['wall_seconds']:.0f}s; {n_params} params"
    )


if __name__ == "__main__":
    main()
