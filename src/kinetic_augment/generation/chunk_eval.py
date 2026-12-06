"""Sampling metrics for the chunk diffusion model (numpy and torch only).

`energy_score` and `noise_sensitivity` work on normalised chunk tensors; the rest work on
`Frame` lists and measure wrist motion of free-running generation against real clips.
MediaPipe pose indices: 15 and 16 are the wrists, 23 and 24 the hips; y points down.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from kinetic_augment.generation.chunk_diffusion import (
    ChunkBundle,
    ChunkDiffusionGenerator,
    _q_sample,
    x0_from_v,
)
from kinetic_augment.generation.frames import Frame

WRISTS = (15, 16)
HIPS = (23, 24)


@torch.no_grad()
def energy_score(samples: torch.Tensor, truth: torch.Tensor, mask: torch.Tensor) -> float:
    """Mean over windows of E||X - y|| - 1/2 E||X - X'|| over masked entries (lower is better).

    samples (S,B,H,D) with S >= 2, truth and mask (B,H,D). A proper scoring rule: a collapsed
    sampler is penalised by the first term, a diffuse one by the second.
    """
    s = samples.shape[0]
    m = mask.to(samples.dtype)
    b = truth.shape[0]
    to_truth = ((samples - truth[None]) * m[None]).reshape(s, b, -1).norm(dim=-1).mean(0)
    flat = (samples * m[None]).reshape(s, b, -1)
    pair = torch.cdist(
        flat.permute(1, 0, 2), flat.permute(1, 0, 2), compute_mode="donot_use_mm_for_euclid_dist"
    )  # (B,S,S), exact zero diagonal
    among = pair.sum((1, 2)) / (s * (s - 1))
    return float((to_truth - 0.5 * among).mean())


@torch.no_grad()
def noise_sensitivity(
    bundle: ChunkBundle,
    windows: Dict[str, torch.Tensor],
    steps: Sequence[int] = (0, 20, 40),
    n_dirs: int = 8,
    eps: float = 1e-2,
    seed: int = 0,
) -> Dict[int, float]:
    """Slope ||d x0_pred|| / ||d x_t|| of the predicted x0 along data directions, per step.

    `windows` is what `gather_windows` returns (built with the bundle's `relative` flag): needs
    "ctx", "ctx_mask", "target", "target_mask" (raw, unnormalised); optional "gloss" (B,) and
    "progress" (B,), default gloss 0 and progress 0.5. Directions are normalised differences of
    two real targets. x_t = q_sample(x0) +- eps * dir; v-prediction outputs go through x0_from_v.
    A slope near 1 means the network passes x_t through (it ignores the context); near 0 it
    ignores the noisy input.
    """
    model, sched, cfg = bundle.model, bundle.sched, bundle.config
    was_training = model.training
    model.eval()
    try:
        dev = windows["ctx"].device
        t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=dev)  # noqa: E731
        tm = windows["target_mask"]
        ctx = (windows["ctx"] - t(bundle.ctx_norm.mean)) / t(bundle.ctx_norm.std)
        ctx = ctx * windows["ctx_mask"]
        x0 = (windows["target"] - t(bundle.tgt_norm.mean)) / t(bundle.tgt_norm.std) * tm
        n = x0.shape[0]
        gloss = windows.get("gloss", torch.zeros(n, dtype=torch.long, device=dev))
        progress = windows.get("progress", torch.full((n,), 0.5, device=dev))
        mf = tm.to(x0.dtype)
        g = torch.Generator(device="cpu").manual_seed(seed)

        def predict(x_t, step):
            out = model(x_t, step, ctx, gloss, progress)
            return x0_from_v(sched, x_t, out, step) if cfg.prediction == "v" else out

        result: Dict[int, float] = {}
        for s in steps:
            step = torch.full((n,), int(s), dtype=torch.long, device=dev)
            noise = torch.randn(x0.shape, generator=g).to(dev)
            x_t = _q_sample(sched, x0, step, noise)
            slopes: List[torch.Tensor] = []
            for _ in range(n_dirs):
                perm = torch.randperm(n, generator=g).to(dev)
                d = (x0 - x0[perm]) * mf
                d = d / d.reshape(n, -1).norm(dim=-1).clamp(min=1e-8)[:, None, None]
                d_x0 = (predict(x_t + eps * d, step) - predict(x_t - eps * d, step)) * mf
                ok = (x0 - x0[perm]).reshape(n, -1).norm(dim=-1) > 1e-8
                ratio = d_x0.reshape(n, -1).norm(dim=-1) / (2 * eps)
                slopes.append(ratio[ok])
            result[int(s)] = float(torch.cat(slopes).mean())
        return result
    finally:
        model.train(was_training)


def _wrist_steps(frames: Sequence[Frame], start: int, bridge: bool) -> np.ndarray:
    """Per-frame max wrist displacement into frame t, for t >= start; NaN if unknown.

    A wrist's step into frame t is measured from its previous frame. With `bridge`, a wrist that
    was non-finite in between is measured from its last finite frame (the motion across the gap
    is kept, booked on the frame where it reappears); without it, such steps are unknown.
    """
    w = np.stack([np.asarray(f.body)[list(WRISTS)] for f in frames])  # (T,2,3)
    steps = np.full((len(frames), 2), np.nan)
    first = max(start, 1)
    last, last_t = w[first - 1].copy(), np.full(2, first - 1)  # last finite position and frame
    for t in range(first, len(frames)):
        for i in range(2):
            if not np.isfinite(w[t, i]).all():
                if not bridge:
                    last[i] = np.nan
                continue
            if np.isfinite(last[i]).all():
                gap = t - last_t[i]
                steps[t - gap + 1 : t + 1, i] = np.linalg.norm(w[t, i] - last[i]) / gap
            last[i], last_t[i] = w[t, i], t
    steps = steps[max(start, 1) :]
    finite = np.isfinite(steps)
    return np.where(finite.any(-1), np.where(finite, steps, -1.0).max(-1), np.nan)


def wrist_path(frames: Sequence[Frame], k: int = 16) -> float:
    """Summed per-frame wrist step (max of the two wrists) from frame k-1 on.

    Gaps of non-finite wrists are bridged: the distance between a wrist's consecutive finite
    frames counts, so dropped frames do not shorten the path.
    """
    steps = _wrist_steps(frames, k, bridge=True)
    return float(np.nansum(steps)) if len(steps) else 0.0


def real_step(frames: Sequence[Frame], k: int = 16) -> float:
    """Median per-frame max wrist step of real frames from k on (steps across gaps are skipped)."""
    steps = _wrist_steps(frames, k, bridge=False)
    steps = steps[np.isfinite(steps)]
    return float(np.median(steps)) if len(steps) else float("nan")


def free_run(
    bundle: ChunkBundle, gloss: str, frames: Sequence[Frame], k: int = 16, seed: int = 0
) -> List[Frame]:
    """Free-running generation of len(frames) frames, seeded with frames[:k]."""
    gen = ChunkDiffusionGenerator(bundle, gloss, len(frames), seed=seed)
    out = list(frames[:k])
    for t in range(k, len(frames)):
        out.append(gen.propose(out, t).frame)
    return out


def first_frame_jump(
    bundle: ChunkBundle,
    gloss: str,
    frames: Sequence[Frame],
    k: int = 16,
    seeds: Tuple[int, ...] = (0, 1, 2, 3),
) -> float:
    """Median over seeds of the max wrist displacement from frames[k-1] to the generated frame k."""
    last = np.asarray(frames[k - 1].body)[list(WRISTS)]
    jumps = []
    for s in seeds:
        gen = ChunkDiffusionGenerator(bundle, gloss, len(frames), seed=s)
        new = np.asarray(gen.propose(list(frames[:k]), k).frame.body)[list(WRISTS)]
        d = np.linalg.norm(new - last, axis=-1)
        jumps.append(float(np.nanmax(d)) if np.isfinite(d).any() else float("nan"))
    return float(np.nanmedian(jumps))


def is_rest_to_rest(frames: Sequence[Frame], max_height: float = 0.15) -> bool:
    """Both wrists at most `max_height` m above the hips at the first and last usable frames."""

    def usable(f: Frame) -> bool:
        b = np.asarray(f.body)
        return bool(np.isfinite(b[list(WRISTS)]).all() and np.isfinite(b[list(HIPS)]).all())

    def low(f: Frame) -> bool:
        b = np.asarray(f.body)
        hip_y = b[list(HIPS), 1].mean()
        return bool(((hip_y - b[list(WRISTS), 1]) <= max_height).all())

    good = [f for f in frames if usable(f)]
    return bool(good) and low(good[0]) and low(good[-1])
