"""Skeleton-constrained chunk diffusion model: bone directions, 4-frame chunks, 16 context frames.

Design: docs/superpowers/specs/2026-11-30-improved-generator-checker-corrector-design.md (§1).

A frame is the body root (left hip, 23) plus one unit direction per bone of the MediaPipe body
tree and of each hand tree (`skeleton_tree`). The model predicts, from `k` context frames, a chunk
of `horizon` frames: per frame the root's change from the last context frame (3), body directions
(33x3) and hand directions (2x21x3). Decoding uses bone lengths fixed from the seed frames, so
lengths cannot drift. Hands stay hand-local and are centred on their mean. MediaPipe world hands
are not (their mean sits about 2.4 cm from the hand origin), so the first generated frame shifts
them by about that much.

A landmark counts as missing only when it is not finite: MediaPipe world landmarks below the
visibility threshold (the hips, the root, in about half the frames) are still usable estimates.

Two opt-in options (`ChunkConfig`, both off by default so old bundles behave exactly as before):
`prediction` is "x0" (the network outputs the clean chunk) or "v" (it outputs
v = sqrt(abar)*noise - sqrt(1-abar)*x0; the sampler converts to x0 before guidance and the
posterior step). `relative` makes the target's direction part the change from the last context
frame's directions; decoding adds them back before renormalising.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn

from kinetic_augment.augmentations.tier1 import POSE_MIRROR
from kinetic_augment.generation.diffusion import Normaliser, Schedule, timestep_embedding
from kinetic_augment.generation.frames import Frame
from kinetic_augment.generation.skeleton_tree import (
    BODY_PARENTS,
    HAND_PARENTS,
    bone_lengths,
    fill_invalid,
    from_directions_torch,
    to_directions,
)
from kinetic_augment.generation.standin import Proposal

ROOT = BODY_PARENTS.index(-1)
BODY_DIR_DIM = 33 * 3
HAND_DIR_DIM = 2 * 21 * 3
DIR_DIM = BODY_DIR_DIM + HAND_DIR_DIM
TARGET_FRAME_DIM = 3 + DIR_DIM  # root delta, body dirs, hand dirs
CTX_FRAME_DIM = 3 + DIR_DIM + 2  # root relative to the last context frame, dirs, presence flags
_DEFAULT_DIR = np.array([0.0, 1.0, 0.0])
_DEGENERATE = 1e-4  # a predicted direction shorter than this is replaced by the previous one


@dataclass
class ChunkConfig:
    k: int = 16
    horizon: int = 4
    d_model: int = 128
    layers: int = 4
    heads: int = 4
    dropout: float = 0.2
    steps: int = 50
    prediction: str = "x0"  # "x0" or "v"
    relative: bool = False  # target directions are relative to the last context frame


# ---------------------------------------------------------------- encoding


def _ffill_root(root: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Fill missing roots from the previous valid frame (leading gaps: next valid; none: 0)."""
    valid = np.isfinite(root).all(-1)
    out = np.zeros_like(root)
    if not valid.any():
        return out, valid
    last = root[np.argmax(valid)]
    for i in range(len(root)):
        if valid[i]:
            last = root[i]
        out[i] = last
    return out, valid


def encode_frames(frames: Sequence[Frame]) -> dict:
    """Root, bone directions and validity of a frame sequence.

    Keys: root (T,3) filled from the previous valid frame, root_valid (T,), body_dirs (T,33,3),
    body_valid (T,33), hand_dirs (T,2,21,3), hand_valid (T,2,21), present (T,2). Directions are
    zero where invalid; a bone with a non-finite end is invalid; an absent hand is all invalid.
    """
    body = np.stack([np.asarray(f.body, dtype=float) for f in frames])
    hands = np.stack([np.asarray(f.hands, dtype=float) for f in frames])
    present = np.stack([np.asarray(f.hand_valid, dtype=bool) for f in frames])
    present = present & np.isfinite(hands).all((-1, -2))
    root, body_dirs, body_valid = to_directions(body, BODY_PARENTS)
    root, root_valid = _ffill_root(root)
    t = len(frames)
    hand_dirs = np.zeros((t, 2, 21, 3))
    hand_valid = np.zeros((t, 2, 21), dtype=bool)
    for s in range(2):
        pts = np.where(present[:, s, None, None], hands[:, s], np.nan)
        _, d, v = to_directions(pts, HAND_PARENTS)
        hand_dirs[:, s], hand_valid[:, s] = d, v
    return {
        "root": root,
        "root_valid": root_valid,
        "body_dirs": body_dirs,
        "body_valid": body_valid,
        "hand_dirs": hand_dirs,
        "hand_valid": hand_valid,
        "present": present,
    }


def _filled_dirs(enc: dict) -> Tuple[np.ndarray, np.ndarray]:
    """Body dirs (T,33,3) and hand dirs (T,2,21,3) with invalid entries filled in time."""
    body = fill_invalid(enc["body_dirs"], enc["body_valid"])
    hands = np.stack(
        [fill_invalid(enc["hand_dirs"][:, s], enc["hand_valid"][:, s]) for s in (0, 1)], 1
    )
    return body, hands


def frame_arrays(frames: Sequence[Frame]) -> Dict[str, np.ndarray]:
    """Per-frame arrays that `gather_windows` turns into context and target windows."""
    enc = encode_frames(frames)
    t = len(frames)
    body_f, hand_f = _filled_dirs(enc)
    present = enc["present"]
    hand_f = np.where(present[:, :, None, None], hand_f, 0.0)
    body_m = np.ones((t, 33), bool)
    body_m[:, ROOT] = False
    hand_m = np.repeat(present[:, :, None], 21, axis=2)
    hand_m[:, :, 0] = False
    rep = lambda m: np.repeat(m.reshape(t, -1), 3, axis=1)  # noqa: E731
    return {
        "root": enc["root"].astype(np.float32),
        "root_valid": enc["root_valid"],
        "ctx_dirs": np.concatenate([body_f.reshape(t, -1), hand_f.reshape(t, -1)], 1).astype(
            np.float32
        ),
        "ctx_mask": np.concatenate([rep(body_m), rep(hand_m)], 1),
        "tgt_dirs": np.concatenate(
            [enc["body_dirs"].reshape(t, -1), enc["hand_dirs"].reshape(t, -1)], 1
        ).astype(np.float32),
        "tgt_mask": np.concatenate([rep(enc["body_valid"]), rep(enc["hand_valid"])], 1),
        "present": present,
        # Reference for relative targets. Hands are zero when absent: filling them in time would
        # look at frames outside the k-frame history that decoding sees, so the two would differ.
        "ref_dirs": np.concatenate([body_f.reshape(t, -1), hand_f.reshape(t, -1)], 1).astype(
            np.float32
        ),
    }


def mirror_frame(frame: Frame) -> Frame:
    """Left/right reflection: flip x, swap left and right body landmarks and the two hands."""
    flip = np.array([-1.0, 1.0, 1.0])
    return Frame(
        body=np.asarray(frame.body)[POSE_MIRROR] * flip,
        body_valid=np.asarray(frame.body_valid)[POSE_MIRROR].copy(),
        hands=np.asarray(frame.hands)[::-1] * flip,
        hand_valid=np.asarray(frame.hand_valid)[::-1].copy(),
    )


def load_left_handed_signers(path) -> frozenset:
    """Signer ids listed under `left_handed_signers` in a YAML file (see configs/)."""
    import yaml
    from pathlib import Path

    data = yaml.safe_load(Path(path).read_text()) or {}
    return frozenset(str(s) for s in data.get("left_handed_signers") or [])


def to_right_handed(frames: Sequence[Frame], left_handed: bool) -> List[Frame]:
    """The clip with a right dominant hand: mirrored when the signer is left-handed."""
    return [mirror_frame(f) for f in frames] if left_handed else list(frames)


def stack_clips(
    clips: Sequence[Sequence[Frame]],
    glosses: Sequence[int],
    k: int,
    horizon: int,
    mirror: bool = False,
) -> Dict[str, np.ndarray]:
    """Concatenated per-frame arrays of all clips plus one row per training window.

    Windows: `starts` (index of the first context frame), `gloss`, `progress` = (chunk start)/T.
    Clips shorter than k + horizon are skipped. With `mirror`, mirrored copies of every frame
    follow the originals; the mirrored window of start s starts at s + n_frames.
    """
    parts, starts, gl, prog = [], [], [], []
    offset = 0
    for frames, g in zip(clips, glosses):
        n = len(frames)
        if n < k + horizon:
            continue
        parts.append(frame_arrays(frames))
        for s in range(n - k - horizon + 1):
            starts.append(offset + s)
            gl.append(g)
            prog.append((s + k) / n)
        offset += n
    if not parts:
        raise ValueError(f"no clip has the {k + horizon} frames a window needs")
    data = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    if mirror:
        kept = [c for c in clips if len(c) >= k + horizon]
        mparts = [frame_arrays([mirror_frame(f) for f in c]) for c in kept]
        for key in data:
            data[key] = np.concatenate([data[key]] + [p[key] for p in mparts])
    data["n_frames"] = np.array(offset)
    data["starts"] = np.asarray(starts, np.int64)
    data["gloss"] = np.asarray(gl, np.int64)
    data["progress"] = np.asarray(prog, np.float32)
    return data


_FRAME_KEYS = (
    "root",
    "root_valid",
    "ctx_dirs",
    "ctx_mask",
    "tgt_dirs",
    "tgt_mask",
    "present",
    "ref_dirs",
)


def gather_windows(
    arr: Dict[str, torch.Tensor],
    start: torch.Tensor,
    k: int,
    horizon: int,
    relative: bool = False,
) -> Dict[str, torch.Tensor]:
    """Raw (unnormalised) context (B,k,Dc) and, if horizon > 0, target (B,H,D) windows.

    With `relative` the target's direction part is its change from the last context frame's
    directions (`ref_dirs`); masks and the context are unchanged.
    """
    dev = arr["root"].device
    start = start.to(dev)
    n = start.shape[0]
    ci = start[:, None] + torch.arange(k, device=dev)
    last = start + k - 1
    root_last = arr["root"][last]
    ones3 = torch.ones(n, k, 3, dtype=torch.bool, device=dev)
    ones2 = torch.ones(n, k, 2, dtype=torch.bool, device=dev)
    out = {
        "ctx": torch.cat(
            [
                arr["root"][ci] - root_last[:, None],
                arr["ctx_dirs"][ci],
                arr["present"][ci].to(arr["root"].dtype),
            ],
            -1,
        ),
        "ctx_mask": torch.cat([ones3, arr["ctx_mask"][ci], ones2], -1),
    }
    if horizon > 0:
        ti = start[:, None] + k + torch.arange(horizon, device=dev)
        root_ok = arr["root_valid"][ti] & arr["root_valid"][last][:, None]
        tgt_dirs = arr["tgt_dirs"][ti]
        if relative:
            tgt_dirs = tgt_dirs - arr["ref_dirs"][last][:, None]
        out["target"] = torch.cat([arr["root"][ti] - root_last[:, None], tgt_dirs], -1)
        out["target_mask"] = torch.cat(
            [root_ok[..., None].expand(-1, -1, 3), arr["tgt_mask"][ti]], -1
        )
        out["present"] = arr["present"][ti]
    return out


def fit_normalisers(
    data: Dict[str, np.ndarray],
    k: int,
    horizon: int,
    max_windows: int = 4096,
    seed: int = 0,
    relative: bool = False,
) -> Tuple[Normaliser, Normaliser]:
    """(context normaliser over Dc, target normaliser over (H, D)) from up to `max_windows`.

    Context stats are shared over the k positions; presence flags keep mean 0, std 1.
    """
    starts = np.asarray(data["starts"])
    if len(starts) > max_windows:
        starts = np.random.default_rng(seed).choice(starts, max_windows, replace=False)
    arr = {key: torch.as_tensor(data[key]) for key in _FRAME_KEYS}
    w = gather_windows(arr, torch.as_tensor(starts), k, horizon, relative)
    ctx_norm = Normaliser.fit(
        w["ctx"].reshape(-1, CTX_FRAME_DIM).numpy(),
        w["ctx_mask"].reshape(-1, CTX_FRAME_DIM).numpy(),
    )
    ctx_norm.mean[-2:], ctx_norm.std[-2:] = 0.0, 1.0
    tgt_norm = Normaliser.fit(w["target"].numpy(), w["target_mask"].numpy())
    return ctx_norm, tgt_norm


def median_lengths(clips: Sequence[Sequence[Frame]]) -> Tuple[np.ndarray, np.ndarray]:
    """Median body (33,) and hand (2,21) bone lengths over all frames; root entries 0."""
    frames = [f for c in clips for f in c]
    body = np.stack([np.asarray(f.body, dtype=float) for f in frames])
    hands = np.stack([np.asarray(f.hands, dtype=float) for f in frames])
    present = np.stack([np.asarray(f.hand_valid, dtype=bool) for f in frames])
    fb_body = np.nan_to_num(bone_lengths(body, BODY_PARENTS), nan=0.0)
    fb_hand = np.stack(
        [
            bone_lengths(np.where(present[:, s, None, None], hands[:, s], np.nan), HAND_PARENTS)
            for s in (0, 1)
        ]
    )
    return fb_body, np.nan_to_num(fb_hand, nan=0.0)


@dataclass
class SeedLengths:
    """Bone lengths a generated clip keeps: body (33,), hands (2,21); always finite."""

    body: np.ndarray
    hands: np.ndarray

    @classmethod
    def from_frames(
        cls,
        frames: Sequence[Frame],
        fallback_hand: np.ndarray,
        fallback_body: Optional[np.ndarray] = None,
    ) -> "SeedLengths":
        """Median over the seed frames; bones never seen fall back to training medians."""
        body = np.stack([np.asarray(f.body, dtype=float) for f in frames])
        b = bone_lengths(body, BODY_PARENTS)
        fb_body = np.zeros(33) if fallback_body is None else np.asarray(fallback_body, float)
        b = np.where(np.isfinite(b), b, fb_body)
        b[ROOT] = 0.0
        hands = np.stack([np.asarray(f.hands, dtype=float) for f in frames])
        present = np.stack([np.asarray(f.hand_valid, dtype=bool) for f in frames])
        fb_hand = np.nan_to_num(np.asarray(fallback_hand, float), nan=0.0)
        h = np.stack(
            [
                bone_lengths(np.where(present[:, s, None, None], hands[:, s], np.nan), HAND_PARENTS)
                for s in (0, 1)
            ]
        )
        h = np.where(np.isfinite(h), h, fb_hand)
        h[:, 0] = 0.0
        return cls(body=np.nan_to_num(b), hands=np.nan_to_num(h))


# ---------------------------------------------------------------- model


class ChunkDenoiser(nn.Module):
    """Transformer over k context tokens and H noisy chunk tokens; predicts the clean chunk.

    Conditioning (diffusion step + gloss + progress t/T) is added to every token. Gloss index
    `n_glosses` is the null (unconditional) token. The presence head is a separate gloss-blind MLP
    over the flattened context and progress.
    """

    def __init__(self, cfg: ChunkConfig, n_glosses: int):
        super().__init__()
        self.cfg, self.n_glosses = cfg, n_glosses
        d = cfg.d_model
        self.ctx_in = nn.Linear(CTX_FRAME_DIM, d)
        self.x_in = nn.Linear(TARGET_FRAME_DIM, d)
        self.pos = nn.Parameter(torch.randn(cfg.k + cfg.horizon, d) * 0.02)
        self.time_mlp = nn.Sequential(nn.Linear(128, d), nn.SiLU(), nn.Linear(d, d))
        self.gloss_emb = nn.Embedding(n_glosses + 1, d)
        self.prog_mlp = nn.Sequential(nn.Linear(1, d), nn.SiLU(), nn.Linear(d, d))
        layer = nn.TransformerEncoderLayer(
            d, cfg.heads, 4 * d, cfg.dropout, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, cfg.layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, TARGET_FRAME_DIM)
        self.presence = nn.Sequential(
            nn.Linear(cfg.k * CTX_FRAME_DIM + 1, 128),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(128, cfg.horizon * 2),
        )

    def forward(
        self,
        x_t: torch.Tensor,
        step: torch.Tensor,
        ctx: torch.Tensor,
        gloss: torch.Tensor,
        progress: torch.Tensor,
    ) -> torch.Tensor:
        cond = (
            self.time_mlp(timestep_embedding(step, 128))
            + self.gloss_emb(gloss)
            + self.prog_mlp(progress.float()[:, None])
        )
        h = torch.cat([self.ctx_in(ctx), self.x_in(x_t)], 1) + self.pos + cond[:, None]
        h = self.encoder(h)
        return self.out(self.out_norm(h[:, self.cfg.k :]))

    def presence_logits(self, ctx: torch.Tensor, progress: torch.Tensor) -> torch.Tensor:
        x = torch.cat([ctx.reshape(ctx.shape[0], -1), progress.float()[:, None]], 1)
        return self.presence(x).reshape(-1, self.cfg.horizon, 2)


def _q_sample(sched: Schedule, x0: torch.Tensor, step: torch.Tensor, noise: torch.Tensor):
    n = x0.shape[0]
    return sched.q_sample(x0.reshape(n, -1), step, noise.reshape(n, -1)).reshape(x0.shape)


def _abar(sched: Schedule, step: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    ab = torch.as_tensor(sched.abar, dtype=like.dtype, device=like.device)[step]
    return ab[:, None, None]


def v_target(
    sched: Schedule, x0: torch.Tensor, noise: torch.Tensor, step: torch.Tensor
) -> torch.Tensor:
    """v = sqrt(abar) * noise - sqrt(1 - abar) * x0 for (B,H,D) tensors and (B,) steps."""
    ab = _abar(sched, step, x0)
    return ab.sqrt() * noise - (1 - ab).sqrt() * x0


def x0_from_v(
    sched: Schedule, x_t: torch.Tensor, v: torch.Tensor, step: torch.Tensor
) -> torch.Tensor:
    """x0 = sqrt(abar) * x_t - sqrt(1 - abar) * v."""
    ab = _abar(sched, step, x_t)
    return ab.sqrt() * x_t - (1 - ab).sqrt() * v


def chunk_loss(
    model: ChunkDenoiser, sched: Schedule, batch: Dict[str, torch.Tensor], p_uncond: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    """(masked MSE on x0 or v per `model.cfg.prediction`, presence BCE) for a normalised batch."""
    x0, m = batch["target"], batch["target_mask"].float()
    n = x0.shape[0]
    step = torch.randint(0, sched.steps, (n,), device=x0.device)
    noise = torch.randn_like(x0)
    x_t = _q_sample(sched, x0, step, noise)
    target = v_target(sched, x0, noise, step) if model.cfg.prediction == "v" else x0
    gloss = batch["gloss"]
    if p_uncond > 0:
        drop = torch.rand(n, device=x0.device) < p_uncond
        gloss = torch.where(drop, torch.full_like(gloss, model.n_glosses), gloss)
    pred = model(x_t, step, batch["ctx"], gloss, batch["progress"])
    mse = (((pred - target) ** 2) * m).sum() / m.sum().clamp(min=1)
    bce = nn.functional.binary_cross_entropy_with_logits(
        model.presence_logits(batch["ctx"], batch["progress"]), batch["present"].float()
    )
    return mse, bce


def augment_windows(
    ctx: torch.Tensor,
    target: torch.Tensor,
    max_yaw: float,
    scale_range: Tuple[float, float],
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Raw windows rotated about the vertical (y) axis; root terms scaled (dirs are scale-free).

    One yaw (radians, uniform in ±max_yaw) and one scale per window. Presence flags untouched.
    """
    n, dev = ctx.shape[0], ctx.device
    yaw = (torch.rand(n, generator=generator) * 2 - 1) * max_yaw
    scale = torch.empty(n).uniform_(*scale_range, generator=generator).to(dev)
    c, s_ = torch.cos(yaw), torch.sin(yaw)
    rot = torch.zeros(n, 3, 3)
    rot[:, 0, 0], rot[:, 0, 2], rot[:, 1, 1], rot[:, 2, 0], rot[:, 2, 2] = c, s_, 1, -s_, c
    rot = rot.to(dev)

    def apply(x, n_vec):
        v = x[..., : 3 * n_vec].reshape(n, x.shape[1], n_vec, 3)
        v = torch.einsum("nij,ntpj->ntpi", rot, v)
        v[:, :, 0] = v[:, :, 0] * scale[:, None, None]
        return torch.cat([v.reshape(n, x.shape[1], -1), x[..., 3 * n_vec :]], -1)

    return apply(ctx, TARGET_FRAME_DIM // 3), apply(target, TARGET_FRAME_DIM // 3)


def context_noise(
    ctx_mask: torch.Tensor, sigma_max: float, generator: Optional[torch.Generator] = None
) -> torch.Tensor:
    """Smooth random-walk noise for normalised contexts (B,k,Dc).

    Per window sigma ~ U(0, sigma_max); Gaussian steps summed over the k frames, scaled so the last
    frame has std sigma. Zero on the presence flags and on masked entries.
    """
    n, k, dc = ctx_mask.shape
    sigma = torch.rand(n, generator=generator) * sigma_max
    steps = torch.randn(n, k, dc, generator=generator) * (sigma / math.sqrt(k))[:, None, None]
    noise = steps.cumsum(1).to(ctx_mask.device)
    noise[..., -2:] = 0.0
    return noise * ctx_mask


# ---------------------------------------------------------------- bundle and sampling


@dataclass
class ChunkBundle:
    model: ChunkDenoiser
    sched: Schedule
    ctx_norm: Normaliser
    tgt_norm: Normaliser
    glosses: List[str]
    config: ChunkConfig
    fallback_hand: np.ndarray  # (2, 21) training-median hand bone lengths
    fallback_body: Optional[np.ndarray] = None  # (33,) training-median body bone lengths

    def save(self, path, extra: Optional[dict] = None) -> None:
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "config": asdict(self.config),
                "ctx_norm": (self.ctx_norm.mean, self.ctx_norm.std),
                "tgt_norm": (self.tgt_norm.mean, self.tgt_norm.std),
                "glosses": list(self.glosses),
                "fallback_hand": np.asarray(self.fallback_hand),
                "fallback_body": (
                    None if self.fallback_body is None else np.asarray(self.fallback_body)
                ),
                "extra": extra or {},
            },
            path,
        )

    @classmethod
    def load(cls, path, device: str = "cpu") -> "ChunkBundle":
        d = torch.load(path, map_location=device, weights_only=False)
        cfg = ChunkConfig(**d["config"])
        model = ChunkDenoiser(cfg, len(d["glosses"]))
        model.load_state_dict(d["state_dict"])
        model.to(device).eval()
        return cls(
            model=model,
            sched=Schedule(cfg.steps),
            ctx_norm=Normaliser(*d["ctx_norm"]),
            tgt_norm=Normaliser(*d["tgt_norm"]),
            glosses=d["glosses"],
            config=cfg,
            fallback_hand=d["fallback_hand"],
            fallback_body=d.get("fallback_body"),
        )


@torch.no_grad()
def sample_chunk(
    bundle: ChunkBundle,
    ctx: torch.Tensor,
    gloss: torch.Tensor,
    progress: torch.Tensor,
    generator: Optional[torch.Generator] = None,
    guidance: float = 1.0,
    energy_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    guide_scale: float = 0.0,
    noise_scale: float = 1.0,
    noise: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Normalised chunks (B,H,D) and presence logits (B,H,2) for normalised contexts (B,k,Dc).

    guidance > 1 applies classifier-free guidance. With `energy_fn` (normalised x0 -> (B,)),
    each predicted x0 takes a gradient step: x0 -= guide_scale * d energy / d x0.
    `noise_scale` multiplies the fresh noise added at each reverse step (a sampling temperature):
    1 is standard DDPM; 0 keeps only the starting noise, so samples still differ by seed.
    `noise` (steps, B, H, D) replaces the random draws: index 0 is the starting noise, index i
    the noise added at reverse step i. `generator` is then unused.
    """
    model, sched, cfg = bundle.model, bundle.sched, bundle.config
    was_training = model.training
    model.eval()  # sampling never uses dropout; the caller's mode is restored on return
    try:
        return _sample_loop(
            model,
            sched,
            cfg,
            ctx,
            gloss,
            progress,
            generator,
            guidance,
            energy_fn,
            guide_scale,
            noise_scale,
            noise,
        )
    finally:
        model.train(was_training)


def _sample_loop(
    model,
    sched,
    cfg,
    ctx,
    gloss,
    progress,
    generator,
    guidance,
    energy_fn,
    guide_scale,
    noise_scale=1.0,
    noise=None,
):
    n, dev = ctx.shape[0], ctx.device
    null = torch.full_like(gloss, model.n_glosses)
    shape = (n, cfg.horizon, TARGET_FRAME_DIM)
    if noise is not None and tuple(noise.shape) != (sched.steps,) + shape:
        raise ValueError(
            f"noise must have shape {(sched.steps,) + shape}, got {tuple(noise.shape)}"
        )

    def draw(i):
        if noise is not None:
            return noise[i].to(dev)
        return torch.randn(shape, generator=generator, device=dev)

    x = draw(0)
    v_pred = cfg.prediction == "v"
    for i in reversed(range(sched.steps)):
        step = torch.full((n,), i, dtype=torch.long, device=dev)
        to_x0 = (lambda out: x0_from_v(sched, x, out, step)) if v_pred else (lambda out: out)
        x0 = to_x0(model(x, step, ctx, gloss, progress))
        if guidance != 1.0:
            x0_u = to_x0(model(x, step, ctx, null, progress))
            x0 = x0_u + guidance * (x0 - x0_u)
        if energy_fn is not None and guide_scale != 0.0:
            with torch.enable_grad():
                xg = x0.detach().requires_grad_(True)
                (grad,) = torch.autograd.grad(energy_fn(xg).sum(), xg)
            x0 = x0 - guide_scale * grad
        mean = sched.coef_x0[i] * x0 + sched.coef_xt[i] * x
        if i > 0:
            x = mean + noise_scale * math.sqrt(sched.post_var[i]) * draw(i)
        else:
            x = mean
    return x, model.presence_logits(ctx, progress)


# ---------------------------------------------------------------- generator


def hysteresis_step(
    state: np.ndarray,
    run: np.ndarray,
    prob: np.ndarray,
    on: float = 0.7,
    off: float = 0.3,
    min_run: int = 3,
) -> np.ndarray:
    """Next per-hand presence: switch on above `on`, off below `off`, only after `min_run` frames.

    `run` is how many frames the current `state` has lasted.
    """
    state = np.asarray(state, bool)
    new = state.copy()
    can = np.asarray(run) >= min_run
    new[can & state & (prob < off)] = False
    new[can & ~state & (prob > on)] = True
    return new


def presence_runs(history: Sequence[Frame]) -> Tuple[np.ndarray, np.ndarray]:
    """(state of the last frame (2,), how many trailing frames share it (2,))."""
    flags = np.stack([np.asarray(f.hand_valid, bool) for f in history])
    state = flags[-1]
    same = flags[::-1] == state
    run = np.where(same.all(0), len(flags), np.argmin(same, axis=0))
    return state.copy(), run


class ChunkDiffusionGenerator:
    """`Generator` backed by the chunk model: samples a chunk, returns its first frame.

    Bone lengths come from the first k frames of the history on the first call and are cached.
    Each call draws a fresh sample (what fixer B needs). Presence uses hysteresis on the chunk's
    first-frame probability, starting from the last history frame's state. `noise_scale` is the
    sampler's per-step noise multiplier (see `sample_chunk`).

    With `persistent_noise`, the first call at each frame t reuses one noise pattern per seed
    instead of a fresh one, so a seed's variation stays the same from frame to frame (no
    re-rolled shake) while different seeds still differ. Repeated calls at the same t (fixer B
    re-drawing a frame) get the 2nd, 3rd, ... pattern of the seed, so re-draws still differ.

    With `noise_drift` d in (0, 1], the pattern drifts slowly instead of staying fixed: at each
    new frame it becomes sqrt(1 - d^2) * previous + d * fresh, which keeps it standard normal.
    d = 0 is the persistent pattern, d = 1 fresh noise every frame. Re-draws at the same frame
    use an independent fresh pattern and do not move the drifting one. Overrides
    `persistent_noise`.
    """

    def __init__(
        self,
        bundle: ChunkBundle,
        gloss: str,
        total_frames: int,
        seed: int = 0,
        guidance: float = 1.0,
        noise_scale: float = 1.0,
        persistent_noise: bool = False,
        noise_drift: Optional[float] = None,
    ):
        if noise_drift is not None and not 0.0 <= noise_drift <= 1.0:
            raise ValueError(f"noise_drift must be in [0, 1], got {noise_drift}")
        self.b = bundle
        self.cfg = bundle.config
        self.gloss_idx = bundle.glosses.index(gloss)
        self.total_frames = total_frames
        self.guidance = guidance
        self.noise_scale = noise_scale
        self.persistent_noise = persistent_noise
        self.noise_drift = noise_drift
        self._pattern: Optional[torch.Tensor] = None  # drifting noise, (steps, 1, H, D)
        self.seed = seed
        self._attempts: Dict[int, int] = {}
        self.device = next(bundle.model.parameters()).device
        self.rng = torch.Generator(device="cpu").manual_seed(seed)
        self.lengths: Optional[SeedLengths] = None

    def _check(self, history: List[Frame]) -> None:
        if len(history) < self.cfg.k:
            raise ValueError(f"history needs at least {self.cfg.k} frames, got {len(history)}")
        if self.lengths is None:
            self.lengths = SeedLengths.from_frames(
                history[: self.cfg.k], self.b.fallback_hand, self.b.fallback_body
            )

    def _context(self, history: List[Frame]) -> torch.Tensor:
        k = self.cfg.k
        arr = {key: torch.as_tensor(v) for key, v in frame_arrays(history[-k:]).items()}
        w = gather_windows(arr, torch.zeros(1, dtype=torch.long), k, 0)
        mean = torch.as_tensor(self.b.ctx_norm.mean)
        std = torch.as_tensor(self.b.ctx_norm.std)
        z = (w["ctx"] - mean) / std * w["ctx_mask"]
        return z.to(self.device)

    def _decode_refs(self, history: List[Frame]):
        """Last root and the last frame's filled body / hand directions.

        Recomputed on every call (about a millisecond): fixers may edit or replace history
        frames in place, so nothing here is cached.
        """
        enc = encode_frames(history[-self.cfg.k :])
        body_f, hand_f = _filled_dirs(enc)
        return enc["root"][-1], body_f[-1], hand_f[-1]

    def decode_torch(
        self, x0_norm: torch.Tensor, history: List[Frame]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Landmarks of normalised chunks: body (B,H,33,3), hands (B,H,2,21,3), differentiable.

        Hands are hand-local (centred on their mean) and decoded whether present or not.
        """
        self._check(history)
        dev, dt = x0_norm.device, x0_norm.dtype
        b, h = x0_norm.shape[:2]
        mean = torch.as_tensor(self.b.tgt_norm.mean[:h], dtype=dt, device=dev)
        std = torch.as_tensor(self.b.tgt_norm.std[:h], dtype=dt, device=dev)
        x = x0_norm * std + mean
        root_last, body_prev, hand_prev = (
            torch.as_tensor(a, dtype=dt, device=dev) for a in self._decode_refs(history)
        )
        root = root_last + x[..., :3]
        dirs = x[..., 3:].reshape(b, h, 75, 3)
        prev = torch.cat([body_prev, hand_prev.reshape(42, 3)], 0).expand(b, 75, 3)
        if self.cfg.relative:
            seen = np.asarray(history[-1].hand_valid, bool) & np.isfinite(
                np.asarray(history[-1].hands, float)
            ).all((-1, -2))
            ref = prev.clone()
            ref[:, 33:] = ref[:, 33:] * torch.as_tensor(
                np.repeat(seen, 21)[:, None], dtype=dt, device=dev
            ).reshape(1, 42, 1)
            dirs = dirs + ref[:, None]
        fixed = []
        for i in range(h):
            d = dirs[:, i]
            bad = d.detach().norm(dim=-1, keepdim=True) < _DEGENERATE
            d = torch.where(bad, prev, d)
            fixed.append(d)
            prev = d
        dirs = torch.stack(fixed, 1)
        body = from_directions_torch(root, dirs[..., :33, :], self.lengths.body, BODY_PARENTS)
        zero = torch.zeros(b, h, 3, dtype=dt, device=dev)
        hands = []
        for s in range(2):
            hd = dirs[..., 33 + 21 * s : 33 + 21 * (s + 1), :]
            pts = from_directions_torch(zero, hd, self.lengths.hands[s], HAND_PARENTS)
            hands.append(pts - pts.mean(-2, keepdim=True))
        return body, torch.stack(hands, 2)

    def _propose(self, history, t, energy_fn=None, guide_scale=0.0) -> Proposal:
        self._check(history)
        ctx = self._context(history)
        gloss = torch.tensor([self.gloss_idx], device=self.device)
        progress = torch.tensor([t / max(self.total_frames, 1)], device=self.device)
        noise = None
        if self.noise_drift is not None:
            attempt = self._attempts.get(t, 0)
            self._attempts[t] = attempt + 1
            noise = self._drift_noise(t, attempt)
            seed = 0  # unused: the noise is given
        elif self.persistent_noise:
            attempt = self._attempts.get(t, 0)
            self._attempts[t] = attempt + 1
            seed = (self.seed * 1_000_003 + attempt) % (2**31 - 1)
        else:
            # draw on CPU for a reproducible stream, then move to the model's device
            seed = int(torch.randint(0, 2**31 - 1, (1,), generator=self.rng))
        g = torch.Generator(device=self.device).manual_seed(seed)
        x0, logits = sample_chunk(
            self.b,
            ctx,
            gloss,
            progress,
            g,
            self.guidance,
            energy_fn,
            guide_scale,
            self.noise_scale,
            noise,
        )
        with torch.no_grad():
            body, hands = self.decode_torch(x0[:, :1].detach().cpu().double(), history)
        prob = torch.sigmoid(logits[0, 0]).cpu().numpy()
        state, run = presence_runs(history)
        present = hysteresis_step(state, run, prob)
        hands = hands[0, 0].numpy().copy()
        hands[~present] = np.nan
        frame = Frame(
            body=body[0, 0].numpy().copy(),
            body_valid=np.asarray(history[-1].body_valid, bool).copy(),
            hands=hands,
            hand_valid=present,
        )
        return Proposal(frame=frame, damage=None)

    def _fresh(self, t: int, attempt: int) -> torch.Tensor:
        shape = (self.b.sched.steps, 1, self.cfg.horizon, TARGET_FRAME_DIM)
        seed = (self.seed * 1_000_003 + t * 1_009 + attempt) % (2**31 - 1)
        return torch.randn(shape, generator=torch.Generator().manual_seed(seed))

    def _drift_noise(self, t: int, attempt: int) -> torch.Tensor:
        """Noise for frame t: the drifting pattern on the first call, a fresh one on re-draws."""
        if attempt > 0:
            return self._fresh(t, attempt)
        d = float(self.noise_drift)
        if self._pattern is None:
            self._pattern = self._fresh(t, 0)
        else:
            self._pattern = math.sqrt(1.0 - d * d) * self._pattern + d * self._fresh(t, 0)
        return self._pattern

    def propose(self, history: List[Frame], t: int) -> Proposal:
        return self._propose(history, t)

    def propose_guided(
        self,
        history: List[Frame],
        t: int,
        energy_fn: Callable[[torch.Tensor], torch.Tensor],
        guide_scale: float,
    ) -> Proposal:
        """`propose` with energy guidance; `energy_fn` gets normalised x0 (B,H,D) -> (B,)."""
        return self._propose(history, t, energy_fn, guide_scale)
