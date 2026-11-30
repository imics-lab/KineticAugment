"""Next-frame pose diffusion model: a gloss-conditioned MLP denoiser over the last k frames.

Design: docs/superpowers/specs/2026-11-29-next-frame-diffusion-model-design.md.

A training window is k context frames plus the frame after them. The target is the body's change
from the last context frame (33x3) and both hands' landmarks (2x21x3, hand-local as MediaPipe
gives them). Absent hands are masked out of the loss, and a separate head predicts hand presence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn

from kinetic_augment.generation.frames import Frame
from kinetic_augment.generation.standin import Proposal

BODY_DIM = 33 * 3
HAND_DIM = 2 * 21 * 3
TARGET_DIM = BODY_DIM + HAND_DIM


def ctx_dim(k: int) -> int:
    """Context length: last body (absolute), k-1 earlier bodies relative to it, k hands, k flags."""
    return BODY_DIM + (k - 1) * BODY_DIM + k * HAND_DIM + k * 2


# ---------------------------------------------------------------- features


def _arrays(frames: Sequence[Frame]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    body = np.stack([np.nan_to_num(f.body, nan=0.0) for f in frames]).reshape(len(frames), -1)
    present = np.stack([f.hand_valid for f in frames]).astype(bool)
    hands = np.stack([f.hands for f in frames]).reshape(len(frames), 2, -1)
    present &= np.isfinite(hands).all(-1)
    hands = np.where(present[..., None], np.nan_to_num(hands, nan=0.0), 0.0)
    return body, hands.reshape(len(frames), -1), present


def context_features(body: np.ndarray, hands: np.ndarray, present: np.ndarray) -> np.ndarray:
    """Raw (unnormalised) context vector from k frames; arrays as returned by `_arrays`."""
    last = body[-1]
    rel = (body[:-1] - last).reshape(-1)
    return np.concatenate([last, rel, hands.reshape(-1), present.reshape(-1).astype(np.float64)])


def context_hand_mask(present: np.ndarray, k: int) -> np.ndarray:
    """Per-dimension validity of a context vector: False on the coordinates of absent hands."""
    m = np.ones(ctx_dim(k), dtype=bool)
    start = BODY_DIM * k
    hand_m = np.repeat(present.reshape(k, 2), 63, axis=1).reshape(-1)
    m[start : start + k * HAND_DIM] = hand_m
    return m


def build_windows(clips: Sequence[Sequence[Frame]], glosses: Sequence[int], k: int) -> dict:
    """All (context, target) windows of the clips, as float32/bool arrays."""
    ctx, ctx_m, tgt, tgt_m, pres, gl = [], [], [], [], [], []
    for frames, g in zip(clips, glosses):
        body, hands, present = _arrays(frames)
        for t in range(k, len(frames)):
            sl = slice(t - k, t)
            ctx.append(context_features(body[sl], hands[sl], present[sl]))
            ctx_m.append(context_hand_mask(present[sl], k))
            tgt.append(np.concatenate([body[t] - body[t - 1], hands[t]]))
            tgt_m.append(np.concatenate([np.ones(BODY_DIM, bool), np.repeat(present[t], 63)]))
            pres.append(present[t])
            gl.append(g)
    if not ctx:
        dim = ctx_dim(k)
        return {
            "ctx": np.zeros((0, dim), np.float32),
            "ctx_mask": np.zeros((0, dim), bool),
            "target": np.zeros((0, TARGET_DIM), np.float32),
            "target_mask": np.zeros((0, TARGET_DIM), bool),
            "present": np.zeros((0, 2), bool),
            "gloss": np.zeros(0, np.int64),
        }
    return {
        "ctx": np.asarray(ctx, np.float32),
        "ctx_mask": np.asarray(ctx_m, bool),
        "target": np.asarray(tgt, np.float32),
        "target_mask": np.asarray(tgt_m, bool),
        "present": np.asarray(pres, bool),
        "gloss": np.asarray(gl, np.int64),
    }


@dataclass
class Normaliser:
    """Per-dimension mean/std, computed over valid entries only."""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray, mask: np.ndarray, min_std: float = 1e-4) -> "Normaliser":
        cnt = mask.sum(0)
        xs = np.where(mask, x, 0.0).astype(np.float64)
        mean = xs.sum(0) / np.maximum(cnt, 1)
        var = (np.where(mask, x - mean, 0.0) ** 2).sum(0) / np.maximum(cnt, 1)
        std = np.maximum(np.sqrt(var), min_std)
        return cls(mean.astype(np.float32), std.astype(np.float32))

    def encode(self, x: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
        z = (x - self.mean) / self.std
        return np.where(mask, z, 0.0).astype(np.float32) if mask is not None else z

    def decode(self, z: np.ndarray) -> np.ndarray:
        return z * self.std + self.mean


# ---------------------------------------------------------------- model


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class _Block(nn.Module):
    def __init__(self, width: int, dropout: float = 0.0):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width)
        self.film = nn.Linear(width, 2 * width)
        self.fc2 = nn.Linear(width, width)
        self.act = nn.SiLU()

    def forward(self, h: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        scale, shift = self.film(emb).chunk(2, dim=-1)
        y = self.act(self.fc1(self.norm(h)))
        y = y * (1 + scale) + shift
        return h + self.fc2(self.drop(self.act(y)))


class NextFrameDenoiser(nn.Module):
    """Predicts the clean target from a noised one, the context, the gloss and the step.

    Gloss index `n_glosses` is the null (unconditional) token.
    """

    def __init__(
        self, k: int, n_glosses: int, width: int = 512, n_blocks: int = 4, dropout: float = 0.0
    ):
        super().__init__()
        self.k, self.n_glosses, self.width, self.dropout = k, n_glosses, width, dropout
        self.ctx_enc = nn.Sequential(
            nn.Linear(ctx_dim(k), width), nn.SiLU(), nn.Linear(width, width)
        )
        self.gloss_emb = nn.Embedding(n_glosses + 1, width)
        self.time_mlp = nn.Sequential(nn.Linear(128, width), nn.SiLU(), nn.Linear(width, width))
        self.inp = nn.Linear(TARGET_DIM, width)
        self.blocks = nn.ModuleList([_Block(width, dropout) for _ in range(n_blocks)])
        self.out_norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, TARGET_DIM)
        # Separate from the denoiser and blind to the gloss: it overfits much faster than the
        # denoiser, so training snapshots it on its own validation loss.
        self.presence = nn.Sequential(
            nn.Linear(ctx_dim(k), 128), nn.SiLU(), nn.Dropout(dropout), nn.Linear(128, 2)
        )

    def cond(self, ctx: torch.Tensor, gloss: torch.Tensor) -> torch.Tensor:
        return self.ctx_enc(ctx) + self.gloss_emb(gloss)

    def presence_logits(self, ctx: torch.Tensor) -> torch.Tensor:
        return self.presence(ctx)

    def forward(self, x_t: torch.Tensor, step: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        emb = cond + self.time_mlp(timestep_embedding(step, 128))
        h = self.inp(x_t)
        for b in self.blocks:
            h = b(h, emb)
        return self.out(self.out_norm(h))


# ---------------------------------------------------------------- diffusion


class Schedule:
    """Cosine noise schedule (Nichol & Dhariwal) with x0-parameterised DDPM steps."""

    def __init__(self, steps: int = 50):
        self.steps = steps
        s = 0.008
        x = np.linspace(0, steps, steps + 1)
        ac = np.cos(((x / steps) + s) / (1 + s) * math.pi / 2) ** 2
        ac = ac / ac[0]
        betas = np.clip(1 - ac[1:] / ac[:-1], 0, 0.999)
        alphas = 1 - betas
        abar = np.cumprod(alphas)
        abar_prev = np.concatenate([[1.0], abar[:-1]])
        self.betas = betas
        self.abar = abar
        self.coef_x0 = betas * np.sqrt(abar_prev) / (1 - abar)
        self.coef_xt = (1 - abar_prev) * np.sqrt(alphas) / (1 - abar)
        self.post_var = betas * (1 - abar_prev) / (1 - abar)

    def q_sample(self, x0: torch.Tensor, step: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        ab = torch.as_tensor(self.abar, dtype=x0.dtype, device=x0.device)[step][:, None]
        return ab.sqrt() * x0 + (1 - ab).sqrt() * noise


@torch.no_grad()
def sample(
    model: NextFrameDenoiser,
    sched: Schedule,
    ctx: torch.Tensor,
    gloss: torch.Tensor,
    generator: Optional[torch.Generator] = None,
    guidance: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Draw normalised targets and presence logits for a batch of contexts.

    guidance 1.0 is plain conditional sampling; > 1 applies classifier-free guidance.
    """
    n = ctx.shape[0]
    dev = ctx.device
    cond = model.cond(ctx, gloss)
    ucond = model.cond(ctx, torch.full_like(gloss, model.n_glosses)) if guidance != 1.0 else None
    x = torch.randn(n, TARGET_DIM, generator=generator, device=dev)
    for i in reversed(range(sched.steps)):
        step = torch.full((n,), i, dtype=torch.long, device=dev)
        x0 = model(x, step, cond)
        if ucond is not None:
            x0_u = model(x, step, ucond)
            x0 = x0_u + guidance * (x0 - x0_u)
        mean = sched.coef_x0[i] * x0 + sched.coef_xt[i] * x
        if i > 0:
            noise = torch.randn(n, TARGET_DIM, generator=generator, device=dev)
            x = mean + math.sqrt(sched.post_var[i]) * noise
        else:
            x = mean
    return x, model.presence_logits(ctx)


def diffusion_loss(
    model: NextFrameDenoiser, sched: Schedule, batch: Dict[str, torch.Tensor], p_uncond: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    """(masked x0 MSE, presence BCE) for a normalised batch."""
    x0, m = batch["target"], batch["target_mask"].float()
    n = x0.shape[0]
    step = torch.randint(0, sched.steps, (n,), device=x0.device)
    noise = torch.randn_like(x0)
    x_t = sched.q_sample(x0, step, noise)
    gloss = batch["gloss"]
    if p_uncond > 0:
        drop = torch.rand(n, device=x0.device) < p_uncond
        gloss = torch.where(drop, torch.full_like(gloss, model.n_glosses), gloss)
    cond = model.cond(batch["ctx"], gloss)
    pred = model(x_t, step, cond)
    mse = (((pred - x0) ** 2) * m).sum() / m.sum().clamp(min=1)
    bce = nn.functional.binary_cross_entropy_with_logits(
        model.presence_logits(batch["ctx"]), batch["present"].float()
    )
    return mse, bce


def augment_raw(
    ctx: torch.Tensor,
    target: torch.Tensor,
    k: int,
    max_yaw: float,
    scale_range: Tuple[float, float],
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rotate every 3-vector about the vertical (y) axis and scale it, one draw per sample.

    Every context and target coordinate is linear in the landmarks (absolute body, body
    differences, hand-local hands; absent hands are zeros), so the same rotation applies to all
    of them. The 2k presence flags at the end of the context are left alone.
    """
    n = ctx.shape[0]
    dev = ctx.device
    yaw = (torch.rand(n, generator=generator) * 2 - 1) * max_yaw
    scale = torch.empty(n).uniform_(*scale_range, generator=generator)
    c, s_ = torch.cos(yaw), torch.sin(yaw)
    rot = torch.zeros(n, 3, 3)
    rot[:, 0, 0], rot[:, 0, 2], rot[:, 1, 1], rot[:, 2, 0], rot[:, 2, 2] = c, s_, 1, -s_, c
    rot = (rot * scale[:, None, None]).to(dev)
    n_flags = 2 * k
    xyz = ctx[:, :-n_flags].reshape(n, -1, 3)
    ctx = torch.cat([torch.einsum("nij,npj->npi", rot, xyz).reshape(n, -1), ctx[:, -n_flags:]], 1)
    target = torch.einsum("nij,npj->npi", rot, target.reshape(n, -1, 3)).reshape(n, -1)
    return ctx, target


# ---------------------------------------------------------------- bundle and generator


@dataclass
class ModelBundle:
    model: NextFrameDenoiser
    sched: Schedule
    ctx_norm: Normaliser
    tgt_norm: Normaliser
    glosses: List[str]
    k: int

    def save(self, path, extra: Optional[dict] = None) -> None:
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "width": self.model.width,
                "n_blocks": len(self.model.blocks),
                "dropout": self.model.dropout,
                "steps": self.sched.steps,
                "ctx_norm": (self.ctx_norm.mean, self.ctx_norm.std),
                "tgt_norm": (self.tgt_norm.mean, self.tgt_norm.std),
                "glosses": list(self.glosses),
                "k": self.k,
                "extra": extra or {},
            },
            path,
        )

    @classmethod
    def load(cls, path, device: str = "cpu") -> "ModelBundle":
        d = torch.load(path, map_location=device, weights_only=False)
        model = NextFrameDenoiser(
            d["k"], len(d["glosses"]), d["width"], d["n_blocks"], d.get("dropout", 0.0)
        )
        model.load_state_dict(d["state_dict"])
        model.to(device).eval()
        return cls(
            model=model,
            sched=Schedule(d["steps"]),
            ctx_norm=Normaliser(*d["ctx_norm"]),
            tgt_norm=Normaliser(*d["tgt_norm"]),
            glosses=d["glosses"],
            k=d["k"],
        )


class DiffusionGenerator:
    """`Generator` backed by the trained model. Proposals carry no damage.

    Each call to `propose` draws a fresh sample, so calling it again on the same history gives a
    different frame (what fixer B needs).
    """

    def __init__(self, bundle: ModelBundle, gloss: str, seed: int = 0, guidance: float = 1.0):
        self.b = bundle
        self.gloss_idx = bundle.glosses.index(gloss)
        self.guidance = guidance
        self.device = next(bundle.model.parameters()).device
        self.rng = torch.Generator(device="cpu").manual_seed(seed)

    def encode_history(self, history: List[Frame]) -> torch.Tensor:
        k = self.b.k
        if len(history) < k:
            raise ValueError(f"history needs at least {k} frames")
        body, hands, present = _arrays(history[-k:])
        raw = context_features(body, hands, present)
        z = self.b.ctx_norm.encode(raw, context_hand_mask(present, k))
        return torch.as_tensor(z[None], dtype=torch.float32, device=self.device)

    def decode(self, z: np.ndarray, logits: np.ndarray, last: Frame) -> Frame:
        x = self.b.tgt_norm.decode(z)
        body = np.nan_to_num(last.body, nan=0.0) + x[:BODY_DIM].reshape(33, 3)
        present = logits > 0.0
        hands = x[BODY_DIM:].reshape(2, 21, 3).astype(np.float64)
        hands[~present] = np.nan
        return Frame(
            body=body.astype(np.float64),
            body_valid=last.body_valid.copy(),
            hands=hands,
            hand_valid=present.copy(),
        )

    def propose(self, history: List[Frame], t: int) -> Proposal:
        ctx = self.encode_history(history)
        gloss = torch.tensor([self.gloss_idx], device=self.device)
        # draw on CPU for a reproducible stream, then move to the model's device
        seed = int(torch.randint(0, 2**31 - 1, (1,), generator=self.rng))
        g = torch.Generator(device=self.device).manual_seed(seed)
        z, logits = sample(self.b.model, self.b.sched, ctx, gloss, g, self.guidance)
        frame = self.decode(z[0].cpu().numpy(), logits[0].cpu().numpy(), history[-1])
        return Proposal(frame=frame, damage=None)
