"""Tests for the chunk model's sampling metrics (synthetic data, CPU, no trained models)."""

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kinetic_augment.generation.chunk_diffusion import (  # noqa: E402
    TARGET_FRAME_DIM,
    ChunkBundle,
    ChunkConfig,
    ChunkDenoiser,
    fit_normalisers,
    median_lengths,
    stack_clips,
)
from kinetic_augment.generation.chunk_eval import (  # noqa: E402
    energy_score,
    first_frame_jump,
    free_run,
    is_rest_to_rest,
    noise_sensitivity,
    real_step,
    wrist_path,
)
from kinetic_augment.generation.diffusion import Normaliser, Schedule  # noqa: E402
from kinetic_augment.generation.frames import Frame  # noqa: E402

CFG = ChunkConfig(k=4, horizon=2, d_model=32, layers=1, heads=2, dropout=0.0, steps=5)


def _frames(n, wrist_y=lambda t: 0.0, wrist_x=lambda t: 0.0, hip_y=0.0):
    out = []
    for t in range(n):
        body = np.zeros((33, 3))
        body[23:25, 1] = hip_y
        body[15:17, 0] = wrist_x(t)
        body[15:17, 1] = wrist_y(t)
        out.append(Frame(body, np.ones(33, bool), np.zeros((2, 21, 3)), np.ones(2, bool)))
    return out


def test_energy_score_prefers_calibrated_over_collapsed():
    g = torch.Generator().manual_seed(0)
    truth = torch.randn(32, 2, 5, generator=g)
    mask = torch.ones_like(truth, dtype=torch.bool)
    calibrated = torch.randn(16, 32, 2, 5, generator=g)
    collapsed = 1e-6 * torch.randn(16, 32, 2, 5, generator=g)
    assert energy_score(calibrated, truth, mask) < energy_score(collapsed, truth, mask)


def test_energy_score_respects_mask():
    g = torch.Generator().manual_seed(1)
    truth = torch.randn(8, 2, 5, generator=g)
    mask = torch.rand(8, 2, 5, generator=g) > 0.4
    a = torch.randn(6, 8, 2, 5, generator=g)
    b = torch.where(mask, a, 100 * torch.randn_like(a))
    assert energy_score(a, truth, mask) == pytest.approx(energy_score(b, truth, mask))


def test_wrist_path_and_real_step_on_synthetic_line():
    frames = _frames(30, wrist_x=lambda t: 0.01 * t)
    assert wrist_path(frames, k=16) == pytest.approx(0.01 * (30 - 16), abs=1e-9)
    assert real_step(frames, k=16) == pytest.approx(0.01, abs=1e-9)


def test_wrist_metrics_ignore_non_finite():
    frames = _frames(30, wrist_x=lambda t: 0.01 * t)
    frames[20].body[15:17] = np.nan
    assert wrist_path(frames, k=16) == pytest.approx(0.01 * (30 - 16), abs=1e-9)
    assert real_step(frames, k=16) == pytest.approx(0.01, abs=1e-9)


def test_is_rest_to_rest():
    low = _frames(10, wrist_y=lambda t: -0.05)  # y down: wrists 0.05 m above the hips
    assert is_rest_to_rest(low)
    high = _frames(10, wrist_y=lambda t: -0.30 if t == 0 else -0.05)
    assert not is_rest_to_rest(high)


def test_noise_sensitivity_identity_denoiser():
    class Identity(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x_t, step, ctx, gloss, progress):
            return x_t

    cfg = ChunkConfig(k=4, horizon=2, steps=50)
    n, h, d, dc = 6, cfg.horizon, TARGET_FRAME_DIM, 10
    bundle = SimpleNamespace(
        model=Identity(),
        sched=Schedule(cfg.steps),
        config=cfg,
        ctx_norm=Normaliser(np.zeros(dc, np.float32), np.ones(dc, np.float32)),
        tgt_norm=Normaliser(np.zeros((h, d), np.float32), np.ones((h, d), np.float32)),
    )
    g = torch.Generator().manual_seed(0)
    windows = {
        "ctx": torch.randn(n, cfg.k, dc, generator=g),
        "ctx_mask": torch.ones(n, cfg.k, dc, dtype=torch.bool),
        "target": torch.randn(n, h, d, generator=g),
        "target_mask": torch.ones(n, h, d, dtype=torch.bool),
    }
    slopes = noise_sensitivity(bundle, windows, steps=(0, 20, 40))
    assert set(slopes) == {0, 20, 40}
    for s in slopes.values():
        assert s == pytest.approx(1.0, rel=0.05)


def _bundle(cfg=CFG):
    clips = [_tiny_clip(0), _tiny_clip(1)]
    data = stack_clips(clips, [0, 1], cfg.k, cfg.horizon)
    ctx_norm, tgt_norm = fit_normalisers(data, cfg.k, cfg.horizon)
    fb_body, fb_hand = median_lengths(clips)
    return ChunkBundle(
        model=ChunkDenoiser(cfg, n_glosses=2),
        sched=Schedule(cfg.steps),
        ctx_norm=ctx_norm,
        tgt_norm=tgt_norm,
        glosses=["a", "b"],
        config=cfg,
        fallback_hand=fb_hand,
        fallback_body=fb_body,
    )


def _tiny_clip(seed, n=20):
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 0.2, (33, 3))
    hand = rng.normal(0, 0.03, (2, 21, 3))
    return [
        Frame(
            base + 0.01 * np.sin(0.3 * t + np.arange(33)[:, None]),
            np.ones(33, bool),
            hand + 0.002 * np.cos(0.2 * t),
            np.ones(2, bool),
        )
        for t in range(n)
    ]


def test_free_run_and_first_frame_jump_with_tiny_model():
    b = _bundle()
    frames = _tiny_clip(5, n=12)
    out = free_run(b, "a", frames, k=CFG.k, seed=0)
    assert len(out) == 12
    for i in range(CFG.k):
        assert out[i] is frames[i]
    assert np.isfinite(out[-1].body).all()
    jump = first_frame_jump(b, "a", frames, k=CFG.k, seeds=(0, 1))
    assert np.isfinite(jump) and jump >= 0


def test_wrist_path_bridges_gaps_and_one_wrist_gap():
    frames = _frames(30, wrist_x=lambda t: 0.01 * t)
    for t in (20, 21, 22):
        frames[t].body[15:17] = np.nan
    assert wrist_path(frames, k=16) == pytest.approx(0.14, abs=1e-9)
    frames = _frames(30, wrist_x=lambda t: 0.01 * t)
    frames[25].body[15] = np.nan  # the right wrist still moves
    assert wrist_path(frames, k=16) == pytest.approx(0.14, abs=1e-9)


def test_energy_score_zero_spread_for_identical_samples_large_s():
    g = torch.Generator().manual_seed(2)
    truth = torch.randn(4, 4, 80, generator=g)
    mask = torch.ones_like(truth, dtype=torch.bool)
    one = torch.randn(1, 4, 4, 80, generator=g) * 5 + 3
    samples = one.expand(40, -1, -1, -1).contiguous()
    expected = float((one[0] - truth).reshape(4, -1).norm(dim=-1).mean())
    assert energy_score(samples, truth, mask) == pytest.approx(expected, rel=1e-6)


def test_noise_sensitivity_v_prediction_identity_in_x0_space():
    from kinetic_augment.generation.chunk_diffusion import x0_from_v  # noqa: F401

    class VIdentity(torch.nn.Module):
        """Outputs v such that x0_from_v(x_t, v) == x_t."""

        def __init__(self, sched):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))
            self.abar = torch.as_tensor(sched.abar, dtype=torch.float32)

        def forward(self, x_t, step, ctx, gloss, progress):
            ab = self.abar[step][:, None, None]
            return (ab.sqrt() - 1) * x_t / (1 - ab).sqrt().clamp(min=1e-6)

    cfg = ChunkConfig(k=4, horizon=2, steps=50, prediction="v")
    n, h, d, dc = 6, cfg.horizon, TARGET_FRAME_DIM, 10
    sched = Schedule(cfg.steps)
    bundle = SimpleNamespace(
        model=VIdentity(sched),
        sched=sched,
        config=cfg,
        ctx_norm=Normaliser(np.zeros(dc, np.float32), np.ones(dc, np.float32)),
        tgt_norm=Normaliser(np.zeros((h, d), np.float32), np.ones((h, d), np.float32)),
    )
    g = torch.Generator().manual_seed(0)
    windows = {
        "ctx": torch.randn(n, cfg.k, dc, generator=g),
        "ctx_mask": torch.ones(n, cfg.k, dc, dtype=torch.bool),
        "target": torch.randn(n, h, d, generator=g),
        "target_mask": torch.ones(n, h, d, dtype=torch.bool),
    }
    slopes = noise_sensitivity(bundle, windows, steps=(10, 20, 40))
    for s in slopes.values():
        assert s == pytest.approx(1.0, rel=0.05)
