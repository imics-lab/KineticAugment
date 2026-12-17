"""Tests for the next-frame diffusion model (synthetic data, no model files)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kinetic_augment.generation.diffusion import (  # noqa: E402
    BODY_DIM,
    TARGET_DIM,
    DiffusionGenerator,
    ModelBundle,
    NextFrameDenoiser,
    Normaliser,
    Schedule,
    build_windows,
    ctx_dim,
    diffusion_loss,
)
from kinetic_augment.generation.frames import Frame  # noqa: E402


def _clip(n=20, seed=0, drop_left=()):
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 0.2, (33, 3))
    hand = rng.normal(0, 0.03, (2, 21, 3))
    frames = []
    for t in range(n):
        body = base + 0.01 * t
        hands = hand + 0.001 * t
        valid = np.array([t not in drop_left, True])
        hands = hands.copy()
        hands[~valid] = np.nan
        frames.append(Frame(body, np.ones(33, bool), hands, valid))
    return frames


def _bundle(k=4, n_glosses=2, steps=5):
    w = build_windows([_clip(), _clip(seed=1)], [0, 1], k)
    return ModelBundle(
        model=NextFrameDenoiser(k, n_glosses, width=32, n_blocks=1),
        sched=Schedule(steps),
        ctx_norm=Normaliser.fit(w["ctx"], w["ctx_mask"]),
        tgt_norm=Normaliser.fit(w["target"], w["target_mask"]),
        glosses=["a", "b"],
        k=k,
    )


def test_windows_shapes_and_masks():
    k = 4
    w = build_windows([_clip(n=10, drop_left={6})], [0], k)
    assert w["ctx"].shape == (6, ctx_dim(k))
    assert w["target"].shape == (6, TARGET_DIM)
    # window with target t=6 has the left hand absent: its target dims are masked
    i = 6 - k
    assert not w["present"][i, 0] and w["present"][i, 1]
    assert not w["target_mask"][i, BODY_DIM : BODY_DIM + 63].any()
    assert w["target_mask"][i, BODY_DIM + 63 :].all()
    assert np.isfinite(w["ctx"]).all() and np.isfinite(w["target"]).all()
    # body target is the change from the previous frame (0.01 per coordinate)
    np.testing.assert_allclose(w["target"][:, :BODY_DIM], 0.01, atol=1e-6)


def test_windows_skip_short_clip():
    w = build_windows([_clip(n=3)], [0], 4)
    assert w["ctx"].shape == (0, ctx_dim(4))


def test_normaliser_ignores_masked_entries():
    x = np.array([[1.0, 100.0], [3.0, -50.0]])
    m = np.array([[True, False], [True, False]])
    n = Normaliser.fit(x, m)
    assert n.mean[0] == pytest.approx(2.0) and n.mean[1] == 0.0
    np.testing.assert_allclose(n.decode(n.encode(x)), x, rtol=1e-6)


def test_schedule_is_monotone():
    s = Schedule(50)
    assert np.all(np.diff(s.abar) < 0) and 0 < s.abar[-1] < 0.01


def test_loss_decreases_on_tiny_set():
    torch.manual_seed(0)
    b = _bundle()
    w = build_windows([_clip(), _clip(seed=1)], [0, 1], b.k)
    batch = {
        "ctx": torch.tensor(b.ctx_norm.encode(w["ctx"], w["ctx_mask"])),
        "target": torch.tensor(b.tgt_norm.encode(w["target"], w["target_mask"])),
        "target_mask": torch.tensor(w["target_mask"]),
        "present": torch.tensor(w["present"]),
        "gloss": torch.tensor(w["gloss"]),
    }
    opt = torch.optim.Adam(b.model.parameters(), lr=3e-3)
    first = None
    for _ in range(150):
        mse, bce = diffusion_loss(b.model, b.sched, batch, p_uncond=0.0)
        loss = mse + bce
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.7 * first


def test_generator_proposes_valid_frame_and_is_seeded(tmp_path):
    b = _bundle()
    path = tmp_path / "m.pt"
    b.save(path)
    b2 = ModelBundle.load(path)
    hist = _clip(n=6)
    p1 = DiffusionGenerator(b2, "b", seed=3).propose(hist, 6)
    p2 = DiffusionGenerator(b2, "b", seed=3).propose(hist, 6)
    assert p1.damage is None
    f = p1.frame
    assert f.body.shape == (33, 3) and f.hands.shape == (2, 21, 3)
    assert np.isfinite(f.body).all()
    for s in range(2):
        assert np.isfinite(f.hands[s]).all() == bool(f.hand_valid[s])
    np.testing.assert_array_equal(p1.frame.body, p2.frame.body)
    # successive draws differ (fixer B relies on this)
    gen = DiffusionGenerator(b2, "b", seed=3)
    a, c = gen.propose(hist, 6).frame, gen.propose(hist, 6).frame
    assert not np.allclose(a.body, c.body)


def test_generator_guidance_and_short_history():
    b = _bundle()
    gen = DiffusionGenerator(b, "a", seed=0, guidance=2.0)
    assert np.isfinite(gen.propose(_clip(n=5), 5).frame.body).all()
    with pytest.raises(ValueError):
        gen.propose(_clip(n=2), 2)


def test_augment_raw_rotates_about_vertical_and_scales():
    from kinetic_augment.generation.diffusion import augment_raw

    k = 4
    w = build_windows([_clip()], [0], k)
    ctx, tgt = torch.tensor(w["ctx"][:3]), torch.tensor(w["target"][:3])
    g = torch.Generator().manual_seed(0)
    c2, t2 = augment_raw(ctx, tgt, k, max_yaw=0.5, scale_range=(1.2, 1.2), generator=g)
    # flags untouched; vertical (y) coordinates only scaled; xz norms scaled
    torch.testing.assert_close(c2[:, -2 * k :], ctx[:, -2 * k :])
    a, b = ctx[:, : -2 * k].reshape(3, -1, 3), c2[:, : -2 * k].reshape(3, -1, 3)
    torch.testing.assert_close(b[..., 1], 1.2 * a[..., 1])
    torch.testing.assert_close(b[..., [0, 2]].norm(dim=-1), 1.2 * a[..., [0, 2]].norm(dim=-1))
    assert not torch.allclose(b, 1.2 * a)
    torch.testing.assert_close(t2.reshape(3, -1, 3)[..., 1], 1.2 * tgt.reshape(3, -1, 3)[..., 1])
