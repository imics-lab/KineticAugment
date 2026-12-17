"""Tests for the skeleton-constrained chunk diffusion model (synthetic data, CPU, no models)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kinetic_augment.generation.chunk_diffusion import (  # noqa: E402
    CTX_FRAME_DIM,
    TARGET_FRAME_DIM,
    ChunkBundle,
    ChunkConfig,
    ChunkDenoiser,
    ChunkDiffusionGenerator,
    SeedLengths,
    chunk_loss,
    encode_frames,
    fit_normalisers,
    gather_windows,
    hysteresis_step,
    median_lengths,
    sample_chunk,
    _q_sample,
    stack_clips,
    v_target,
    x0_from_v,
)
from kinetic_augment.generation.diffusion import Schedule  # noqa: E402
from kinetic_augment.generation.frames import Frame  # noqa: E402
from kinetic_augment.generation.skeleton_tree import BODY_PARENTS, bone_lengths  # noqa: E402

CFG = ChunkConfig(k=4, horizon=2, d_model=32, layers=1, heads=2, dropout=0.0, steps=5)


def _clip(n=20, seed=0, absent_left=(), nan_leg=()):
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 0.2, (33, 3))
    hand = rng.normal(0, 0.03, (2, 21, 3))
    frames = []
    for t in range(n):
        body = base + 0.01 * np.sin(0.3 * t + np.arange(33)[:, None])
        if t in nan_leg:
            body = body.copy()
            body[27] = np.nan
        hands = hand + 0.002 * np.cos(0.2 * t)
        present = np.array([t not in absent_left, True])
        hands = hands.copy()
        hands[~present] = np.nan
        frames.append(Frame(body, np.ones(33, bool), hands, present))
    return frames


def _bundle(cfg=CFG):
    clips = [_clip(seed=0), _clip(seed=1)]
    data = stack_clips(clips, [0, 1], cfg.k, cfg.horizon)
    ctx_norm, tgt_norm = fit_normalisers(data, cfg.k, cfg.horizon)
    fb_body, fb_hand = median_lengths(clips)
    return (
        ChunkBundle(
            model=ChunkDenoiser(cfg, n_glosses=2),
            sched=Schedule(cfg.steps),
            ctx_norm=ctx_norm,
            tgt_norm=tgt_norm,
            glosses=["a", "b"],
            config=cfg,
            fallback_hand=fb_hand,
            fallback_body=fb_body,
        ),
        data,
    )


def _batch(b, data, idx):
    """Normalised batch of the windows with row indices `idx`."""
    arr = {k: torch.as_tensor(v) for k, v in data.items()}
    w = gather_windows(arr, arr["starts"][idx], b.config.k, b.config.horizon)
    cm, cs = (torch.as_tensor(a) for a in (b.ctx_norm.mean, b.ctx_norm.std))
    tm, ts = (torch.as_tensor(a) for a in (b.tgt_norm.mean, b.tgt_norm.std))
    w["ctx"] = (w["ctx"] - cm) / cs * w["ctx_mask"]
    w["target"] = (w["target"] - tm) / ts * w["target_mask"]
    w["gloss"] = torch.as_tensor(data["gloss"])[idx]
    w["progress"] = torch.as_tensor(data["progress"])[idx]
    return w


def test_window_shapes():
    k, h = CFG.k, CFG.horizon
    clips = [_clip(n=20), _clip(n=k + h - 1, seed=2), _clip(n=12, seed=3, absent_left={9})]
    data = stack_clips(clips, [0, 1, 1], k, h)
    # the short clip is skipped; windows per clip = n - k - h + 1
    assert len(data["starts"]) == (20 - k - h + 1) + (12 - k - h + 1)
    assert set(data["gloss"].tolist()) == {0, 1}
    assert np.all((data["progress"] > 0) & (data["progress"] < 1))
    arr = {n: torch.as_tensor(v) for n, v in data.items()}
    idx = torch.as_tensor(data["starts"])
    w = gather_windows(arr, idx, k, h)
    n = len(idx)
    assert w["ctx"].shape == (n, k, CTX_FRAME_DIM)
    assert w["ctx_mask"].shape == (n, k, CTX_FRAME_DIM)
    assert w["target"].shape == (n, h, TARGET_FRAME_DIM)
    assert w["target_mask"].shape == (n, h, TARGET_FRAME_DIM)
    assert w["present"].shape == (n, h, 2)
    assert torch.isfinite(w["ctx"]).all() and torch.isfinite(w["target"]).all()
    # root relative to the last context frame is zero there
    assert torch.allclose(w["ctx"][:, -1, :3], torch.zeros(n, 3))
    # chunks holding the third clip's frame 9 (left hand absent) mask that hand's directions
    absent = ~w["present"][..., 0]
    assert int(absent.sum()) == h  # frame 9 falls in exactly `h` chunks
    hand_l = slice(3 + 99, 3 + 99 + 63)
    assert not w["target_mask"][..., hand_l][absent].any()


def test_encode_frames_nan_leg_masked():
    frames = _clip(n=6, nan_leg={2})
    enc = encode_frames(frames)
    assert enc["root"].shape == (6, 3) and enc["body_dirs"].shape == (6, 33, 3)
    assert enc["hand_dirs"].shape == (6, 2, 21, 3) and enc["present"].shape == (6, 2)
    # bones touching landmark 27 (its own bone from 25 and its children 29, 31) are missing
    assert not enc["body_valid"][2, [27, 29, 31]].any()
    assert enc["body_valid"][3, [27, 29, 31]].all()
    assert np.isfinite(enc["body_dirs"]).all() and np.isfinite(enc["hand_dirs"]).all()


def test_train_step_reduces_loss():
    torch.manual_seed(0)
    b, data = _bundle()
    batch = _batch(b, data, torch.arange(len(data["starts"])))

    def eval_loss():
        with torch.random.fork_rng():
            torch.manual_seed(123)
            m, c = chunk_loss(b.model, b.sched, batch, p_uncond=0.0)
        return (m + c).item()

    before = eval_loss()
    opt = torch.optim.Adam(b.model.parameters(), lr=3e-3)
    for _ in range(20):
        m, c = chunk_loss(b.model, b.sched, batch, p_uncond=0.1)
        opt.zero_grad()
        (m + c).backward()
        opt.step()
    assert eval_loss() < 0.8 * before


def test_generator_bone_lengths_constant():
    b, _ = _bundle()
    hist = _clip(n=CFG.k, seed=5, nan_leg={1})
    seed_len = bone_lengths(np.stack([f.body for f in hist]), BODY_PARENTS)
    gen = ChunkDiffusionGenerator(b, "a", total_frames=20, seed=1)
    for t in range(CFG.k, CFG.k + 10):
        f = gen.propose(hist, t).frame
        assert f.body.shape == (33, 3) and f.hands.shape == (2, 21, 3)
        assert np.isfinite(f.body).all()
        hist.append(f)
    for f in hist[CFG.k :]:
        for c, p in enumerate(BODY_PARENTS):
            if p < 0:
                continue
            length = np.linalg.norm(f.body[c] - f.body[p])
            assert abs(length - seed_len[c]) < 1e-6
        for s in range(2):
            assert np.isfinite(f.hands[s]).all() == bool(f.hand_valid[s])


def test_generator_seeded_and_resamples():
    b, _ = _bundle()
    hist = _clip(n=6)
    a = ChunkDiffusionGenerator(b, "b", total_frames=20, seed=3).propose(hist, 6).frame
    c = ChunkDiffusionGenerator(b, "b", total_frames=20, seed=3).propose(hist, 6).frame
    np.testing.assert_array_equal(a.body, c.body)
    gen = ChunkDiffusionGenerator(b, "b", total_frames=20, seed=3, guidance=2.0)
    x, y = gen.propose(hist, 6).frame, gen.propose(hist, 6).frame
    assert not np.allclose(x.body, y.body)


def test_presence_hysteresis():
    state, run = np.array([False, True]), np.array([5, 5])
    probs = [0.6, 0.75, 0.2, 0.1, 0.5, 0.25, 0.8]
    seq = []
    for p in probs:
        new = hysteresis_step(state, run, np.array([p, 1.0 - p]))
        run = np.where(new == state, run + 1, 1)
        state = new
        seq.append(state.copy())
    seq = np.array(seq)
    # left: 0.6 holds off (below 0.7); 0.75 turns on; 0.2 and 0.1 cannot turn off before a run
    # of 3; 0.5 holds; 0.25 turns off (run 4 >= 3); 0.8 cannot turn on (run 1)
    np.testing.assert_array_equal(seq[:, 0], [False, True, True, True, True, False, False])
    # right: probs 0.4, 0.25 -> off; 0.8, 0.9 cannot turn on (run < 3); 0.5 holds; 0.75 turns on
    np.testing.assert_array_equal(seq[:, 1], [True, False, False, False, False, True, True])


def test_presence_initial_state_from_last_seed_frame():
    b, _ = _bundle()
    with torch.no_grad():
        b.model.presence[-1].bias.fill_(0.0)  # p = 0.5 is inside the band: state must hold
        b.model.presence[-1].weight.zero_()
    hist = _clip(n=6, absent_left={5})
    f = ChunkDiffusionGenerator(b, "a", total_frames=20).propose(hist, 6).frame
    np.testing.assert_array_equal(f.hand_valid, [False, True])


def test_history_too_short_raises():
    b, _ = _bundle()
    gen = ChunkDiffusionGenerator(b, "a", total_frames=20)
    with pytest.raises(ValueError, match="at least"):
        gen.propose(_clip(n=CFG.k - 1), CFG.k - 1)


def test_absent_seed_hand_uses_fallback():
    b, _ = _bundle()
    with torch.no_grad():  # force both hands on
        b.model.presence[-1].weight.zero_()
        b.model.presence[-1].bias.fill_(10.0)
    hist = _clip(n=8, absent_left=set(range(8)))
    gen = ChunkDiffusionGenerator(b, "a", total_frames=20, seed=0)
    f = gen.propose(hist, 8).frame
    assert f.hand_valid[0]
    assert np.isfinite(f.hands).all()
    np.testing.assert_allclose(gen.lengths.hands[0, 1:], b.fallback_hand[0, 1:])
    assert np.isfinite(gen.lengths.hands).all() and np.isfinite(gen.lengths.body).all()


def test_seed_lengths_fallback():
    frames = _clip(n=4, absent_left={0, 1, 2, 3})
    fb = np.full((2, 21), 0.5)
    sl = SeedLengths.from_frames(frames, fb)
    np.testing.assert_allclose(sl.hands[0, 1:], 0.5)
    assert not np.allclose(sl.hands[1, 1:], 0.5)
    assert np.isfinite(sl.body).all()


def test_bundle_round_trip(tmp_path):
    b, data = _bundle()
    path = tmp_path / "m.pt"
    b.save(path, extra={"note": 1})
    b2 = ChunkBundle.load(path)
    assert b2.config == b.config and b2.glosses == b.glosses
    np.testing.assert_array_equal(b2.fallback_hand, b.fallback_hand)
    np.testing.assert_array_equal(b2.tgt_norm.mean, b.tgt_norm.mean)
    hist = _clip(n=6)
    f1 = ChunkDiffusionGenerator(b, "a", total_frames=20, seed=4).propose(hist, 6).frame
    f2 = ChunkDiffusionGenerator(b2, "a", total_frames=20, seed=4).propose(hist, 6).frame
    np.testing.assert_allclose(f1.body, f2.body, atol=1e-6)


def test_guidance_hook_lowers_energy():
    b, data = _bundle()
    batch = _batch(b, data, torch.arange(3))

    def energy(x0):
        return (x0**2).sum(dim=(1, 2))

    def run(**kw):
        g = torch.Generator().manual_seed(7)
        x0, logits = sample_chunk(b, batch["ctx"], batch["gloss"], batch["progress"], g, **kw)
        assert x0.shape == (3, CFG.horizon, TARGET_FRAME_DIM) and logits.shape == (
            3,
            CFG.horizon,
            2,
        )
        return energy(x0)

    plain = run()
    guided = run(energy_fn=energy, guide_scale=0.2)
    assert (guided < plain).all()


def test_propose_guided_and_decode_torch_differentiable():
    b, _ = _bundle()
    hist = _clip(n=6)
    gen = ChunkDiffusionGenerator(b, "a", total_frames=20, seed=0)
    x0 = torch.randn(2, CFG.horizon, TARGET_FRAME_DIM, requires_grad=True)
    body, hands = gen.decode_torch(x0, hist)
    assert body.shape == (2, CFG.horizon, 33, 3) and hands.shape == (2, CFG.horizon, 2, 21, 3)
    (body.square().sum() + hands.square().sum()).backward()
    assert torch.isfinite(x0.grad).all() and x0.grad.abs().sum() > 0
    # hands are hand-local: centred on their mean
    assert torch.allclose(hands.mean(-2), torch.zeros(2, CFG.horizon, 2, 3), atol=1e-6)
    calls = []

    def energy(x):
        calls.append(1)
        bd, _ = gen.decode_torch(x, hist)
        return bd[..., 15, 1].sum(-1)

    f = gen.propose_guided(hist, 6, energy, 0.1).frame
    assert len(calls) == CFG.steps and np.isfinite(f.body).all()


def test_mirror_frame_is_an_involution_and_swaps_sides():
    from kinetic_augment.generation.chunk_diffusion import mirror_frame

    f = _clip(n=1, absent_left={0})[0]
    m = mirror_frame(f)
    np.testing.assert_array_equal(m.hand_valid, [True, False])
    np.testing.assert_allclose(m.body[12], f.body[11] * [-1, 1, 1])
    back = mirror_frame(m)
    np.testing.assert_allclose(back.body, f.body)
    np.testing.assert_allclose(back.hands, f.hands)


def test_to_right_handed_mirrors_only_left_handed_clips():
    from kinetic_augment.generation.chunk_diffusion import mirror_frame, to_right_handed

    clip = _clip(n=3, absent_left={0})
    kept = to_right_handed(clip, left_handed=False)
    assert all(a is b for a, b in zip(kept, clip))
    flipped = to_right_handed(clip, left_handed=True)
    for a, b in zip(flipped, clip):
        np.testing.assert_allclose(a.body, mirror_frame(b).body)
        np.testing.assert_array_equal(a.hand_valid, mirror_frame(b).hand_valid)


def test_load_left_handed_signers_reads_ids_as_strings(tmp_path):
    from kinetic_augment.generation.chunk_diffusion import load_left_handed_signers

    p = tmp_path / "lh.yaml"
    p.write_text("left_handed_signers: [31, '116']\n")
    assert load_left_handed_signers(p) == {"31", "116"}
    (tmp_path / "empty.yaml").write_text("")
    assert load_left_handed_signers(tmp_path / "empty.yaml") == frozenset()


def test_repo_left_handed_config_lists_signers_31_and_116():
    from pathlib import Path

    from kinetic_augment.generation.chunk_diffusion import load_left_handed_signers

    root = Path(__file__).resolve().parents[1]
    assert load_left_handed_signers(root / "configs/left_handed_signers.yaml") == {"31", "116"}


def test_augment_windows_keeps_unit_dirs_and_flags():
    from kinetic_augment.generation.chunk_diffusion import augment_windows

    data = stack_clips([_clip()], [0], CFG.k, CFG.horizon)
    arr = {k: torch.as_tensor(v) for k, v in data.items()}
    w = gather_windows(arr, arr["starts"][:3], CFG.k, CFG.horizon)
    g = torch.Generator().manual_seed(0)
    c2, t2 = augment_windows(w["ctx"], w["target"], 0.5, (1.2, 1.2), g)
    torch.testing.assert_close(c2[..., -2:], w["ctx"][..., -2:])
    dirs = lambda x: x[..., 3 : 3 + 99].reshape(*x.shape[:2], 33, 3).norm(dim=-1)  # noqa: E731
    torch.testing.assert_close(dirs(c2), dirs(w["ctx"]))
    torch.testing.assert_close(dirs(t2), dirs(w["target"]))
    torch.testing.assert_close(t2[..., :3].norm(dim=-1), 1.2 * w["target"][..., :3].norm(dim=-1))


def test_context_noise_is_a_random_walk():
    from kinetic_augment.generation.chunk_diffusion import context_noise

    mask = torch.ones(4000, 16, CTX_FRAME_DIM, dtype=torch.bool)
    mask[0, :, 5] = False
    g = torch.Generator().manual_seed(0)
    noise = context_noise(mask, 0.3, g)
    assert (noise[..., -2:] == 0).all() and (noise[0, :, 5] == 0).all()
    # sigma ~ U(0, 0.3): last-frame variance E[sigma^2] = 0.03; first frame 1/16 of that
    assert noise[:, -1, :-2].var().item() == pytest.approx(0.03, rel=0.1)
    assert noise[:, 0, :-2].var().item() == pytest.approx(0.03 / 16, rel=0.1)


def test_decode_follows_a_replaced_last_frame():
    b, _ = _bundle()
    hist = _clip(n=6)
    gen = ChunkDiffusionGenerator(b, "a", total_frames=20, seed=0)
    gen.propose(hist, 6)
    x0 = torch.zeros(1, CFG.horizon, TARGET_FRAME_DIM, dtype=torch.float64)
    root_mean = torch.as_tensor(b.tgt_norm.mean[0, :3], dtype=torch.float64)
    body, _ = gen.decode_torch(x0, hist)
    np.testing.assert_allclose(body[0, 0, 23].numpy(), hist[-1].body[23] + root_mean.numpy())
    # replace the last frame in place (same list length), then mutate it in place too
    moved = Frame(hist[-1].body + 0.5, hist[-1].body_valid, hist[-1].hands, hist[-1].hand_valid)
    hist[-1] = moved
    body, _ = gen.decode_torch(x0, hist)
    np.testing.assert_allclose(body[0, 0, 23].numpy(), moved.body[23] + root_mean.numpy())
    moved.body[23] += 1.0
    body, _ = gen.decode_torch(x0, hist)
    np.testing.assert_allclose(body[0, 0, 23].numpy(), moved.body[23] + root_mean.numpy())


def test_sampling_ignores_dropout_and_restores_mode():
    cfg = ChunkConfig(k=4, horizon=2, d_model=32, layers=1, heads=2, dropout=0.5, steps=5)
    b, data = _bundle(cfg)
    b.model.train()
    batch = _batch(b, data, torch.arange(2))

    def draw():
        g = torch.Generator().manual_seed(11)
        return sample_chunk(b, batch["ctx"], batch["gloss"], batch["progress"], g)

    (x1, l1), (x2, l2) = draw(), draw()
    torch.testing.assert_close(x1, x2)
    torch.testing.assert_close(l1, l2)
    assert b.model.training
    hist = _clip(n=6)
    f1 = ChunkDiffusionGenerator(b, "a", total_frames=20, seed=2).propose(hist, 6).frame
    f2 = ChunkDiffusionGenerator(b, "a", total_frames=20, seed=2).propose(hist, 6).frame
    np.testing.assert_array_equal(f1.body, f2.body)


def test_v_roundtrip():
    sched = Schedule(50)
    x0 = torch.randn(3, 4, TARGET_FRAME_DIM)
    eps = torch.randn_like(x0)
    step = torch.tensor([0, 25, 49])
    x_t = _q_sample(sched, x0, step, eps)
    v = v_target(sched, x0, eps, step)
    assert torch.allclose(x0_from_v(sched, x_t, v, step), x0, atol=1e-5)


def test_old_bundle_defaults_and_identical_samples(tmp_path):
    b, data = _bundle()
    batch = _batch(b, data, torch.arange(2))

    def draw(bundle):
        g = torch.Generator().manual_seed(3)
        return sample_chunk(bundle, batch["ctx"], batch["gloss"], batch["progress"], g)[0]

    before = draw(b)
    path = tmp_path / "m.pt"
    b.save(path)
    d = torch.load(path, weights_only=False)
    del d["config"]["prediction"], d["config"]["relative"]
    torch.save(d, path)
    old = ChunkBundle.load(path)
    assert old.config.prediction == "x0" and old.config.relative is False
    torch.testing.assert_close(draw(old), before, rtol=0, atol=0)


def _real_like_clip(n=14):
    """Rigid body and hands that rotate and drift (bone lengths constant); left hand absent early."""
    rng = np.random.default_rng(5)
    base, hand = rng.normal(0, 0.2, (33, 3)), rng.normal(0, 0.03, (2, 21, 3))
    frames = []
    for t in range(n):
        a = 0.08 * t
        rot = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        hands = hand @ rot.T + 0.01 * t
        present = np.array([t >= 8, True])
        hands[~present] = np.nan
        frames.append(Frame(base @ rot.T + 0.01 * t, np.ones(33, bool), hands, present))
    return frames


def test_relative_encode_decode_roundtrip():
    from kinetic_augment.generation.skeleton_tree import HAND_PARENTS

    cfg = ChunkConfig(k=4, horizon=2, d_model=32, layers=1, heads=2, dropout=0.0, steps=5,
                      relative=True)  # fmt: skip
    clip = _real_like_clip()
    # context frames 4..7 (left hand absent in the last), targets 8 and 9 (left hand present)
    data = stack_clips([clip], [0], cfg.k, cfg.horizon)
    arr = {k: torch.as_tensor(v) for k, v in data.items()}
    w = gather_windows(arr, torch.tensor([4]), cfg.k, cfg.horizon, relative=True)
    assert not clip[7].hand_valid[0] and clip[8].hand_valid[0]
    b, _ = _bundle(cfg)
    b.tgt_norm = type(b.tgt_norm)(np.zeros_like(b.tgt_norm.mean), np.ones_like(b.tgt_norm.std))
    gen = ChunkDiffusionGenerator(b, "a", total_frames=20)
    body_len = np.nan_to_num(bone_lengths(np.stack([clip[9].body]), BODY_PARENTS))
    hand_len = np.stack([bone_lengths(clip[9].hands[s][None], HAND_PARENTS) for s in range(2)])
    gen.lengths = SeedLengths(body=body_len, hands=np.nan_to_num(hand_len))
    body, hands = gen.decode_torch(w["target"].double(), clip[:8])
    for i, f in enumerate(clip[8:10]):
        np.testing.assert_allclose(body[0, i].numpy(), f.body, atol=1e-5)
        for s in range(2):
            local = f.hands[s] - f.hands[s].mean(0)
            np.testing.assert_allclose(hands[0, i, s].numpy(), local, atol=1e-5)


def test_relative_commutes_with_yaw():
    from kinetic_augment.generation.chunk_diffusion import augment_windows

    clip = _real_like_clip()
    data = stack_clips([clip], [0], CFG.k, CFG.horizon)
    starts = torch.tensor([0, 3, 6])
    arr = {k: torch.as_tensor(v) for k, v in data.items()}
    w = gather_windows(arr, starts, CFG.k, CFG.horizon, relative=True)
    g = torch.Generator().manual_seed(1)
    c2, t2 = augment_windows(w["ctx"], w["target"], 0.7, (1.0, 1.0), g)
    # rotate the raw per-frame arrays with the same yaws
    g = torch.Generator().manual_seed(1)
    yaw = (torch.rand(3, generator=g) * 2 - 1) * 0.7
    for j in range(3):
        c, s_ = torch.cos(yaw[j]), torch.sin(yaw[j])
        rot = torch.tensor([[c, 0, s_], [0, 1, 0], [-s_, 0, c]])
        rarr = dict(arr)
        for key in ("root", "ctx_dirs", "tgt_dirs", "ref_dirs"):
            x = arr[key]
            rarr[key] = (x.reshape(x.shape[0], -1, 3) @ rot.T).reshape(x.shape)
        wr = gather_windows(rarr, starts[j : j + 1], CFG.k, CFG.horizon, relative=True)
        # masked-out dirs are zero in ctx_dirs but not necessarily elsewhere; compare masked
        m = w["target_mask"][j : j + 1]
        torch.testing.assert_close(t2[j : j + 1] * m, wr["target"] * m, atol=1e-5, rtol=0)


def test_v_prediction_sampler_returns_x0_scale():
    cfg = ChunkConfig(k=4, horizon=2, d_model=32, layers=1, heads=2, dropout=0.0, steps=5,
                      prediction="v")  # fmt: skip
    b, data = _bundle(cfg)
    batch = _batch(b, data, torch.arange(3))
    shapes = []

    def energy(x0):
        shapes.append(tuple(x0.shape))
        return (x0**2).sum(dim=(1, 2))

    g = torch.Generator().manual_seed(2)
    x, logits = sample_chunk(
        b, batch["ctx"], batch["gloss"], batch["progress"], g, guidance=2.0,
        energy_fn=energy, guide_scale=0.1,
    )  # fmt: skip
    assert x.shape == (3, 2, TARGET_FRAME_DIM) and torch.isfinite(x).all()
    assert shapes and set(shapes) == {(3, 2, TARGET_FRAME_DIM)}


def test_chunk_loss_v_finite_and_differs_from_x0():
    b, data = _bundle()
    batch = _batch(b, data, torch.arange(4))
    losses = {}
    for pred in ("x0", "v"):
        b.model.cfg.prediction = pred
        torch.manual_seed(0)
        mse, bce = chunk_loss(b.model, b.sched, batch, 0.0)
        assert torch.isfinite(mse) and torch.isfinite(bce)
        losses[pred] = mse.item()
    assert losses["x0"] != losses["v"]


def test_fit_normalisers_relative_differs():
    data = stack_clips([_clip(), _clip(seed=1)], [0, 1], CFG.k, CFG.horizon)
    _, t_abs = fit_normalisers(data, CFG.k, CFG.horizon)
    _, t_rel = fit_normalisers(data, CFG.k, CFG.horizon, relative=True)
    assert np.isfinite(t_rel.mean).all() and np.isfinite(t_rel.std).all()
    assert not np.allclose(t_abs.mean, t_rel.mean)


def test_stack_clips_mirror_keeps_ref_dirs():
    data = stack_clips([_clip()], [0], CFG.k, CFG.horizon, mirror=True)
    assert data["ref_dirs"].shape == data["tgt_dirs"].shape


def test_noise_scale_changes_samples_but_keeps_seed_variety():
    b, data = _bundle()
    batch = _batch(b, data, torch.arange(3))

    def run(seed, scale):
        g = torch.Generator().manual_seed(seed)
        return sample_chunk(
            b, batch["ctx"], batch["gloss"], batch["progress"], g, noise_scale=scale
        )[0]

    cold_a, cold_b = run(1, 0.0), run(2, 0.0)
    assert not torch.allclose(cold_a, cold_b)  # the starting noise still differs by seed
    torch.testing.assert_close(cold_a, run(1, 0.0))  # reproducible for a seed
    assert not torch.allclose(cold_a, run(1, 1.0))  # the per-step noise is really scaled
    torch.testing.assert_close(run(1, 1.0), run(1, 1.0))


def test_generator_passes_noise_scale():
    b, _ = _bundle()
    hist = _clip(n=6)
    full = ChunkDiffusionGenerator(b, "a", total_frames=20, seed=5).propose(hist, 6).frame
    gen = ChunkDiffusionGenerator(b, "a", total_frames=20, seed=5, noise_scale=0.0)
    assert gen.noise_scale == 0.0
    cold = gen.propose(hist, 6).frame
    assert not np.allclose(full.body, cold.body)


def test_persistent_noise_reuses_pattern_per_frame_but_redraws_differ():
    b, _ = _bundle()
    hist = _clip(n=6)

    def gen(seed):
        return ChunkDiffusionGenerator(b, "a", total_frames=20, seed=seed, persistent_noise=True)

    g = gen(3)
    first = g.propose(hist, 6).frame
    redraw = g.propose(hist, 6).frame  # fixer B re-drawing the same frame
    assert not np.allclose(first.body, redraw.body)
    later = g.propose(hist, 7).frame  # first draw at the next frame: same pattern as at frame 6
    again = gen(3)
    again.propose(hist, 6)
    np.testing.assert_allclose(again.propose(hist, 7).frame.body, later.body)
    assert not np.allclose(gen(4).propose(hist, 6).frame.body, first.body)  # seeds differ


def test_sample_chunk_uses_given_noise():
    b, data = _bundle()
    batch = _batch(b, data, torch.arange(1))
    ctx, gloss, progress = batch["ctx"], batch["gloss"], batch["progress"]
    shape = (b.sched.steps, 1, b.config.horizon, TARGET_FRAME_DIM)
    noise = torch.randn(shape, generator=torch.Generator().manual_seed(0))
    x1, _ = sample_chunk(b, ctx, gloss, progress, torch.Generator().manual_seed(1), noise=noise)
    x2, _ = sample_chunk(b, ctx, gloss, progress, torch.Generator().manual_seed(2), noise=noise)
    torch.testing.assert_close(x1, x2)
    with pytest.raises(ValueError):
        sample_chunk(b, ctx, gloss, progress, noise=noise[:, :, :1])


def test_noise_drift_pattern_moves_slowly_and_redraws_are_fresh():
    b, _ = _bundle()
    hist = _clip(n=6)
    g = ChunkDiffusionGenerator(b, "a", total_frames=20, seed=3, noise_drift=0.2)
    g.propose(hist, 6)
    p6 = g._pattern.clone()
    redraw = g.propose(hist, 6)  # a re-draw does not move the drifting pattern
    torch.testing.assert_close(g._pattern, p6)
    assert redraw is not None
    g.propose(hist, 7)
    p7 = g._pattern
    corr = torch.corrcoef(torch.stack([p6.flatten(), p7.flatten()]))[0, 1]
    assert 0.95 < float(corr) < 0.995  # sqrt(1 - 0.2^2) = 0.98
    assert abs(float(p7.std()) - 1.0) < 0.05  # stays standard normal
    zero = ChunkDiffusionGenerator(b, "a", total_frames=20, seed=3, noise_drift=0.0)
    zero.propose(hist, 6)
    q6 = zero._pattern.clone()
    zero.propose(hist, 7)
    torch.testing.assert_close(zero._pattern, q6)  # d = 0 is a fixed pattern
    with pytest.raises(ValueError):
        ChunkDiffusionGenerator(b, "a", total_frames=20, noise_drift=1.5)
