"""Tests for the plausibility energy used by guided sampling (synthetic data, no models)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kinetic_augment.generation.frames import Frame  # noqa: E402
from kinetic_augment.generation.plausibility import (  # noqa: E402
    PlausibilityLimits,
    calibrate_plausibility,
    energy,
)

FPS = 30.0
DT = 1.0 / FPS


def _hand(curl):
    """(21, 3) hand with every finger bent by ``curl`` radians at each joint."""
    pts = np.zeros((21, 3))
    for f, start in enumerate((1, 5, 9, 13, 17)):
        base = np.array([0.02 * (f - 2), -0.04, 0.0])
        pts[start] = base
        d = np.array([0.0, -1.0, 0.0])
        for k in range(1, 4):
            ang = curl * k
            d = np.array([0.0, -np.cos(ang), np.sin(ang)])
            pts[start + k] = pts[start + k - 1] + 0.025 * d
    return pts


def _clip(n=60, phase=0.0):
    """Smooth synthetic clip: arms swing slowly, fingers curl slowly."""
    frames = []
    for t in range(n):
        s = np.sin(2 * np.pi * (t / n) + phase)
        body = np.zeros((33, 3))
        body[:, 1] = -0.5 + 0.03 * np.arange(33)  # spread so nothing is degenerate
        body[11], body[12] = [0.18, -0.5, 0.0], [-0.18, -0.5, 0.0]
        body[13], body[14] = [0.2, -0.22, 0.0], [-0.2, -0.22, 0.0]
        bend = 0.6 + 0.3 * s
        body[15] = body[13] + 0.25 * np.array([0.0, np.cos(bend), -np.sin(bend)])
        body[16] = body[14] + 0.25 * np.array([0.0, np.cos(bend), -np.sin(bend)])
        body[:, 0] += 0.01 * s
        hands = np.stack([_hand(0.2 + 0.1 * s), _hand(0.2 + 0.1 * s)])
        frames.append(Frame(body, np.ones(33, bool), hands, np.ones(2, bool)))
    return frames


def _tensors(frames):
    body = torch.tensor(np.stack([f.body for f in frames]))
    hands = torch.tensor(np.stack([f.hands for f in frames]))
    return body, hands


def test_zero_energy_on_calibration_clip():
    frames = _clip()
    lim = calibrate_plausibility([frames], [FPS], percentile=100.0)
    body, hands = _tensors(frames)
    e = energy(body[2:], hands[2:], body[:2], DT, lim)
    assert e.shape == ()
    assert float(e) == pytest.approx(0.0, abs=1e-9)
    # batched form: (B, H, ...) -> (B,)
    e2 = energy(
        body[None, 2:12].repeat(3, 1, 1, 1),
        hands[None, 2:12].repeat(3, 1, 1, 1, 1),
        body[None, :2].repeat(3, 1, 1, 1),
        DT,
        lim,
    )
    assert e2.shape == (3,)
    assert torch.allclose(e2, torch.zeros(3, dtype=e2.dtype), atol=1e-9)


def test_jump_gives_positive_differentiable_energy():
    frames = _clip()
    lim = calibrate_plausibility([frames], [FPS], percentile=100.0)
    body, hands = _tensors(frames)
    chunk = body[2:10].clone()
    chunk[3, 15] += torch.tensor([0.0, 0.0, 0.2], dtype=chunk.dtype)  # wrist jumps 20 cm
    chunk.requires_grad_(True)
    e = energy(chunk, hands[2:10], body[:2], DT, lim)
    assert float(e.detach()) > 0
    (g,) = torch.autograd.grad(e, chunk)
    assert torch.isfinite(g).all()
    assert g[3, 15].abs().sum() > 0
    # a small step down the gradient lowers the energy
    e_after = energy(chunk.detach() - 1e-3 * g / g.norm(), hands[2:10], body[:2], DT, lim)
    assert float(e_after) < float(e.detach())


def test_finger_and_elbow_terms():
    frames = _clip()
    lim = calibrate_plausibility([frames], [FPS], percentile=100.0)
    body, hands = _tensors(frames)
    bent = hands[2:6].clone()
    bent[:, 0] = torch.tensor(_hand(1.2))  # left fingers curled far past the cap
    e = energy(body[2:6], bent, body[:2], DT, lim)
    assert float(e) > 0
    # an absent hand (weight 0) contributes nothing
    w = torch.tensor([0.0, 1.0])
    assert float(energy(body[2:6], bent, body[:2], DT, lim, hand_weight=w)) == pytest.approx(0.0)
    straight = body[2:6].clone()
    straight[:, 15] = straight[:, 13] + torch.tensor([0.0, 0.25, 0.0], dtype=straight.dtype)
    hist = straight[:2].clone()
    assert float(energy(straight, hands[2:6], hist, DT, lim)) > 0  # elbow below the band


def test_nan_history_landmark_is_masked():
    frames = _clip()
    lim = calibrate_plausibility([frames], [FPS], percentile=100.0)
    body, hands = _tensors(frames)
    hist = body[:2].clone()
    hist[:, 25] = float("nan")  # invalid leg landmark in the history
    e = energy(body[2:8], hands[2:8], hist, DT, lim)
    assert torch.isfinite(e)
    assert float(e) == pytest.approx(0.0, abs=1e-9)


def test_save_load_roundtrip(tmp_path):
    frames = _clip()
    frames[3].body_valid[30] = False
    lim = calibrate_plausibility([frames, _clip(phase=1.0)], [FPS, FPS])
    p = tmp_path / "plaus.yaml"
    lim.save(p)
    back = PlausibilityLimits.load(p)
    for name in ("speed_mps", "accel_mps2", "elbow_bend", "finger_bend_hi"):
        np.testing.assert_array_equal(getattr(back, name), getattr(lim, name))
    assert np.isnan(lim.finger_bend_hi[0]) and np.isnan(lim.finger_bend_hi[4])
    assert back.meta["percentile"] == 99.5
