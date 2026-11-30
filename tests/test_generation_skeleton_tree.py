"""Tests for the skeleton tree direction representation (synthetic data, no model files)."""

import numpy as np
import pytest

from kinetic_augment.generation.skeleton_tree import (
    BODY_PARENTS,
    HAND_PARENTS,
    bone_lengths,
    fill_invalid,
    from_directions,
    from_directions_torch,
    to_directions,
)

RNG = np.random.default_rng(0)
LENGTHS = RNG.uniform(0.05, 0.4, 33)


def _random_dirs(t, n):
    d = RNG.normal(size=(t, n, 3))
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def _body_points(t=10):
    root = RNG.normal(size=(t, 3))
    return from_directions(root, _random_dirs(t, 33), LENGTHS, BODY_PARENTS)


def test_round_trip_exact():
    pts = _body_points()
    root, dirs, valid = to_directions(pts, BODY_PARENTS)
    assert valid.sum() == pts.shape[0] * 32
    back = from_directions(root, dirs, bone_lengths(pts, BODY_PARENTS), BODY_PARENTS)
    assert np.allclose(back, pts, atol=1e-9)


def test_lengths_fixed_under_direction_noise():
    pts = _body_points()
    root, dirs, _ = to_directions(pts, BODY_PARENTS)
    lengths = bone_lengths(pts, BODY_PARENTS)
    noisy = dirs + 0.3 * RNG.normal(size=dirs.shape)
    out = from_directions(root, noisy, lengths, BODY_PARENTS)
    for c, p in enumerate(BODY_PARENTS):
        if p >= 0:
            got = np.linalg.norm(out[:, c] - out[:, p], axis=-1)
            assert np.allclose(got, lengths[c], atol=1e-9)


def test_torch_matches_numpy():
    torch = pytest.importorskip("torch")
    pts = _body_points()
    root, dirs, _ = to_directions(pts, BODY_PARENTS)
    lengths = bone_lengths(pts, BODY_PARENTS)
    ref = from_directions(root, dirs, lengths, BODY_PARENTS)
    d = torch.tensor(dirs, dtype=torch.float64, requires_grad=True)
    got = from_directions_torch(torch.tensor(root), d, lengths, BODY_PARENTS)
    assert np.allclose(got.detach().numpy(), ref, atol=1e-6)
    got.sum().backward()
    assert d.grad is not None and torch.isfinite(d.grad).all()
    # batched over leading dims
    batched = from_directions_torch(
        torch.tensor(root)[None].repeat(2, 1, 1), d[None].repeat(2, 1, 1, 1), lengths, BODY_PARENTS
    )
    assert batched.shape == (2,) + pts.shape


@pytest.mark.parametrize("parents,n", [(BODY_PARENTS, 33), (HAND_PARENTS, 21)])
def test_tree_is_valid(parents, n):
    assert len(parents) == n
    assert sum(p == -1 for p in parents) == 1
    assert all(p < n for p in parents)
    for i in range(n):
        node, steps = i, 0
        while parents[node] != -1:
            node = parents[node]
            steps += 1
            assert steps <= n, "cycle"


def test_nan_end_marks_invalid():
    pts = _body_points(5)
    pts[2, 27] = np.nan
    _, dirs, valid = to_directions(pts, BODY_PARENTS)
    assert not valid[2, 27]
    assert not valid[2, 29] and not valid[2, 31]  # children of the NaN node
    assert valid[1, 27]
    assert not np.isnan(dirs).any()
    assert np.isnan(bone_lengths(pts, BODY_PARENTS)[23])  # root


def test_fill_invalid_no_nan():
    pts = _body_points(6)
    pts[0:2, 15] = np.nan
    pts[:, 31] = np.nan  # never observed
    root, dirs, valid = to_directions(pts, BODY_PARENTS)
    filled = fill_invalid(dirs, valid)
    assert not np.isnan(filled).any()
    assert np.allclose(filled[0, 15], dirs[2, 15])  # leading gap from next valid
    assert np.allclose(filled[:, 31], [0.0, 1.0, 0.0])
    lengths = np.nan_to_num(bone_lengths(pts, BODY_PARENTS))
    assert not np.isnan(from_directions(root, filled, lengths, BODY_PARENTS)).any()
