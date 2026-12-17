"""Tests for swing/twist angles (pure numpy, no model files)."""

import numpy as np

from kinetic_augment.body_model.skeleton import SyntheticSkeleton
from kinetic_augment.generation.angles import (
    bend,
    bone_axes,
    compose,
    relative_angle,
    swing_twist,
    with_bend,
)

AXIS = np.array([0.0, 1.0, 0.0])


def _u(axis):
    e = np.zeros(3)
    e[np.argmin(np.abs(axis))] = 1.0
    u = np.cross(axis, e)
    return u / np.linalg.norm(u)


def test_pure_twist():
    out = swing_twist(np.array([0.7 * AXIS]), AXIS)
    np.testing.assert_allclose(out, [[0.7, 0.0, 0.0]], atol=1e-9)


def test_pure_swing():
    out = swing_twist(np.array([0.5 * _u(AXIS)]), AXIS)
    np.testing.assert_allclose(out, [[0.0, 0.5, 0.0]], atol=1e-9)


def test_round_trip_random():
    rng = np.random.default_rng(0)
    for _ in range(3):
        ax = rng.normal(size=3)
        ax /= np.linalg.norm(ax)
        d = rng.normal(size=(1000, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        r = d * rng.uniform(0, 3.0, size=(1000, 1))
        back = compose(swing_twist(r, ax), ax)
        assert np.all(relative_angle(back, r) < 1e-8)


def test_near_pi_and_identity():
    np.testing.assert_allclose(swing_twist(np.zeros((1, 3)), AXIS), 0.0, atol=1e-12)
    rng = np.random.default_rng(1)
    d = rng.normal(size=(50, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    r = d * (np.pi - 1e-6)
    p = swing_twist(r, AXIS)
    assert not np.isnan(p).any()
    assert np.all(relative_angle(compose(p, AXIS), r) < 1e-8)


def test_bone_axes_synthetic():
    sk = SyntheticSkeleton()
    axes = bone_axes(sk.rest_joints, sk.parents)
    np.testing.assert_allclose(axes, np.tile([1.0, 0.0, 0.0], (4, 1)))


def test_torch_free_modules_import_without_torch():
    import subprocess
    import sys
    import textwrap
    from pathlib import Path

    code = textwrap.dedent("""
        import sys
        class Block:
            def find_spec(self, name, path=None, target=None):
                if name == "torch" or name.startswith("torch."):
                    raise ImportError("torch blocked")
        sys.meta_path.insert(0, Block())
        from kinetic_augment.generation import angles, calibration, checks, frames, metrics
        assert "torch" not in sys.modules
        """)
    src = Path(__file__).resolve().parents[1] / "src"
    subprocess.run([sys.executable, "-c", code], check=True, env={"PYTHONPATH": str(src)})


def test_bend_and_with_bend():
    from scipy.spatial.transform import Rotation

    rv = Rotation.from_euler("zx", [0.4, 0.3]).as_rotvec()
    b = bend(rv, AXIS)
    assert isinstance(b, float) and b > 0
    assert bend(np.stack([rv, rv]), AXIS).shape == (2,)
    out = with_bend(rv, AXIS, 0.7)
    assert np.isclose(bend(out, AXIS), 0.7)
    # twist preserved
    assert np.isclose(swing_twist(out[None], AXIS)[0, 0], swing_twist(rv[None], AXIS)[0, 0])
    zero = with_bend(np.zeros(3), AXIS, 0.5)  # zero swing: no NaN, bend reached
    assert np.isfinite(zero).all() and np.isclose(bend(zero, AXIS), 0.5)
