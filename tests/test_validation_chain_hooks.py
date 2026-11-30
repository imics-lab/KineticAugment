"""The chain's step hook and last_context (validation replay, task 2)."""

import dataclasses
from pathlib import Path

import numpy as np

from kinetic_augment.augmentations.chain import ORDER, AugmentationChain
from kinetic_augment.augmentations.outputs import ClipOutputs
from kinetic_augment.augmentations.profile import load_profile
from tests.clip_fixtures import get_skeleton, synthetic_clip
from tests.hand_assets import requires_smplx

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
DEFAULT = CONFIGS / "slr_week4_default.yaml"


# body.joint_coupled_noise and body.tier1_arm_joints are mutually exclusive in a profile.
ENABLED = tuple(n for n in ORDER if n != "body.joint_coupled_noise")


def _profile():
    return load_profile(DEFAULT, enable=ENABLED, disable=["body.joint_coupled_noise"])


def _run(profile, clip, hook=None, draw_hook=None):
    chain = AugmentationChain(profile, get_skeleton(), draw_hook=draw_hook, step_hook=hook)
    return chain, chain.run(clip)


def _record():
    calls = []
    return calls, lambda name, before, after, draw: calls.append((name, before, after, draw))


@requires_smplx
def test_hooks_do_not_change_results():
    clip, profile = synthetic_clip(frames=24), _profile()
    _, a = _run(profile, clip)
    _, b = _run(profile, clip, hook=lambda *args: None, draw_hook=lambda n, d, aug: d)
    assert a.draws.keys() == b.draws.keys()
    for name in a.draws:
        assert repr(a.draws[name]) == repr(b.draws[name])
    assert a.applied == b.applied and a.fallbacks == b.fallbacks
    for f in dataclasses.fields(ClipOutputs):
        x, y = getattr(a.outputs, f.name), getattr(b.outputs, f.name)
        if isinstance(x, np.ndarray):
            assert np.array_equal(x, y, equal_nan=True), f.name


@requires_smplx
def test_step_hook_order_and_identity():
    calls, hook = _record()
    _run(_profile(), synthetic_clip(frames=24), hook=hook)
    assert [c[0] for c in calls] == list(ENABLED)
    clip_calls = [c for c in calls if not isinstance(c[1], ClipOutputs)]
    assert clip_calls and len(clip_calls) < len(calls)
    for prev, cur in zip(clip_calls, clip_calls[1:]):
        assert cur[1] is prev[2]
    assert all(isinstance(c[1], ClipOutputs) for c in calls[len(clip_calls) :])


@requires_smplx
def test_step_hook_gated():
    profile = _profile()
    profile.entry("body.movement_size").probability = 0.0
    profile.entry("body.movement_size").enabled = True
    calls, hook = _record()
    _, result = _run(profile, synthetic_clip(frames=24), hook=hook)
    (call,) = [c for c in calls if c[0] == "body.movement_size"]
    assert call[3] == {"gated": True}
    assert call[2] is call[1]
    assert result.draws["body.movement_size"] == {"gated": True}


@requires_smplx
def test_step_hook_no_camera():
    clip = synthetic_clip(frames=24).replace(camera=None)
    calls, hook = _record()
    _, result = _run(_profile(), clip, hook=hook)
    (call,) = [c for c in calls if c[0] == "scene.uncentre"]
    assert call[3] is None and call[2] is call[1]
    assert result.fallbacks["scene.uncentre"] == "no_camera"


@requires_smplx
def test_last_context_pivot():
    clip = synthetic_clip(frames=24)
    chain = AugmentationChain(_profile(), get_skeleton())
    assert chain.last_context is None
    chain.run(clip)
    pivot = chain.last_context.pivot
    assert pivot.shape == (3,) and np.isfinite(pivot).all()
    from kinetic_augment.augmentations.outputs import build_outputs

    pose = build_outputs(clip, get_skeleton()).pose_world
    expected = np.median((pose[:, 11] + pose[:, 12]) / 2.0, axis=0)
    assert np.allclose(pivot, expected, atol=1e-9)
