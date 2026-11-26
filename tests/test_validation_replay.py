"""Replay of a generated run with per-step snapshots (validation task 6)."""

import copy
import dataclasses
from pathlib import Path

import numpy as np
import pytest

from kinetic_augment.augmentations.chain import ORDER
from kinetic_augment.augmentations.profile import load_profile
from kinetic_augment.validation.manifest import generate_run, load_source, read_manifest
from kinetic_augment.validation.replay import ReplayResult, replay
from kinetic_augment.validation.results import Status
from tests.clip_fixtures import get_skeleton, synthetic_clip
from tests.hand_assets import requires_smplx

DEFAULT = Path(__file__).resolve().parents[1] / "configs" / "slr_week4_default.yaml"
# body.joint_coupled_noise and body.tier1_arm_joints are mutually exclusive in a profile.
ENABLED = tuple(n for n in ORDER if n != "body.joint_coupled_noise")


def _profile():
    return load_profile(DEFAULT, enable=ENABLED, disable=["body.joint_coupled_noise"])


def _generate(tmp_path, clip, profile=None):
    profile = profile or _profile()
    generate_run([clip], profile, get_skeleton(), tmp_path, 5, 1)
    return list(read_manifest(tmp_path).values())[0]


def _status(result: ReplayResult):
    return {c.name: c.status for c in result.checks}


@requires_smplx
def test_replay_matches_generation(tmp_path):
    record = _generate(tmp_path, synthetic_clip(24))
    result = replay(record, tmp_path, get_skeleton())
    assert _status(result) == {
        "replay.source": Status.PASS,
        "replay.draws": Status.PASS,
        "replay.pivot": Status.PASS,
        "replay.final": Status.PASS,
    }
    # synthetic clip has a camera: every enabled entry is reached once
    enabled = [e.name for e in _profile().entries if e.enabled]
    assert [s.name for s in result.snapshots] == [n for n in ORDER if n in enabled]
    for snap in result.snapshots:
        assert snap.stage in ("clip", "outputs")
        assert snap.before_outputs is not None and snap.after_outputs is not None
        assert not snap.mutated
        assert set(result.ranges) >= {snap.name}
    assert result.context.camera is not None


@requires_smplx
def test_replay_detects_edited_draw(tmp_path):
    record = _generate(tmp_path, synthetic_clip(24))
    entry = record.sampled["scene.scale"]
    assert "factor" in entry
    entry["factor"] = float(entry["factor"]) * 1.05 + 0.01
    result = replay(record, tmp_path, get_skeleton())
    status = _status(result)
    assert status["replay.draws"] == Status.FAIL
    assert status["replay.final"] == Status.FAIL
    assert status["replay.source"] == Status.PASS


@requires_smplx
def test_replay_detects_changed_source(tmp_path):
    clip = synthetic_clip(24)
    record = _generate(tmp_path, clip)
    path = tmp_path / record.source["clip_path"]
    other = clip.replace(transl=clip.transl + 0.01)
    from kinetic_augment.validation.manifest import save_source

    save_source(other, path)
    result = replay(record, tmp_path, get_skeleton())
    assert _status(result)["replay.source"] == Status.FAIL
    assert len(result.checks) == 4  # the rest still ran


@requires_smplx
def test_replay_no_camera_clip(tmp_path):
    clip = synthetic_clip(24).replace(camera=None)
    record = _generate(tmp_path, clip)
    assert record.sampled["scene.uncentre"] == {"skipped": "no_camera"}
    result = replay(record, tmp_path, get_skeleton())
    assert all(s == Status.PASS for s in _status(result).values())
    snap = {s.name: s for s in result.snapshots}["scene.uncentre"]
    assert snap.fallback == "no_camera"
    assert snap.draw is None
    assert snap.after is snap.before
    assert result.context.camera is None


@requires_smplx
def test_replay_flags_in_place_mutation(tmp_path, monkeypatch):
    record = _generate(tmp_path, synthetic_clip(24))
    from kinetic_augment.augmentations.base import AugmentationRegistry

    cls = AugmentationRegistry.get("body.movement_size")
    original = cls.apply

    def sloppy(self, target, draw, ctx):
        target.rotations[...] = target.rotations + 0.0  # same values: in place write
        target.transl[0, 0] += 1e-9  # a real in-place edit of the input
        return original(self, target, draw, ctx)

    monkeypatch.setattr(cls, "apply", sloppy)
    result = replay(record, tmp_path, get_skeleton())
    flags = {s.name: s.mutated for s in result.snapshots}
    assert flags["body.movement_size"] is True
    assert not any(v for k, v in flags.items() if k != "body.movement_size")


@requires_smplx
@pytest.mark.parametrize("drift_deg", [0.0, 1.5])
def test_replay_joint_coupled_noise(tmp_path, drift_deg):
    profile = load_profile(DEFAULT, disable=["body.tier1_arm_joints"])
    entry = profile.entry("body.joint_coupled_noise")
    entry.enabled, entry.probability = True, 1.0
    entry.ranges["drift_deg"] = drift_deg
    record = _generate(tmp_path, synthetic_clip(24), profile)
    assert (record.sampled["body.joint_coupled_noise"]["drift"] is not None) == (drift_deg > 0)
    result = replay(record, tmp_path, get_skeleton())
    assert all(s == Status.PASS for s in _status(result).values()), _status(result)
    assert "body.joint_coupled_noise" in [s.name for s in result.snapshots]


@requires_smplx
def test_replay_gated_entry(tmp_path):
    profile = _profile()
    profile.entry("body.movement_size").probability = 0.0
    record = _generate(tmp_path, synthetic_clip(24), profile)
    assert record.sampled["body.movement_size"] == {"gated": True}
    result = replay(record, tmp_path, get_skeleton())
    assert all(s == Status.PASS for s in _status(result).values()), _status(result)
    snap = {s.name: s for s in result.snapshots}["body.movement_size"]
    assert snap.gated and snap.after is snap.before
