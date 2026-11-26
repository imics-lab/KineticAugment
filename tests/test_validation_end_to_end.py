"""Generate then validate a run end to end (validation task 11)."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from kinetic_augment.augmentations import scene as scene_module
from kinetic_augment.augmentations.chain import ORDER
from kinetic_augment.augmentations.profile import load_profile
from kinetic_augment.validation.manifest import generate_run, read_manifest
from kinetic_augment.validation.results import Status
from kinetic_augment.validation.validate import validate_run, validate_sample
from tests.clip_fixtures import get_skeleton, synthetic_clip
from tests.hand_assets import requires_smplx

DEFAULT = Path(__file__).resolve().parents[1] / "configs" / "slr_week4_default.yaml"


def _profile(probability=1.0):
    """The default profile, every enabled entry forced to `probability`."""
    profile = load_profile(DEFAULT)
    for entry in profile.entries:
        if entry.enabled:
            entry.probability = probability
    return profile


def _generate(run_dir, profile=None, variants=1, clip=None):
    profile = profile or _profile()
    generate_run([clip or synthetic_clip(24)], profile, get_skeleton(), run_dir, 3, variants)
    return read_manifest(run_dir)


def _checks(report):
    out = list(report["replay"])
    for step in report["steps"]:
        out += step["checks"]
    return out


@requires_smplx
def test_generate_then_validate_passes(tmp_path):
    manifest = _generate(tmp_path, variants=2)
    summary = validate_run(tmp_path, get_skeleton())
    enabled = [n for n in ORDER if n in {e.name for e in _profile().entries if e.enabled}]
    assert summary["samples"] == len(manifest) == 2
    assert summary["by_status"].get("FAIL", 0) == 0
    assert sum(summary["by_status"].values()) == 2
    assert summary["errors"] == {}
    assert list(summary["by_entry"]) == enabled
    for name, per_entry in summary["by_entry"].items():
        assert sum(per_entry["status"].values()) == 2, name
        assert sum(per_entry["own_status"].values()) == 2, name
        assert sum(per_entry["universal_status"].values()) == 2, name
        assert per_entry["applied"] == 2, name  # probability 1: never gated
    for sid in manifest:
        report = json.loads((tmp_path / "validation" / f"{sid}.json").read_text())
        assert report["status"] in ("PASS", "NOT EVALUATED", "REVIEW")
        assert [st["name"] for st in report["steps"]] == enabled
        assert not any(st["gated"] for st in report["steps"])
        for st in report["steps"]:
            assert len(st["checks"]) > 1, st["name"]  # more than no_mutation ran
    for check, per_check in summary["by_check"].items():
        assert sum(per_check.values()) == 2, check
    text = (tmp_path / "validation" / "summary.md").read_text()
    assert "does not mean a sample is good for training" in text
    assert "| Own checks | Universal checks |" in text
    for row in summary["attention"]:
        assert row["status"] in ("NOT EVALUATED", "REVIEW") and row["count"] >= 1


@requires_smplx
def test_validate_detects_edited_manifest_draw(tmp_path):
    manifest = _generate(tmp_path)
    sid = next(iter(manifest))
    lines = (tmp_path / "manifest.jsonl").read_text().splitlines()
    rec = json.loads(lines[0])
    rec["sampled"]["scene.scale"]["factor"] = rec["sampled"]["scene.scale"]["factor"] + 0.05
    (tmp_path / "manifest.jsonl").write_text(json.dumps(rec) + "\n")
    report = validate_sample(read_manifest(tmp_path)[sid], tmp_path, get_skeleton())
    assert report["status"] == "FAIL"
    draws = [c for c in report["replay"] if c["name"] == "replay.draws"][0]
    assert draws["status"] == "FAIL"


@requires_smplx
def test_validate_detects_broken_entry(tmp_path, monkeypatch):
    cls = scene_module.Scale
    original = cls.apply

    def body_only(self, target, draw, ctx):
        out = original(self, target, draw, ctx)
        factor = float(draw["factor"])
        rest = np.array(out.rest_joints, dtype=float)
        for wrist, lo, hi in ((20, 25, 40), (21, 40, 55)):
            rest[lo:hi] = rest[wrist] + (rest[lo:hi] - rest[wrist]) / factor
        return out.replace(rest_joints=rest)

    monkeypatch.setattr(cls, "apply", body_only)
    profile = load_profile(
        DEFAULT, enable=["scene.scale"], disable=[n for n in ORDER if n != "scene.scale"]
    )
    profile.entry("scene.scale").probability = 1.0
    profile.entry("scene.scale").ranges.update({"factor": [1.2, 1.3]})
    manifest = _generate(tmp_path, profile=profile)
    sid = next(iter(manifest))
    report = validate_sample(manifest[sid], tmp_path, get_skeleton())
    assert report["status"] == "FAIL"
    failed = [c for c in _checks(report) if c["status"] == "FAIL"]
    assert any(c["name"].startswith("scene.scale.") for c in failed), failed


@requires_smplx
def test_validate_ignores_changed_yaml(tmp_path):
    profile_path = tmp_path / "profile.yaml"
    shutil.copy(DEFAULT, profile_path)
    run_dir = tmp_path / "run"
    profile = load_profile(profile_path)
    for entry in profile.entries:
        if entry.enabled:
            entry.probability = 1.0
    generate_run(
        [synthetic_clip(24)], profile, get_skeleton(), run_dir, 3, 1, profile_path=profile_path
    )
    profile_path.write_text("profile_name: other\nseed: 1\nschema_version: 1\nregions: {}\n")
    summary = validate_run(run_dir, get_skeleton())
    assert summary["by_status"].get("FAIL", 0) == 0


@requires_smplx
def test_validate_all_gated(tmp_path):
    manifest = _generate(tmp_path, profile=_profile(probability=0.0))
    sid = next(iter(manifest))
    report = validate_sample(manifest[sid], tmp_path, get_skeleton())
    assert report["status"] == "PASS"
    assert report["steps"] and all(s["gated"] for s in report["steps"])
    for step in report["steps"]:
        assert [c["name"] for c in step["checks"]] == [f"{step['name']}.no_mutation"]


@requires_smplx
def test_validation_json_has_no_nan(tmp_path):
    _generate(tmp_path)
    validate_run(tmp_path, get_skeleton())

    def refuse(token):
        raise ValueError(f"non-finite constant {token}")

    files = list((tmp_path / "validation").glob("*.json"))
    assert len(files) >= 2
    for path in files:
        json.loads(path.read_text(), parse_constant=refuse)


@requires_smplx
def test_validate_run_survives_a_broken_sample(tmp_path):
    manifest = _generate(tmp_path, variants=2)
    first, second = list(manifest)
    (tmp_path / "samples" / f"{first}.npz").unlink()
    summary = validate_run(tmp_path, get_skeleton())
    assert summary["by_status"]["FAIL"] == 1
    report = json.loads((tmp_path / "validation" / f"{first}.json").read_text())
    assert report["status"] == "FAIL" and report["reason"]
    reason = report["reason"].splitlines()[0]
    assert summary["errors"] == {first: reason}
    assert reason in (tmp_path / "validation" / "summary.md").read_text()
    healthy = json.loads((tmp_path / "validation" / f"{second}.json").read_text())
    assert healthy["status"] != "FAIL" and healthy["steps"] and healthy["replay"]
    assert all(v["applied"] == 1 for v in summary["by_entry"].values())


@requires_smplx
def test_validate_run_removes_stale_reports_only_for_full_runs(tmp_path):
    manifest = _generate(tmp_path, variants=2)
    first, second = list(manifest)
    validate_run(tmp_path, get_skeleton())
    stale = tmp_path / "validation" / "gone__x__b0__v0.json"
    stale.write_text("{}")
    validate_run(tmp_path, get_skeleton(), [second])
    assert stale.exists()
    validate_run(tmp_path, get_skeleton())
    assert not stale.exists()
    assert (tmp_path / "validation" / f"{first}.json").exists()


@requires_smplx
@pytest.mark.parametrize("dropped", ["body.joint_coupled_noise", "body.tier1_arm_joints"])
def test_every_entry_enabled_but_one_arm_noise(tmp_path, dropped):
    """All of `ORDER` at probability 1 (one arm-noise entry off, as the two conflict): no FAIL."""
    profile = load_profile(
        DEFAULT, enable=[n for n in ORDER if n != dropped], disable=[dropped]
    )
    for entry in profile.entries:
        if entry.enabled:
            entry.probability = 1.0
    assert {e.name for e in profile.entries if e.enabled} == set(ORDER) - {dropped}
    manifest = _generate(tmp_path, profile=profile)
    summary = validate_run(tmp_path, get_skeleton())
    assert summary["errors"] == {}
    assert summary["by_status"].get("FAIL", 0) == 0, summary["failed"]
    assert summary["samples"] == len(manifest) == 1
    sid = next(iter(manifest))
    report = json.loads((tmp_path / "validation" / f"{sid}.json").read_text())
    assert [st["name"] for st in report["steps"]] == [n for n in ORDER if n != dropped]
    assert not any(st["gated"] for st in report["steps"])
