"""Tests for the stand-in loop run script (the smoke test needs the SMPL-X models and a clip)."""

import json
import shutil
import sys
from pathlib import Path

import pytest

from tests.hand_assets import MODEL_DIR, requires_smplx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

CLIP = Path(__file__).resolve().parents[1] / "data" / "test_output" / "01988_hands.npz"
needs_clip = pytest.mark.skipif(not CLIP.exists(), reason="cached test clip absent")


def test_pick_clips_is_deterministic_and_capped():
    from run_standin_loop import pick_clips

    ids = ["c", "a", "d", "b", "e"]
    first = pick_clips(ids, max_clips=3, seed=1)
    assert first == pick_clips(list(reversed(ids)), max_clips=3, seed=1)
    assert len(first) == 3 and set(first) <= set(ids)
    assert pick_clips(ids, max_clips=None, seed=1) == sorted(ids)


def test_clip_seed_differs_per_clip_and_is_stable_across_calls():
    from run_standin_loop import clip_seed

    assert clip_seed(0, "01988") != clip_seed(0, "01991")
    assert clip_seed(0, "01988") == clip_seed(0, "01988")
    assert clip_seed(1, "01988") != clip_seed(0, "01988")


def test_target_flags_report_restricted_draws():
    from run_standin_loop import target_flags

    r = target_flags(_summary())["draws_restricted"]
    assert set(r) == {"angle_violation", "finger_violation"}
    assert "DETECTABLE_FINGER_JOINTS" in r["finger_violation"]


def _summary(**over):
    from kinetic_augment.generation.standin import MAGNITUDES

    recall = {k: {m: 1.0 for m in v} for k, v in MAGNITUDES.items()}
    mpjpe = {k: {"before": 0.05, "after": 0.01} for k in MAGNITUDES}
    s = {"recall": recall, "mpjpe": mpjpe, "fp_rate": 0.0}
    s.update(over)
    return s


def test_target_flags_pass_and_fail():
    from run_standin_loop import target_flags

    t = target_flags(_summary())
    assert t["fp_rate_le_0.01"] is True
    assert all(v["ge_0.90"] is True for v in t["recall_at_largest_magnitude"].values())
    assert all(v is True for v in t["mpjpe_after_lt_before"].values())
    s = _summary(fp_rate=0.02)
    s["recall"]["joint_jump"][0.12] = 0.5
    s["mpjpe"]["bone_stretch"] = {"before": 0.01, "after": 0.02}
    t = target_flags(s)
    assert t["fp_rate_le_0.01"] is False
    assert t["recall_at_largest_magnitude"]["joint_jump"]["ge_0.90"] is False
    assert t["mpjpe_after_lt_before"]["bone_stretch"] is False


def test_target_flags_unmeasured_is_none():
    from run_standin_loop import target_flags

    s = _summary(fp_rate=float("nan"))
    del s["recall"]["bone_stretch"]  # kind never sampled
    del s["recall"]["joint_jump"][0.12]  # largest magnitude never sampled
    s["recall"]["joint_jump"][0.03] = 1.0
    s["mpjpe"]["angle_violation"] = {"before": float("nan"), "after": 0.01}
    del s["mpjpe"]["finger_violation"]
    t = target_flags(s)
    assert t["fp_rate_le_0.01"] is None
    top = t["recall_at_largest_magnitude"]
    assert set(top) == {"bone_stretch", "angle_violation", "joint_jump", "finger_violation"}
    assert top["bone_stretch"]["ge_0.90"] is None
    assert top["joint_jump"]["value"] is None and top["joint_jump"]["ge_0.90"] is None
    assert t["mpjpe_after_lt_before"]["angle_violation"] is None
    assert t["mpjpe_after_lt_before"]["finger_violation"] is None


def test_held_out_clip_ids(tmp_path):
    from run_standin_loop import held_out_clip_ids

    for cid in ("a1", "b2", "c3"):
        (tmp_path / f"{cid}_hands.npz").touch()
    (tmp_path / "other.txt").touch()
    csv_path = tmp_path / "g.csv"
    csv_path.write_text("clip_id,signer_id\nc3,11\na1,10\nb2,12\nzz,10\n")
    assert held_out_clip_ids(tmp_path, csv_path, ["10", 11]) == ["a1", "c3"]
    assert held_out_clip_ids(tmp_path, csv_path, []) == []


@requires_smplx
@needs_clip
def test_script_smoke(tmp_path):
    from kinetic_augment.body_model.hand_observations import load_hand_clip
    from kinetic_augment.generation.angles import bone_axes
    from kinetic_augment.generation.calibration import calibrate
    from kinetic_augment.generation.checks import save_limits
    from kinetic_augment.generation.fitting import FrameFitter
    from kinetic_augment.generation.frames import frames_from_hand_clip
    from run_standin_loop import main

    cache = tmp_path / "cache"
    cache.mkdir()
    shutil.copy(CLIP, cache / CLIP.name)
    frames = frames_from_hand_clip(load_hand_clip(CLIP))[36:128]
    fitter = FrameFitter.for_frames(frames, model_dir=MODEL_DIR)
    axes = bone_axes(fitter.skeleton.rest_joints, fitter.skeleton.parents)
    limits = calibrate([fitter.fit_clip(frames)], [30.0], axes, min_samples=20)
    save_limits(limits, tmp_path / "limits.yaml")

    out = tmp_path / "out"
    main(
        [
            "--cache", str(cache), "--limits", str(tmp_path / "limits.yaml"),
            "--clips", "01988", "--max-clips", "1", "--mode", "teacher", "--k", "8",
            "--max-frames", "30", "--model-dir", MODEL_DIR, "--out", str(out),
        ]
    )  # fmt: skip
    report = json.loads((out / "standin_report.json").read_text())
    teacher = report["teacher"]
    assert "recall" in teacher and "fp_rate" in teacher and "mpjpe" in teacher
    assert (out / "01988_teacher_hands.npz").exists()
    assert (out / "01988_teacher_log.json").exists()
    assert teacher["clips_run"] == ["01988"]
    assert report["jitter_weighting"] == "per-clip mean"
    targets = teacher["targets"]
    assert set(targets["recall_at_largest_magnitude"]) and set(targets["mpjpe_after_lt_before"])
    for v in [teacher["fp_rate"]] + [r for per in teacher["recall"].values() for r in per.values()]:
        assert v is None or v == v  # finite or None, never NaN

    # rebuild from the files on disk: same structure, no refit
    main(
        [
            "--cache", str(cache), "--out", str(out), "--mode", "teacher",
            "--max-frames", "30", "--rebuild-report",
        ]
    )  # fmt: skip
    rebuilt = json.loads((out / "standin_report.json").read_text())
    assert set(rebuilt) == set(report)
    assert set(rebuilt["teacher"]) == set(teacher)
    assert rebuilt["teacher"]["clips_run"] == ["01988"]
    assert rebuilt["teacher"]["fp_rate"] == teacher["fp_rate"]
