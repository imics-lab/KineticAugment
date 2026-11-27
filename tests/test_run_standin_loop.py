"""Tests for the stand-in loop run script (the smoke test needs the SMPL-X models and a clip)."""

import json
import shutil
import sys
from pathlib import Path

import pytest

from tests.hand_assets import MODEL_DIR, requires_smplx

sys.path.insert(0, "scripts")

CLIP = Path(__file__).resolve().parents[1] / "data" / "test_output" / "01988_hands.npz"
needs_clip = pytest.mark.skipif(not CLIP.exists(), reason="cached test clip absent")


def test_pick_clips_is_deterministic_and_capped():
    from run_standin_loop import pick_clips

    ids = ["c", "a", "d", "b", "e"]
    first = pick_clips(ids, max_clips=3, seed=1)
    assert first == pick_clips(list(reversed(ids)), max_clips=3, seed=1)
    assert len(first) == 3 and set(first) <= set(ids)
    assert pick_clips(ids, max_clips=None, seed=1) == sorted(ids)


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
    assert report["clips_run"] == ["01988"]
