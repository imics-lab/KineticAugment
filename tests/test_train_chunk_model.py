"""Smoke test of scripts/train_chunk_model.py on tiny synthetic cached clips (CPU)."""

import csv
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from kinetic_augment.body_model.hand_observations import HandClip, save_hand_clip  # noqa: E402
from kinetic_augment.generation.chunk_diffusion import ChunkBundle  # noqa: E402


def write_clip(path, seed, n=20):
    rng = np.random.default_rng(seed)
    t = np.arange(n)[:, None, None]
    pose = rng.normal(0, 0.2, (1, 33, 3)) + 0.01 * np.sin(0.3 * t + np.arange(33)[None, :, None])
    hands = rng.normal(0, 0.03, (1, 2, 21, 3)) + 0.002 * np.cos(0.2 * t[..., None])
    clip = HandClip(
        world=np.broadcast_to(hands, (n, 2, 21, 3)).astype(np.float32).copy(),
        image=np.zeros((n, 2, 21, 3), np.float32),
        present=np.ones((n, 2), bool),
        handedness_score=np.ones((n, 2), np.float32),
        label_agrees=np.ones((n, 2), bool),
        unassigned=np.zeros(n, np.int8),
        pose_world=pose.astype(np.float32),
        pose_image=np.zeros((n, 33, 3), np.float32),
        pose_visibility=np.ones((n, 33), np.float32),
        timestamp_ms=np.arange(n) * 33.0,
        width=64,
        height=64,
        fps=30.0,
    )
    save_hand_clip(path, clip)


def write_limits(path, held):
    yaml.safe_dump(
        {
            "angle": {},
            "speed": {},
            "accel": {},
            "residual_body_m": 0.1,
            "residual_hand_mm": 10.0,
            "axes": [[1.0, 0.0, 0.0]],
            "meta": {"held_out_signers": held},
        },
        open(path, "w"),
    )


def make_dataset(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    rows = [
        ("c1", "a", "1", "train"),
        ("c2", "b", "1", "train"),
        ("c3", "a", "2", "val"),
        ("c4", "b", "3", "train"),  # held-out signer
    ]
    for i, (cid, *_rest) in enumerate(rows):
        write_clip(cache / f"{cid}_hands.npz", i)
    csv_path = tmp_path / "clips.csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["clip_id", "gloss", "signer_id", "split"])
        w.writerows(rows)
    limits = tmp_path / "limits.yaml"
    write_limits(limits, ["3"])
    lefties = tmp_path / "left.yaml"
    yaml.safe_dump({"left_handed_signers": ["2"]}, open(lefties, "w"))
    return cache, csv_path, limits, lefties


def run_train(tmp_path, extra):
    import train_chunk_model

    cache, csv_path, limits, lefties = make_dataset(tmp_path)
    out = tmp_path / "model" / "m.pt"
    train_chunk_model.main(
        ["--cache", str(cache), "--csv", str(csv_path), "--limits", str(limits)]
        + ["--left-handed", str(lefties), "--out", str(out), "--device", "cpu"]
        + ["--k", "4", "--horizon", "2", "--d-model", "16", "--layers", "1", "--heads", "2"]
        + ["--diffusion-steps", "5", "--batch", "8"]
        + extra
    )
    return out


def test_train_smoke_v_relative_energy(tmp_path):
    out = run_train(
        tmp_path,
        ["--steps", "4", "--eval-every", "2", "--prediction", "v", "--relative"]
        + ["--stop-on", "energy", "--energy-windows", "8", "--energy-samples", "2"],
    )
    bundle = ChunkBundle.load(out)
    assert bundle.config.prediction == "v"
    assert bundle.config.relative is True
    log = __import__("json").loads((out.parent / "chunk_train_log.json").read_text())
    assert all(np.isfinite(r["energy"]) for r in log["curve"])
    extra = torch.load(out, weights_only=False)["extra"]
    assert extra["prediction"] == "v" and extra["relative"] is True
    assert extra["stop_on"] == "energy"


def test_train_defaults_keep_x0_and_mse(tmp_path):
    out = run_train(tmp_path, ["--steps", "2", "--eval-every", "2"])
    bundle = ChunkBundle.load(out)
    assert bundle.config.prediction == "x0" and bundle.config.relative is False
    log = __import__("json").loads((out.parent / "chunk_train_log.json").read_text())
    assert "energy" not in log["curve"][0]


def test_train_threads_flag_caps_torch_threads(tmp_path):
    run_train(tmp_path, ["--steps", "2", "--eval-every", "2", "--threads", "1"])
    assert torch.get_num_threads() == 1
