"""Smoke test of scripts/eval_chunk_model.py on tiny synthetic cached clips (CPU)."""

import csv
import json
import sys
from pathlib import Path

import pytest
import yaml

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

from kinetic_augment.generation.chunk_diffusion import (  # noqa: E402
    ChunkBundle,
    ChunkConfig,
    ChunkDenoiser,
    fit_normalisers,
    median_lengths,
    stack_clips,
)
from kinetic_augment.generation.diffusion import Schedule  # noqa: E402
from kinetic_augment.generation.frames import frames_from_hand_clip  # noqa: E402
from kinetic_augment.body_model.hand_observations import load_hand_clip  # noqa: E402
from test_train_chunk_model import write_clip, write_limits  # noqa: E402


def tiny_bundle(cache, cfg, relative):
    clips = [frames_from_hand_clip(load_hand_clip(cache / f"{c}_hands.npz")) for c in ("c1", "c2")]
    data = stack_clips(clips, [0, 1], cfg.k, cfg.horizon)
    ctx_norm, tgt_norm = fit_normalisers(data, cfg.k, cfg.horizon, relative=relative)
    fb_body, fb_hand = median_lengths(clips)
    return ChunkBundle(
        ChunkDenoiser(cfg, 2), Schedule(cfg.steps), ctx_norm, tgt_norm, ["a", "b"], cfg,
        fb_hand, fb_body,
    )  # fmt: skip


def test_eval_script_smoke(tmp_path):
    import eval_chunk_model

    cache = tmp_path / "cache"
    cache.mkdir()
    rows = [("c1", "a", "1", "train"), ("c2", "b", "1", "train"), ("c3", "a", "2", "val"),
            ("c4", "b", "3", "train")]  # fmt: skip
    for i, (cid, *_rest) in enumerate(rows):
        write_clip(cache / f"{cid}_hands.npz", i)  # wrists at hip height: rest to rest
    csv_path = tmp_path / "clips.csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["clip_id", "gloss", "signer_id", "split"])
        w.writerows(rows)
    limits, lefties = tmp_path / "limits.yaml", tmp_path / "left.yaml"
    write_limits(limits, ["3"])
    yaml.safe_dump({"left_handed_signers": ["2"]}, open(lefties, "w"))

    paths = []
    for name, cfg, rel in (
        ("old", ChunkConfig(k=4, horizon=2, d_model=16, layers=1, heads=2, steps=50), False),
        ("new", ChunkConfig(k=4, horizon=2, d_model=16, layers=1, heads=2, steps=50,
                            prediction="v", relative=True), True),
    ):  # fmt: skip
        p = tmp_path / f"{name}.pt"
        tiny_bundle(cache, cfg, rel).save(p)
        paths.append(str(p))
    out = tmp_path / "eval.json"
    eval_chunk_model.main(
        ["--models", *paths, "--out", str(out), "--cache", str(cache), "--csv", str(csv_path)]
        + ["--limits", str(limits), "--left-handed", str(lefties), "--seeds", "2"]
        + ["--max-clips", "2", "--noise-scale", "0.5", "--persistent-noise"]
    )
    res = json.loads(out.read_text())
    assert set(res) == set(paths)
    for path, model in res.items():
        assert model["signer_clips"] == {"val": {"2": 1}, "held_out_rest": {"3": 1}}
        assert model["n_clips"] == {"val": 1, "held_out_rest": 1}
        for key in ("val", "held_out_rest"):
            r = model[key]
            for field in ("sensitivity", "path_ratio", "jump_ratio", "seed_spread", "pass"):
                assert field in r
            assert set(r["sensitivity"]) == {"0", "20", "40"}
            assert set(r["net_slope"]) == set(r["baseline"]) == {"0", "20", "40"}
            assert set(r["calibration"]) == {"mean_error", "spread", "ratio", "energy"}
            assert r["noise_scale"] == 0.5 and r["persistent_noise"] is True
            assert set(r["finger_turn"]) == {"real", "generated"}
            first = "samples" if path.endswith("new.pt") else "sensitivity"
            assert set(r["pass"]) == {first, "path", "jump"}


def test_evaluate_set_skips_clips_shorter_than_a_window_and_handles_empty(tmp_path):
    import eval_chunk_model

    cache = tmp_path / "cache"
    cache.mkdir()
    write_clip(cache / "c1_hands.npz", 0)
    write_clip(cache / "c2_hands.npz", 1)
    cfg = ChunkConfig(k=4, horizon=2, d_model=16, layers=1, heads=2, steps=50)
    bundle = tiny_bundle(cache, cfg, False)
    short = frames_from_hand_clip(load_hand_clip(cache / "c1_hands.npz"))[:5]  # k < len < k + H
    res = eval_chunk_model.evaluate_set(bundle, [("a", short)], seeds=2)
    assert res == {"n_clips": 0}
    full = frames_from_hand_clip(load_hand_clip(cache / "c2_hands.npz"))
    res = eval_chunk_model.evaluate_set(bundle, [("a", short), ("b", full)], seeds=2)
    assert res["n_clips"] == 1 and "sensitivity" in res
