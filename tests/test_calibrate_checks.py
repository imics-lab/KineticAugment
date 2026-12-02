"""Tests for scripts/calibrate_checks.py helpers (synthetic, no model files needed)."""

import importlib.util
import pickle
from pathlib import Path

import numpy as np
import pytest

from kinetic_augment.generation.checks import SeedContext
from kinetic_augment.generation.fitting import FrameFit

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "calibrate_checks.py"


@pytest.fixture(scope="module")
def cc():
    spec = importlib.util.spec_from_file_location("calibrate_checks_script", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fit():
    return FrameFit(
        body_ok=True,
        body_fit=None,
        rotations=np.zeros((55, 3)),
        hand_ok=np.array([True, False]),
        hand_fits={},
        body_recon=np.full((33, 3), np.nan),
        hand_recon=np.full((2, 21, 3), np.nan),
        body_residual=np.full(6, 0.005),
        hand_rms_mm=np.full(2, 3.0),
    )


def _fake_fit_one(cid, cache, skeleton, model_dir, window):
    seed = SeedContext(arm_lengths=np.full(4, 0.3))
    return cid, ([_fit(), _fit()], 30.0, seed, 2, 0.5), None


def test_parser_options(cc):
    args = cc.build_parser().parse_args([])
    assert args.workers == 1 and args.fits_cache is None
    assert args.cv_target == 0.015 and args.folds == 5
    args = cc.build_parser().parse_args(
        ["--workers", "4", "--fits-cache", "x", "--cv-target", "0.02", "--folds", "3"]
    )
    assert args.workers == 4 and args.fits_cache == Path("x")
    assert args.cv_target == 0.02 and args.folds == 3


def test_fits_cache_round_trip(cc, monkeypatch, tmp_path):
    monkeypatch.setattr(cc, "_fit_one", _fake_fit_one)
    cache = tmp_path / "fits"
    first = cc._fit_clips(["a", "b"], tmp_path, None, "models", "t", 8, fits_cache=cache)
    assert sorted(p.name for p in cache.iterdir()) == ["a.pkl", "b.pkl"]
    assert first[3] == ["a", "b"] and first[5] == 1.0 and first[6] == 4

    def boom(*a, **k):
        raise AssertionError("refit despite cache")

    monkeypatch.setattr(cc, "_fit_one", boom)
    second = cc._fit_clips(["a", "b"], tmp_path, None, "models", "t", 8, fits_cache=cache)
    assert second[3] == ["a", "b"] and second[4] == 4 and second[5] == 0.0 and second[6] == 0
    assert second[1] == [30.0, 30.0]
    assert np.array_equal(second[2][0].arm_lengths, first[2][0].arm_lengths)
    assert len(second[0][0]) == 2
    with open(cache / "a.pkl", "rb") as fh:
        fits, fps, seed = pickle.load(fh)
    assert fps == 30.0 and isinstance(seed, SeedContext)


def test_signers_missing_from_csv_are_their_own(cc, tmp_path):
    csv_path = tmp_path / "g.csv"
    csv_path.write_text("clip_id,signer_id\nx,7\ny,7\n")
    assert cc._signers_of(["x", "y", "z"], csv_path) == ["7", "7", "clip:z"]


def test_truncated_cache_file_is_refitted(cc, monkeypatch, tmp_path):
    monkeypatch.setattr(cc, "_fit_one", _fake_fit_one)
    cache = tmp_path / "fits"
    cc._fit_clips(["a"], tmp_path, None, "models", "t", 8, fits_cache=cache)
    good = (cache / "a.pkl").read_bytes()
    (cache / "a.pkl").write_bytes(good[: len(good) // 2])
    out = cc._fit_clips(["a"], tmp_path, None, "models", "t", 8, fits_cache=cache)
    assert out[3] == ["a"] and out[6] == 2  # refitted
    assert pickle.loads((cache / "a.pkl").read_bytes())[1] == 30.0  # overwritten
    assert [p.name for p in cache.iterdir()] == ["a.pkl"]  # no temp file left
