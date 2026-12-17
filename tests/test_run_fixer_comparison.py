"""Tests for the Phase 2b comparison script's helpers (synthetic data only)."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_fixer_comparison import (  # noqa: E402
    ALL_CONFIGS,
    build_parser,
    dtw_distance,
    flagged_frames,
    flicker_count,
    log_counts,
    parse_configs,
    pool_rows,
)

from kinetic_augment.generation.frames import Frame  # noqa: E402


def _frame(left: bool, right: bool) -> Frame:
    return Frame(
        body=np.zeros((33, 3)),
        body_valid=np.ones(33, bool),
        hands=np.zeros((2, 21, 3)),
        hand_valid=np.array([left, right]),
    )


def test_defaults_and_config_selection():
    args = build_parser().parse_args([])
    assert args.configs == ALL_CONFIGS
    assert args.max_clips == 24 and args.guide_scale == 1.0
    assert args.limits == Path("configs/generation_limits_v2.yaml")
    args = build_parser().parse_args(["--configs", "new_none,new_C", "--max-clips", "1"])
    assert args.configs == ["new_none", "new_C"] and args.max_clips == 1


def test_unknown_config_rejected():
    with pytest.raises(argparse.ArgumentTypeError):
        parse_configs("new_none,bogus")


def test_dtw_identical_is_zero_and_symmetric():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(12, 6, 3)), rng.normal(size=(9, 6, 3))
    assert dtw_distance(a, a) == 0.0
    assert dtw_distance(a, b) == pytest.approx(dtw_distance(b, a))
    assert dtw_distance(a, b) > 0


def test_dtw_tolerates_nan_and_time_warp():
    a = np.linspace(0, 1, 10)[:, None, None] * np.ones((10, 2, 3))
    slow = np.repeat(a, 2, axis=0)
    assert dtw_distance(a, slow) == pytest.approx(0.0)
    b = a.copy()
    b[3] = np.nan
    assert np.isfinite(dtw_distance(a, b))


def test_flicker_counts_presence_changes_from_last_seed_frame():
    frames = [_frame(True, False)] * 2  # k = 2 seed frames, last has the left hand
    frames += [_frame(True, False), _frame(False, False), _frame(True, True), _frame(True, True)]
    # left: on->on->off->on->on = 2 changes; right: off->off->off->on->on = 1
    assert flicker_count(frames, 2) == 3
    assert flicker_count([_frame(True, True)] * 5, 2) == 0


def test_log_counts():
    log = [
        {"unchecked": True, "violations": [], "passes_after_fix": None, "seconds": 1.0},
        {"unchecked": False, "violations": [], "passes_after_fix": None, "seconds": 1.0},
        {"unchecked": False, "violations": [1], "passes_after_fix": True, "seconds": 1.0},
        {"unchecked": False, "violations": [1], "passes_after_fix": False, "seconds": 1.0},
    ]
    assert log_counts(log, True) == (3, 2, 1, 2, 4.0)
    assert log_counts(log, False)[3] == 0


def _row(checked, flagged, failed, fixes, jitter, seconds=1.0, n=10, tries=(0, 0), fb=0):
    return {
        "checked": checked,
        "flagged": flagged,
        "failed_after": failed,
        "fixes": fixes,
        "jitter": jitter,
        "bone_cv": 0.1,
        "arm_growth": 1.0,
        "hand_present": 0.5,
        "flicker": 2,
        "dtw": None,
        "seconds": seconds,
        "n_generated": n,
        "tries_sum": tries[0],
        "tries_n": tries[1],
        "fallbacks": fb,
    }


def test_pool_rows_weights_rates_by_frames_and_means_clip_metrics():
    rows = [
        _row(10, 4, 1, 4, 2.0, seconds=5.0, n=10, tries=(8, 4), fb=1),
        _row(30, 6, 3, 6, 4.0, seconds=15.0, n=30, tries=(6, 6), fb=2),
    ]
    p = pool_rows(rows)
    assert p["clips"] == 2
    assert p["raw_flag_rate"] == pytest.approx(10 / 40)
    assert p["after_fix_failure_rate"] == pytest.approx(4 / 40)
    assert p["fixes_per_clip"] == 5.0
    assert p["jitter"] == pytest.approx(3.0)
    assert p["seconds_per_frame"] == pytest.approx(0.5)
    assert p["mean_tries"] == pytest.approx(14 / 10)
    assert p["fallback_share"] == pytest.approx(3 / 10)
    assert p["nearest_train_dtw"] is None


def test_pool_rows_without_fixes_has_no_fallback_share():
    p = pool_rows([_row(10, 2, 2, 0, 1.0)])
    assert p["fallback_share"] is None and p["mean_tries"] is None


def test_flagged_frames_records_kinds_joints_and_outcome():
    v = lambda kind, joint: {"kind": kind, "joint": joint}  # noqa: E731
    log = [
        {"t": 16, "unchecked": True, "violations": [v("angle", 3)], "passes_after_fix": None},
        {"t": 17, "unchecked": False, "violations": [], "passes_after_fix": None},
        {
            "t": 18,
            "unchecked": False,
            "violations": [v("angle", 16), v("speed", 16), v("angle", 17)],
            "passes_after_fix": False,
        },
    ]
    assert flagged_frames(log) == [
        {"t": 18, "kinds": ["angle", "speed"], "joints": [16, 17], "passes_after_fix": False}
    ]


def test_pool_rows_counts_after_fix_failures_by_kind():
    a = _row(10, 2, 1, 2, 1.0)
    a["flagged_frames"] = [
        {"t": 1, "kinds": ["angle", "speed"], "joints": [1], "passes_after_fix": False},
        {"t": 2, "kinds": ["angle"], "joints": [1], "passes_after_fix": True},
    ]
    p = pool_rows([a, _row(10, 0, 0, 0, 1.0)])
    assert p["flagged_frames_by_kind"] == {"angle": 2, "speed": 1}
    assert p["after_fix_failures_by_kind"] == {"angle": 1, "speed": 1}


def test_load_right_handed_mirrors_only_left_handed_signers(tmp_path):
    from run_fixer_comparison import load_right_handed
    from test_train_chunk_model import write_clip

    path = tmp_path / "c_hands.npz"
    write_clip(path, 0)
    plain = load_right_handed(path, False)
    mirrored = load_right_handed(path, True)
    assert len(plain) == len(mirrored)
    assert not np.allclose(plain[3].body[16], mirrored[3].body[16])
    assert build_parser().parse_args([]).left_handed == Path("configs/left_handed_signers.yaml")


def test_noise_flags_default_off_and_parse():
    args = build_parser().parse_args([])
    assert args.noise_scale == 1.0 and not args.persistent_noise and args.noise_drift is None
    assert not args.no_real
    args = build_parser().parse_args(["--noise-drift", "0.2", "--persistent-noise"])
    assert args.noise_drift == 0.2 and args.persistent_noise


def test_get_plausibility_calibrates_on_right_handed_clips(tmp_path):
    from run_fixer_comparison import get_plausibility
    from test_train_chunk_model import write_clip

    for i in range(2):
        write_clip(tmp_path / f"c{i}_hands.npz", i)
    rows = [{"clip_id": "c0", "signer_id": "1"}, {"clip_id": "c1", "signer_id": "2"}]

    def run(lefties, name):
        args = argparse.Namespace(cache=tmp_path, plausibility=tmp_path / name)
        return get_plausibility(args, rows, lefties)

    plain, mirrored = run(frozenset(), "a.yaml"), run(frozenset({"1", "2"}), "b.yaml")
    assert mirrored.meta["right_handed"] is True
    # mirroring swaps the left and right body landmarks' speed caps
    np.testing.assert_allclose(mirrored.speed_mps[15], plain.speed_mps[16], rtol=1e-6)
