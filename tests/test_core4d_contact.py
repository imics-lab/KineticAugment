"""Tests for the CORE4D contact-scoring helpers on small synthetic signals."""

import numpy as np
import pytest

from kinetic_augment.augmentations import core4d_contact as cc
from kinetic_augment.augmentations import objects as ob


def test_flag_runs():
    f = np.array([0, 1, 1, 0, 0, 1, 0, 1, 1, 1], bool)
    assert cc.flag_runs(f) == [(1, 2), (5, 5), (7, 9)]
    assert cc.flag_runs(np.zeros(4, bool)) == []


def test_window_iou():
    assert cc.window_iou((0, 9), (5, 14)) == pytest.approx(5 / 15)
    assert cc.window_iou((0, 3), (4, 8)) == 0.0
    assert cc.window_iou((2, 5), (2, 5)) == 1.0


def test_match_windows_errors_and_unmatched():
    gt = [(10, 29), (50, 59), (80, 89)]
    pred = [(12, 31), (52, 70), (200, 210)]
    m = cc.match_windows(pred, gt, min_iou=0.3)
    assert [(p["pred"], p["gt"]) for p in m["pairs"]] == [(0, 0), (1, 1)]
    first = m["pairs"][0]
    assert first["onset_error"] == 2 and first["offset_error"] == 2
    assert first["iou"] == pytest.approx(18 / 22)
    second = m["pairs"][1]  # iou = 8 / 21 >= 0.3, offset error 11
    assert second["onset_error"] == 2 and second["offset_error"] == 11
    assert m["missed"] == [2] and m["false"] == [2]


def test_match_windows_one_to_one_greedy():
    gt = [(0, 9)]
    pred = [(0, 4), (0, 9)]  # the better one wins, the other is a false window
    m = cc.match_windows(pred, gt, min_iou=0.3)
    assert [(p["pred"], p["gt"]) for p in m["pairs"]] == [(1, 0)]
    assert m["false"] == [0] and m["missed"] == []


def test_counts_and_scores_match_reference_kappa():
    rng = np.random.default_rng(0)
    truth = rng.random(200) < 0.4
    pred = np.where(rng.random(200) < 0.8, truth, ~truth)
    keep = rng.random(200) < 0.9
    c = cc.confusion(pred, truth, keep)
    s = cc.scores(c)
    p, r, f = ob.precision_recall_f1(pred[keep], truth[keep])
    assert (s["precision"], s["recall"], s["f1"]) == pytest.approx((p, r, f))
    assert s["kappa"] == pytest.approx(ob.cohens_kappa(pred[keep], truth[keep]))
    assert c["tp"] + c["fp"] + c["fn"] + c["tn"] == keep.sum()


def test_scores_degenerate_and_pooling():
    c = cc.confusion(np.zeros(5, bool), np.zeros(5, bool))
    s = cc.scores(c)
    assert np.isnan(s["kappa"]) and np.isnan(s["f1"])
    both = cc.add_counts(cc.confusion([1, 1, 0, 0], [1, 0, 1, 0]), cc.confusion([1, 0], [1, 0]))
    assert both == {"tp": 2, "fp": 1, "fn": 1, "tn": 2}


def test_verdict_rule():
    assert cc.verdict(0.75, 0.55) == "works"
    assert cc.verdict(0.75, 0.40) == "needs owner review"
    assert cc.verdict(0.39, 0.9) == "fails"
    assert cc.verdict(float("nan"), float("nan")) == "fails"


def _script():
    import importlib.util
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "scripts" / "core4d"
    sys.path.insert(0, str(root.parent / "adl_objects"))
    spec = importlib.util.spec_from_file_location(
        "core4d_contact_methods", root / "contact_methods.py"
    )
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except Exception as exc:  # optional heavy imports (cv2, models) missing
        pytest.skip(f"script not importable: {exc}")
    return mod


def _cache_item(gt, T):
    return {
        "fps": np.array(30.0),
        "wrist_world": np.zeros((T, 2, 3)),
        "nose": np.zeros((T, 3)),
        "flagged": np.zeros(T, bool),
        "gt_flags": gt,
    }


def test_like_for_like_windows_same_construction_for_gt_and_method():
    mod = _script()
    T = 60
    flags = np.zeros((T, 2), bool)
    flags[10:30, 0] = True
    flags[40:42, 0] = True  # a 2-frame flicker: below the 3-frame opening rule, dropped
    d = _cache_item(flags, T)
    pred = lambda d: mod.like_for_like_flags(d, flags)
    gt = lambda d: mod.like_for_like_flags(d, d["gt_flags"])
    out = mod.window_scores([d], pred, gt)
    assert out["gt_windows"] == out["method_windows"] == out["matched"] == 1
    assert out["onset_error_frames"]["median"] == 0 and out["offset_error_frames"]["median"] == 0
    assert out["matched_iou"]["mean"] == 1.0


def test_like_for_like_keeps_real_timing_offset_unpadded():
    mod = _script()
    T = 80
    gt = np.zeros((T, 2), bool)
    gt[30:50, 1] = True
    pred = np.zeros((T, 2), bool)
    pred[35:55, 1] = True  # method is genuinely 5 frames late
    d = _cache_item(gt, T)
    out = mod.window_scores(
        [d], lambda d: mod.like_for_like_flags(d, pred), lambda d: mod.like_for_like_flags(d, gt)
    )
    assert out["onset_error_frames"]["median"] == 5 and out["offset_error_frames"]["median"] == 5
    raw = mod.window_scores([d], lambda d: pred, lambda d: d["gt_flags"])
    assert raw["onset_error_frames"]["median"] == 5


def test_low_kappa_warning():
    assert cc.low_kappa_warning(0.51, 0.22)
    assert cc.low_kappa_warning(0.5, float("nan"))
    assert not cc.low_kappa_warning(0.75, 0.55)  # works
    assert not cc.low_kappa_warning(0.6, 0.55)  # review but kappa >= 0.5
    assert not cc.low_kappa_warning(0.3, 0.1)  # fails, not review
