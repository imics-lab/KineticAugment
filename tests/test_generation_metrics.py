"""Tests for loop metrics (no model files needed)."""

import math

import numpy as np
import pytest

from kinetic_augment.generation.frames import Frame
from kinetic_augment.generation.metrics import motion_jitter, summarize


def _entry(damage=None, flagged=False, follow_on=False):
    return {
        "t": 0,
        "damage": damage,
        "violations": [{"kind": "angle"}] if flagged else [],
        "unchecked": False,
        "fixed": flagged,
        "passes_after_fix": True if flagged else None,
        "mpjpe_before": 0.02,
        "mpjpe_after": 0.01,
        "follow_on": follow_on,
        "seconds": 0.5,
    }


def test_summarize_counts():
    dmg = {"kind": "joint_jump", "magnitude": 0.06}
    logs = [_entry(dmg, True), _entry(dmg, False)]
    logs += [_entry(flagged=True)] + [_entry() for _ in range(7)]
    logs += [_entry(flagged=True, follow_on=True)]
    s = summarize(logs)
    assert s["recall"]["joint_jump"][0.06] == 0.5
    assert s["fp_rate"] == 1 / 8
    assert s["follow_on_count"] == 1
    assert s["fp_rate_raw"] == 2 / 9  # follow_on frame included
    assert math.isclose(s["precision"], 1 / 2)
    assert s["repass_rate"] == 1.0
    assert math.isclose(s["seconds_per_frame"], 0.5)
    assert math.isclose(s["mpjpe"]["joint_jump"]["before"], 0.02)


def test_summarize_excludes_unchecked():
    dmg = {"kind": "joint_jump", "magnitude": 0.06}
    base = [_entry(dmg, True), _entry(dmg, False), _entry(flagged=True)]
    base += [_entry() for _ in range(2)]
    a = summarize(base)
    un_d, un_c = _entry(dmg, False), _entry()
    un_d["unchecked"] = un_c["unchecked"] = True
    b = summarize(base + [un_d, un_c])
    assert b["recall"] == a["recall"] == {"joint_jump": {0.06: 0.5}}
    assert a["fp_rate"] == pytest.approx(1 / 3)
    assert b["fp_rate"] == pytest.approx(1 / 3)  # 1/4 if unchecked frames were counted
    assert b["precision"] == a["precision"]
    assert b["unchecked_count"] == 2


def _frames(n=10):
    out = []
    for t in range(n):
        body = np.zeros((33, 3))
        body[:, 0] = 0.01 * t
        out.append(Frame(body, np.ones(33, bool), np.zeros((2, 21, 3)), np.zeros(2, dtype=bool)))
    return out


def test_motion_jitter():
    frames = _frames()
    assert motion_jitter(frames, 30.0) < 1e-6
    frames[5].body[13, 1] += 0.01
    # Landmark 13 only: the spike gives second differences 0.01, -0.02, 0.01 at frames 4-6 of the
    # 8 interior steps, summed over 6 landmarks x 3 coordinates x 8 steps.
    expected = (0.01 + 0.02 + 0.01) / (6 * 3 * 8) * 30.0**2
    assert motion_jitter(frames, 30.0) == pytest.approx(expected)
    # Masking the spiked landmark in the spiked frame removes it; those steps become NaN.
    frames[5].body_valid[13] = False
    assert motion_jitter(frames, 30.0) < 1e-6


def test_summarize_fp_rate_raw_includes_follow_on():
    logs = [_entry() for _ in range(6)] + [_entry(flagged=True)]
    logs += [_entry(flagged=True, follow_on=True) for _ in range(2)]
    s = summarize(logs)
    assert s["fp_rate"] == 1 / 7
    assert s["fp_rate_raw"] == 3 / 9
